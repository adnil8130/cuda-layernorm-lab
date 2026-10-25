"""Compare exported NCU wide CSVs without importing CUDA or launching a GPU."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


METRICS = {
    "duration_ns": "gpu__time_duration.sum",
    "sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_throughput_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "compute_memory_throughput_pct": "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "achieved_occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "registers_per_thread": "launch__registers_per_thread",
    "dram_read_bytes": "dram__bytes_read.sum",
    "dram_write_bytes": "dram__bytes_write.sum",
    "l2_sectors": "lts__t_sectors.sum",
    "global_load_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "global_load_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "global_store_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "global_store_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
}
BASELINE_ORDER = ["average_kernel", "variant_kernel", "output_kernel"] * 3


def number(value):
    if value is None or value.strip().lower() in ("", "n/a", "nan", "not supported"):
        return None
    result = float(value.replace(",", "").replace("%", ""))
    if not math.isfinite(result):
        raise ValueError(f"Non-finite metric: {value!r}")
    return result


def optional_metadata(directory):
    """Capture scripts put common metadata beside their profile subdirectories."""
    for path in (directory / "metadata.json", directory.parent / "metadata.json"):
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise ValueError(f"{path}: metadata must be an object")
            # Unknown keys are retained verbatim; absent metadata is reported explicitly.
            for key, expected in (("shape", [64, 1024]), ("dtype", "float32"), ("eps", 1e-5)):
                if key not in data:
                    continue
                actual = data[key]
                valid = actual == expected
                if key == "dtype":
                    valid = str(actual).lower() in ("float32", "fp32", "float")
                if key == "eps":
                    valid = math.isclose(float(actual), expected, rel_tol=1e-6)
                if not valid:
                    raise ValueError(f"{path}: incompatible {key}: {actual!r}")
            return {"path": str(path.resolve()), "data": data}
    return None


def read_profile(directory, label):
    path = directory / "metrics-raw.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.reader(stream) if any(cell.strip() for cell in row)]
    if len(rows) < 3 or "Kernel Name" not in rows[0]:
        raise ValueError(f"{path}: expected NCU wide CSV header, unit row, records")
    header, unit_row, data = rows[0], rows[1], rows[2:]
    if len(header) != len(set(header)):
        raise ValueError(f"{path}: duplicate CSV columns")
    units = dict(zip(header, unit_row))
    if units.get(METRICS["duration_ns"]) not in ("ns", "nsecond"):
        raise ValueError(f"{path}: duration unit must be ns, got {units.get(METRICS['duration_ns'])!r}")
    expected_count = 3 if label == "fused" else 9
    if len(data) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} records, got {len(data)}")
    records = []
    for index, values in enumerate(data):
        if len(values) != len(header):
            raise ValueError(f"{path}: record {index} has {len(values)} columns, expected {len(header)}")
        row = dict(zip(header, values))
        name = row["Kernel Name"].split("(")[0].strip()
        if name.startswith("void "):
            name = name[len("void "):]
        if label == "fused":
            if not name.startswith("layernorm_cuda_fused"):
                raise ValueError(f"{path}: unexpected fused kernel {name!r}")
            if row.get("Grid Size") != "(64, 1, 1)" or row.get("Block Size") != "(256, 1, 1)":
                raise ValueError(f"{path}: fused launch must be grid=64, block=256")
        elif name != BASELINE_ORDER[index]:
            raise ValueError(f"{path}: incorrect kernel order at record {index}: {name!r}")
        if label != "fused" and (row.get("Grid Size") != "(64, 1, 1)" or row.get("Block Size") != "(1024, 1, 1)"):
            raise ValueError(f"{path}: baseline launch must be grid=64, block=1024")
        gpu = row.get("device__attribute_display_name", "").strip()
        if not gpu:
            raise ValueError(f"{path}: missing GPU name in record {index}")
        record = {
            "label": label, "record_index": index, "source_id": row.get("ID"),
            "cycle": index + 1 if label == "fused" else index // 3 + 1,
            "kernel": name, "kernel_full_name": row["Kernel Name"],
            "gpu": gpu, "grid": row.get("Grid Size"), "block": row.get("Block Size"),
        }
        for key, metric in METRICS.items():
            record[key] = number(row.get(metric))
        if record["duration_ns"] is None or record["duration_ns"] <= 0:
            raise ValueError(f"{path}: missing or nonpositive duration in record {index}")
        read, write = record["dram_read_bytes"], record["dram_write_bytes"]
        record["dram_bytes"] = None if read is None or write is None else read + write
        sectors = record["l2_sectors"]
        record["l2_bytes"] = None if sectors is None else sectors * 32
        for operation in ("load", "store"):
            sectors = record[f"global_{operation}_sectors"]
            requests = record[f"global_{operation}_requests"]
            record[f"{operation}_sectors_per_request"] = (
                None if sectors is None or requests in (None, 0) else sectors / requests
            )
        records.append(record)
    call_times = [
        sum(record["duration_ns"] for record in records if record["cycle"] == cycle) / 1000
        for cycle in (1, 2, 3)
    ]
    return {
        "directory": str(directory.resolve()), "record_count": len(records),
        "metadata": optional_metadata(directory),
        "metric_units": {key: units.get(metric) for key, metric in METRICS.items()},
        "records": records, "call_duration_us_samples": call_times,
        "median_call_duration_us": statistics.median(call_times),
    }


def compare(old_dir, baseline_dir, fused_dir, out):
    if out.resolve() in {directory.resolve() for directory in (old_dir, baseline_dir, fused_dir)}:
        raise ValueError("Output directory must differ from profile directories; preserve source analysis files")
    profiles = {
        "old": read_profile(old_dir, "old"),
        "newbaseline": read_profile(baseline_dir, "newbaseline"),
        "fused": read_profile(fused_dir, "fused"),
    }
    gpu_names = {record["gpu"] for profile in profiles.values() for record in profile["records"]}
    if len(gpu_names) != 1:
        raise ValueError(f"GPU mismatch across profiles: {sorted(gpu_names)}")
    fused_time = profiles["fused"]["median_call_duration_us"]
    speedups = {
        "old_over_fused": profiles["old"]["median_call_duration_us"] / fused_time,
        "fresh_baseline_over_fused": profiles["newbaseline"]["median_call_duration_us"] / fused_time,
    }
    warnings = [
        "这是 XPU 思想的独立 CUDA 移植；原始 moment 方差改为平移 FP32 Welford。",
        "NCU full-set per-kernel replay、cache-control all、base 时钟条件下的隔离时长比较。",
        "旧与重测 baseline 每组三个 kernel 时长求和，再对三组取中位数；fused 对三条时长取中位数。",
        "三个 kernel 时长和不含 launch 间隔；冷缓存边界也与融合 kernel 不同，不能等同端到端收益。",
        "每个实现只有三个调用样本；微小差异及 PM Sampling 结果需谨慎解读。",
        "百分比指标逐记录保留，不相加；DRAM 字节=read+write，L2 字节=sectors×32。",
        "GPU 名称一致不能证明驱动、实际时钟、后台负载和编译参数完全相同。",
    ]
    missing = [label for label, profile in profiles.items() if profile["metadata"] is None]
    if missing:
        warnings.append("以下输入缺少 metadata.json，shape/dtype/eps 仅可参照源码与旧报告，未由元数据验证：" + ", ".join(missing))
    result = {
        "gpu": next(iter(gpu_names)), "profiles": profiles, "speedups": speedups,
        "expected_workload": {"shape": [64, 1024], "dtype": "float32", "eps": 1e-5,
                              "input": "contiguous integers 1..65536", "gamma": 1.0, "beta": 0.0,
                              "variance": "population variance (divide by 1024)"},
        "warnings": warnings,
    }
    lines = ["# LayerNorm CUDA 移植 NCU 比较", "", f"GPU：{result['gpu']}。", "",
             "| 实现 | 记录数 | 三个调用时长 / μs | 中位数 / μs |",
             "|---|---:|---|---:|"]
    for label, profile in profiles.items():
        times = ", ".join(f"{value:.3f}" for value in profile["call_duration_us_samples"])
        lines.append(f"| {label} | {profile['record_count']} | {times} | {profile['median_call_duration_us']:.3f} |")
    lines += ["", f"旧 baseline / fused：**{speedups['old_over_fused']:.3f}×**。",
              f"同轮重测 baseline / fused：**{speedups['fresh_baseline_over_fused']:.3f}×**。", ""]
    lines += ["- " + warning for warning in warnings]
    lines += ["", "comparison.json 保留元数据、每条记录、单位、各轮时长及未舍入比值；selected-metrics.csv 为 9+9+3 条记录。", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")
    records = [record for profile in profiles.values() for record in profile["records"]]
    with (out / "selected-metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("old-dir", "baseline-dir", "fused-dir", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.old_dir, args.baseline_dir, args.fused_dir, args.out)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Comparison failed: {error}\n")
    print(json.dumps({"gpu": result["gpu"], "speedups": result["speedups"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
