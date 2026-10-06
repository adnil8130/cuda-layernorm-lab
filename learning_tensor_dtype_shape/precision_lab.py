"""CPU teaching model, not a CUDA or PyTorch implementation.

Round each arithmetic result; reduce left to right. This intentionally exposes
precision loss. It does not model warp reduction, FMA, GPU rsqrt or flush-to-zero.
Input/output use storage_dtype. Statistics/arithmetic use arithmetic_dtype.
Gamma=1, beta=0. Reference uses binary64 and math.fsum on the same stored input.
"""
import math
import struct


def quantize(value, dtype):
    """Round to nearest, ties to even; keep overflow as signed infinity."""
    value = float(value)
    if dtype not in ("fp32", "fp16", "bf16"):
        raise ValueError("dtype must be fp32, fp16 or bf16")
    if dtype in ("fp32", "fp16"):
        fmt = "f" if dtype == "fp32" else "e"
        try:
            return struct.unpack("<" + fmt, struct.pack("<" + fmt, value))[0]
        except OverflowError:
            return math.copysign(math.inf, value)
    value = quantize(value, "fp32")
    if not math.isfinite(value):
        return value
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def reference(row, eps=1e-5):
    if not row or not math.isfinite(eps) or eps <= 0:
        raise ValueError("reference requires nonempty row and positive finite eps")
    if not all(math.isfinite(x) for x in row):
        return [math.nan] * len(row)
    mean = math.fsum(row) / len(row)
    var = math.fsum((x - mean)**2 for x in row) / len(row)
    return [(x - mean) / math.sqrt(var + eps) for x in row]


def layer_norm(row, storage_dtype, arithmetic_dtype, eps=1e-5):
    if not row or not math.isfinite(eps) or eps <= 0:
        raise ValueError("model requires nonempty row and positive finite eps")
    x = [quantize(v, storage_dtype) for v in row]
    q = lambda v: quantize(v, arithmetic_dtype)
    n = q(len(x))
    total = q(0)
    for v in x:
        total = q(total + q(v))
    mean = q(total / n)
    total = q(0)
    for v in x:
        d = q(q(v) - mean)
        total = q(total + q(d * d))
    variance = q(total / n)
    denom = q(math.sqrt(q(variance + q(eps))))
    output = []
    for v in x:
        d = q(q(v) - mean)
        result = d / denom if denom != 0 else (math.nan if d == 0 else math.copysign(math.inf, d))
        output.append(quantize(q(result), storage_dtype))
    return output, mean, variance


def max_error(actual, expected):
    if not all(math.isfinite(v) for v in actual + expected):
        return math.nan
    return max(abs(a-b) for a, b in zip(actual, expected))


def run():
    cases = {
        "hand4": [1, 2, 3, 4],
        "constant33": [7]*33,
        "close4": [1000, 1000.1, 1000.2, 1000.3],
        "tail33": [(j % 11 - 5) / 8 for j in range(33)],
        "width1024": [(j % 17 - 8) / 8 for j in range(1024)],
        "width2048": [(j % 17 - 8) / 8 for j in range(2048)],
        "width4096": [(j % 17 - 8) / 8 for j in range(4096)],
        "extreme60000": [60000, -60000]*2,
        "cast70000": [70000, -70000]*2,
        "fp32_square_overflow": [3e38, -3e38]*2,
    }
    modes = [("fp32", "fp32"), ("fp16", "fp32"), ("fp16", "fp16"),
             ("bf16", "fp32"), ("bf16", "bf16")]
    print("CPU SIMULATION: scalar sequential reduction; gamma=1, beta=0, eps=1e-5")
    print("Storage = input/output; arithmetic = every operation + statistics.")
    print("err_same: binary64 reference after input cast; err_original: before cast.")
    print("NONFINITE_STATS is an observation, never a numerical PASS. No GPU timing.\n")
    print(f"{'case':24} {'in/out':7} {'arith':6} {'mean':>12} {'variance':>12} {'err_same':>12} {'err_original':>12} status")
    for name, row in cases.items():
        original = [quantize(x, "fp32") for x in row]
        ref_original = reference(original)
        for storage, arithmetic in modes:
            cast = [quantize(v, storage) for v in original]
            y, mean, var = layer_norm(original, storage, arithmetic)
            finite = all(math.isfinite(v) for v in cast + y + [mean, var])
            status = "FINITE" if finite else "NONFINITE_STATS/INPUT/OUTPUT"
            print(f"{name:24} {storage:7} {arithmetic:6} {mean:12.8g} {var:12.8g} "
                  f"{max_error(y, reference(cast)):12.6g} {max_error(y, ref_original):12.6g} {status}")
    print("\nFINITE does not assert accuracy. Inspect both errors and the stored input.")


if __name__ == "__main__":
    run()
