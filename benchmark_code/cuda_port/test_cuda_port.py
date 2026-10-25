"""End-to-end acceptance tests; only this runner launches the GPU executable."""
import argparse
import json
from pathlib import Path
import subprocess
import unittest

EXE = None


class CudaPortAcceptance(unittest.TestCase):
    def invoke(self, argument):
        self.assertTrue(EXE.is_file(), f"CUDA port executable has not been built: {EXE}")
        result = subprocess.run([str(EXE), argument], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=90)
        records = []
        for line in result.stdout.splitlines():
            if line.strip().startswith("{"):
                records.append(json.loads(line))
        return result, records

    def test_stable_path_matches_cpu_reference_on_edge_cases(self):
        result, records = self.invoke("--self-test")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(records, result.stdout)
        report = records[-1]
        self.assertEqual(report["mode"], "self-test")
        self.assertTrue(report["passed"], report)
        self.assertGreaterEqual(report["cases"], 8)
        self.assertGreaterEqual(report["max_abs_output_error"], 0)

    def test_original_variance_formula_exposes_legacy_input_error(self):
        result, records = self.invoke("--moments-check")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertTrue(records, result.stdout)
        report = records[-1]
        self.assertEqual(report["mode"], "moments-check")
        self.assertFalse(report["passed"], report)
        self.assertGreater(report["max_abs_variance_error"], 1.0)

    def test_profile_runs_four_complete_layernorm_calls(self):
        result, records = self.invoke("--profile")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(records, result.stdout)
        report = records[-1]
        self.assertEqual(report["mode"], "profile")
        self.assertEqual((report["rows"], report["cols"]), (64, 1024))
        self.assertEqual(report["launches"], 4)
        self.assertTrue(report["passed"], report)

    def test_unknown_arguments_are_rejected(self):
        result, _ = self.invoke("--not-a-valid-option")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("Usage", result.stdout + result.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    args = parser.parse_args()
    EXE = args.exe.resolve()
    unittest.main(argv=[__file__], verbosity=2)
