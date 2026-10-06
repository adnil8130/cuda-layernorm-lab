"""Numerical acceptance checks; standard-library only."""
import importlib.util
import math
from pathlib import Path
import unittest


class ModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("precision_lab.py")
        assert path.exists(), "precision_lab.py must implement the numerical model"
        spec = importlib.util.spec_from_file_location("precision_lab", path)
        cls.lab = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.lab)

    def test_known_rounding_and_overflow(self):
        q = self.lab.quantize
        self.assertEqual(q(1.00048828125, "fp16"), 1.0)  # exact tie, even
        self.assertEqual(q(1.00146484375, "fp16"), 1.001953125)
        self.assertEqual(q(65504, "fp16"), 65504)
        self.assertTrue(math.isinf(q(65520, "fp16")))
        self.assertEqual(q(2**-24, "fp16"), 2**-24)
        self.assertEqual(q(2**-25, "fp16"), 0)
        self.assertEqual(q(1.00390625, "bf16"), 1.0)
        self.assertEqual(q(70000, "bf16"), 70144)
        self.assertTrue(math.isnan(q(math.nan, "bf16")))

    def test_hand_calculation(self):
        y, mean, var = self.lab.layer_norm([1, 2, 3, 4], "fp32", "fp32")
        self.assertEqual(mean, 2.5)
        self.assertEqual(var, 1.25)
        self.assertLess(max(abs(a-b) for a,b in zip(y, self.lab.reference([1,2,3,4]))), 2e-6)

    def test_constant_and_information_loss(self):
        y, _, var = self.lab.layer_norm([7]*33, "fp16", "fp32")
        self.assertEqual(var, 0)
        self.assertEqual(y, [0]*33)
        close = [1000, 1000.1, 1000.2, 1000.3]
        y, _, _ = self.lab.layer_norm(close, "bf16", "fp32")
        self.assertEqual(y, [0]*4)
        self.assertGreater(max(abs(v) for v in self.lab.reference(close)), 1)

    def test_extreme_is_not_silently_accepted(self):
        _, _, var = self.lab.layer_norm([60000,-60000]*2, "fp16", "fp16")
        self.assertTrue(math.isinf(var))
        y, _, var = self.lab.layer_norm([60000,-60000]*2, "fp16", "fp32")
        self.assertTrue(math.isfinite(var))
        self.assertTrue(all(math.isfinite(v) for v in y))
        with self.assertRaises(ValueError):
            self.lab.layer_norm([], "fp32", "fp32")


if __name__ == "__main__":
    unittest.main()
