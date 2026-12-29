from pathlib import Path
import unittest

import numpy as np

from robotics_math.calibration import calibrate, monotone_table


class SensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = calibrate(Path(__file__).resolve().parents[1] / "data/calibration.csv")

    def test_flagged_rows_are_original_observations(self):
        np.testing.assert_array_equal(np.flatnonzero(~self.model.keep) + 1, [5, 12, 13, 15])
        self.assertEqual(len(self.model.volts), 40)

    def test_order_is_preserved_between_knots(self):
        values = self.model.force(np.linspace(4, 10, 2001))
        self.assertTrue(np.all(np.diff(values) >= -1e-10))
        self.assertIsInstance(self.model.force(6), float)
        self.assertAlmostEqual(values[1000], self.model.force(7))

    def test_reject_or_clip_invalid_voltage(self):
        with self.assertWarns(UserWarning):
            result = self.model.force([3, 11])
        np.testing.assert_allclose(result, self.model.force([4, 10]))
        with self.assertRaises(ValueError):
            self.model.force(3, strict=True)
        with self.assertRaises(ValueError):
            self.model.force(np.nan)

    def test_fit_and_prediction_are_distinct(self):
        m = self.model.metrics
        self.assertAlmostEqual(m["Monotone"]["rmse_N"], 4.619, places=3)
        self.assertLess(m["Quadratic"]["interior_cv_rmse_N"],
                        m["Monotone"]["interior_cv_rmse_N"])
        self.assertGreater(m["Monotone"]["interior_cv_rmse_N"], 7)

    def test_linear_data_survive_smoothing(self):
        x = np.array([1.0, 1.4, 2.5, 2.8, 3.0])
        table = monotone_table(x, 5 + 2*x)
        np.testing.assert_allclose(table(x), 5 + 2*x)
