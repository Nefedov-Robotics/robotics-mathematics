import unittest

import numpy as np
from scipy.integrate import quad

from robotics_math import motion


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trip = motion.plan()

    def test_endpoints_and_arc_length(self):
        p = self.trip
        np.testing.assert_allclose(p.x[[0, -1]], [0, 4])
        np.testing.assert_allclose(p.speed[[0, -1]], [0, 0])
        self.assertEqual(p.y[0], 0)
        self.assertTrue(np.all(np.diff(p.time) > 0))
        reference = quad(motion.arc_factor, 0, motion.END)[0]
        self.assertAlmostEqual(p.s[-1], reference, places=8)

    def test_velocity_integrates_to_distance(self):
        p = self.trip
        dt = np.diff(p.time)
        np.testing.assert_allclose(np.diff(p.speed), p.tangential * dt, atol=1e-10)
        distance = 0.5 * (p.speed[:-1] + p.speed[1:]) * dt
        np.testing.assert_allclose(distance, np.diff(p.s), atol=1e-12)

    def test_limits_and_interior_curvature(self):
        p = self.trip
        self.assertLessEqual(p.speed.max(), motion.V_MAX + 1e-10)
        self.assertLessEqual(abs(p.tangential).max(), motion.AT_MAX + 1e-9)
        self.assertLessEqual(p.normal_bound, motion.AN_MAX + 1e-9)
        # Independently check interior points by direct arc length integration.
        for i in np.r_[0, np.linspace(1, len(p.x)-2, 60, dtype=int)]:
            mid = (p.x[i] + p.x[i+1]) / 2
            arc = quad(motion.arc_factor, p.x[i], mid, epsabs=1e-15)[0]
            w_mid = p.speed[i]**2 + 2 * p.tangential[i] * arc
            self.assertLessEqual(w_mid * motion.curvature(mid), motion.AN_MAX + 1e-8)

    def test_convergence(self):
        p = self.trip
        coarse = motion.plan(1000)
        gap = p.time[-1] - p.lower_time
        self.assertTrue(0 <= gap < 0.00035)
        self.assertLess(gap, coarse.time[-1] - coarse.lower_time)
        self.assertLess(p.time[-1], 6)
        with self.assertRaises(ValueError):
            motion.plan(2)
