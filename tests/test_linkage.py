import unittest

import numpy as np

from robotics_math import linkage as link


class LinkageTests(unittest.TestCase):
    def test_loop_closure_and_branch(self):
        for q in np.linspace(link.Q0, link.Q1, 51):
            arms, _, _ = link.pose(q)
            np.testing.assert_allclose(abs(arms), [link.A, link.B, link.C], atol=1e-12)
            self.assertLess(abs(arms[0] + arms[1] - link.D - arms[2]), 1e-12)
        reference = 0.120 - 0.030j
        self.assertLess(abs(link.D + link.pose(0)[0][2] - reference), 0.0003)

    def test_sector_boundaries(self):
        first, other = link.sectors()
        self.assertAlmostEqual(np.ptp(first), np.ptp(other))
        self.assertAlmostEqual(link.angle_at(link.DURATION), link.Q1)
        with self.assertRaises(ValueError):
            link.pose(link.Q1 + 0.01)
        for q in first:
            with self.assertRaises(ValueError):
                link.torque(q)

    def test_two_inverse_dynamics_methods(self):
        _, analytic, balance = link.compare()
        np.testing.assert_allclose(analytic, balance, atol=1e-5, rtol=0)
        self.assertAlmostEqual(link.torque(0.0), 0.1319885, places=6)

    def test_final_toggle_growth(self):
        delta = np.radians([0.1, 0.01, 0.001])
        tau = np.array([link.torque(link.Q1 - e) for e in delta])
        # Leading order is inverse-square in the remaining angle.
        np.testing.assert_allclose(tau[1:] / tau[:-1], [100, 100], rtol=0.05)
