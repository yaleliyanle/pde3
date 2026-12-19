"""Cross-check the tridiagonal solver independently of the plotting pipeline."""

import unittest

import numpy as np
from scipy.linalg import expm

from experiments import continuous_step, sampled_step, semidiscrete
from rod import METHODS, Stepper, evolve, modal_limit, sine


class RodTests(unittest.TestCase):
    def test_zero_and_boundary(self):
        for name in (*METHODS, "R-CN"):
            for m in (2, 5, 100):
                stepper = Stepper(name, m, 0.3)
                np.testing.assert_array_equal(stepper.run(np.zeros(m + 1), 3), 0)
                np.testing.assert_array_equal(stepper.run(sine(m), 3)[[0, -1]], 0)
                with self.assertRaises(ValueError):
                    stepper.run(np.ones(m + 1), 1)

    def test_dense_oracle_and_residual(self):
        m, r = 19, 3.8
        a = 2 * np.eye(m - 1) - np.eye(m - 1, k=1) - np.eye(m - 1, k=-1)
        u = np.random.default_rng(91).normal(size=m - 1)
        eye = np.eye(m - 1)
        for name, theta in (("FTCS", 0), ("BE", 1), ("CN", 0.5)):
            left = eye + r * theta * a
            right = (eye - r * (1 - theta) * a) @ u
            x = Stepper(name, m, r).step(np.pad(u, 1))[1:-1]
            np.testing.assert_allclose(x, np.linalg.solve(left, right), atol=3e-14)
            self.assertLess(np.max(abs(left @ x - right)) / np.max(abs(right)), 1e-14)
        np.testing.assert_allclose(
            semidiscrete(np.pad(u, 1), r / m**2)[1:-1], expm(-r * a) @ u, atol=2e-14
        )

    def test_rannacher_clock(self):
        m, r = 100, 5
        u = sampled_step(m)
        expected = Stepper("BE", m, r / 2).run(u, 2)
        result = Stepper("R-CN", m, r)
        np.testing.assert_allclose(result.step(u), expected, atol=1e-15)
        for n in (1, 2, 3, 1000):
            reference = Stepper("CN", m, r).run(expected, n - 1)
            np.testing.assert_allclose(
                evolve("R-CN", u, n * r / m**2, n), reference, atol=2e-14
            )

    def test_threshold_and_sign(self):
        m = 100
        v = sine(m, 99)
        for offset in (-1e-5, 0, 1e-5):
            w = Stepper("FTCS", m, modal_limit(m) + offset).step(v)
            self.assertAlmostEqual(
                (w @ v) / (v @ v), -1 - 2 * offset / modal_limit(m), places=13
            )
        u = sampled_step(m)
        for name, sign in (("CN", -1), ("R-CN", 1)):
            stepper = Stepper(name, m, 5)
            p = [u @ v]
            x = u
            for _ in range(3):
                x = stepper.step(x)
                p.append(x @ v)
            self.assertEqual(np.sign(p[1] / p[0]), sign)
            self.assertLess(p[2] * p[1], 0)
            self.assertLess(p[3] * p[2], 0)

    def test_eigenmode_all_steps(self):
        m, r = 17, 0.36
        for k in range(1, m):
            v = sine(m, k)
            z = 2 * r * (1 - np.cos(k * np.pi / m))
            cn = (2 - z) / (2 + z)
            for name, expected in (
                ("BE", (1 + z) ** -7),
                ("FTCS", (1 - z) ** 7),
                ("CN", cn**7),
                ("R-CN", cn**6 / (1 + z / 2) ** 2),
            ):
                np.testing.assert_allclose(
                    Stepper(name, m, r).run(v, 7), expected * v, atol=1e-14
                )

    def test_step_reference_and_cost(self):
        self.assertEqual(np.sum(sampled_step(100)), 26)
        self.assertEqual(np.sum(sampled_step(100, midpoint=True)), 25)
        ref = continuous_step(100, 0.5)
        self.assertLess(np.max(abs(ref - continuous_step(100, 0.5, 4000))), 1e-14)
        solver = Stepper("R-CN", 100, 5)
        solver.run(sampled_step(100), 3)
        self.assertEqual(solver.operations(), 3 * 98 + 2 * 4 * 99 + 4 * (5 * 99 - 4))


if __name__ == "__main__":
    unittest.main()
