"""Check the plate solver against geometry and independent dense linear algebra."""

import unittest

import numpy as np
from scipy.linalg import expm

from fem import (
    T,
    assemble,
    exact,
    integrate,
    integrated_errors,
    parity_reference,
    square,
)


class FiniteElementTests(unittest.TestCase):
    def test_mesh_and_affine_gradient(self):
        for m in (4, 8, 16):
            mesh = square(m)
            self.assertEqual(len(mesh.triangles), 2 * m * m)
            self.assertEqual(len(mesh.interior), (m - 1) ** 2)
            _, _, grad = assemble(mesh)
            linear = 3 * mesh.xy[:, 0] - 2 * mesh.xy[:, 1] + 1
            result = np.einsum("ijk,ik->ij", grad, linear[mesh.triangles])
            np.testing.assert_allclose(result[:, 0], 3, atol=1e-13)
            np.testing.assert_allclose(result[:, 1], -2, atol=1e-13)

    def test_mass_and_stiffness(self):
        mesh = square(8)
        mass, stiff, _ = assemble(mesh)
        for matrix in (mass, stiff):
            dense = matrix.toarray()
            np.testing.assert_allclose(dense, dense.T, atol=1e-14)
            self.assertGreater(np.linalg.eigvalsh(dense).min(), 0)
        # Interior vertex (1,1) meets eight triangles, (2,1) meets four.
        np.testing.assert_allclose(mass.diagonal()[:2], np.array([2, 1]) / (3 * 8**2))
        np.testing.assert_allclose(stiff.diagonal(), 4)
        self.assertAlmostEqual(stiff[0, 1], -1, places=13)
        self.assertAlmostEqual(mass[0, 1], 1 / (12 * 8**2))

    def test_independent_exponential(self):
        mesh = square(8)
        mass, stiff, _ = assemble(mesh)
        u = exact(mesh.xy[mesh.interior], 0)
        operator = np.linalg.solve(mass.toarray(), stiff.toarray())
        for t in (0, 0.0005, T):
            np.testing.assert_allclose(
                expm(-t * operator) @ u, parity_reference(mesh, t), atol=5e-14, rtol=0
            )

    def test_cn_and_startup(self):
        mesh = square(8)
        mass, stiff, grad = assemble(mesh)
        u = exact(mesh.xy[mesh.interior], 0)
        dt = T / 16
        for startup in (False, True):
            states, residual, balance = integrate(mass, stiff, u, dt, 16, startup)
            self.assertLess(residual, 1e-12)
            self.assertLess(balance, 1e-12)
            lhs = (mass + dt / 2 * stiff).toarray()
            if startup:
                half = np.linalg.solve(lhs, mass @ u)
                first = np.linalg.solve(lhs, mass @ half)
            else:
                first = np.linalg.solve(lhs, (mass - dt / 2 * stiff) @ u)
            np.testing.assert_allclose(states[1], first, atol=1e-14)
            grid = mesh.expand(states[-1]).reshape(9, 9)
            self.assertFalse(grid[[0, -1], :].any() or grid[:, [0, -1]].any())
            coarse = integrated_errors(mesh, grad, states[-1], T, 6)
            fine = integrated_errors(mesh, grad, states[-1], T, 8)
            np.testing.assert_allclose(coarse, fine, rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
