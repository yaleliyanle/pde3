"""Dirichlet heat flow on a uniform mesh. Extend the original slide stencil to BE."""

import numpy as np
from scipy.linalg.lapack import dpttrf, dpttrs

METHODS = ("FTCS", "BE", "CN")
THETA = {"FTCS": 0.0, "BE": 1.0, "CN": 0.5}


def sine(m, k=1):
    result = np.sin(np.pi * k * np.arange(m + 1) / m)
    result[[0, -1]] = 0
    return result


def rate(m, k=1):
    return 4 * m**2 * np.sin(k * np.pi / (2 * m)) ** 2


def norms(error):
    return np.linalg.norm(error[1:-1]) / np.sqrt(len(error) - 1), np.max(np.abs(error))


def gain(method, z):
    theta = THETA[method]
    return (1 - (1 - theta) * z) / (1 + theta * z)


def modal_limit(m):
    return 2 * m**2 / rate(m, m - 1)


class Stepper:
    """One factorization per step size. Arrays include both fixed endpoints."""

    def __init__(self, method, m, r):
        if m < 2 or not np.isfinite(r) or r <= 0:
            raise ValueError("Need at least two intervals and a positive finite r")
        self.method, self.m, self.r = method, m, r
        theta = THETA["CN" if method == "R-CN" else method]
        self.w = (1 - theta) * r
        self.center = 1 - 2 * self.w
        self.implicit = theta * r
        self.steps = 0
        if self.implicit and m > 2:
            diagonal = np.full(m - 1, 1 + 2 * self.implicit)
            off = np.full(m - 2, -self.implicit)
            self.d, self.e, info = dpttrf(diagonal, off)
            if info:
                raise ArithmeticError(f"dpttrf failed, INFO={info}")

    def rhs(self, u):
        if self.method == "BE":
            return u[1:-1].copy()
        return self.center * u[1:-1] + self.w * (u[:-2] + u[2:])

    def solve(self, b):
        if self.implicit:
            if self.m == 2:
                b /= 1 + 2 * self.implicit
            else:
                x, info = dpttrs(self.d, self.e, b[:, None], overwrite_b=1)
                if info:
                    raise ArithmeticError(f"dpttrs failed, INFO={info}")
                b = x[:, 0]
        v = np.empty(self.m + 1)
        v[0] = v[-1] = 0
        v[1:-1] = b
        return v

    def step(self, u):
        self.steps += 1
        if self.method == "R-CN" and self.steps == 1:
            # Both BE half-steps and subsequent CN steps use the same matrix.
            half = self.solve(u[1:-1].copy())
            return self.solve(half[1:-1].copy())
        return self.solve(self.rhs(u))

    def run(self, initial, steps):
        u = np.asarray(initial, dtype=float)
        if u.shape != (self.m + 1,) or u[0] != 0 or u[-1] != 0:
            raise ValueError("Expected grid values with two zero boundary values")
        for _ in range(steps):
            u = self.step(u)
        return u

    def operations(self):
        """Scalar arithmetic in the executed stencil and direct LDL^T kernels."""
        n = self.m - 1
        stencil = 4 * n if self.w else 0
        solve = 5 * n - 4 if self.implicit else 0
        factor = 3 * (n - 1) if self.implicit else 0
        startup = int(self.method == "R-CN" and self.steps > 0)
        return (
            factor + (self.steps - startup) * stencil + (self.steps + startup) * solve
        )


def evolve(method, initial, end_time, steps):
    m = len(initial) - 1
    r = end_time * m**2 / steps
    return Stepper(method, m, r).run(initial, steps)
