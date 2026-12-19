"""Continuous P1 finite elements for a square with zero Dirichlet data."""

from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from numpy.polynomial.legendre import leggauss
from PIL import Image
from scipy.linalg import eigh, expm
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from experiments import OUT, finish, save

T = 1 / 16


@dataclass
class Mesh:
    m: int
    xy: np.ndarray
    triangles: np.ndarray
    interior: np.ndarray

    def expand(self, u):
        result = np.zeros(len(self.xy))
        result[self.interior] = u
        return result


def square(m):
    """Each diagonal joins even vertices. Local vertices are counterclockwise."""
    i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1))
    xy = np.column_stack((i.ravel(), j.ravel())) / m
    sw = (i + (m + 1) * j)[:-1, :-1].ravel()
    se, nw, ne = sw + 1, sw + m + 1, sw + m + 2
    even = (i + j)[:-1, :-1].ravel() % 2 == 0
    triangles = np.vstack(
        (
            np.column_stack((sw, se, np.where(even, ne, nw))),
            np.column_stack((np.where(even, sw, se), ne, nw)),
        )
    )
    interior = np.flatnonzero((i > 0) & (j > 0) & (i < m) & (j < m))
    return Mesh(m, xy, triangles, interior)


def assemble(mesh):
    tri = mesh.triangles
    # The inverse maps vertex values to the coefficients of a + bx + cy.
    affine = np.ones((len(tri), 3, 3))
    affine[:, :, 1:] = mesh.xy[tri]
    area = np.linalg.det(affine) / 2
    if np.any(area <= 0):
        raise ValueError("Each triangle must be positively oriented")
    grad = np.linalg.inv(affine)[:, 1:, :]
    mass = area[:, None, None] * (np.eye(3) + 1) / 12
    stiffness = area[:, None, None] * (grad.transpose(0, 2, 1) @ grad)
    rows = np.repeat(tri, 3, axis=1).ravel()
    cols = np.tile(tri, (1, 3)).ravel()

    def scatter(local):
        size = len(mesh.xy)
        full = coo_matrix((local.ravel(), (rows, cols)), shape=(size, size)).tocsc()
        return full[mesh.interior][:, mesh.interior]

    return scatter(mass), scatter(stiffness), grad


def exact(xy, t, gradient=False):
    a, b = xy.T * np.pi
    w = np.exp(-2 * np.pi**2 * t)
    d = 0.45 * np.exp(-5 * np.pi**2 * t)
    profile = w * np.sin(a) + d * np.sin(2 * a)
    if gradient:
        dx = (w * np.cos(a) + 2 * d * np.cos(2 * a)) * np.sin(b)
        return np.pi * np.column_stack((dx, profile * np.cos(b)))
    return profile * np.sin(b)


def parity_reference(mesh, t):
    """Action of the exact semidiscrete exponential using only two 2x2 systems."""
    xy = mesh.xy[mesh.interior]
    parity = np.rint(xy * mesh.m).astype(int).sum(axis=1) % 2
    u = np.zeros(len(xy))
    for p, weight in ((1, 1), (2, 0.45)):
        a, b = np.cos(p * np.pi / mesh.m), np.cos(np.pi / mesh.m)
        mass = (
            np.array([[(2 + a * b) / 3, (a + b) / 6], [(a + b) / 6, 1 / 3]]) / mesh.m**2
        )
        stiff = np.array([[4, -2 * (a + b)], [-2 * (a + b), 4]])
        amps = expm(-t * np.linalg.solve(mass, stiff)) @ np.ones(2)
        u += (
            weight
            * np.sin(p * np.pi * xy[:, 0])
            * np.sin(np.pi * xy[:, 1])
            * amps[parity]
        )
    return u


def integrated_errors(mesh, grad, u, t, degree):
    """Elementwise Gauss quadrature on the square mapped to each triangle."""
    tri = mesh.triangles
    local = mesh.expand(u)[tri]
    coords = mesh.xy[tri]
    numerical_grad = np.einsum("ijk,ik->ij", grad, local)
    pts, weights = leggauss(degree)
    rule = list(zip((pts + 1) / 2, weights / 2))
    l2, h1 = 0.0, 0.0
    for a, wa in rule:
        for b, wb in rule:
            lam = np.array([a, (1 - a) * b, (1 - a) * (1 - b)])
            points = np.einsum("ijk,j->ik", coords, lam)
            values = np.einsum("ij,j->i", local, lam)
            scale = wa * wb * (1 - a) / mesh.m**2
            l2 += scale * np.sum((values - exact(points, t)) ** 2)
            h1 += scale * np.sum((numerical_grad - exact(points, t, True)) ** 2)
    return np.sqrt([l2, h1])


def energy(u, matrix):
    return u @ (matrix @ u)


def integrate(mass, stiff, initial, dt, steps, startup=False):
    left = mass + (dt / 2) * stiff
    right = mass - (dt / 2) * stiff
    lu = splu(left.tocsc(), permc_spec="COLAMD")
    u = initial.copy()
    states = [u]
    residual, defect = 0.0, 0.0
    initial_energy = energy(u, mass)
    for n in range(steps):
        use_be = startup and n == 0
        for _ in range(2 if use_be else 1):
            rhs = (mass if use_be else right) @ u
            v = lu.solve(rhs)
            scale = max(np.max(np.abs(rhs)), 1e-30)
            residual = max(residual, np.max(np.abs(left @ v - rhs)) / scale)
            increment = energy(v, mass) - energy(u, mass)
            if use_be:
                balance = increment + energy(v - u, mass) + dt * energy(v, stiff)
            else:
                balance = increment + 2 * dt * energy((v + u) / 2, stiff)
            defect = max(defect, abs(balance) / initial_energy)
            assert increment <= 1e-12 * initial_energy
            u = v
        states.append(u)
    return np.array(states), residual, defect


def refinements():
    rows = []
    for study, levels in (("space", (8, 16, 32, 64)), ("time", (16, 32, 64, 128))):
        previous = None
        for level in levels:
            m, steps = (level, 512) if study == "space" else (16, level)
            mesh = square(m)
            mass, stiff, grad = assemble(mesh)
            u0 = exact(mesh.xy[mesh.interior], 0)
            states, residual, defect = integrate(mass, stiff, u0, T / steps, steps)
            ref = parity_reference(mesh, T)
            e = states[-1] - ref
            temporal = np.sqrt([energy(e, mass), energy(e, stiff)])
            total = integrated_errors(mesh, grad, states[-1], T, 6)
            check = integrated_errors(mesh, grad, states[-1], T, 8)
            quadrature = np.max(np.abs(total - check) / check)
            spatial = integrated_errors(mesh, grad, ref, T, 6)
            if study == "space":
                assert np.max(temporal / spatial) < 0.001
                fields = states
                field_mesh = mesh
            error = total if study == "space" else temporal
            orders = ("", "") if previous is None else np.log2(previous / error)
            rows.append(
                {
                    "study": study,
                    "m": m,
                    "K": steps,
                    "L2": error[0],
                    "H1": error[1],
                    "p_L2": orders[0],
                    "p_H1": orders[1],
                    "time_L2": temporal[0],
                    "time_H1": temporal[1],
                    "time_ratio": max(temporal / spatial),
                    "quadrature": quadrature,
                    "residual": residual,
                    "balance": defect,
                }
            )
            assert residual < 1e-11 and defect < 1e-11 and quadrature < 1e-8
            previous = error
        expected = (2, 1) if study == "space" else (2, 2)
        np.testing.assert_allclose(orders, expected, atol=0.03)
    save("fem_orders", rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5), layout="constrained")
    for ax, subset, key in zip(axes, (rows[:4], rows[4:]), ("m", "K")):
        x = [entry[key] for entry in subset]
        for norm, marker, color, label in (
            ("L2", "o", "#08766B", r"$L^2$"),
            ("H1", "s", "#B74928", r"$H^1$ seminorm"),
        ):
            ax.loglog(
                x,
                [entry[norm] for entry in subset],
                marker=marker,
                color=color,
                label=label,
            )
        ax.minorticks_off()
        ax.set_xticks(x, x)
        ax.grid(alpha=0.22)
        ax.legend(frameon=False)
    axes[0].set(
        title="Space • fixed K = 512",
        xlabel="Intervals per side m",
        ylabel="Total error",
    )
    axes[1].set(title="Time • fixed m = 16", xlabel="Time steps K", ylabel="Time error")
    finish(fig, "fem_convergence")
    return field_mesh, fields


def extreme_mode():
    mesh = square(16)
    mass, stiff, _ = assemble(mesh)
    values, vectors = eigh(stiff.toarray(), mass.toarray())
    # Resolve the unexpectedly steep first pair of temporal H1 errors.
    initial = exact(mesh.xy[mesh.interior], 0)
    coeff = vectors.T @ (mass @ initial)
    reference = parity_reference(mesh, T)
    diagnostics = []
    for steps in (16, 32, 64, 128):
        z = values * T / steps
        g = (1 - z / 2) / (1 + z / 2)
        for startup in (False, True):
            states, _, _ = integrate(mass, stiff, initial, T / steps, steps, startup)
            amplitude = g ** (steps - 1) / (1 + z / 2) ** 2 if startup else g**steps
            error = states[-1] - reference
            modal = (amplitude - np.exp(-values * T)) * coeff
            np.testing.assert_allclose(error, vectors @ modal, atol=1e-12, rtol=0)
            contribution = values * modal**2
            diagnostics.append(
                {
                    "method": "R-CN" if startup else "CN",
                    "K": steps,
                    "L2": np.sqrt(energy(error, mass)),
                    "H1": np.sqrt(energy(error, stiff)),
                    "stiff_fraction": sum(contribution[z > 2]) / sum(contribution),
                }
            )
    save("fem_transient", diagnostics)
    dt = 1 / 256
    v = vectors[:, -1]
    rows = []
    for start in (False, True):
        states, residual, defect = integrate(mass, stiff, v, dt, 90, start)
        z = values[-1] * dt
        g = (1 - z / 2) / (1 + z / 2)
        for n, u in enumerate(states):
            predicted = g ** (n - 1) / (1 + z / 2) ** 2 if start and n else g**n
            signed = v @ (mass @ u)
            assert abs(signed - predicted) < 1e-12
            rows.append(
                {
                    "method": "R-CN" if start else "CN",
                    "n": n,
                    "mu": values[-1],
                    "z": z,
                    "signed": signed,
                    "predicted": predicted,
                    "residual": residual,
                    "balance": defect,
                }
            )
    save("fem_mode", rows)


def illustrate(mesh, states):
    tri = mtri.Triangulation(*mesh.xy.T, triangles=mesh.triangles)
    profiles = np.stack([mesh.expand(u) for u in states])
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), layout="constrained")
    peak_rows = []
    for ax, n in zip(axes, (0, 128, 512)):
        v = profiles[n]
        peak = mesh.xy[np.argmax(v)]
        peak_rows.append(
            {
                "n": n,
                "t": n * T / 512,
                "x": peak[0],
                "y": peak[1],
                "maximum": v.max(),
                "minimum": v.min(),
            }
        )
        im = ax.tripcolor(
            tri, v, shading="gouraud", vmin=0, vmax=1.3, cmap="inferno", rasterized=True
        )
        ax.plot(*peak, marker="+", color="white", markersize=8)
        ax.set(
            aspect="equal",
            xlabel="x",
            title=f"t = {n * T / 512:g}",
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
        )
    axes[0].set_ylabel("y")
    fig.colorbar(im, ax=axes, shrink=0.81, label="Temperature")
    save("fem_peaks", peak_rows)
    with plt.rc_context({"savefig.dpi": 320}):
        finish(fig, "fem_field")
    fig, (ax, profile) = plt.subplots(
        1, 2, figsize=(8.6, 3.7), dpi=110, layout="constrained"
    )
    field = ax.tripcolor(
        tri, profiles[0], shading="gouraud", vmin=0, vmax=1.3, cmap="inferno"
    )
    ax.set(aspect="equal", xlabel="x", ylabel="y", title="Temperature on the plate")
    fig.colorbar(field, ax=ax, shrink=0.84)
    mid = mesh.xy[:, 1] == 0.5
    x = mesh.xy[mid, 0]
    (numerical,) = profile.plot(
        x, profiles[0, mid], color="#08766B", lw=2.4, label="P1 finite elements"
    )
    (analytic,) = profile.plot(
        x[::4],
        profiles[0, mid][::4],
        "o",
        mfc="none",
        ms=5,
        color="#B74928",
        label="Exact",
    )
    profile.set(xlim=(0, 1), ylim=(0, 1.35), xlabel="x", ylabel="Temperature")
    profile.legend(frameon=False, loc="upper right")
    profile.grid(alpha=0.22)
    frames = []
    for n in range(0, 513, 16):
        t = n * T / 512
        field.set_array(profiles[n])
        numerical.set_ydata(profiles[n, mid])
        analytic.set_ydata(exact(mesh.xy[mid][::4], t))
        profile.set_title(f"Centreline y = 0.5     t = {t:.5f}")
        fig.canvas.draw()
        frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert("RGB")
        )
    frames[0].save(
        OUT / "fem_heat.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[700] + [110] * 31 + [900],
        loop=0,
    )
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    with plt.rc_context(
        {
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "pdf.fonttype": 42,
            "text.color": "#162F43",
        }
    ):
        mesh, states = refinements()
        extreme_mode()
        illustrate(mesh, states)
    print("2D plate, independent semidiscrete reference and modal test passed.")


if __name__ == "__main__":
    main()
