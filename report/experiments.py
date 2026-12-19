"""Reproduce the one-dimensional experiments, tables of raw values and plots."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dst

from rod import METHODS, Stepper, evolve, gain, modal_limit, norms, rate, sine

OUT = Path(__file__).resolve().parent / "results"
ORDER = (*METHODS, "R-CN")
COLORS = dict(zip(ORDER, ("#B74928", "#32649B", "#08766B", "#874478")))
MARKERS = dict(zip(ORDER, ("o", "^", "s", "D")))
TOL = 1e-4


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def finish(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def curve(ax, x, y, method, **kwargs):
    ax.plot(
        x,
        y,
        label=method,
        color=COLORS[method],
        marker=MARKERS[method],
        markerfacecolor="white",
        markersize=4,
        **kwargs,
    )


def order(previous, current):
    return np.log2(previous / current) if previous is not None else ""


def continuous_step(m, t, terms=80):
    """Sine series for the indicator of [1/4,1/2] at positive times."""
    k = np.arange(1, terms + 1) * np.pi
    coefficients = 2 * (np.cos(k / 4) - np.cos(k / 2)) * np.exp(-t * k**2) / k
    values = np.zeros(m + 1)
    values[1:-1] = coefficients @ np.sin(np.outer(k, np.arange(1, m) / m))
    return values


def sampled_step(m, midpoint=False):
    if m % 4:
        raise ValueError("Both jumps must be aligned with grid nodes")
    u = np.zeros(m + 1)
    u[m // 4 : m // 2 + 1] = 1
    if midpoint:
        u[[m // 4, m // 2]] = 0.5
    return u


def semidiscrete(u, t):
    m = len(u) - 1
    spectrum = dst(u[1:-1], type=1, norm="ortho")
    decay = np.exp(-rate(m, np.arange(1, m)) * t)
    return np.pad(dst(decay * spectrum, type=1, norm="ortho"), 1)


def smooth():
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), layout="constrained")
    for dim, levels, ax in zip(
        ("space", "time"), ((8, 16, 32, 64), (256, 512, 1024, 2048)), axes
    ):
        for method in ORDER:
            last = None
            errors = []
            for level in levels:
                m, steps = (level, 65536) if dim == "space" else (32, level)
                initial = sine(m)
                exact = np.exp(-(np.pi**2) / 8) * initial
                semi = np.exp(-rate(m) / 8) * initial
                result = evolve(method, initial, 1 / 8, steps)
                error = result - (exact if dim == "space" else semi)
                l2, linf = norms(error)
                p = order(last, l2)
                ratio = norms(result - semi)[0] / norms(semi - exact)[0]
                if dim == "space":
                    assert ratio < 0.05
                rows.append(
                    {
                        "study": dim,
                        "method": method,
                        "m": m,
                        "K": steps,
                        "L2": l2,
                        "Linf": linf,
                        "order": p,
                        "time_over_space": ratio,
                        "signed_center": error[m // 2],
                    }
                )
                last = l2
                errors.append(l2)
            theory = 2 if dim == "space" or method in ("CN", "R-CN") else 1
            assert abs(p - theory) < 0.08
            if dim == "time":
                curve(ax, levels, errors, method)
            else:
                # The actual curves nearly coincide. Scale by h² to resolve the bias.
                curve(ax, levels, np.array(errors) * np.array(levels) ** 2, method)
        ax.set_xscale("log", base=2)
        ax.set_xticks(levels, levels)
        ax.grid(alpha=0.23)
    axes[0].set(
        xlabel="Intervals m",
        ylabel=r"$\|U-u\|_{2,h}/h^2$",
        title="Space • fixed time step",
    )
    axes[1].set_yscale("log")
    axes[1].set(
        xlabel="Time steps K",
        ylabel=r"$\|U-\rho_h\|_{2,h}$",
        title="Time • fixed spatial grid",
    )
    axes[1].legend(ncol=2, loc="center", frameon=False)
    finish(fig, "smooth")
    save("smooth", rows)


def matched_work():
    """Count executed kernels. Keep the complete search, including failed candidates."""
    rows = []
    for method in ORDER:
        for m in (16, 32, 64, 128, 256):
            u = sine(m)
            exact = np.exp(-(np.pi**2) / 8) * u
            semi = np.exp(-rate(m) / 8) * u
            spatial = norms(semi - exact)[1]
            for power in range(2, 17):
                steps = 2**power
                r = m**2 / (8 * steps)
                if method == "FTCS" and r > 0.5:
                    continue
                solver = Stepper(method, m, r)
                result = solver.run(u, steps)
                total = norms(result - exact)[1]
                bound = spatial + norms(result - semi)[1]
                assert total <= bound + 1e-15
                rows.append(
                    {
                        "method": method,
                        "m": m,
                        "K": steps,
                        "r": r,
                        "error": total,
                        "bound": bound,
                        "work": solver.operations(),
                        "selected": False,
                    }
                )
        candidates = [
            row for row in rows if row["method"] == method and row["bound"] <= 1e-5
        ]
        min(candidates, key=lambda row: row["work"])["selected"] = True
    save("cost", rows)


def stability():
    m = 100
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.48), layout="constrained")
    for r, color in zip((0.5, 0.50005, 0.50020, 0.51), COLORS.values()):
        for k in (1, 99):
            v = sine(m, k)
            solver = Stepper("FTCS", m, r)
            u = v.copy()
            values = []
            for n in range(81):
                a = 2 * (v @ u) / m
                values.append(a)
                rows.append({"r": r, "k": k, "n": n, "a": a})
                if n < 80:
                    u = solver.step(u)
            g = gain("FTCS", r * rate(m, k) / m**2)
            np.testing.assert_allclose(
                values, g ** np.arange(81), atol=1e-11, rtol=1e-12
            )
            if k == 99 and r != 0.51:
                axes[0].plot(np.abs(values), color=color, label=f"r = {r:.5f}")
            if r == 0.51:
                axes[1].plot(
                    np.abs(values),
                    color=COLORS["FTCS" if k == 99 else "BE"],
                    label=f"k = {k}",
                )
    axes[0].set(title="Highest mode near the threshold", ylabel=r"$|a_k^n/a_k^0|$")
    axes[1].set(title="Two initial modes at r = 0.51", yscale="log")
    for ax in axes:
        ax.grid(alpha=0.23)
        ax.set(xlim=(0, 80), xlabel="Time level n")
        ax.legend(frameon=False)
    assert 0.50005 < modal_limit(m) < 0.50020
    save("ftcs", rows)
    finish(fig, "ftcs")


def history(initial, method, r, steps):
    m = len(initial) - 1
    solver = Stepper(method, m, r)
    states = [initial]
    for _ in range(steps):
        states.append(solver.step(states[-1]))
    return np.array(states)


def diagnostics(states, dt):
    m = states.shape[1] - 1
    return {
        "t": dt * np.arange(len(states)),
        "minimum": states.min(axis=1),
        "maximum": states.max(axis=1),
        "norm": np.linalg.norm(states, axis=1) / np.sqrt(m),
        "projection": 2 * (states @ sine(m, m - 1)) / m,
    }


def worksheet():
    m = 100
    rows, early, summaries = [], [], []
    records = {}
    for datum, initial in (("sine", sine(m)), ("step", sampled_step(m))):
        exact = (
            np.exp(-(np.pi**2) / 2) * initial
            if datum == "sine"
            else continuous_step(m, 0.5)
        )
        semi = semidiscrete(initial, 0.5)
        for r in (0.5, 5.0):
            dt = r / m**2
            methods = ("CN", "R-CN", "BE") if r == 5 and datum == "step" else ("CN",)
            for method in methods:
                states = history(initial, method, r, round(0.5 / dt))
                data = diagnostics(states, dt)
                for n in range(4):
                    early.append(
                        dict(
                            datum=datum,
                            r=r,
                            method=method,
                            n=n,
                            **{k: v[n] for k, v in data.items()},
                        )
                    )
                summaries.append(
                    dict(
                        datum=datum,
                        r=r,
                        method=method,
                        K=len(states) - 1,
                        **{k: v[-1] for k, v in data.items()},
                        total_L2=norms(states[-1] - exact)[0],
                        time_L2=norms(states[-1] - semi)[0],
                        space_L2=norms(semi - exact)[0],
                    )
                )
                if r == 5 and datum == "step":
                    records[method] = (states, data)
                    for n in range(len(states)):
                        rows.append(
                            dict(
                                method=method, n=n, **{k: v[n] for k, v in data.items()}
                            )
                        )
    save("worksheet_late", summaries)
    save("worksheet_early", early)
    save("worksheet_history", rows)
    ratio = max(abs(records["R-CN"][1]["projection"][1:4])) / max(
        abs(records["CN"][1]["projection"][1:4])
    )
    assert abs(ratio - 0.010106) < 2e-6
    assert np.max(np.abs(records["R-CN"][1]["projection"][1:])) < TOL
    assert min(records["R-CN"][1]["minimum"][1:]) >= -TOL

    fig, axes = plt.subplots(2, 3, figsize=(7.15, 4.05), layout="constrained")
    x = np.arange(m + 1) / m
    for ax, n in zip(axes[0], (1, 2, 3)):
        ref = semidiscrete(initial, n * 5e-4)
        ax.plot(x, ref, ":", color="#243B50", label="Exact grid", lw=1.6)
        for method in ("CN", "R-CN"):
            ax.plot(x, records[method][0][n], color=COLORS[method], label=method)
        ax.set(
            xlim=(0.18, 0.32), ylim=(-0.05, 1.05), xlabel="Position x", title=f"n = {n}"
        )
    axes[0, 0].set_ylabel("Temperature")
    axes[0, 0].legend(frameon=False, fontsize=6.7, loc="upper left", handlelength=1.25)
    for ax, key, label in zip(
        axes[1],
        ("minimum", "maximum", "norm"),
        ("Minimum", "Maximum", r"$\|U^n\|_{2,h}$"),
    ):
        for method, ls in (("CN", "-"), ("R-CN", "--")):
            data = records[method][1]
            ax.semilogx(
                data["t"][1:], data[key][1:], ls, color=COLORS[method], label=method
            )
        ax.set(title=label, xlabel="Time t", xlim=(5e-4, 0.5))
        ax.grid(alpha=0.22)
    axes[1, 0].set_ylim(-0.01, 0.01)
    axes[1, 0].legend(frameon=False)
    finish(fig, "worksheet")


def rough_orders():
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.48), layout="constrained")
    for study in ("closed", "midpoint", "time"):
        levels = (1000, 2000, 4000, 8000) if study == "time" else (40, 80, 160, 320)
        for method in ("CN", "R-CN"):
            errors = []
            last = None
            for level in levels:
                m, steps = (100, level) if study == "time" else (level, level**2 // 10)
                u = sampled_step(m, midpoint=(study == "midpoint"))
                u_ref = (
                    semidiscrete(u, 0.5) if study == "time" else continuous_step(m, 0.5)
                )
                result = evolve(method, u, 0.5, steps)
                l2, linf = norms(result - u_ref)
                p = order(last, l2)
                rows.append(
                    {
                        "study": study,
                        "method": method,
                        "m": m,
                        "K": steps,
                        "L2": l2,
                        "Linf": linf,
                        "order": p,
                    }
                )
                errors.append(l2)
                last = l2
            if study == "time":
                curve(axes[1], levels, errors, method)
            else:
                label = method + (" • full" if study == "closed" else " • half")
                axes[0].plot(
                    levels,
                    errors,
                    marker=MARKERS[method],
                    markersize=4,
                    ls="-" if study == "closed" else "--",
                    color=COLORS[method],
                    label=label,
                    markerfacecolor="white",
                )
    for ax, levels in zip(axes, ((40, 80, 160, 320), (1000, 2000, 4000, 8000))):
        ax.set(xscale="log", yscale="log")
        ax.minorticks_off()
        ax.set_xticks(levels, levels)
        ax.legend(frameon=False, fontsize=7)
        ax.grid(alpha=0.22)
    axes[0].set(
        xlabel="Intervals m",
        ylabel=r"Total $L^2_h$ error",
        title="Fixed r = 5 • two jump conventions",
    )
    axes[1].set(
        xlabel="Time steps K",
        ylabel=r"Temporal $L^2_h$ error",
        title="Fixed m = 100 • closed step",
    )
    save("step_orders", rows)
    finish(fig, "step_orders")
    checks = []
    for t in (5e-4, 0.5):
        ref = continuous_step(100, t, 4000)
        for terms in (20, 60, 80):
            l2, linf = norms(continuous_step(100, t, terms) - ref)
            checks.append({"t": t, "terms": terms, "L2": l2, "Linf": linf})
    save("series", checks)


def pulse():
    m = 100
    x = np.arange(m + 1) / m
    u = np.zeros(m + 1)
    u[m // 2] = 1
    rows = []
    fig, (profile, trace) = plt.subplots(
        1, 2, figsize=(7.12, 2.58), layout="constrained"
    )
    for method in ORDER:
        count = 40 if method == "FTCS" else 1
        states = history(u, method, 20 / count, 10 * count)[::count]
        data = diagnostics(states, 0.002)
        for n, v in enumerate(states):
            rows.append(
                dict(
                    method=method,
                    n=n,
                    **{k: a[n] for k, a in data.items()},
                    grid_error=norms(v - semidiscrete(u, n * 0.002))[0],
                )
            )
        profile.plot(x, states[1], color=COLORS[method], label=method, lw=1.15)
        curve(trace, np.arange(1, 11), abs(data["projection"][1:]), method)
        if method == "R-CN":
            assert min(data["minimum"][1:]) >= -TOL
            assert np.max(np.abs(data["projection"][1:])) < TOL
    profile.set(
        xlabel="Position x",
        ylabel="Temperature",
        xlim=(0.36, 0.64),
        title="First output at t = 0.002",
    )
    profile.legend(frameon=False, loc="lower left")
    trace.set(
        yscale="log",
        xlabel="Output index n",
        ylabel=r"$|P^n|$",
        title="Highest-mode magnitude",
        ylim=(1e-10, 0.05),
        xticks=(1, 2, 4, 6, 8, 10),
    )
    trace.axhline(TOL, c="#536172", ls=":", lw=1)
    trace.text(6, 1.4e-4, r"$10^{-4}$", color="#536172")
    for ax in (profile, trace):
        ax.grid(alpha=0.22)
    save("pulse", rows)
    finish(fig, "pulse")


def pulse_work():
    initial = np.zeros(101)
    initial[50] = 1
    references = [semidiscrete(initial, n * 0.002) for n in range(1, 11)]
    rows = []
    for method in ORDER:
        for power in range(14):
            substeps = 2**power
            r = 20 / substeps
            if method == "FTCS" and r > 0.5:
                continue
            solver = Stepper(method, 100, r)
            u = initial.copy()
            errors = []
            for ref in references:
                u = solver.run(u, substeps)
                errors.append(norms(u - ref)[1])
            passed = max(errors) <= TOL
            rows.append(
                {
                    "method": method,
                    "per_output": substeps,
                    "error": max(errors),
                    "work": solver.operations(),
                    "selected": passed,
                }
            )
            if passed:
                break
        assert passed
    save("pulse_cost", rows)


def alternating_band():
    """Check the whole negative-gain subspace, including modes missed by P."""
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.52), layout="constrained")
    for ax, r in zip(axes, (5, 20)):
        u = sampled_step(100) if r == 5 else np.eye(1, 101, 50)[0]
        z = r * rate(100, np.arange(1, 100)) / 100**2
        n = np.arange(1, 241)
        for method in ("CN", "R-CN"):
            states = history(u, method, r, len(n))
            coeff = dst(states[:, 1:-1], type=1, axis=1, norm="ortho") / 10
            energy = np.linalg.norm(coeff[:, z > 2], axis=1)
            factor = (np.maximum(0, n - 1) / (n + 1)) ** (n - 1) / (n + 1) ** 2
            bound = energy[0] * factor
            if method == "R-CN":
                assert np.all(energy[1:] <= bound + 1e-14)
                ax.loglog(n, bound, "--", color="#384E60", label="R-CN bound")
            ax.loglog(n, energy[1:], c=COLORS[method], label=method)
            for i in n:
                rows.append(
                    {
                        "r": r,
                        "method": method,
                        "n": i,
                        "band": energy[i],
                        "initial": energy[0],
                        "upper_bound": bound[i - 1] if method == "R-CN" else "",
                    }
                )
        ax.axhline(TOL, color="#8192a3", ls=":")
        ax.set(
            xlim=(1, 240),
            ylim=(1e-8, 0.2),
            xlabel="Time level n",
            title="Closed step • r = 5" if r == 5 else "Unit pulse • r = 20",
        )
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Alternating-band norm")
    axes[1].legend(frameon=False, fontsize=7)
    save("band", rows)
    finish(fig, "band")


def clock_audit():
    rows = []
    printed = (1.830e-4, 1.005e-4, 5.230e-5, 2.664e-5)
    for m, listed in zip((40, 80, 160, 320), printed):
        u = sampled_step(m)
        k = np.arange(1, m)
        q = np.sin(np.pi * np.outer(k, k) / m)
        coefficients = (2 / m) * (q.T @ u[1:-1])
        z = 20 * np.sin(k * np.pi / (2 * m)) ** 2
        g = (1 - z / 2) / (1 + z / 2)
        steps = m**2 // 10
        correct = np.pad(q @ (coefficients * g ** (steps - 1) / (1 + z / 2) ** 2), 1)
        shifted = np.pad(q @ (coefficients * g**steps / (1 + z / 4) ** 2), 1)
        direct = evolve("R-CN", u, 0.5, steps)
        diff = norms(correct - direct)[1]
        assert diff < 1e-12
        ref = continuous_step(m, 0.5)
        rows.append(
            {
                "m": m,
                "K": steps,
                "worksheet": listed,
                "aligned": norms(correct - ref)[0],
                "off_clock_control": norms(shifted - ref)[0],
                "solver_diff": diff,
            }
        )
    save("clock_audit", rows)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelcolor": "#162F43",
            "text.color": "#162F43",
            "lines.linewidth": 1.45,
            "pdf.fonttype": 42,
        }
    )
    smooth()
    stability()
    worksheet()
    rough_orders()
    pulse()
    pulse_work()
    alternating_band()
    clock_audit()
    matched_work()
    print("1D verification and stress tests passed.")


if __name__ == "__main__":
    main()
