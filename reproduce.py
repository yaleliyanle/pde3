"""Regenerate the figures and results for the heat-equation slides.

Run python3 reproduce.py with NumPy, SciPy and Matplotlib installed.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg.lapack import dpttrf, dpttrs


OUTPUT = Path(__file__).resolve().parent / "figures"
T = 1 / 8
TARGET = 1e-5
FTCS = "FTCS"
CN = "CN"
COLORS = {FTCS: "#ba502e", CN: "#177b78"}


class Stepper:
    def __init__(self, method, m, r):
        self.method = method
        self.r = r
        if method == CN:
            diagonal = np.full(m - 1, 1 + r)
            off_diagonal = np.full(m - 2, -r / 2)
            self.d, self.e, info = dpttrf(diagonal, off_diagonal)
            if info != 0:
                raise RuntimeError(f"Tridiagonal factorization failed (INFO={info})")
            self.weight = r / 2
        else:
            self.weight = r

    def rhs(self, values):
        w = self.weight
        return (1 - 2 * w) * values[1:-1] + w * (values[:-2] + values[2:])

    def step(self, values):
        interior = self.rhs(values)
        if self.method == CN:
            interior, info = dpttrs(self.d, self.e, interior[:, None], overwrite_b=1)
            if info != 0:
                raise RuntimeError(f"Tridiagonal solve failed (INFO={info})")
            interior = interior[:, 0]
        updated = np.empty_like(values)
        updated[0] = updated[-1] = 0.0
        updated[1:-1] = interior
        return updated

    def advance(self, initial, steps):
        values = initial.copy()
        for _ in range(steps):
            values = self.step(values)
        return values


def sine(m, k=1):
    values = np.sin(np.pi * k * np.arange(m + 1) / m)
    values[0] = values[-1] = 0.0
    return values


def decay_rate(m, k=1):
    return 4 * m**2 * np.sin(k * np.pi / (2 * m)) ** 2


def norms(values):
    h = 1 / (len(values) - 1)
    return np.array([np.sqrt(h) * np.linalg.norm(values[1:-1]), np.max(np.abs(values))])


def smooth_errors(method, m, steps):
    initial = sine(m)
    continuous = np.exp(-np.pi**2 * T) * initial
    semidiscrete = np.exp(-decay_rate(m) * T) * initial
    computed = Stepper(method, m, T * m**2 / steps).advance(initial, steps)
    return norms(computed - continuous), norms(computed - semidiscrete), norms(semidiscrete - continuous)


def observed_orders(errors):
    return np.log2(errors[:-1] / errors[1:])


def refinement():
    meshes = np.array([8, 16, 32, 64])
    time_steps = np.array([256, 512, 1024, 2048])
    fig, (space_ax, time_ax) = plt.subplots(1, 2, figsize=(8.25, 2.65), layout="constrained")
    results = {}
    for method, symbol in [(FTCS, "o"), (CN, "s")]:
        space, time_contamination, space_reference = np.array(
            [smooth_errors(method, int(m), 65536) for m in meshes]
        ).transpose(1, 0, 2)
        _, time, _ = np.array(
            [smooth_errors(method, 32, int(steps)) for steps in time_steps]
        ).transpose(1, 0, 2)
        ratio = np.max(time_contamination / space_reference)
        space_order, time_order = observed_orders(space)[-1], observed_orders(time)[-1]
        expected_time_order = 1 if method == FTCS else 2
        assert ratio < 0.05
        assert np.max(np.abs(space_order - 2)) < 0.1
        assert np.max(np.abs(time_order - expected_time_order)) < 0.03
        results[method] = (space_order, time_order, ratio, space[-1], time[-1])

        for ax, x, err in [(space_ax, meshes, space), (time_ax, time_steps, time)]:
            ax.loglog(
                x, err[:, 0], marker=symbol, color=COLORS[method],
                markerfacecolor="none", label=method,
            )
            ax.set_xticks(x, [str(value) for value in x])
            ax.minorticks_off()
            ax.grid(alpha=0.25)

    space_ax.set(xlabel=r"Space intervals $m=1/h$", ylabel=r"Total $L^2_h$ error")
    time_ax.set(xlabel=r"Time steps $K=T/\Delta t$", ylabel=r"Temporal $L^2_h$ error")
    space_ax.legend(loc="upper right", frameon=False)
    time_ax.legend(loc="lower left", frameon=False)
    fig.savefig(OUTPUT / "refinement.pdf")
    plt.close(fig)
    return results


def modal_trace(method, m, k, r, steps):
    initial = sine(m, k)
    values = initial.copy()
    stepper = Stepper(method, m, r)
    coefficient = [1.0]
    normalization = initial @ initial
    for _ in range(steps):
        values = stepper.step(values)
        coefficient.append((values @ initial) / normalization)
    z = r * decay_rate(m, k) / m**2
    multiplier = 1 - z if method == FTCS else (1 - z / 2) / (1 + z / 2)
    np.testing.assert_allclose(coefficient, multiplier ** np.arange(steps + 1), atol=2e-12)
    return np.array(coefficient), multiplier


def stability():
    m = 100
    k = m - 1
    threshold = 2 * m**2 / decay_rate(m, k)
    ratios = [0.5, 0.50005, 0.5002, 0.51]
    fig, (near, far) = plt.subplots(1, 2, figsize=(8.25, 2.65), layout="constrained")
    magnitudes = []
    for r, color, style in zip(ratios, ["#394a60", "#177b78", "#ba502e", "#8d3859"], ["--", "-", "-", ":"]):
        trace, multiplier = modal_trace(FTCS, m, k, r, 80)
        magnitudes.append(abs(trace[-1]))
        expected_growth = r > threshold
        assert (abs(multiplier) > 1) == expected_growth
        assert (abs(trace[-1]) > 1) == expected_growth
        near.plot(np.abs(trace), label=f"r = {r:g}", color=color, linestyle=style)
        far.semilogy(np.abs(trace), color=color, linestyle=style)
    near.set_ylim(0.94, 1.03)
    near.axhline(1, color="#8192a3", linewidth=0.8, zorder=0)
    near.legend(loc="lower left", frameon=False, fontsize=9)
    near.set(title="Near the finite-grid limit", ylabel=r"Measured $|a_{99}^{n}/a_{99}^{0}|$")
    far.set(title="Full growth scale (log axis)")
    for ax in (near, far):
        ax.set(xlabel="Step n", xlim=(0, 80))
        ax.grid(alpha=0.25)
    fig.savefig(OUTPUT / "ftcs_boundary.pdf")
    plt.close(fig)

    low_trace, low_multiplier = modal_trace(FTCS, m, 1, 0.51, 80)
    assert 0 < low_trace[-1] < 1
    cn_trace, cn_multiplier = modal_trace(CN, m, k, 20, 14)
    assert np.all(cn_trace[1:] * cn_trace[:-1] < 0)
    assert np.all(np.abs(cn_trace[1:]) < np.abs(cn_trace[:-1]))
    exact_first = np.exp(-20 * decay_rate(m, k) / m**2)

    fig, ax = plt.subplots(figsize=(5.25, 2.55), layout="constrained")
    levels = np.arange(len(cn_trace))
    ax.plot(levels, cn_trace, "o-", color=COLORS[CN], label="CN")
    ax.plot(levels, exact_first**levels, "x--", color="#394a60", label="Exact semidiscrete")
    ax.axhline(0, color="#8192a3", linewidth=0.8, zorder=0)
    ax.set(xlabel="Step n", ylabel=r"Signed $a_{99}^{n}/a_{99}^{0}$", xlim=(-0.3, 14.3), ylim=(-1.13, 1.2))
    ax.set_xticks(range(0, 15, 2))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=False)
    fig.savefig(OUTPUT / "cn_mode.pdf")
    plt.close(fig)
    return threshold, magnitudes, low_multiplier, cn_multiplier, exact_first, abs(cn_trace[10])


def positivity():
    m = 100
    x = np.linspace(0, 1, m + 1)
    initial = np.zeros(m + 1)
    initial[m // 2] = 1.0
    cn = Stepper(CN, m, 20)
    ftcs_values = Stepper(FTCS, m, 0.5).advance(initial, 40)
    cn_values = cn.step(initial)

    rhs = cn.rhs(initial)
    matrix_product = (1 + cn.r) * cn_values[1:-1] - (cn.r / 2) * (cn_values[:-2] + cn_values[2:])
    residual = np.max(np.abs(matrix_product - rhs)) / np.max(np.abs(rhs))
    assert residual < 1e-13
    assert np.min(ftcs_values) >= 0
    assert np.min(cn_values) < 0
    assert norms(cn_values)[0] < norms(initial)[0]

    fig, ax = plt.subplots(figsize=(5.25, 2.55), layout="constrained")
    ax.plot(x, initial, "--", color="#8192a3", linewidth=1.25, label="Initial samples")
    ax.plot(x, ftcs_values, ".-", color=COLORS[FTCS], label="FTCS, 40 steps")
    ax.plot(x, cn_values, ".-", color=COLORS[CN], label="CN, 1 step")
    ax.axhline(0, color="#8192a3", linewidth=0.8, zorder=0)
    ax.set(xlabel="Position x", ylabel="Grid value", xlim=(0.33, 0.67), ylim=(-0.78, 1.12))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(OUTPUT / "positivity.pdf")
    plt.close(fig)
    return {
        "residual": residual,
        FTCS: (np.min(ftcs_values), np.max(ftcs_values), norms(ftcs_values)[0]),
        CN: (np.min(cn_values), np.max(cn_values), norms(cn_values)[0]),
    }


def operation_count(method, m, steps):
    n = m - 1
    stencil = 4 * n
    if method == FTCS:
        return steps * stencil
    factorization = 3 * (n - 1)
    solve = 4 * (n - 1) + n
    return factorization + steps * (stencil + solve)


def matched_cost():
    results = {}
    for method in (FTCS, CN):
        candidates = []
        for m in [16, 32, 64, 128, 256]:
            for steps in [2**exponent for exponent in range(2, 17)]:
                r = T * m**2 / steps
                if method == FTCS and r > 0.5:
                    continue
                candidates.append((operation_count(method, m, steps), m, steps))
        for work, m, steps in sorted(candidates):
            total, temporal, spatial = smooth_errors(method, m, steps)
            bound = temporal[1] + spatial[1]
            if bound <= TARGET:
                assert total[1] <= bound
                results[method] = (work, m, steps, total[1], bound)
                break
        if method not in results:
            raise RuntimeError(f"No {method} candidate met the cost-study error target")
    return results


def scientific(x, places=2):
    coefficient, exponent = f"{x:.{places}e}".split("e")
    return rf"{coefficient}\times10^{{{int(exponent)}}}"


def write_results(refinements, modes, pulse, cost):
    values = {}
    for method in (FTCS, CN):
        space_order, time_order, _, space_errors, time_errors = refinements[method]
        for norm, i in [("Two", 0), ("Inf", 1)]:
            values[f"{method}SpaceOrder{norm}"] = f"{space_order[i]:.2f}"
            values[f"{method}TimeOrder{norm}"] = f"{time_order[i]:.2f}"
            values[f"{method}SpaceError{norm}"] = scientific(space_errors[i])
            values[f"{method}TimeError{norm}"] = scientific(time_errors[i])
        minimum, maximum, l2 = pulse[method]
        values[f"{method}PulseMin"] = f"{minimum:.4f}"
        values[f"{method}PulseMax"] = f"{maximum:.4f}"
        values[f"{method}PulseNorm"] = f"{l2:.4f}"

        work, m, steps, total, bound = cost[method]
        values[f"{method}CostWork"] = scientific(work)
        values[f"{method}CostMesh"] = str(m)
        values[f"{method}CostSteps"] = str(steps)
        values[f"{method}CostError"] = scientific(total)
        values[f"{method}CostBound"] = scientific(bound)

    threshold, magnitudes, low_mult, cn_mult, exact_first, cn_tenth = modes
    values.update({
        "SpaceContamination": f"{100 * max(result[2] for result in refinements.values()):.3g}",
        "FiniteThreshold": f"{threshold:.8f}",
        "FTCSBelowAmplitude": f"{magnitudes[1]:.4f}",
        "FTCSAboveAmplitude": f"{magnitudes[2]:.4f}",
        "FTCSFarAmplitude": f"{magnitudes[3]:.2f}",
        "LowModeMultiplier": f"{low_mult:.6f}",
        "CNHighMultiplier": f"{cn_mult:.5f}",
        "CNExactFirst": scientific(exact_first),
        "CNTenthAmplitude": f"{cn_tenth:.3f}",
        "CNPulseResidual": scientific(pulse["residual"]),
        "CostRatio": f"{cost[FTCS][0] / cost[CN][0]:.1f}",
    })
    lines = ["% Generated by reproduce.py"]
    lines.extend(rf"\newcommand{{\{name}}}{{{value}}}" for name, value in values.items())
    (OUTPUT / "numerical_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#172d40",
        "axes.titlecolor": "#172d40",
        "text.color": "#172d40",
        "lines.linewidth": 2,
        "lines.markersize": 4,
        "pdf.fonttype": 42,
    })
    write_results(refinement(), stability(), positivity(), matched_cost())
    print(f"Verified and regenerated the slide results in {OUTPUT}")


if __name__ == "__main__":
    main()
