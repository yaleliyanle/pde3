"""Build projection-size plots from the report's results and discrete solvers."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "report"))
from experiments import COLORS, MARKERS, ORDER, OUT, history, sampled_step, semidiscrete
from fem import square


def results(name):
    with (OUT / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def export(fig, name):
    fig.savefig(ROOT / "figures" / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def smooth():
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.23), layout="constrained")
    rows = results("smooth")
    for ax, study, key in zip(axes, ("space", "time"), ("m", "K")):
        for method in ("FTCS", "BE", "CN"):
            data = [r for r in rows if r["study"] == study and r["method"] == method]
            x = np.array([int(r[key]) for r in data])
            y = np.array([float(r["L2"]) for r in data])
            if study == "space":
                y *= x**2
            ax.plot(
                x,
                y,
                marker=MARKERS[method],
                label=method,
                color=COLORS[method],
                markerfacecolor="white",
                markersize=5 if method == "FTCS" else 4,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, x)
        ax.grid(alpha=0.2)
    axes[0].set(xlabel="Space intervals m", ylabel=r"$\|U-u\|_{2,h}/h^2$")
    axes[1].set(yscale="log", xlabel="Time steps K", ylabel=r"$\|U-\rho_h\|_{2,h}$")
    axes[1].legend(
        loc="center", ncol=3, frameon=False, handlelength=1.4, columnspacing=1
    )
    export(fig, "rod_orders")


def jump():
    x = np.arange(101) / 100
    u = sampled_step(100)
    paths = {method: history(u, method, 5, 3) for method in ("CN", "R-CN")}
    fig, axes = plt.subplots(
        1, 3, figsize=(8.4, 2.05), layout="constrained", sharey=True
    )
    for n, ax in enumerate(axes, 1):
        ax.plot(
            x, semidiscrete(u, n * 0.0005), ":", color="#172D40", label="Exact grid"
        )
        for method, path in paths.items():
            ax.plot(x, path[n], color=COLORS[method], label=method)
        ax.set(
            xlim=(0.18, 0.32),
            ylim=(-0.04, 1.03),
            xticks=[0.20, 0.25, 0.30],
            title=f"Step {n}",
        )
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Temperature")
    axes[0].legend(
        loc="upper left",
        fontsize=8,
        frameon=False,
        borderaxespad=0.1,
        handlelength=1.25,
    )
    export(fig, "jump_profiles")


def pulse():
    u = np.zeros(101)
    u[50] = 1
    fig, ax = plt.subplots(figsize=(4.7, 2.95), layout="constrained")
    for method in ORDER:
        count = 40 if method == "FTCS" else 1
        v = history(u, method, 20 / count, count)[-1]
        ax.plot(
            np.arange(101) / 100,
            v,
            ".-",
            markersize=3.5,
            color=COLORS[method],
            label=method,
        )
    ax.set(
        xlim=(0.36, 0.64), xlabel="Position x", ylabel="Temperature", ylim=(-0.75, 0.3)
    )
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    export(fig, "pulse_comparison")


def mesh_example():
    mesh = square(4)
    fig, ax = plt.subplots(figsize=(2.7, 2.7))
    ax.triplot(*mesh.xy.T, mesh.triangles, color="#7595A3", lw=1.3)
    ax.scatter(*mesh.xy.T, s=21, color="#FFFFFF", edgecolor="#7595A3", zorder=2)
    ax.scatter(*mesh.xy[mesh.interior].T, s=37, color="#08766B", zorder=3)
    ax.set(aspect="equal", xlim=(-0.04, 1.04), ylim=(-0.04, 1.04))
    ax.axis("off")
    export(fig, "plate_mesh")


def stiff_error():
    data = results("fem_transient")
    fig, ax = plt.subplots(figsize=(4.7, 3.02), layout="constrained")
    for method in ("CN", "R-CN"):
        rows = [r for r in data if r["method"] == method]
        steps = [int(r["K"]) for r in rows]
        ax.loglog(
            steps,
            [float(r["H1"]) for r in rows],
            color=COLORS[method],
            marker=MARKERS[method],
            label=method,
            markerfacecolor="white",
        )
    ax.set(xlabel="Time steps K", ylabel=r"Time error in the $H^1$ seminorm")
    ax.minorticks_off()
    ax.set_xticks(steps, steps)
    ax.grid(alpha=0.23)
    ax.legend(frameon=False)
    export(fig, "plate_time_error")


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#172D40",
            "axes.labelcolor": "#172D40",
            "font.size": 10.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "lines.linewidth": 1.8,
        }
    )
    (ROOT / "figures").mkdir(exist_ok=True)
    smooth()
    jump()
    pulse()
    mesh_example()
    stiff_error()
