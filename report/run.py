"""Run the complete study from a clean directory, then check the reported decisions."""

import csv
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import experiments
import fem


def read_table(name):
    with (experiments.OUT / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def validate_results():
    data = read_table("band")
    for r, first in (("5", 29), ("20", 120)):
        for method, expected in (("CN", first), ("R-CN", 9)):
            rows = [row for row in data if row["r"] == r and row["method"] == method]
            below = [
                int(row["n"]) for row in rows if float(row["band"]) < experiments.TOL
            ]
            assert min(below) == expected
    for filename, expected in (
        ("cost", [66846720, 83297018, 294010, 294261]),
        ("pulse_cost", [1013760, 1257254, 142214, 142309]),
    ):
        selected = [row for row in read_table(filename) if row["selected"] == "True"]
        assert [row["method"] for row in selected] == list(experiments.ORDER)
        assert [int(row["work"]) for row in selected] == expected
    step = read_table("step_orders")
    for study, expected in (("closed", 1), ("midpoint", 2), ("time", 2)):
        for method in ("CN", "R-CN"):
            group = [
                row for row in step if row["study"] == study and row["method"] == method
            ]
            assert abs(float(group[-1]["order"]) - expected) < 0.02
    for method in ("CN", "R-CN"):
        trace = [row for row in read_table("fem_mode") if row["method"] == method]
        crossing = next(
            int(row["n"]) for row in trace if abs(float(row["signed"])) < 1e-4
        )
        print(
            f"Plate {method}, first highest-mode magnitude below 1e-4 at n={crossing}."
        )
    stiff = read_table("fem_transient")
    np.testing.assert_allclose(
        [float(row["stiff_fraction"]) for row in stiff[:2]],
        [0.99784529, 0.01006695],
        atol=1e-7,
    )
    with Image.open(experiments.OUT / "fem_heat.gif") as gif:
        assert gif.n_frames == 33


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all experimental checks are active.")
    tests = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parent))
    if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
        raise SystemExit(1)
    experiments.main()
    fem.main()
    validate_results()
    print("All checks passed. Numerical outputs are in", experiments.OUT)
