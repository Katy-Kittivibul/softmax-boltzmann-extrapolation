"""Compare cold-limit tabular KL with the ground-state count-noise estimate r^2 / (2 n_g)."""
import csv
from pathlib import Path

import numpy as np

from core import E_ISING, boltzmann

RES = Path(__file__).parent / "results"
TP = 0.2
ground = E_ISING == E_ISING.min()

groups = {}
with open(RES / "e1_grid.csv") as f:
    for r in csv.DictReader(f):
        if r["model"] == "tab_a1" and r["N"] in ("1000", "10000", "100000") and float(r["Tp"]) == TP:
            groups.setdefault((float(r["T0"]), int(r["N"])), []).append(float(r["kl"]))

with open(RES / "ground_split_estimate.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["T0", "N", "Tp", "expected_ground_counts", "kl_mean", "kl_median", "estimate"])
    for (T0, N), kl in sorted(groups.items()):
        n_g = N * boltzmann(E_ISING, T0)[ground].sum()
        w.writerow([T0, N, TP, f"{n_g:.6g}", f"{np.mean(kl):.6g}", f"{np.median(kl):.6g}",
                    f"{(T0 / TP) ** 2 / (2 * n_g):.6g}"])
print("saved ground_split_estimate.csv")
