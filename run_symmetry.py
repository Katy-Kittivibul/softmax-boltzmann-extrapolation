"""Symmetry-aware MLPs (part A) and misspecified Hamiltonians (part B).

Writes results/sym_a_summary.csv and results/sym_b_summary.csv.
Usage: python run_symmetry.py [A|B|AB]
"""
import csv
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from core import *

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
start = time.time()
PARTS = sys.argv[1] if len(sys.argv) > 1 else "AB"
N_RUN = [1_000, 100_000, None]          # None = exact probabilities (bias only)


def log(msg):
    print(f"[{time.time() - start:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- symmetry groups
IDX = np.arange(2 ** N_SPINS)


def _bits(i):
    return (i[:, None] >> np.arange(N_SPINS)) & 1


def _from_bits(b):
    return (b << np.arange(N_SPINS)).sum(1)


def translate(t):
    return _from_bits(np.roll(_bits(IDX), t, axis=1))


def reflect():
    return _from_bits(_bits(IDX)[:, ::-1])


FLIP = IDX ^ (2 ** N_SPINS - 1)
TRANS = [translate(t) for t in range(N_SPINS)]
REFL = [reflect()[tr] for tr in TRANS]
ORBITS = {
    "mlp": None,
    "mlp_Z2": np.stack([IDX, FLIP]),                                        # spin flip
    "mlp_T": np.stack(TRANS),                                               # translations
    "mlp_Z2T": np.stack(TRANS + [FLIP[t] for t in TRANS]),                  # both
    "mlp_Z2D": np.stack(TRANS + REFL + [FLIP[t] for t in TRANS + REFL]),    # + reflection
}
# sanity: each orbit set is closed, so the averaged logit is exactly invariant
for name, o in ORBITS.items():
    if o is not None:
        assert (np.sort(o, axis=1) == IDX).all(), name

# ---------------------------------------------------------------- features / Hamiltonians
S = SPINS
TRIPLE = sum(S[:, i] * S[:, (i + 1) % N_SPINS] * S[:, (i + 2) % N_SPINS] for i in range(N_SPINS))
QUAD = sum(S[:, i] * S[:, (i + 1) % N_SPINS] * S[:, (i + 2) % N_SPINS] * S[:, (i + 3) % N_SPINS]
           for i in range(N_SPINS))
TRI_F = np.stack([S[:, a] * S[:, b] * S[:, c] for a, b, c in combinations(range(N_SPINS), 3)], 1)
QUAD_F = np.stack([S[:, a] * S[:, b] * S[:, c] * S[:, d]
                   for a, b, c, d in combinations(range(N_SPINS), 4)], 1)
PHI_POLY4 = np.hstack([PHI, TRI_F, QUAD_F])          # 45 + 120 + 210 features
# Hamiltonian terms are even/odd under spin flip: pair, quad even; triple odd.
assert np.allclose(TRIPLE[FLIP], -TRIPLE) and np.allclose(QUAD[FLIP], QUAD)


def energy(kind, K):
    if kind == "none":
        return E_ISING
    return E_ISING - K * (TRIPLE if kind == "triple" else QUAD)


# ---------------------------------------------------------------- fitting / summary
def fit_all(models, E, T0, N, seed, key):
    p = boltzmann(E, T0)
    c = sample_counts(p, N, key)
    f = c / c.sum(1, keepdims=True)
    out = {}
    for m in models:
        if m == "tab_a1":
            out[m] = fit_tabular(c, 1.0) if N is not None else np.tile(np.log(p), (N_SEEDS, 1))
        elif m.startswith("mlp"):
            out[m] = fit_mlp([f], seed=seed, orbit=ORBITS[m])
        elif m in ("pair", "poly4"):
            phi = None if m == "pair" else PHI_POLY4
            if N is None:
                l, _, _ = fit_pairwise([c[0]], pseudo_total=0.0, phi=phi)
                out[m] = np.tile(l, (N_SEEDS, 1))
            else:
                out[m] = fit_pairwise_batch(c, phi=phi)[0]
    return out


def summarise(E, logits, T0):
    """Median/quartile KL per T' on the standard grid."""
    rows = []
    for Tp in TP_GRID:
        kl = evaluate(E, logits, T0, float(Tp))["kl"]
        q25, med, q75 = np.quantile(kl, [.25, .5, .75], method="nearest")
        rows.append([float(Tp), float(med), float(q25), float(q75)])
    return rows


def save(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[f"{v:.8g}" if isinstance(v, float) else v for v in r] for r in rows])
    log(f"saved {name} ({len(rows)} rows)")


HEADER = ["system", "K", "model", "T0", "N", "Tp", "kl_median", "kl_q25", "kl_q75"]


def run(systems, models, tag, out_name):
    rows = []
    for si, (kind, K) in enumerate(systems):
        E = energy(kind, K)
        for ti, T0 in enumerate(T0_LIST):
            for N in N_RUN:
                fits = fit_all(models, E, T0, N, 100 + ti, (20 + si, ti))
                for m, l in fits.items():
                    for r in summarise(E, l, T0):
                        rows.append([kind, K, m, T0, "inf" if N is None else N] + r)
                log(f"{tag} {kind} K={K} T0={T0} N={N}")
            save(out_name, HEADER, rows)       # checkpoint
    return rows


if "A" in PARTS:
    run([("none", 0.0)], ["tab_a1", "mlp", "mlp_Z2", "mlp_T", "mlp_Z2T", "mlp_Z2D", "pair"],
        "A", "sym_a_summary.csv")

if "B" in PARTS:
    systems = [(k, K) for k in ("triple", "quad") for K in (0.1, 0.3, 0.6)]
    run(systems, ["tab_a1", "mlp", "mlp_T", "mlp_Z2T", "pair", "poly4"],
        "B", "sym_b_summary.csv")
