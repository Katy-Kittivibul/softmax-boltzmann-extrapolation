"""2D periodic Ising model (L x L, J = 1) near T_c = 2.269: tabular, MLP,
symmetric MLPs and the pairwise model, all on exact enumeration.

Usage: python run_ising2d.py L [n_seeds] [steps]      e.g.  python run_ising2d.py 3 20
Writes results/ising2d_L{L}_summary.csv.
"""
import csv
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

import core
from core import (boltzmann, evaluate, fit_mlp, fit_pairwise, fit_tabular)

L = int(sys.argv[1]) if len(sys.argv) > 1 else 3
SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else core.STEPS
n = L * L
K = 2 ** n
TC = 2.0 / np.log(1 + np.sqrt(2))                  # infinite-lattice T_c
T0_LIST = [1.5, round(TC, 3), 3.5]
N_RUN = [1_000, 100_000]
TP_GRID = np.unique(np.round(np.concatenate([np.geomspace(1.0, 6.0, 15), T0_LIST, [TC]]), 4))
OUT = Path(__file__).parent / "results"
start = time.time()


def log(msg):
    print(f"[{time.time() - start:6.0f}s] {msg}", flush=True)


IDX = np.arange(K)
BITS = ((IDX[:, None] >> np.arange(n)) & 1).astype(np.int64)
S = 2.0 * BITS - 1.0
site = lambda r, c: (r % L) * L + (c % L)
bonds = {tuple(sorted((site(r, c), site(r, c + 1)))) for r in range(L) for c in range(L)} | \
        {tuple(sorted((site(r, c), site(r + 1, c)))) for r in range(L) for c in range(L)}
E_TRUE = -sum(S[:, a] * S[:, b] for a, b in bonds)
log(f"L={L}: {K} states, {len(bonds)} bonds, E in [{E_TRUE.min():.0f}, {E_TRUE.max():.0f}]")

# ---------------------------------------------------------------- symmetries
def from_bits(b):
    return (b << np.arange(n)).sum(1)


def site_perm_orbit(perm):
    """Index of g(state) for the site permutation perm (new[j] = old[perm[j]])."""
    return from_bits(BITS[:, perm])


FLIP = IDX ^ (K - 1)
TRANS = [site_perm_orbit(np.array([site(r + dr, c + dc) for r in range(L) for c in range(L)]))
         for dr in range(L) for dc in range(L)]
ORBITS = {
    "mlp": None,
    "mlp_Z2": np.stack([IDX, FLIP]),
    "mlp_Z2T": np.stack(TRANS + [FLIP[t] for t in TRANS]),
}
for name, o in ORBITS.items():
    if o is not None:
        assert (np.sort(o, axis=1) == IDX).all(), name
# energy is invariant under every orbit element
for name, o in ORBITS.items():
    if o is not None:
        assert np.allclose(E_TRUE[o], E_TRUE[None, :]), name

PAIRS = list(combinations(range(n), 2))
PHI = np.stack([S[:, a] * S[:, b] for a, b in PAIRS], 1)       # (K, n(n-1)/2)
log(f"pairwise model: {PHI.shape[1]} parameters; Z2xT group size {len(ORBITS['mlp_Z2T'])}")


# ---------------------------------------------------------------- run
def sample(p, N, key):
    return np.stack([np.random.default_rng(np.random.SeedSequence([*key, N, s])).multinomial(N, p / p.sum())
                     for s in range(SEEDS)]).astype(float)


def summarise(logits, T0):
    rows = []
    for Tp in TP_GRID:
        kl = evaluate(E_TRUE, logits, T0, float(Tp))["kl"]
        q25, med, q75 = np.quantile(kl, [.25, .5, .75], method="nearest")
        rows.append([float(Tp), float(med), float(q25), float(q75)])
    return rows


rows = []
header = ["L", "model", "T0", "N", "Tp", "kl_median", "kl_q25", "kl_q75"]
for ti, T0 in enumerate(T0_LIST):
    p = boltzmann(E_TRUE, T0)
    for N in N_RUN:
        c = sample(p, N, (30, L, ti))
        f = c / c.sum(1, keepdims=True)
        fits = {"tab_a1": fit_tabular(c, 1.0)}
        for m, orb in ORBITS.items():
            fits[m] = fit_mlp([f], seed=100 + ti, steps=STEPS, orbit=orb, states=S)
            log(f"T0={T0} N={N} fitted {m}")
        fits["pair"] = np.stack([fit_pairwise([ci], phi=PHI)[0] for ci in c])
        for m, l in fits.items():
            for r in summarise(l, T0):
                rows.append([L, m, T0, N] + r)
        log(f"T0={T0} N={N} done")
        with open(OUT / f"ising2d_L{L}_summary.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows([[f"{v:.8g}" if isinstance(v, float) else v for v in r] for r in rows])
log("saved")
