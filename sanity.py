"""Sanity checks. Run first; exits non-zero on any failure."""
import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import torch

from core import *

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
rows = []


def check(name, value, ok):
    rows.append([name, f"{value:.6g}", "PASS" if ok else "FAIL"])
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value:.6g}", flush=True)


temps = [0.125, 0.2, 0.5, 1, 2, 4, 10, 16]

# 1. normalisation, and Z against two independent references
for name, E in [("ising", E_ISING), ("box", E_BOX)]:
    err = max(abs(boltzmann(E, T).sum() - 1) for T in temps)
    check(f"{name}: max |sum p - 1|", err, err < 1e-12)
brute_E = [-sum(s[i] * s[(i + 1) % N_SPINS] for i in range(N_SPINS))
           for s in itertools.product([-1, 1], repeat=N_SPINS)]
err_bf = err_tm = 0.0
for T in temps:
    logZ = logsumexp(-E_ISING / T)
    bf = math.log(math.fsum(math.exp(-e / T) for e in brute_E))
    lp, lm = 2 * math.cosh(1 / T), 2 * math.sinh(1 / T)   # transfer-matrix eigenvalues
    tm = N_SPINS * math.log(lp) + math.log1p((lm / lp) ** N_SPINS)
    err_bf, err_tm = max(err_bf, abs(logZ - bf)), max(err_tm, abs(logZ - tm))
check("max |log Z - brute force|", err_bf, err_bf < 1e-10)
check("max |log Z - transfer matrix|", err_tm, err_tm < 1e-10)

# 2. at T' = T0, KL equals the plain training error (computed independently)
for T0 in T0_LIST:
    p = boltzmann(E_ISING, T0)
    c = sample_counts(p, 1000, (1, int(T0 * 10)))
    q_tab = (c + 1) / (c.sum(1, keepdims=True) + c.shape[1])
    direct = np.sum(p * np.log(p / q_tab), 1)
    got = evaluate(E_ISING, fit_tabular(c, 1.0), T0, T0)["kl"]
    err = np.max(np.abs(direct - got))
    check(f"tabular T0={T0}: |KL(T'=T0) - training KL|", err, err < 1e-10)
    logits = fit_mlp([c / 1000], seed=1)
    lq = torch.log_softmax(torch.tensor(logits), -1)
    direct = torch.nn.functional.kl_div(
        lq, torch.tensor(p).expand_as(lq), reduction="none").sum(-1).numpy()
    got = evaluate(E_ISING, logits, T0, T0)["kl"]
    err = np.max(np.abs(direct - got))
    check(f"MLP T0={T0}: |KL(T'=T0) - training KL|", err, err < 1e-10)

# pairwise model: training KL, solver convergence, exact recovery, symmetry
sep = PAIR_INDEX[1] - PAIR_INDEX[0]
ring = (sep == 1) | (sep == N_SPINS - 1)       # true nearest-neighbour pairs
for T0 in T0_LIST:
    p = boltzmann(E_ISING, T0)
    c = sample_counts(p, 1000, (1, int(T0 * 10)))
    logits, res = fit_pairwise_batch(c)
    lq = torch.log_softmax(torch.tensor(logits), -1)
    direct = torch.nn.functional.kl_div(
        lq, torch.tensor(p).expand_as(lq), reduction="none").sum(-1).numpy()
    err = np.max(np.abs(direct - evaluate(E_ISING, logits, T0, T0)["kl"]))
    check(f"pairwise T0={T0}: |KL(T'=T0) - training KL|", err, err < 1e-10)
    check(f"pairwise T0={T0}: max |gradient|, N=1000", res, res < 1e-8)
    flip = np.max(np.abs(logits - logits[:, ::-1]))     # state k and its spin flip
    check(f"pairwise T0={T0}: spin-flip symmetry", flip, flip < 1e-9)
    J = fit_pairwise([p], pseudo_total=0.0)[1]
    err = np.max(np.abs(J - ring / T0))
    check(f"pairwise T0={T0}: max |J - true J| on exact p", err, err < 1e-5)

# 3. exact identity: KL = log E_p[exp(r (d - E_p d))]
p = boltzmann(E_ISING, 1.0)
l = -E_ISING / 1.0 + 0.3 * rng_for(7).standard_normal(len(E_ISING))
for Tp in [0.3, 1.0, 5.0]:
    res = evaluate(E_ISING, l, 1.0, Tp)
    P = np.exp(res["logp"])
    d = l + E_ISING / 1.0
    cgf = logsumexp(res["logp"] + res["r"] * (d - P @ d))
    err = abs(cgf - res["kl"])
    check(f"cumulant identity T'={Tp}", err, err < 1e-10)
    # perfect logits give zero error at every temperature
    z = evaluate(E_ISING, -E_ISING / 1.0 + 3.0, 1.0, Tp)["kl"]
    check(f"perfect logits give KL=0 at T'={Tp}", abs(z), abs(z) < 1e-12)

# 4. KL -> 0 as samples -> infinity
conv = []
for T0 in T0_LIST:
    p = boltzmann(E_ISING, T0)
    for model in ["tabular", "mlp", "pairwise"]:
        med = []
        for n in [100, 1000, 10_000, 100_000, 1_000_000, 10_000_000, None]:
            c = sample_counts(p, n, (2, int(T0 * 10)))
            freq = c / c.sum(1, keepdims=True)
            if model == "tabular":
                # alpha=0 with exact p reproduces p; otherwise Laplace smoothing
                logits = fit_tabular(c, 0.0 if n is None else 1.0)
            elif model == "mlp":
                logits = fit_mlp([freq], seed=2)
            else:
                logits = (fit_pairwise([p], pseudo_total=0.0)[0][None] if n is None
                          else fit_pairwise_batch(c)[0])
            m = float(np.median(evaluate(E_ISING, logits, T0, T0)["kl"]))
            med.append(m)
            conv.append([model, T0, "inf" if n is None else n, m])
        finite = med[:-1]
        mono = all(b < a for a, b in zip(finite[:4], finite[1:5]))
        check(f"{model} T0={T0}: median KL at N=1e7", finite[-1], mono and finite[-1] < 2e-3)
        check(f"{model} T0={T0}: median KL on exact p", med[-1], med[-1] < 2e-3)

# 5. fixed seeds reproduce
p = boltzmann(E_ISING, 1.0)
a = sample_counts(p, 1000, (3,))
same = float(np.abs(a - sample_counts(p, 1000, (3,))).max())
check("same seed, same counts", same, same == 0)
diff = float(np.abs(fit_mlp([a / 1000], seed=5) - fit_mlp([a / 1000], seed=5)).max())
check("same seed, same MLP logits", diff, diff < 1e-6)

with open(OUT / "sanity_checks.csv", "w", newline="") as f:
    csv.writer(f).writerows([["check", "value", "status"]] + rows)
with open(OUT / "sanity_convergence.csv", "w", newline="") as f:
    csv.writer(f).writerows([["model", "T0", "N", "median_kl_at_T0"]] + conv)
failed = sum(r[2] == "FAIL" for r in rows)
print(f"{len(rows) - failed}/{len(rows)} checks passed")
sys.exit(1 if failed else 0)
