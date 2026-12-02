"""E1-E5 plus sensitivity runs. Writes results/*.csv."""
import csv
import time
from pathlib import Path

import numpy as np

from core import *

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
METRICS = ["kl", "tv", "E_err", "C_err", "pred"]
start = time.time()


def log(msg):
    print(f"[{time.time() - start:6.0f}s] {msg}", flush=True)


def save(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[f"{v:.8g}" if isinstance(v, float) else v for v in r] for r in rows])
    log(f"saved {name} ({len(rows)} rows)")


def eval_rows(prefix, E, logits, T_ref, temps):
    """One row per (T', seed)."""
    rows = []
    for Tp in temps:
        m = evaluate(E, logits, T_ref, float(Tp))
        for s in range(len(logits)):
            rows.append(prefix + [float(Tp), float(m["r"]), s]
                        + [float(m[k][s]) for k in METRICS] + [m["kl_uniform"]])
    return rows


TAIL = ["Tp", "r", "seed"] + METRICS + ["kl_uniform"]

# ------------------------------------------------ fit all single-T0 models
fits = {}   # (model, T0, N) -> (counts, logits)
for i, T0 in enumerate(T0_LIST):
    p = boltzmann(E_ISING, T0)
    for N in N_LIST + [None]:
        c = sample_counts(p, N, (10, i))
        if N is not None:      # tabular on exact p is exact by construction
            fits["tab_a0", T0, N] = c, fit_tabular(c, 0.0)
            fits["tab_a1", T0, N] = c, fit_tabular(c, 1.0)
        fits["mlp", T0, N] = c, fit_mlp([c / c.sum(1, keepdims=True)], seed=100 + i)
    log(f"fitted T0={T0}")
pair_resid = 0.0
for T0 in T0_LIST:
    for N in N_LIST + [None]:
        c = fits["mlp", T0, N][0]      # same samples as the other models
        if N is None:      # all rows are the exact p: fit once
            l, _, res = fit_pairwise([c[0]], pseudo_total=0.0)
            l = np.tile(l, (N_SEEDS, 1))
        else:
            l, res = fit_pairwise_batch(c)
        pair_resid = max(pair_resid, res)
        fits["pair", T0, N] = c, l
log("fitted pairwise models")

# ------------------------------------------------ E1 grid
rows = []
for (model, T0, N), (c, l) in fits.items():
    rows += eval_rows([model, T0, "inf" if N is None else N], E_ISING, l, T0, TP_GRID)
save("e1_grid.csv", ["model", "T0", "N"] + TAIL, rows)


def summarise(rows, n_key):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[:n_key]) + (r[n_key],), []).append(r[n_key + 3:])
    out = []
    for key, vals in groups.items():
        v = np.array(vals, float)
        kl = v[:, 0]
        q25, med, q75 = np.quantile(kl, [.25, .5, .75], method="nearest")
        out.append(list(key) + [float(med), float(q25), float(q75),
                   float(np.mean(~np.isfinite(kl))), float(np.median(v[:, 1])),
                   float(np.median(np.abs(v[:, 2]))), float(np.median(np.abs(v[:, 3]))),
                   float(v[0, 5])])
    return out


SUM_TAIL = ["Tp", "kl_median", "kl_q25", "kl_q75", "frac_kl_inf", "tv_median",
            "abs_E_err_median", "abs_C_err_median", "kl_uniform"]
save("e1_summary.csv", ["model", "T0", "N"] + SUM_TAIL, summarise(rows, 3))

# ------------------------------------------------ E2 hot/cold asymmetry
rows = []
for (model, T0, N), (c, l) in fits.items():
    if model == "tab_a0" or N is None:
        continue
    for k in [1.5, 2.0, 4.0]:
        cold, hot = evaluate(E_ISING, l, T0, T0 / k), evaluate(E_ISING, l, T0, T0 * k)
        for s in range(N_SEEDS):
            rows.append([model, T0, N, k, s, float(cold["kl"][s]), float(hot["kl"][s]),
                         float(cold["kl"][s] / hot["kl"][s]),
                         float(cold["kl"][s] / cold["kl_uniform"]),
                         float(hot["kl"][s] / hot["kl_uniform"]),
                         float(cold["tv"][s]), float(hot["tv"][s])])
save("e2_asymmetry.csv", ["model", "T0", "N", "k", "seed", "kl_cold", "kl_hot",
     "cold_over_hot", "kl_cold_over_uniform", "kl_hot_over_uniform",
     "tv_cold", "tv_hot"], rows)
a = np.array([r[1:] for r in rows], float)
model_col = np.array([r[0] for r in rows])
summ = []
for model in ["tab_a1", "mlp", "pair"]:
    for T0 in T0_LIST:
        for N in N_LIST:
            for k in [1.5, 2.0, 4.0]:
                s = a[(model_col == model) & (a[:, 0] == T0) & (a[:, 1] == N) & (a[:, 2] == k)]
                summ.append([model, T0, N, k] + [float(np.median(s[:, j])) for j in (4, 5, 6, 7, 8, 9, 10)]
                            + [float(np.mean(s[:, 4] > s[:, 5]))])
save("e2_summary.csv", ["model", "T0", "N", "k", "kl_cold", "kl_hot", "cold_over_hot",
     "kl_cold_over_uniform", "kl_hot_over_uniform", "tv_cold", "tv_hot",
     "frac_seeds_cold_worse_kl"], summ)

# ------------------------------------------------ E3 theory check
e1 = list(csv.DictReader(open(OUT / "e1_grid.csv")))
kl = np.array([float(r["kl"]) for r in e1])
pred = np.array([float(r["pred"]) for r in e1])
rr = np.array([float(r["r"]) for r in e1])
mod = np.array([r["model"] for r in e1])


def ols(x, y):
    slope, icpt = np.polyfit(x, y, 1)
    res = y - (slope * x + icpt)
    return float(slope), float(icpt), float(1 - res.var() / y.var())


rows = []
for model in ["tab_a1", "mlp", "pair"]:
    for direction, dm in [("all", rr > 0), ("cold r>1", rr > 1.0001), ("hot r<1", rr < 0.9999)]:
        base = (mod == model) & dm & np.isfinite(kl) & (kl > 1e-10) & (pred > 1e-10)
        for regime, m in [("all", base), ("pred<0.1", base & (pred < 0.1)),
                          ("pred>=0.1", base & (pred >= 0.1))]:
            ratio = kl[m] / pred[m]
            s_log = ols(np.log10(pred[m]), np.log10(kl[m]))
            s_lin = ols(pred[m], kl[m])
            rows.append([model, direction, regime, int(m.sum()), s_log[0], s_log[1], s_log[2],
                         s_lin[0], s_lin[2], float(np.median(ratio)),
                         float(np.mean((ratio > 0.8) & (ratio < 1.25)))])
save("e3_fits.csv", ["model", "direction", "regime", "n_points", "loglog_slope",
     "loglog_intercept", "loglog_R2", "linear_slope", "linear_R2",
     "median_kl_over_pred", "frac_within_25pct"], rows)

# ------------------------------------------------ E4 where the error lives
levels = np.unique(E_ISING)
ground = np.where(E_ISING == levels[0])[0]
rows, zrows = [], []
for (model, T0, N), (c, l) in fits.items():
    if model == "tab_a0" or N is None:
        continue
    for Tp in [0.2, 0.5, 1.0]:
        m = evaluate(E_ISING, l, T0, Tp)
        p, q = np.exp(m["logp"]), np.exp(m["logq"])
        term = p * (m["logp"] - m["logq"]) - p + q     # >= 0 per state, sums to KL
        assert np.allclose(term.sum(1), m["kl"], atol=1e-9)
        total = term.sum(1)
        for E in levels:
            sel = E_ISING == E
            cl = term[:, sel].sum(1)
            rows.append([model, T0, N, Tp, float(E), int(sel.sum()), float(p[sel].sum()),
                         float(q[:, sel].sum(1).mean()), float(cl.mean()),
                         float((cl / total).mean())])
        zero = c == 0
        zc = (term * zero).sum(1)
        # chain rule: part of KL due only to the split between the two ground states
        lg = m["logq"][:, ground]
        split = p[ground].sum() * np.sum(0.5 * (np.log(0.5) - log_softmax(lg)), 1)
        zrows.append([model, T0, N, Tp, float(zero.mean()), float((p * zero).sum(1).mean()),
                      float((q * zero).sum(1).mean()), float(np.median(total)),
                      float(zc.mean()), float((zc / total).mean()),
                      float((split / total).mean()), float(zero[:, ground].any(1).mean())])
save("e4_by_level.csv", ["model", "T0", "N", "Tp", "energy", "n_states", "p_mass",
     "q_mass_mean", "kl_contrib_mean", "kl_share_mean"], rows)
save("e4_zero_count.csv", ["model", "T0", "N", "Tp", "frac_states_zero", "p_mass_zero",
     "q_mass_zero", "kl_median", "kl_contrib_zero_mean", "kl_share_zero_mean",
     "kl_share_ground_split_mean", "frac_seeds_ground_state_unseen"], zrows)

# ------------------------------------------------ E5 two training temperatures
PAIRS = [(0.5, 2.0), (0.5, 4.0), (1.0, 4.0)]
cache, rows, resid = {}, [], 0.0


def data(T, N, stream):
    return sample_counts(boltzmann(E_ISING, T), N, (stream, int(T * 100)))


for T1, T2 in PAIRS:
    Tg = float(np.sqrt(T1 * T2))
    for N in [1_000, 10_000, 100_000]:
        for model in ["tab_a1", "mlp", "pair"]:
            def single(T):
                if (model, T, N) not in cache:
                    c = data(T, N, 50)
                    if model == "tab_a1":
                        cache[model, T, N] = fit_tabular(c, 1.0)
                    elif model == "mlp":
                        cache[model, T, N] = fit_mlp([c / N], seed=500)
                    else:
                        cache[model, T, N] = fit_pairwise_batch(c)[0]
                return cache[model, T, N]

            half = [data(T1, N // 2, 51), data(T2, N // 2, 52)]
            pooled = half[0] + half[1]
            betas = (Tg / T1, Tg / T2)
            methods = {"single_T1": (single(T1), T1), "single_T2": (single(T2), T2),
                       "single_geomean": (single(Tg), Tg)}
            if model == "tab_a1":
                methods["mix_pooled"] = fit_tabular(pooled, 1.0), Tg
                # pseudo-count 1 per state: split between both datasets, or
                # (added after seeing the split version) on the hotter one only
                for name, pseudo in [("mix_joint", (0.5, 0.5)),
                                     ("mix_joint_hotprior", (0.0, 1.0))]:
                    out = [fit_tabular_joint([half[0][s], half[1][s]], betas, pseudo)
                           for s in range(N_SEEDS)]
                    resid = max(resid, max(o[1] for o in out))
                    methods[name] = np.stack([o[0] for o in out]), Tg
            elif model == "pair":
                methods["mix_pooled"] = fit_pairwise_batch(pooled)[0], Tg
                out = [fit_pairwise([half[0][s], half[1][s]], betas) for s in range(N_SEEDS)]
                pair_resid = max(pair_resid, max(o[2] for o in out))
                methods["mix_joint"] = np.stack([o[0] for o in out]), Tg
            else:
                methods["mix_pooled"] = fit_mlp([pooled / N], seed=500), Tg
                methods["mix_joint"] = fit_mlp([h / (N // 2) for h in half], betas=betas,
                                               weights=(0.5, 0.5), seed=500), Tg
            for name, (l, T_ref) in methods.items():
                rows += eval_rows([model, T1, T2, N, name], E_ISING, l, T_ref, TP_GRID)
        log(f"E5 pair=({T1},{T2}) N={N}")
log(f"E5 tabular joint max gradient residual: {resid:.2e}")
log(f"pairwise max gradient residual (E1 and E5 joint fits): {pair_resid:.2e}")
save("e5_runs.csv", ["model", "T1", "T2", "N", "method"] + TAIL, rows)
save("e5_summary.csv", ["model", "T1", "T2", "N", "method"] + SUM_TAIL, summarise(rows, 5))

# ------------------------------------------------ sensitivity
rows = []
for i, T0 in enumerate(T0_LIST):
    p = boltzmann(E_ISING, T0)
    for N in [1_000, 100_000]:
        c = fits["mlp", T0, N][0]
        for name, kw in [("base", {}), ("steps=500", dict(steps=500)),
                         ("steps=5000", dict(steps=5000)), ("hidden=16", dict(hidden=16)),
                         ("hidden=64", dict(hidden=64))]:
            l = fits["mlp", T0, N][1] if not kw else fit_mlp([c / N], seed=100 + i, **kw)
            for Tp in [T0 / 4, T0 / 2, T0, T0 * 2, T0 * 4]:
                m = evaluate(E_ISING, l, T0, Tp)
                rows.append(["mlp", name, T0, N, Tp, float(np.median(m["kl"]))])
        for alpha in [0.01, 0.1, 0.5, 1.0, 5.0]:
            l = fit_tabular(c, alpha)
            for Tp in [T0 / 4, T0 / 2, T0, T0 * 2, T0 * 4]:
                m = evaluate(E_ISING, l, T0, Tp)
                rows.append(["tabular", f"alpha={alpha}", T0, N, Tp, float(np.median(m["kl"]))])
        for total in [0.01, 1.0, 10.0, 1024.0]:     # 1024 = same total as tabular alpha=1
            l = fit_pairwise_batch(c, total)[0]
            for Tp in [T0 / 4, T0 / 2, T0, T0 * 2, T0 * 4]:
                m = evaluate(E_ISING, l, T0, Tp)
                rows.append(["pairwise", f"pseudo_total={total}", T0, N, Tp,
                             float(np.median(m["kl"]))])
    log(f"sensitivity T0={T0}")
save("sensitivity.csv", ["model", "variant", "T0", "N", "Tp", "kl_median"], rows)

# ------------------------------------------------ second system (tabular only)
rows = []
for i, T0 in enumerate(T0_LIST):
    p = boltzmann(E_BOX, T0)
    for N in N_LIST:
        c = sample_counts(p, N, (90, i))
        for model, alpha in [("tab_a0", 0.0), ("tab_a1", 1.0)]:
            rows += eval_rows([model, T0, N], E_BOX, fit_tabular(c, alpha), T0, TP_GRID)
save("box_summary.csv", ["model", "T0", "N"] + SUM_TAIL, summarise(rows, 3))
log("done")
