"""Figures from results/*.csv."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

ROOT = Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK = "#8a8a8a", "#191919"
SEQ = LinearSegmentedColormap.from_list("blue", ["#f1f6fd", "#9cc3f0", "#257de0", "#0b2f5c"])
SEQ.set_over("#06182f")
MODELS = [("tab_a1", "Tabular (α=1)"), ("mlp", "MLP"), ("pair", "Pairwise")]
T0S, NS = [0.5, 1.0, 2.0, 4.0], [100, 1000, 10000, 100000]
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "text.color": INK, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 160,
})


def read(name):
    return list(csv.DictReader(open(RES / name)))


def pick(rows, **kw):
    return [r for r in rows
            if all((r[k] == v) if isinstance(v, str) else (float(r[k]) == v)
                   for k, v in kw.items() if not (isinstance(v, float) and r[k] == "inf"))
            and all(r[k] != "inf" for k, v in kw.items() if not isinstance(v, str))]


def col(rows, key):
    return np.array([float(r[key]) for r in rows])


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- fig 1: heatmaps
e1 = read("e1_summary.csv")
tps = np.unique(col(e1, "Tp"))
logt = np.log(tps)
edges = np.exp(np.concatenate([[logt[0] - (logt[1] - logt[0]) / 2], (logt[1:] + logt[:-1]) / 2,
                               [logt[-1] + (logt[-1] - logt[-2]) / 2]]))
fig, axes = plt.subplots(3, 4, figsize=(12, 6.8), sharex=True, sharey=True, layout="constrained")
norm = LogNorm(1e-5, 10)
for i, (model, label) in enumerate(MODELS):
    for j, N in enumerate(NS):
        ax = axes[i, j]
        Z = np.array([col(sorted(pick(e1, model=model, T0=T0, N=N), key=lambda r: float(r["Tp"])),
                          "kl_median") for T0 in T0S])
        im = ax.pcolormesh(edges, np.arange(5), np.clip(Z, 1e-5, None), cmap=SEQ, norm=norm)
        for k, T0 in enumerate(T0S):     # mark the training temperature
            ax.plot([T0, T0], [k + 0.04, k + 0.96], color=ORANGE, lw=2)
        ax.set_xscale("log")
        ax.set_title(f"{label},  N = {N:,}")
        ax.grid(False)
        ax.set_yticks(np.arange(4) + 0.5, [f"{t:g}" for t in T0S])
        ax.set_xticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
        ax.minorticks_off()
for ax in axes[-1]:
    ax.set_xlabel("target temperature T′")
for ax in axes[:, 0]:
    ax.set_ylabel("training temperature T₀")
fig.colorbar(im, ax=axes, label="median KL(p_T′ ‖ q_T′), nats", extend="both", shrink=0.85)
fig.suptitle("KL after temperature rescaling (orange tick: T′ = T₀)")
save(fig, "fig1_kl_heatmaps.png")

# ---------------------------------------------------------------- fig 2: asymmetry
e2 = read("e2_summary.csv")
fig, axes = plt.subplots(3, 4, figsize=(12, 7), sharex=True, sharey=True, layout="constrained")
for i, (model, label) in enumerate(MODELS):
    for j, T0 in enumerate(T0S):
        ax = axes[i, j]
        for N, ls in [(1000, "-"), (100000, "--")]:
            rows = pick(e2, model=model, T0=T0, N=N)
            k = col(rows, "k")
            for key, c, name in [("kl_cold", BLUE, "colder, T₀/k"), ("kl_hot", ORANGE, "hotter, T₀·k")]:
                ax.plot(k, np.clip(col(rows, key), 1e-9, None), ls, color=c, marker="o", ms=5,
                        label=f"{name}, N={N:,}")
        ax.set_yscale("log")
        ax.set_title(f"{label},  T₀ = {T0:g}")
        ax.set_xticks([1.5, 2, 4])
for ax in axes[-1]:
    ax.set_xlabel("extrapolation factor k")
for ax in axes[:, 0]:
    ax.set_ylabel("median KL (nats)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4, handlelength=4.5)
fig.suptitle("Colder vs hotter extrapolation by the same factor")
save(fig, "fig2_asymmetry.png")

# ---------------------------------------------------------------- fig 3: theory
e3 = read("e1_grid.csv")
fits = read("e3_fits.csv")
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True, sharey=True, layout="constrained")
for ax, (model, label) in zip(axes, MODELS):
    rows = [r for r in e3 if r["model"] == model]
    x, y, r = col(rows, "pred"), col(rows, "kl"), col(rows, "r")
    ok = np.isfinite(y) & (x > 1e-10) & (y > 1e-10)
    idx = np.random.default_rng(0).permutation(np.where(ok & (np.abs(r - 1) > 1e-4))[0])
    colors = np.where(r[idx] > 1, BLUE, ORANGE)
    ax.scatter(x[idx], y[idx], s=4, c=colors, alpha=0.35, linewidths=0, rasterized=True)
    lim = [1e-9, 1e5]
    ax.plot(lim, lim, color=INK, lw=1)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=[1e-9, 1e3], xlabel="predicted  ½ Var[r·d]")
    f = {g["regime"]: g for g in fits if g["model"] == model and g["direction"] == "all"}
    text = "\n".join(f"{name}: slope {float(f[key]['loglog_slope']):.2f}, "
                     f"R² {float(f[key]['loglog_R2']):.3f}"
                     for key, name in [("pred<0.1", "pred < 0.1"), ("pred>=0.1", "pred ≥ 0.1")])
    ax.text(0.03, 0.97, "log–log fit\n" + text, transform=ax.transAxes, va="top")
    ax.set_title(label)
axes[0].set_ylabel("measured KL (nats)")
handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l)
           for c, l in [(BLUE, "colder (r > 1)"), (ORANGE, "hotter (r < 1)")]]
handles.append(plt.Line2D([], [], color=INK, lw=1, label="measured = predicted"))
fig.legend(handles=handles, loc="outside lower center", ncols=3)
fig.suptitle("Second-order prediction vs measured KL (all T₀, N, T′, seeds)")
save(fig, "fig3_theory.png")

# ---------------------------------------------------------------- fig 4: error location
e4 = read("e4_by_level.csv")
z = read("e4_zero_count.csv")
levels = np.unique(col(e4, "energy"))
fig, axes = plt.subplots(2, 4, figsize=(12, 5.4), sharex=True, sharey=True, layout="constrained")
for i, N in enumerate([1000, 100000]):
    for j, T0 in enumerate(T0S):
        ax = axes[i, j]
        for m, ((model, label), c) in enumerate(zip(MODELS, [BLUE, ORANGE, AQUA])):
            rows = sorted(pick(e4, model=model, T0=T0, N=N, Tp=0.5), key=lambda r: float(r["energy"]))
            ax.bar(np.arange(len(levels)) + (m - 1) * 0.28, col(rows, "kl_share_mean"),
                   0.25, color=c, label=label)
            zr = pick(z, model=model, T0=T0, N=N, Tp=0.5)[0]
            ax.text(0.97, 0.98 - 0.17 * m,
                    f"{label.split()[0]}: KL {float(zr['kl_median']):.2g}\n"
                    f"unseen states {float(zr['kl_share_zero_mean']):.0%}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8)
        ax.set_title(f"T₀ = {T0:g},  N = {N:,}")
        ax.set_xticks(np.arange(len(levels)), [f"{int(e)}" for e in levels])
        ax.set_ylim(0, 1.7)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
for ax in axes[-1]:
    ax.set_xlabel("energy level E")
for ax in axes[:, 0]:
    ax.set_ylabel("mean share of KL")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
fig.suptitle("Where the error lives at T′ = 0.5 (terms p·log(p/q) − p + q, each ≥ 0)")
save(fig, "fig4_error_location.png")

# ---------------------------------------------------------------- fig 5: two temperatures
e5 = read("e5_summary.csv")
STYLE = {"single_T1": (GREY, "--", "single T₁ (cold)"), "single_T2": (GREY, ":", "single T₂ (hot)"),
         "single_geomean": (GREY, "-", "single √(T₁T₂)"),
         "mix_pooled": (ORANGE, "-", "mix, pooled (ignores T)"),
         "mix_joint": (BLUE, "-", "mix, temperature-aware"),
         "mix_joint_hotprior": (AQUA, "-", "same, prior on T₂ only (tabular)")}
pairs = [(0.5, 2.0), (0.5, 4.0), (1.0, 4.0)]
fig, axes = plt.subplots(3, 3, figsize=(11, 8.5), sharex=True, sharey=True, layout="constrained")
for i, (model, label) in enumerate(MODELS):
    for j, (T1, T2) in enumerate(pairs):
        ax = axes[i, j]
        for method, (c, ls, name) in STYLE.items():
            rows = sorted(pick(e5, model=model, T1=T1, T2=T2, N=10000, method=method),
                          key=lambda r: float(r["Tp"]))
            if not rows:
                continue
            ax.plot(col(rows, "Tp"), np.clip(col(rows, "kl_median"), 1e-8, None),
                    color=c, ls=ls, label=name)
        for T in (T1, T2):
            ax.axvline(T, color="#c4c4c4", lw=1, zorder=0)
        ax.set(xscale="log", yscale="log", ylim=(1e-8, 30))
        ax.set_title(f"{label},  (T₁, T₂) = ({T1:g}, {T2:g})")
        ax.set_xticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
        ax.minorticks_off()
for ax in axes[-1]:
    ax.set_xlabel("target temperature T′")
for ax in axes[:, 0]:
    ax.set_ylabel("median KL (nats)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
fig.suptitle("Training on two temperatures, total N = 10,000 (vertical lines: T₁, T₂)")
save(fig, "fig5_two_temperatures.png")

# ---------------------------------------------------------------- fig 6: model comparison
fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), sharex=True, sharey=True, layout="constrained")
for i, N in enumerate([1000, 100000]):
    for j, T0 in enumerate(T0S):
        ax = axes[i, j]
        for (model, label), c, ls in zip(MODELS, [BLUE, ORANGE, AQUA], ["--", "-.", "-"]):
            rows = sorted(pick(e1, model=model, T0=T0, N=N), key=lambda r: float(r["Tp"]))
            ax.plot(col(rows, "Tp"), np.clip(col(rows, "kl_median"), 1e-8, None),
                    color=c, ls=ls, label=label)
        ax.axvline(T0, color="#9c9c9c", lw=1, zorder=0)
        ax.set(xscale="log", yscale="log", ylim=(1e-8, 30))
        ax.set_title(f"T₀ = {T0:g},  N = {N:,}")
        ax.set_xticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
        ax.minorticks_off()
for ax in axes[-1]:
    ax.set_xlabel("target temperature T′")
for ax in axes[:, 0]:
    ax.set_ylabel("median KL (nats)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, handlelength=4)
fig.suptitle("Three models compared (vertical line: training temperature; below 10⁻⁸ is off the plot)")
save(fig, "fig6_model_comparison.png")


# ================================================================ figs 7-9 (sections 5.11, 5.12)
PURPLE, MAGENTA = "#8e5bd0", "#d6336c"
VAR = {   # model -> (label, colour, linestyle, marker); the plain MLP is the neutral baseline
    "tab_a1": ("Tabular (α=1)", GREY, (0, (1, 1.5)), None),
    "mlp": ("MLP", "#555555", "-", None),
    "mlp_Z2": ("MLP + Z2", ORANGE, "-", "s"),
    "mlp_T": ("MLP + T", AQUA, "-", "^"),
    "mlp_Z2T": ("MLP + Z2×T", BLUE, "-", "o"),
    "pair": ("Pairwise", MAGENTA, (0, (5, 2)), "D"),
    "poly4": ("Poly-4 (≤4 spins)", PURPLE, (0, (5, 2)), "v"),
}
FLOOR = 1e-9


def curve(rows, **kw):
    r = sorted(pick(rows, **kw), key=lambda x: float(x["Tp"]))
    return col(r, "Tp"), np.clip(col(r, "kl_median"), FLOOR, None)


def style_line(ax, m, x, y, mark_every=None):
    lab, c, ls, mk = VAR[m]
    ax.plot(x, y, color=c, ls=ls, label=lab, marker=mk, markersize=4.5,
            markevery=mark_every or 3, markeredgecolor="white", markeredgewidth=0.6)


def legend_row(fig, models):
    h = [plt.Line2D([], [], color=VAR[m][1], ls=VAR[m][2], marker=VAR[m][3], markersize=5,
                    markeredgecolor="white", label=VAR[m][0]) for m in models]
    fig.legend(handles=h, loc="outside upper center", ncol=len(h), frameon=False)


def log_ticks(ax, ticks):
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()


# ---------------------------------------------------------------- fig 7: part A
sa = read("sym_a_summary.csv")
models = ["tab_a1", "mlp", "mlp_Z2", "mlp_T", "mlp_Z2T", "pair"]
fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.2), sharex=True, sharey="row", layout="constrained")
for i, N in enumerate([1000, 100000]):
    for j, T0 in enumerate(T0S):
        ax = axes[i, j]
        for m in models:
            style_line(ax, m, *curve(sa, model=m, T0=T0, N=N))
        ax.axvline(T0, color=ORANGE, lw=1, alpha=.5, zorder=0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylim(1e-8, 20)
        log_ticks(ax, [0.2, 0.5, 1, 2, 5, 10])
        ax.set_title(f"T0 = {T0:g},  N = {N:,}")
        if j == 0: ax.set_ylabel("median KL (nats)")
        if i == 1: ax.set_xlabel("target temperature T'")
legend_row(fig, models)
save(fig, "fig7_symmetric_mlp.png")

# ---------------------------------------------------------------- fig 8: part B
sb = read("sym_b_summary.csv")
models = ["mlp", "mlp_T", "mlp_Z2T", "pair", "poly4"]
Ks = [0.1, 0.3, 0.6]
fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, sharey=True, layout="constrained")
for i, N in enumerate([1000, 100000]):
    for j, (kind, title) in enumerate([("triple", "3-spin term (breaks spin flip)"),
                                       ("quad", "4-spin term (keeps spin flip)")]):
        ax = axes[i, j]
        for m in models:
            ys = []
            for K in Ks:
                x, y = curve(sb, system=kind, K=K, model=m, T0=2.0, N=N)
                ys.append(y[np.argmin(np.abs(x - 2.0))])
            style_line(ax, m, Ks, ys, mark_every=1)
        ax.set_yscale("log"); ax.set_xticks(Ks); ax.set_ylim(1e-5, 3)
        ax.set_title(f"{title},  N = {N:,}")
        if j == 0: ax.set_ylabel("median KL at T' = T0 = 2")
        if i == 1: ax.set_xlabel("perturbation strength K")
        ax.axhline(np.log(2), color=GREY, lw=.8, ls=":")
axes[1, 0].text(0.31, np.log(2) * 1.15, "ln 2", color="#666666", fontsize=8)
legend_row(fig, models)
save(fig, "fig8_misspecified.png")

# ---------------------------------------------------------------- fig 9: 2D Ising
models = ["tab_a1", "mlp", "mlp_Z2", "mlp_Z2T", "pair"]
T0_2D = [1.5, 2.269, 3.5]
fig, axes = plt.subplots(4, 3, figsize=(10.5, 10), sharex=True, sharey=True, layout="constrained")
for i, (L, N) in enumerate([(3, 1000), (3, 100000), (4, 1000), (4, 100000)]):
    rows = read(f"ising2d_L{L}_summary.csv")
    for j, T0 in enumerate(T0_2D):
        ax = axes[i, j]
        for m in models:
            style_line(ax, m, *curve(rows, model=m, T0=T0, N=N), mark_every=4)
        ax.axvline(T0, color=ORANGE, lw=1, alpha=.5, zorder=0)
        ax.axvline(2.269, color=INK, lw=.8, ls=":", alpha=.6, zorder=0)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-7, 20)
        log_ticks(ax, [1, 1.5, 2.269, 3.5, 6])
        ax.set_title(f"{L}×{L}, T0 = {T0:g}, N = {N:,}")
        if j == 0: ax.set_ylabel("median KL (nats)")
        if i == 3: ax.set_xlabel("target temperature T'")
legend_row(fig, models)
save(fig, "fig9_ising2d.png")
