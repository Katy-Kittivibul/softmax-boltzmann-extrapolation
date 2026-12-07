# Does softmax temperature match physical temperature?

In statistical physics, a system at temperature $T$ follows the Boltzmann distribution $`p_T(s) \propto e^{-E(s)/T}`$. In machine learning, rescaling a model's learned logits $\ell$ from training temperature $`T_0`$ to target temperature $T'$ via $`\mathrm{softmax}(\ell \cdot T_0 / T')`$ should reproduce $`p_{T'}`$ exactly if the model is perfect.

This project uses exact enumeration on small discrete systems (1D and 2D Ising models, plus a particle-in-a-box system) to measure what actually happens when finite data, unseen states, model capacity, and symmetry enter the picture.

![Model comparison](figures/fig6_model_comparison.png)

_Median KL divergence against target temperature $T'$ for tabular, MLP, and pairwise models (vertical line marks training temperature $`T_0`$)._

## Core takeaways

- **Extrapolation asymmetry flips with $`T_0`$:** Cold training degrades when heated (because high-energy states were never seen), while hot training degrades when cooled (because noisy counts split probability unevenly across degenerate ground states).
- **Second-order theory works for small errors:** The cumulant expansion $`\mathrm{KL} \approx \frac{1}{2}\mathrm{Var}_{p_{T'}}[r \cdot d]`$ (with $`r = T_0/T'`$) predicts KL accurately below $0.1$, but misses rare states with large positive logit errors.
- **Model structure and symmetry dominate:** A lightly smoothed pairwise Boltzmann machine beats tabular and plain MLP models at every finite-data grid point (median $18\times$ over tabular, $22\times$ over MLP). Adding spin-flip and translation symmetry ($`Z_2 \times T`$) to the MLP closes most of the gap, unless the true Hamiltonian breaks that symmetry (such as a 3-spin term).
- **Two training temperatures rarely beat one well-chosen temperature:** Splitting the sample budget across two temperatures avoids bad single-temperature choices, but a single intermediate temperature near the specific-heat peak ($T \approx 0.83$ in 1D) maximizes Fisher information per sample.

## Summary of results

- **Model comparison (1D Ising, 464 finite-data cells):** The lightly smoothed pairwise model had lower median KL than both tabular and plain MLP models in all 464 combinations (median $18\times$ lower than tabular, $22\times$ lower than MLP). For example, at $`N = 10^5, T_0 = 0.5`$, heating to $`T' = 2 \cdot T_0 = 1`$ gave median KL $0.62$ (tabular), $0.16$ (MLP), and $0.0026$ (pairwise).
- **Colder vs. hotter extrapolation:** In raw KL, colder extrapolation was worse in 41% (tabular), 37% (MLP), and 48% (pairwise) of paired runs (never worse at $`T_0 = 0.5`$, always worse at $`T_0 = 4`$). Measured relative to a uniform guess at $T'$, hotter extrapolation was worse in at least 98% of runs.
- **Second-order theory check:** Below predicted KL $0.1$, $`\frac{1}{2}\mathrm{Var}_{p_{T'}}[r \cdot d]`$ matched measured KL within $\pm 25\%$ in 85% of MLP runs (log-log $R^2 = 0.98$), 84% of pairwise runs ($R^2 = 0.92$), and 71% of tabular runs ($R^2 = 0.73$).
- **Symmetry and 2D Ising:** Adding $`Z_2 \times T`$ symmetry to the MLP closed most of the gap with the pairwise model on 1D (beating it at cold $`T_0`$). On 2D lattices, $`\text{MLP} + Z_2 \times T`$ won 11 of 18 cells on $3 \times 3$, while the pairwise model won 12 of 18 cells on $4 \times 4$. When a 3-spin term broke spin-flip symmetry, spin-flip-invariant models hit a floor of $\mathrm{KL} \approx \ln 2 \approx 0.69$ at low $T'$.
- **Two training temperatures:** Temperature-aware training on $(T_1, T_2)$ beat the best single temperature in only 1 of 9 cases for the MLP and 0 of 9 for the pairwise model, though it beat the worst single temperature in all 9 cases.

For the full methodology, tables, all 9 figures, theoretical derivations, and references, see [**`REPORT.md`**](REPORT.md).

## Quickstart

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs all 60 sanity checks, experiments E1–E5, symmetry and misspecification runs, 2D Ising lattices, and figure generation. Set `SOFTMAX_DEVICE=cpu` to force CPU execution for the MLPs.

## Repository layout

| Path | Description |
| --- | --- |
| [`REPORT.md`](REPORT.md) | Full research write-up, derivations, tables, and references |
| [`core.py`](core.py) | Ising/box systems, tabular/MLP/pairwise models, and metrics |
| [`sanity.py`](sanity.py) | 60 automated exactness and convergence checks |
| [`run_experiments.py`](run_experiments.py) | Main experiments E1–E5, sensitivity, and box system |
| [`run_symmetry.py`](run_symmetry.py) | Symmetry-invariant MLPs ($`Z_2, T, D_{10}`$) and 3/4-spin misspecification |
| [`run_ising2d.py`](run_ising2d.py) | Exact $3 \times 3$ and $4 \times 4$ 2D Ising experiments |
| [`make_figures.py`](make_figures.py) | Generates Figures 1–9 in `figures/` |
| [`results/`](results/) | Saved CSV summaries from the full run |
| [`LICENSE`](LICENSE) | MIT License |
