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
