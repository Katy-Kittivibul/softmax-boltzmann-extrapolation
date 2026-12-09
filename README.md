# Does softmax temperature match physical temperature?

## Why we did this project

On paper, the **Boltzmann distribution** from physics and the **softmax function** from machine learning look almost identical:

- **Physics (Boltzmann):** $`p_T(s) \propto e^{-E(s)/T}`$
- **Machine learning (softmax):** $`q_\tau(s) \propto e^{\ell(s)/\tau}`$

Because both divide by a "temperature" parameter, it is tempting to treat ML softmax temperature as if it works just like physical temperature. If a model learns a system at one temperature $`T_0`$, rescaling its logits $\ell$ by $`T_0 / T'`$ should reproduce the true physical distribution $`p_{T'}`$ at any other temperature $T'$.

In practice, however, the two are fundamentally different:

- In physics, the energy $E(s)$ is a **fixed, real property** of every state, even states you have never observed.
- In machine learning, the logits $\ell(s)$ are **learned guesses** fitted from finite samples at $`T_0`$. Rare or unseen states barely affect the training loss, so their logits can be wildly wrong.

This project asks a simple question: **When does a learned softmax model actually behave like a real physical Boltzmann distribution when you change the temperature?** To answer this cleanly without sampling approximations, we enumerate every state exactly on small 1D and 2D Ising models (plus a particle-in-a-box system) and compare tabular, neural network (MLP), and physics-structured (pairwise) models.

![Model comparison](figures/fig6_model_comparison.png)

_Median KL divergence against target temperature $`T'`$ for tabular, MLP, and pairwise models (vertical line marks training temperature $`T_0`$)._

## What we found

- **Fitting $`T_0`$ well is not enough.** Even an MLP trained on exact probabilities at $`T_0 = 0.5`$ breaks when heated up (KL jumps from $0.0012$ at $T' = 0.5$ to $0.26$ at $T' = 2$), because states with tiny probability at $`T_0`$ were never properly constrained.
- **Which direction is worse depends on $`T_0`$.** You might expect cooling ($`r = T_0/T' > 1`$) to always be worse because it scales up logit errors. Instead, cold training fails when heated (unseen high-energy states), and hot training fails when cooled (noisy counts split probability unevenly between ground states). In raw KL, cooling was worse in 41% (tabular), 37% (MLP), and 48% (pairwise) of paired runs (never worse at $`T_0 = 0.5`$, always worse at $`T_0 = 4`$). Relative to a uniform guess at $T'$, heating was worse in at least 98% of runs.
- **A second-order formula predicts small errors well.** Below a predicted KL of $0.1$, $`\mathrm{KL} \approx \frac{1}{2}\mathrm{Var}_{p_{T'}}[r \cdot d]`$ matched measured KL within $\pm 25\%$ in 85% of MLP runs (log-log $R^2 = 0.98$), 84% of pairwise runs ($R^2 = 0.92$), and 71% of tabular runs ($R^2 = 0.73$). Above $0.1$, rare states with large positive errors break the approximation.
- **Physical structure and symmetry make the biggest difference.** A lightly smoothed pairwise model beat both tabular and plain MLP models in all 464 finite-data 1D Ising combinations (median $18\times$ lower KL than tabular, $22\times$ lower than MLP). For example, at $`N = 10^5, T_0 = 0.5`$, heating to $T' = 1$ gave median KL $0.62$ (tabular), $0.16$ (MLP), and $0.0026$ (pairwise). Adding spin-flip and translation symmetry ($`Z_2 \times T`$) to the MLP closed most of that gap on 1D and won 11 of 18 cells on the $3 \times 3$ 2D lattice (pairwise won 12 of 18 on $4 \times 4$). However, when a 3-spin term broke spin-flip symmetry, spin-flip-invariant models got stuck at $\mathrm{KL} \approx \ln 2 \approx 0.69$ at low $T'$.
- **Training on two temperatures rarely beats one good temperature.** Temperature-aware training on $(T_1, T_2)$ avoids terrible single-temperature choices, beating the worst single temperature in all 9 cases, but beat the best single temperature in only 1 of 9 cases (MLP) and 0 of 9 cases (pairwise). One possible reason (not tested directly): in the simpler case where only the overall coupling strength is unknown, Fisher information per sample equals the heat capacity, which peaks near $T \approx 0.92$ for the 10-spin chain.

## Conclusion

The Boltzmann/softmax analogy only holds when the model captures the true energy differences of the states that matter at the new temperature $T'$. Generic models (tabular or plain MLPs) only learn what they see at $`T_0`$, so rescaling their logits fails whenever $T'$ shifts weight onto poorly sampled states. Building in the right physical structure or symmetry forces every training sample to constrain unseen states as well, turning learned logits into something much closer to a real physical energy, as long as those structural assumptions match the true system.

For the full methodology, derivations, tables, all 9 figures, and references, see [**`REPORT.md`**](REPORT.md).

## Quickstart

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs all 60 sanity checks, experiments E1–E5, symmetry and misspecification runs, 2D Ising lattices, and figure generation. Set `SOFTMAX_DEVICE=cpu` to force CPU execution for the MLPs.

## Repository layout

| Path                                       | Description                                                                |
| ------------------------------------------ | -------------------------------------------------------------------------- |
| [`REPORT.md`](REPORT.md)                   | Full research write-up, derivations, tables, and references                |
| [`core.py`](core.py)                       | Ising/box systems, tabular/MLP/pairwise models, and metrics                |
| [`sanity.py`](sanity.py)                   | 60 automated exactness and convergence checks                              |
| [`run_experiments.py`](run_experiments.py) | Main experiments E1–E5, sensitivity, and box system                        |
| [`run_symmetry.py`](run_symmetry.py)       | Symmetry-invariant MLPs ($`Z_2, T, D_{10}`$) and 3/4-spin misspecification |
| [`run_ising2d.py`](run_ising2d.py)         | Exact $3 \times 3$ and $4 \times 4$ 2D Ising experiments                   |
| [`make_figures.py`](make_figures.py)       | Generates Figures 1–9 in `figures/`                                        |
| [`results/`](results/)                     | Saved CSV summaries from the full run                                      |
| [`LICENSE`](LICENSE)                       | MIT License                                                                |
