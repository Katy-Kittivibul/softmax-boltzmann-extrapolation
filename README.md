# Does softmax temperature match physical temperature?

## Why we test this

In physics, the **Boltzmann distribution** tells us how likely a state is at temperature $T$. In machine learning, the **softmax function** uses a "temperature" parameter in almost the exact same formula:

- **Physics (Boltzmann):** $`p_T(s) \propto e^{-E(s)/T}`$
- **Machine learning (softmax):** $`q_\tau(s) \propto e^{\ell(s)/\tau}`$

If a model learns a system at one temperature $`T_0`$, rescaling its logits $\ell$ by $`T_0 / T'`$ should reproduce the exact physics at any new temperature $T'$ for free, with no new simulations or retraining.

In practice, however, the two are different:

- In physics, $E(s)$ is a **fixed, real property** of every state, even states we have never seen.
- In machine learning, $\ell(s)$ is just a **learned guess** from finite data at $`T_0`$. Rare or unseen states barely affect training, so their logits can be far off.

Knowing they are different on paper is not enough. We still need to know **how badly predictions break in practice, which direction breaks worse, and what actually fixes it**. To test this without sampling noise, we list every state exactly on small 1D and 2D Ising models (plus a particle-in-a-box system) and compare three models.

## Models we tested

- **Tabular (lookup table):** Gives every state its own separate logit based directly on how often it appeared in the samples (plus a small smoothing constant). It cannot generalize to states it has never seen.
- **MLP (neural network):** A small neural network ($10 \to 32 \to 32 \to 1$ with `tanh` activations) that predicts a logit from the spin pattern. It can generalize across states, but has no built-in physics knowledge.
- **Pairwise (physics-structured model):** Assigns one coupling weight $`J_{ij}`$ to every pair of spins, $`\ell_J(s) = \sum_{i \lt j} J_{ij}\sigma_i\sigma_j`$ (45 parameters in 1D). Every sample helps constrain all states at once, including unseen ones, and it automatically respects spin-flip symmetry.

![Model comparison](figures/fig6_model_comparison.png)

_Median KL divergence against target temperature $`T'`$ for tabular, MLP, and pairwise models (vertical line marks training temperature $`T_0`$)._

## What we found

- **A good fit at $`T_0`$ is not enough.** Even an MLP trained on exact probabilities at cold $`T_0 = 0.5`$ breaks when heated up (KL jumps from $0.0012$ at $T' = 0.5$ to $0.26$ at $T' = 2$). States with tiny probability at $`T_0`$ were never properly learned.
- **Which direction is worse depends on $`T_0`$.** We first guessed that cooling ($`T' < T_0`$) would always be worse because it scales errors up. Instead, cold training fails when heated (unseen high-energy states), and hot training fails when cooled (noisy counts split probability unevenly between ground states). Relative to a uniform guess, heating was worse in at least 98% of runs.
- **A simple formula predicts small errors.** When errors are small (predicted KL below $0.1$), the second-order formula $`\frac{1}{2}\mathrm{Var}_{p_{T'}}[r \cdot d]`$ matches the measured error within $\pm 25\%$ in 85% of MLP runs and 84% of pairwise runs. Above $0.1$, rare states with large errors break the approximation.
- **Physical structure and symmetry help the most.** A lightly smoothed pairwise model beat tabular and plain MLP models in all 464 finite-data 1D Ising tests (median $18\times$ better than tabular, $22\times$ better than MLP). Adding spin-flip and translation symmetry ($`Z_2 \times T`$) to the MLP closed most of that gap on 1D and won 11 of 18 cells on the $3 \times 3$ 2D lattice (pairwise won 12 of 18 on $4 \times 4$). But when a 3-spin term broke spin-flip symmetry, symmetric models got stuck at $\mathrm{KL} \approx \ln 2 \approx 0.69$ at low $T'$.
- **Two temperatures rarely beat one good temperature.** Splitting data between two temperatures protects against a bad choice, beating the worst single temperature in all 9 cases. Still, it beat the best single temperature in only 1 of 9 cases (MLP) and 0 of 9 (pairwise). One possible reason (not tested directly): in the simpler case where only the overall coupling strength is unknown, Fisher information per sample equals the heat capacity, which peaks near $T \approx 0.91$ for the 10-spin chain.

## Conclusion

Softmax temperature only acts like physical temperature when the model learns the true energy differences of the states that matter at $T'$. Generic models (tabular or plain MLPs) only learn what they see at $`T_0`$, so rescaling fails when $T'$ shifts weight onto poorly sampled states. Adding the right physical structure or symmetry forces every sample to constrain unseen states too, making learned logits behave much more like real physical energy, as long as those assumptions match the true system.

For the full methods, derivations, tables, all 9 figures, and references, see [**`REPORT.md`**](REPORT.md).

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
