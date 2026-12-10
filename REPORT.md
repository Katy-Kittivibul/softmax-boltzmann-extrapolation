# Does softmax temperature match physical temperature?

**Contents:** [1 Problem](#1-problem) ·
[2 Questions](#2-research-questions) ·
[3 Literature review](#3-literature-review) ·
[4 Method](#4-method) ·
[5 Results](#5-results) ·
[6 Discussion](#6-discussion) ·
[7 Conclusion](#7-conclusion) ·
[Reproducing](#reproducing-the-results) ·
[References](#references)

## 1 Problem

In statistical physics, a system in thermal equilibrium at temperature $T$ occupies a state $s$ with the Boltzmann probability:

$$p_T(s) = \frac{e^{-E(s)/T}}{Z(T)}, \qquad Z(T) = \sum_s e^{-E(s)/T} \qquad (k_B = 1).$$

In machine learning, a softmax layer over logits $\ell(s)$ with a "temperature" parameter $\tau$ has the exact same form:

$$q_\tau(s) = \frac{e^{\ell(s)/\tau}}{\sum_{s'} e^{\ell(s')/\tau}}.$$

Suppose a model is trained on samples from $p$ at one temperature $`T_0`$ and learns the distribution perfectly. Its logits will equal $`-E(s)/T_0`$ (up to an additive constant). In that ideal case, setting $`\tau = T'/T_0`$ reproduces the true Boltzmann distribution at any new temperature $T'$:

$$\mathrm{softmax}\left(\ell \cdot \frac{T_0}{T'}\right) = p_{T'}.$$

In principle, samples from a single temperature should tell us about the system at _every_ temperature. In practice, however, learned logits are never exact: training data are finite, some states never appear in the samples, and the model has a limited training budget.

This project studies **what happens to those errors when we change the temperature**. Because the main system is small (1,024 states), we can compute every probability, partition function, and error exactly, so the only errors are from the learned model itself.

## 2 Research questions

1. **Accuracy.** After rescaling the logits to $T'$, how close is the model to the true distribution $`p_{T'}`$? How does this depend on $`T_0`$, $T'$, and the number of samples $N$?
2. **Asymmetry.** Is it worse to extrapolate to colder temperatures than to hotter ones?
3. **Theory.** Does a second-order expansion in the logit error accurately predict the measured error?
4. **Location.** Which states cause the most error, especially at low $T'$?
5. **Remedy (stretch goal).** Does training on two temperatures fix extrapolation?
6. **Model structure (added later).** Does building the pairwise form of the energy into the model help?
7. **Symmetry vs. interaction order (added last).** How much of the pairwise model's advantage comes just from spin-flip and translation symmetry? (Sections 5.11, 5.12)
8. **Misspecification (added last).** What happens when the true energy includes terms the model cannot represent, such as 3-spin or 4-spin interactions in 1D, or 2D Ising lattices? (Sections 5.11, 5.12)

**Initial hypothesis (stated before the experiments).** Since the rescaling factor is $`r = T_0/T'`$, logit errors get multiplied by $r$. Extrapolating to colder temperatures ($`r > 1`$) should therefore be worse than extrapolating to hotter ones ($`r < 1`$).

**Second prediction.** Question 6 was added after seeing the tabular and MLP results. Before running the pairwise model, the prediction was that it would extrapolate much better in both directions, because every sample helps constrain the energy of states that were never seen.

Questions 7 and 8 were added after all earlier results were known and had no written prediction beforehand.

## 3 Literature review

This is a short, selective overview to put the question in context, rather than a systematic survey. It is based on abstracts and bibliographic records rather than a deep reading of every paper.

**Softmax and temperature in machine learning.** Boltzmann machines define a network's probability distribution using an energy function learned from data [1]. Later, temperature became a practical knob for softmax outputs: knowledge distillation raises $\tau$ to soften a teacher model's probabilities [2], and _temperature scaling_ fits a single scalar after training to calibrate classifiers [3]. In both cases, $\tau$ is a tuning parameter: there is no true physical energy or ground-truth distribution at the new temperature to compare against.

**Reweighting in statistical physics.** Moving between temperatures is well studied when the energy function is _known_. Zwanzig wrote the free energy as a perturbation series around a reference system [4]. Histogram reweighting uses a simulation at one condition to estimate observables nearby [5], and MBAR combines samples from multiple equilibrium states with optimal weights [6]. Our problem is different because the energy itself must be learned from samples.

**Learning Boltzmann distributions.** Restricted Boltzmann machines (RBMs) have been trained on Ising configurations at different temperatures to reproduce thermodynamic observables [7], and the effect of network depth on learning the 2D Ising model has been studied near criticality [8]. Other approaches start from a known energy: variational autoregressive networks solve statistical-mechanics problems without training data [9], and Boltzmann generators train invertible networks to sample equilibrium states [10].

**Transfer across temperatures.** Temperature-steerable flows build temperature dependence directly into a generative model so one model covers a family of thermodynamic states [11]. Diffusion models have also been paired with replica-exchange molecular dynamics (treating temperature as a random variable) to generate samples across temperatures [12].

**Where this project fits.** This project isolates the simplest version of the temperature-transfer problem: a small discrete system, generic or minimally constrained models, plain logit rescaling, and an exact ground-truth reference. A brief search did not turn up a study of this exact setup, though that search was not exhaustive and no novelty is claimed.

## 4 Method

### 4.1 System

We use a periodic 1D Ising chain with $`N_s = 10`$ spins ($`\sigma_i \in \{-1, +1\}`$) and coupling $J = 1$:

$$E(s) = -J \sum_{i=1}^{10} \sigma_i \sigma_{i+1}, \qquad \sigma_{11} = \sigma_1.$$

All $`2^{10} = 1,024`$ states are enumerated exactly. The energy levels are $-10, -6, -2, 2, 6, 10$ with $2, 90, 420, 420, 90,$ and $2$ states respectively. The two ground states are all-up and all-down.

We also test a second system (with the tabular model only): particle-in-a-box energy levels $`E_n = n^2`$ for $n = 1, \dots, 20$, which has a single ground state.

### 4.2 Data

We draw $N$ independent samples directly from the exact distribution $`p_{T_0}`$, giving state counts $c(s)$ with $`\sum_s c(s) = N`$. All models are trained on the same sample counts.

### 4.3 Models

**A. Tabular.** One free logit per state. With additive (Laplace) smoothing $\alpha$, the maximum-likelihood logit is:

$$\ell(s) = \log \frac{c(s) + \alpha}{N + \alpha K}, \qquad K = \text{number of states}.$$

We report both $\alpha = 1$ and $\alpha = 0$ (no smoothing, where unseen states get $\ell = -\infty$).

**B. MLP.** A neural network takes the spin vector as input and outputs a single scalar logit $`\ell_\theta(s)`$, normalized via softmax over all 1,024 states. The architecture is $10 \to 32 \to 32 \to 1$ with `tanh` activations. It minimizes the negative log-likelihood:

$$\mathcal{L}(\theta) = -\sum_s \frac{c(s)}{N} \log \mathrm{softmax}(\ell_\theta)(s)$$

using full-batch Adam for 1,500 steps, cosine learning-rate decay from $0.02$, and no weight decay.

**C. Pairwise.** One coupling parameter for every pair of spins (45 parameters total):

$$\ell_J(s) = \sum_{i \lt j} J_{ij} \sigma_i \sigma_j.$$

This is a Boltzmann machine with no hidden units [1]. It can represent the true energy exactly ($`J_{ij} = 1/T_0`$ for ring neighbors and $0$ otherwise), though it is not told which pairs are neighbors. It is also symmetric under flipping all spins. Its loss is convex and solved via damped Newton iteration. Because unregularized couplings can diverge with little cold data, we add **one pseudo-count in total**, spread evenly across all 1,024 states (and none when training on exact probabilities). This is much lighter smoothing than the tabular $\alpha = 1$, which adds 1,024 pseudo-counts (see Section 5.9).

### 4.4 Temperature rescaling and error

The predicted distribution at target temperature $T'$ is:

$$q_{T'}(s) = \frac{e^{r \ell(s)}}{\sum_{s'} e^{r \ell(s')}}, \qquad r = \frac{T_0}{T'}.$$

Define the logit error as $`d(s) = \ell(s) + E(s)/T_0`$ (adding a constant to $d$ changes nothing). Substituting $`\ell = -E/T_0 + d`$ gives:

$$q_{T'}(s) = \frac{p_{T'}(s) e^{r d(s)}}{\mathbb{E}_{p_{T'}}[e^{r d}]},$$

which leads to an exact formula for the KL divergence:

$$\mathrm{KL}(p_{T'} \Vert q_{T'}) = \log \mathbb{E}_{p_{T'}}\left[e^{r d}\right] - r \mathbb{E}_{p_{T'}}[d].$$

This is the cumulant generating function of $d$ under $`p_{T'}`$ (with the mean removed). Expanding in cumulants $`\kappa_n`$:

$$\mathrm{KL} = \frac{r^2}{2} \mathrm{Var}_{p_{T'}}[d] + \frac{r^3}{6} \kappa_3 + \frac{r^4}{24} \kappa_4 + \dots$$

The **theoretical prediction** we test is the leading term: $`\frac{1}{2} \mathrm{Var}_{p_{T'}}[r \cdot d]`$. Notice that $r$ enters twice: directly as a multiplier, and indirectly through $T'$ in the weighting distribution $`p_{T'}`$.

### 4.5 Metrics

| Metric               | Definition                                     |
| -------------------- | ---------------------------------------------- |
| KL divergence (nats) | $`\sum_s p \log (p/q)`$                          |
| Total variation      | $`\frac{1}{2} \sum_s \lvert p - q \rvert`$       |
| Mean energy error    | $`\langle E \rangle_q - \langle E \rangle_p`$    |
| Heat capacity error  | $`(\mathrm{Var}_q E - \mathrm{Var}_p E) / T'^2`$ |

Here $`p = p_{T'}`$, $`q = q_{T'}`$, and $E$ is the true energy. We report medians across random seeds, taking the absolute value for the two thermodynamic errors.

### 4.6 Experiments

| ID  | Design                                                                                                                                                                                                |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| E1  | $`T_0 \in \{0.5, 1, 2, 4\}`$; $T'$ on 25 log-spaced points in $[0.2, 10]$ plus each $`T_0`$; $`N \in \{10^2, 10^3, 10^4, 10^5\}`$; 20 seeds. The MLP is also trained on exact probabilities ($N = \infty$). |
| E2  | Compare KL at $`T' = T_0/k`$ (colder) and $`T' = T_0 \cdot k`$ (hotter) for $`k \in \{1.5, 2, 4\}`$, paired by trained model.                                                                               |
| E3  | Fit measured KL against the second-order prediction, in both log-log and linear form.                                                                                                                 |
| E4  | Break down KL into per-state contributions and sum by energy level and by unseen states, at $`T' \in \{0.2, 0.5, 1\}`$.                                                                                 |
| E5  | Split $N$ equally between two temperatures $`T_1`$ and $`T_2`$, and compare against single-temperature training.                                                                                          |

**E4 decomposition.** Raw per-state terms $p \log(p/q)$ can be negative, so we assign each state the non-negative Bregman term $p \log(p/q) - p + q$, which still sums to the total KL. We also measure the KL coming solely from how probability is split between the two ground states $g$:

$$\mathrm{KL}_{\text{split}} = p_{T'}(g) \sum_{s \in g} \frac{1}{2} \log \frac{1/2}{q_{T'}(s \mid g)}.$$

**E5 methods.** _Pooled_ ignores temperature and fits the combined counts as if they all came from $`T_{\text{ref}} = \sqrt{T_1 \cdot T_2}`$. _Temperature-aware_ learns one shared set of logits $\ell$ that must explain both datasets simultaneously:

$$\mathcal{L} = -\sum_{i=1}^{2} w_i \sum_s f_i(s) \log \mathrm{softmax}\left(\ell \cdot \frac{T_{\text{ref}}}{T_i}\right)(s),$$

where $`f_i`$ are the observed frequencies (smoothed for the tabular model) and $`w_i`$ are the dataset weights. Both the tabular and pairwise versions are solved with damped Newton steps; for the pairwise model, the single pseudo-count is split between the two datasets. Baselines train on a single temperature ($`T_1`$, $`T_2`$, or $`\sqrt{T_1 \cdot T_2}`$) with the same total $N$.

### 4.7 Sanity checks

Before running the experiments, we run 60 automated checks (`sanity.py`): probabilities sum to 1; $Z$ matches both an explicit loop over states and the exact transfer-matrix formula $`Z = \lambda_+^{10} + \lambda_-^{10}`$ (with $`\lambda_+ = 2 \cosh(J/T)`$ and $`\lambda_- = 2 \sinh(J/T)`$); KL at $`T' = T_0`$ matches an independent training KL calculation; the exact KL identity in 4.4 holds numerically; KL shrinks toward zero as $N$ grows; and fixed seeds reproduce identical results. For the pairwise model, we also verify solver convergence, spin-flip symmetry of logits, and exact recovery of the true couplings from exact probabilities.

## 5 Results

All KL values are in nats. This section reports what was measured; interpretation is in Section 6.

### 5.1 Sanity checks

All 60 checks pass. At $N = 10^7$, the tabular model's median KL at $`T_0`$ is between $`5 \times 10^{-5}`$ and $`8 \times 10^{-5}`$. The MLP hits an accuracy floor set by its training budget: on exact probabilities, its KL at $`T_0`$ is $0.0019$ at $`T_0 = 0.5`$ and between $0.00002$ and $0.0006$ at the other temperatures (below the $0.002$ pass threshold). The pairwise model reaches about $`2 \times 10^{-6}`$ at $N = 10^7$ and zero (machine precision) on exact probabilities, recovering the true couplings to within $`10^{-11}`$.

### 5.2 Key numbers

Median KL over 20 seeds:

| Model    | N       | T0  | at T' = T0 | colder, T' = T0/2 | hotter, T' = 2·T0 |
| -------- | ------- | --- | ---------- | ----------------- | ----------------- |
| Tabular  | 1,000   | 0.5 | 0.68       | 0.0036            | 1.9               |
| Tabular  | 1,000   | 1   | 0.56       | 0.015             | 0.56              |
| Tabular  | 1,000   | 2   | 0.31       | 0.29              | 0.13              |
| Tabular  | 1,000   | 4   | 0.19       | 0.58              | 0.051             |
| Tabular  | 100,000 | 0.5 | 0.0096     | 0.0000098         | 0.62              |
| Tabular  | 100,000 | 1   | 0.0063     | 0.000092          | 0.049             |
| Tabular  | 100,000 | 2   | 0.0050     | 0.0027            | 0.0038            |
| Tabular  | 100,000 | 4   | 0.0051     | 0.012             | 0.0017            |
| MLP      | 1,000   | 0.5 | 0.071      | 0.0015            | 0.85              |
| MLP      | 1,000   | 1   | 0.23       | 0.0095            | 0.66              |
| MLP      | 1,000   | 2   | 1.1        | 0.40              | 0.82              |
| MLP      | 1,000   | 4   | 1.6        | 2.3               | 0.79              |
| MLP      | 100,000 | 0.5 | 0.0017     | 0.000010          | 0.16              |
| MLP      | 100,000 | 1   | 0.0022     | 0.000090          | 0.0085            |
| MLP      | 100,000 | 2   | 0.0028     | 0.0023            | 0.0016            |
| MLP      | 100,000 | 4   | 0.0043     | 0.010             | 0.0014            |
| Pairwise | 1,000   | 0.5 | 0.024      | 0.000030          | 0.30              |
| Pairwise | 1,000   | 1   | 0.021      | 0.0021            | 0.023             |
| Pairwise | 1,000   | 2   | 0.024      | 0.031             | 0.0095            |
| Pairwise | 1,000   | 4   | 0.022      | 0.067             | 0.0058            |
| Pairwise | 100,000 | 0.5 | 0.00025    | 0.00000033        | 0.0026            |
| Pairwise | 100,000 | 1   | 0.00022    | 0.000021          | 0.00022           |
| Pairwise | 100,000 | 2   | 0.00021    | 0.00029           | 0.000083          |
| Pairwise | 100,000 | 4   | 0.00023    | 0.00066           | 0.000064          |

### 5.3 E1: error over the $`(T_0, T')`$ grid

![KL heatmaps](figures/fig1_kl_heatmaps.png)

_Figure 1. Median KL for each training temperature (rows) and target temperature (horizontal axis). Orange ticks mark $`T' = T_0`$._

- More data reduces the error. At $N = 100$ and $1,000$, KL is often already large even at $`T' = T_0`$.
- The lowest error is often _not_ at the training temperature $`T_0`$. For cold training ($`T_0 = 0.5, 1`$), the error is actually smaller at even colder $T'$.
- Even with exact probabilities ($N = \infty$), an MLP trained at $`T_0 = 0.5`$ has KL $0.0012$ at $T' = 0.5$, but jumps to $0.16$ at $T' = 1$ and $0.26$ at $T' = 2$.
- Without smoothing ($\alpha = 0$), the tabular KL is infinite whenever any state goes unseen, which happens in every configuration except $`T_0 = 4, N = 10^5`$. Total variation stays finite (`e1_summary.csv`).

Thermodynamic errors at $N = 10^5$ (median absolute error):

| Model    | T0  | energy, T' = T0 | energy, T' = 2·T0 | heat capacity, T' = T0 | heat capacity, T' = 2·T0 |
| -------- | --- | --------------- | ----------------- | ---------------------- | ------------------------ |
| Tabular  | 0.5 | 0.10            | 4.5               | 4.4                    | 19                       |
| Tabular  | 1   | 0.080           | 0.71              | 0.69                   | 1.0                      |
| Tabular  | 2   | 0.050           | 0.061             | 0.057                  | 0.019                    |
| MLP      | 0.5 | 0.0041          | 1.3               | 0.23                   | 8.0                      |
| MLP      | 1   | 0.0047          | 0.089             | 0.032                  | 0.18                     |
| MLP      | 2   | 0.0040          | 0.0042            | 0.0062                 | 0.0032                   |
| Pairwise | 0.5 | 0.0011          | 0.010             | 0.017                  | 0.029                    |
| Pairwise | 1   | 0.0033          | 0.0050            | 0.0086                 | 0.0037                   |
| Pairwise | 2   | 0.0041          | 0.0037            | 0.0036                 | 0.00036                  |

For reference, the true values at $T = 1$ are $\langle E \rangle = -7.96$ and $C = 5.25$.

### 5.4 E2: colder versus hotter

![Asymmetry](figures/fig2_asymmetry.png)

_Figure 2. Median KL at $`T_0/k`$ (blue) and $`T_0 \cdot k`$ (orange). Solid: $N = 10^3$. Dashed: $N = 10^5$. Values below $`10^{-9}`$ are drawn at $`10^{-9}`$._

Fraction of paired runs where extrapolating colder was worse than extrapolating hotter:

| Measure                                   | Tabular | MLP  | Pairwise |
| ----------------------------------------- | ------- | ---- | -------- |
| KL                                        | 0.41    | 0.37 | 0.48     |
| Total variation                           | 0.42    | 0.29 | 0.42     |
| KL ÷ KL of a uniform guess at the same T' | 0.02    | 0.00 | 0.00     |

In raw KL, colder was never worse at $`T_0 = 0.5`$, and always worse at $`T_0 = 4`$, for all three models. At $`T_0 = 2`$, colder was worse in 60% (tabular), 49% (MLP), and 93% (pairwise) of pairs.

### 5.5 E3: second-order prediction

![Theory check](figures/fig3_theory.png)

_Figure 3. Measured KL against $`\frac{1}{2}\mathrm{Var}_{p_{T'}}[r \cdot d]`$ for all finite-KL runs._

| Model    | Predicted KL | log-log slope | log-log R² | linear slope | linear R² | within ±25% |
| -------- | ------------ | ------------- | ---------- | ------------ | --------- | ----------- |
| Tabular  | < 0.1        | 0.93          | 0.73       | 1.01         | 0.001     | 71%         |
| Tabular  | ≥ 0.1        | 0.82          | 0.69       | 0.29         | 0.51      | 47%         |
| MLP      | < 0.1        | 1.00          | 0.98       | 0.97         | 0.005     | 85%         |
| MLP      | ≥ 0.1        | 0.69          | 0.90       | 0.03         | 0.57      | 31%         |
| Pairwise | < 0.1        | 0.98          | 0.92       | 0.98         | 0.001     | 84%         |
| Pairwise | ≥ 0.1        | 0.93          | 0.63       | 0.95         | 0.21      | 59%         |

Separate fits for the colder and hotter directions are in `e3_fits.csv`.

### 5.6 E4: where the error is

![Error location](figures/fig4_error_location.png)

_Figure 4. Share of KL at $T' = 0.5$ by energy level._

- **At $`T' = 0.2, N \ge 10^3`$ (tabular and MLP):** An uneven split between the two ground states causes at least 75% of the KL on average in all 24 configurations, and over 90% in 20 of them.
- **At $`T' = 0.5, T_0 = 0.5, N = 10^3`$:** Never-observed states carry 70% (tabular) and 86% (MLP) of the KL.
- **At $`T_0 = 4, N = 100`$:** One of the ground states is completely missed in 80% of seeds, pushing the median KL at $T' = 0.2$ to 16 (tabular) and 100 (MLP).
- **Pairwise:** Because of spin-flip symmetry, the ground-state split error is always zero. At $T' = 0.2$ and $N = 10^3$, its median KL stays below $`6 \times 10^{-6}`$ for every $`T_0`$. However, at $`T_0 = 4, N = 100`$, it rises to $2.2$.

### 5.7 E5: two training temperatures

![Two temperatures](figures/fig5_two_temperatures.png)

_Figure 5. Median KL against $T'$ at total $N = 10^4$. Values below $`10^{-8}`$ are off the plot._

Mean over the $T'$ grid of the median KL, $N = 10^4$:

| Model    | (T1, T2) | single T1 | single T2 | single √(T1·T2) | pooled | T-aware | T-aware, prior on T2 only |
| -------- | -------- | --------- | --------- | --------------- | ------ | ------- | ------------------------- |
| MLP      | (0.5, 2) | 0.12      | 0.027     | 0.018           | 0.082  | 0.016   | –                         |
| MLP      | (0.5, 4) | 0.12      | 0.18      | 0.016           | 0.25   | 0.034   | –                         |
| MLP      | (1, 4)   | 0.018     | 0.18      | 0.027           | 0.21   | 0.024   | –                         |
| Tabular  | (0.5, 2) | 0.46      | 0.025     | 0.079           | 0.13   | 0.18    | 0.035                     |
| Tabular  | (0.5, 4) | 0.46      | 0.17      | 0.031           | 0.26   | 0.37    | 0.071                     |
| Tabular  | (1, 4)   | 0.079     | 0.17      | 0.025           | 0.21   | 0.049   | 0.033                     |
| Pairwise | (0.5, 2) | 0.026     | 0.0011    | 0.0011          | 0.042  | 0.0020  | –                         |
| Pairwise | (0.5, 4) | 0.026     | 0.0045    | 0.00094         | 0.14   | 0.0044  | –                         |
| Pairwise | (1, 4)   | 0.0011    | 0.0045    | 0.0011          | 0.10   | 0.0018  | –                         |

- Across all three pairs and $`N \in \{10^3, 10^4, 10^5\}`$, the temperature-aware MLP beat the best single temperature in only 1 of 9 cases, though it beat the worst single temperature in all 9.
- The temperature-aware pairwise model beat the best single temperature in 0 of 9 cases, and beat the worst in all 9.
- Simply pooling samples keeps mean KL at $0.041$ or higher for all three models, even at $N = 10^5$.
- The "prior on $`T_2`$ only" variant applies all smoothing to the hotter dataset. It was **added after** seeing the poor equal-split results, so it is exploratory.

### 5.8 Sensitivity to modelling choices

Median KL at $`T_0 = 0.5, N = 10^5, T' = 1`$:

| Choice                      | Values                   | KL                               |
| --------------------------- | ------------------------ | -------------------------------- |
| MLP training steps          | 500 / 1500 / 5000        | 0.47 / 0.16 / 0.024              |
| MLP hidden width            | 16 / 32 / 64             | 0.49 / 0.16 / 0.066              |
| Tabular α                   | 0.01 / 0.1 / 0.5 / 1 / 5 | 0.062 / 0.22 / 0.47 / 0.62 / 1.1 |
| Pairwise total pseudo-count | 0.01 / 1 / 10 / 1024     | 0.0026 / 0.0026 / 0.0027 / 0.16  |

At $`T_0 = 4, N = 10^3`$, training the MLP longer actually hurts the fit at $`T_0`$ due to overfitting: KL rises from $1.0$ (500 steps) to $1.6$ (1,500) and $2.2$ (5,000).

For the pairwise model, results barely change between $0.01$ and $10$ pseudo-counts, except with scarce cold data: at $`T_0 = 0.5, N = 10^3, T' = 1`$, KL is $0.97$ with $0.01$ pseudo-counts versus $0.30$ with $1$.

### 5.9 Comparing the three models

![Model comparison](figures/fig6_model_comparison.png)

_Figure 6. Median KL against $T'$ for the three models. The vertical line marks $`T_0`$._

Pairwise improvement is defined as the baseline's median KL divided by the pairwise median KL, summarized across all $`(T_0, T')`$ grid cells at each $N$:

| N       | Median improvement over tabular | Median improvement over MLP | Grid cells where pairwise is lowest |
| ------- | ------------------------------- | --------------------------- | ----------------------------------- |
| 100     | 3×                              | 18×                         | 116 of 116                          |
| 1,000   | 14×                             | 27×                         | 116 of 116                          |
| 10,000  | 24×                             | 20×                         | 116 of 116                          |
| 100,000 | 61×                             | 22×                         | 116 of 116                          |

KL at $`T' = T_0/2`$, $`T_0`$, and $`2 \cdot T_0`$ for all three models is shown in Section 5.2.

- Across all 464 combinations of finite $N$, $`T_0`$, and $T'$, the pairwise model has a lower median KL than both the tabular and MLP models (224 colder, 224 hotter, and 16 at $`T_0`$). Its median improvement is roughly $18\times$ over tabular and $22\times$ over the MLP.
- **Against the best baseline settings.** On the sensitivity grid ($`N \in \{10^3, 10^5\}`$, $`T' = T_0 \times \frac{1}{4}`$ to $4$; 40 cases), the default pairwise model beat both the best tabular $\alpha$ and the best MLP variant (chosen per case) in 40 of 40 cases, with median ratios of about $15\times$ and $13\times$.
- **With equal smoothing.** When given 1,024 pseudo-counts (matching tabular $\alpha = 1$), the pairwise model beats tabular in only 13 of 20 cases at $N = 10^3$ and 17 of 20 at $N = 10^5$.
- **Degradation still happens.** At $`T_0 = 0.5`$, heating to $T' = 1$ still raises the pairwise model's median KL by about $12\times$ at $N = 10^3$ ($0.024 \to 0.30$) and $10\times$ at $N = 10^5$.

### 5.10 Second system: particle in a box

Tabular model, $\alpha = 1, N = 10^3$. Heating from $`T_0 = 0.5`$ to $T' = 2$ gives KL $1.2$. Cooling from $`T_0 = 4`$ to $T' = 0.2$ gives KL $`2 \times 10^{-7}`$, compared with $4.3$ for the Ising chain under the same settings.

### 5.11 Symmetry-aware MLPs and misspecified Hamiltonians

Added after the main study (`run_symmetry.py`; results in `sym_a_summary.csv` and `sym_b_summary.csv`). It was run once, and none of its results were used to adjust the design. Medians over 20 seeds; $`N \in \{10^3, 10^5, \infty\}`$; $`T_0 \in \{0.5, 1, 2, 4\}`$.

**Method.** A symmetric MLP averages the network's logit over a symmetry group's orbit, $`\ell(s) = \frac{1}{|G|} \sum_g \ell_\theta(g \cdot s)`$, making it exactly invariant. We test four groups: $`Z_2`$ (global spin flip), $T$ (10 ring translations), $`Z_2 \times T`$ (20 elements), and $`Z_2 \times D_{10}`$ (spin flip, translations, and reflection; 40 elements), using the same MLP architecture and training budget as Section 4.3B.

Part B modifies the true energy by adding $`-K \sum_{i=1}^{10} \sigma_i \sigma_{i+1} \sigma_{i+2}`$ ("triple", which breaks spin-flip symmetry) or $`-K \sum_{i=1}^{10} \sigma_i \sigma_{i+1} \sigma_{i+2} \sigma_{i+3}`$ ("quad", which preserves it), with periodic indices and $`K \in \{0.1, 0.3, 0.6\}`$. We also test `poly4`, a log-linear model with all 45 pair, 120 triple, and 210 quad terms (375 parameters total), using the same single pseudo-count as the pairwise model and no other regularization.

![Symmetric MLPs](figures/fig7_symmetric_mlp.png)

_Figure 7. Median KL against $T'$ on the 1D chain for the plain, spin-flip ($`Z_2`$), translation ($T$), and $`Z_2 \times T`$ MLPs, the pairwise model, and the tabular model ($\alpha = 1$). Orange vertical line: $`T_0`$. Values below $`10^{-8}`$ are off the plot._

**Part A: correctly specified Ising chain.** KL at $`N = 10^3, T_0 = 0.5`$:

| Model      | colder, T0/2 | at T0  | hotter, 2·T0 |
| ---------- | ------------ | ------ | ------------ |
| MLP        | 1.9e-3       | 0.066  | 0.80         |
| MLP + Z2   | 2.5e-5       | 0.066  | 0.80         |
| MLP + T    | 1.8e-3       | 0.0080 | 0.17         |
| MLP + Z2×T | 1.3e-6       | 0.0027 | 0.055        |
| Pairwise   | 1.3e-5       | 0.026  | 0.33         |

- Spin-flip symmetry ($`Z_2`$) alone cuts the cold error (about $74\times$ at $`T_0/2`$ for $`T_0 = 0.5`$, though only $`2\text{--}3.5\times`$ for $`T_0 \ge 1`$ at $N = 10^3$), while changing almost nothing at $`T_0`$ or when heating at $N = 10^3$.
- Translation symmetry ($T$) gives the bigger gain at $`T_0`$ and when heating (about $8\times$ at $`T_0 = 0.5`$), with little effect in the cold direction.
- The $`Z_2 \times T`$ MLP beats the pairwise model at $`T_0 = 0.5`$ and $1$ across all three columns at $N = 10^3$. At $`T_0 \ge 2`$, the pairwise model stays lower when heating ($`T_0 = 2`$: $`9.1 \times 10^{-3}`$ vs. $`4.7 \times 10^{-2}`$).
- Adding reflection ($`Z_2 \times D_{10}`$) makes little additional difference.
- On exact probabilities ($N = \infty$), the $`Z_2 \times T`$ MLP reaches $`10^{-9}\text{--}10^{-7}`$ at $`T_0 = 2`$ and $4$, and about $`10^{-4}`$ at $`T_0 = 0.5`$ (the training-budget floor from Section 5.1).

![Misspecified Hamiltonians](figures/fig8_misspecified.png)

_Figure 8. Median KL at $`T' = T_0 = 2`$ against perturbation strength $K$, for the 3-spin term (left) and 4-spin term (right). Dotted line: $\ln 2$. At $K = 0.6, N = 10^5$, the pairwise and $`Z_2 \times T`$ lines on the left nearly overlap. Values below $`10^{-9}`$ are drawn at $`10^{-9}`$._

**Part B, triple term (breaks spin-flip symmetry).**

- Models with built-in spin-flip symmetry (pairwise, $`\text{MLP} + Z_2 \times T`$) get stuck at $`\mathrm{KL} \approx 0.69 = \ln 2`$ at $`T' = T_0/2`$ for $`T_0 = 0.5`$ and every $K$, and for $K = 0.6$ at $`T_0 = 2`$, even at $N = \infty$. Because the true system now has only one ground state, spin-flip-symmetric models are forced to split probability 50/50 between all-up and all-down.
- The translation-only MLP was the best or near-best in most cells shown (though at $`N = 10^3, T_0 = 2, K = 0.1`$, the pairwise model is lower when heating: $`1.3 \times 10^{-2}`$ vs. $`6.4 \times 10^{-2}`$). At $`N = 10^5, T_0 = 2, K = 0.6`$, its KL at $`T_0`$ is $`3.6 \times 10^{-4}`$, compared to $0.53$ for the pairwise model.
- `poly4` is exact at $N = \infty$, but overfits badly at $N = 10^3$ (worse than the translation-only MLP: $`T_0 = 0.5, K = 0.1`$ gives KL $1.9$ at $`T_0`$ and $35$ at $`2 \cdot T_0`$).

**Part B, quad term (preserves spin-flip symmetry).** Pairwise and $`Z_2 \times T`$ MLP, KL at $`T_0 = 2`$ unless stated:

| K                      | N   | Pairwise | MLP + Z2×T |
| ---------------------- | --- | -------- | ---------- |
| 0.1                    | 10⁵ | 5.8e-3   | 2.7e-4     |
| 0.6                    | 10⁵ | 7.8e-2   | 2.4e-4     |
| 0.1                    | 10³ | 2.6e-2   | 3.7e-2     |
| 0.6                    | 10³ | 1.0e-1   | 3.2e-2     |
| 0.1, T0 = 0.5, at 2·T0 | 10⁵ | 9.9e-3   | 8.4e-2     |

- The pairwise model hits a bias floor: at $`T_0 = 2, K = 0.6`$, its KL at $`T_0`$ stays at $`7.8 \times 10^{-2}`$ for both $N = 10^5$ and $N = \infty$.
- At $`T_0 = 2`$, the symmetric MLP is lower at $N = 10^5$ for $K = 0.1$ and $0.6$; at $N = 10^3$, the crossover sits between $K = 0.1$ and $K = 0.3$ in the cells checked.
- Heating from cold data ($`T_0 = 0.5, N = 10^5`$) favors the pairwise model for $K = 0.1$ and $0.3$, and ties at $K = 0.6$, because the quad term has little effect at low energy.

### 5.12 Two-dimensional Ising model

Added last (`run_ising2d.py`, `ising2d_L3_summary.csv`, `ising2d_L4_summary.csv`). We run exact enumeration on periodic $L \times L$ lattices ($J = 1$, nearest-neighbor bonds): $3 \times 3$ (512 states, 20 seeds) and $4 \times 4$ (65,536 states, 8 seeds). Settings: $`T_0 \in \{1.5, 2.269, 3.5\}`$ (the infinite-lattice critical temperature $`T_c`$ is $2.269$; finite lattices have no sharp phase transition), $`N \in \{10^3, 10^5\}`$, and $T'$ on a log grid in $[1, 6]$. Models tested: tabular ($\alpha = 1$), MLP, $`\text{MLP} + Z_2`$, $`\text{MLP} + Z_2 \times T`$ (all lattice translations and spin flip: 18 and 32 group elements), and the pairwise model (36 and 120 site-pair couplings). The MLP architecture and training budget match Section 4.3B and were not retuned for 65,536 states. All values are medians.

![2D Ising](figures/fig9_ising2d.png)

_Figure 9. Median KL against $T'$ for the 2D Ising lattices (rows: $3 \times 3$ and $4 \times 4$, $N = 10^3$ and $10^5$; columns: $`T_0`$). Orange vertical line: $`T_0`$. Dotted vertical line: infinite-lattice $`T_c = 2.269`$._

Which model achieved the lowest median KL at $`T' = T_0/1.5`$, $`T_0`$, and $`1.5 \cdot T_0`$ (18 cells per lattice; no other model won any cell):

| Lattice | MLP + Z2×T | Pairwise |
| ------- | ---------- | -------- |
| 3 × 3   | 11         | 7        |
| 4 × 4   | 6          | 12       |

KL at $`T_0 = 2.269, N = 10^5`$ ($4 \times 4$): MLP $`7.8 \times 10^{-3}`$, $`\text{MLP} + Z_2`$ $`5.4 \times 10^{-3}`$, $`\text{MLP} + Z_2 \times T`$ $`1.1 \times 10^{-3}`$, pairwise $`5.7 \times 10^{-4}`$. At $N = 10^3$, it is $0.20$ for $`\text{MLP} + Z_2 \times T`$ and $0.068$ for pairwise. For $3 \times 3$ at the same settings: MLP $`1.6 \times 10^{-3}`$, $`\text{MLP} + Z_2`$ $`1.1 \times 10^{-3}`$, $`\text{MLP} + Z_2 \times T`$ $`1.2 \times 10^{-4}`$, pairwise $`2.0 \times 10^{-4}`$.

- On $3 \times 3$, the $`Z_2 \times T`$ MLP beats the pairwise model in most cells; the pairwise model wins when heating at $`T_0 = 3.5`$ and at $N = 10^3$.
- On $4 \times 4$, the $`Z_2 \times T`$ MLP wins at $`T_0 = 1.5, N = 10^3`$ (all three columns) and in the colder direction at $`T_0 = 1.5`$ and $2.269$. The pairwise model wins every cell at $`T_0 = 3.5`$ ($N = 10^3$ at $`T_0`$: $0.064$ vs. $1.1$) and when heating near $`T_c`$.
- The tabular model is worst at $N = 10^5$ on $4 \times 4$ and for cold training, though not everywhere: at $`N = 10^3, T_0 = 3.5`$, the plain MLP has higher KL than tabular on both lattices ($4 \times 4$: $3.9$ vs. $1.6$ at $`T_0`$). At $`4 \times 4, N = 10^3, T_0 = 1.5`$, tabular KL is $1.5$ to $4.5$.
- Not run in 2D: $N = \infty$ and misspecified Hamiltonians.

## 6 Discussion

### 6.1 Why the hypothesis fails

Our initial hypothesis only looked at the multiplier $r$. The exact formula in Section 4.4 shows that $`p_{T'}`$ also matters, because it decides _which_ states' errors count. Logit errors are small for frequently sampled states and large for rarely or never sampled states:

- **Cooling** increases $r$, but focuses $`p_{T'}`$ onto low-energy states. If those states were already well sampled at $`T_0`$, the large multiplier just scales small errors.
- **Heating** shrinks $r$, but spreads $`p_{T'}`$ onto high-energy states. If $`T_0`$ was cold, those states have almost no training data, so their logits are left to smoothing constants or arbitrary network extrapolation.

This explains why the weaker direction flips with $`T_0`$: heating is harder after cold training, and cooling is harder after hot training with limited data. The exact-data MLP run ($N = \infty$, Section 5.3) confirms this even without sampling noise: states with tiny probability at $`T_0`$ barely affect the training loss, so a small KL at $`T_0`$ does not constrain them.

### 6.2 The yardstick matters

As $T' \to \infty$, both $p$ and $q$ approach the uniform distribution, so raw KL naturally shrinks toward zero for _any_ finite logits. This automatically favors the hot direction regardless of how good the model is. Measured relative to a uniform guess at the same $T'$, extrapolating hotter was worse in at least 98% of paired runs. Neither metric is wrong, but "which direction is worse" depends on which yardstick you choose.

### 6.3 When the second-order formula works

The second-order formula $`\frac{1}{2}\mathrm{Var}_{p_{T'}}[r \cdot d]`$ works well when $r \cdot d$ is small across the states that matter, mainly for the MLP below a predicted KL of $0.1$. Two failure modes show up in Figure 3:

- **Measured KL much higher than predicted.** A single state with tiny $`p_{T'}`$ but a large positive $r \cdot d$ barely moves the variance, yet can blow up the exponential average $`\mathbb{E}_{p_{T'}}[e^{rd}]`$. A few such points push the linear $R^2$ near zero, while the log-log fit (which weights by ratio) remains informative.
- **Measured KL lower than predicted at large values.** For a fixed $`p_{T'}`$, $`\log \mathbb{E}_{p_{T'}}[e^{rd}]`$ eventually grows linearly in $r$ rather than as $r^2$.

### 6.4 Ground-state imbalance at low temperature

For two degenerate ground states with logit-error difference $\Delta$, the KL from splitting probability unevenly between them is $\log \cosh(r\Delta/2) \approx r^2\Delta^2/8$ when small. For the tabular model, $\Delta$ is the log ratio of the two smoothed counts. With $`n_g`$ expected ground-state samples, count noise gives $`\mathrm{Var}(\Delta) \approx 4/n_g`$, so:

$$\mathbb{E}[\mathrm{KL}] \approx \frac{r^2}{2 n_g}.$$

This estimate was derived during write-up and checked against the saved $T' = 0.2$ results (`ground_split_check.py`). When $`n_g > 5,000`$, it matches the measured mean KL within 30% (for smaller $`n_g`$, it can be off by up to a factor of ~3). This explains why cold error falls roughly as $1/N$, why it grows when $`T_0`$ is hot (fewer ground-state samples), and why the particle-in-a-box system has tiny cold error (with only one ground state, there is no split to get wrong).

### 6.5 Two temperatures

Pooling samples from two temperatures is misspecified: a mixture of two Boltzmann distributions is not itself a Boltzmann distribution for this system, so more data cannot fix the error.

Temperature-aware training avoids that bias and protects against picking a bad single temperature, yet a well-chosen intermediate temperature usually performs just as well or better, even for the correctly specified pairwise model. One likely reason (not directly tested here) is that a single well-placed temperature gives more information per sample about the couplings than splitting the budget with a less informative temperature. A simplified case illustrates this. Suppose the form of the energy is known and only one overall coupling strength $J$ is unknown. At a known temperature $T$, the Fisher information per sample about $J$ (evaluated at $J = 1$) is $`\mathrm{Var}_{p_T}(E) / T^2 = C(T)`$, the heat capacity. For the 10-spin chain, $C(T)$ peaks near $T \approx 0.91$ (the infinite chain peaks near $T \approx 0.83$), so samples near that temperature are the most informative about $J$. This depends on which parameter is estimated: the information about the inverse temperature $\beta = 1/T$ is $`\mathrm{Var}_{p_T}(E)`$, which keeps increasing with $T$. The pairwise model also has 45 couplings rather than one, so this argument does not establish its optimal training temperature. In practice, the best single temperature is not known in advance. For the tabular model, smoothing the cold dataset gives its unseen high-energy states more weight than the hot data support, explaining the poor equal-split result.

### 6.6 Model structure

Our second prediction held: the pairwise model extrapolated better in both directions. The tabular model learns nothing about unseen states, and the MLP fills them in using an unconstrained rule. In the pairwise model, every sample constrains the 45 couplings that determine the energy of all 1,024 states.

Three caveats are important:

- **Best-case match.** The true energy lies inside the pairwise model family. If the true system had higher-order terms (like 3-spin interactions), a pairwise model would retain a bias that more data cannot remove. Section 5.11 confirmed this: the bias is real and can be large or small depending on the interaction and $N$.
- **Built-in cold advantage.** Spin-flip symmetry forces the ground-state split error (Section 6.4) to be exactly zero.
- **The core issue remains.** Which direction is worse still depends on $`T_0`$, and heating from small cold datasets still degrades accuracy by an order of magnitude. Better structure shrinks the error, but does not remove the dependence on where the training data came from.

Smoothing also matters: with heavy smoothing, the pairwise model's advantage over tabular shrinks and can even reverse. Structure helps most when the data are allowed to determine the couplings.

In short: temperature rescaling is only as reliable as the model's estimate of energy differences among the states that matter at $T'$, including states with little or no training data.

### 6.7 Limitations

- The main system is tiny, 1D, and has no phase transition. Exact enumeration makes this study possible, but does not show how results scale to larger systems.
- MLP results depend strongly on the fixed training budget (Section 5.8), with no validation set, early stopping, or weight decay; they reflect this specific training setup rather than MLPs in general.
- The main-study MLP ignores ring and spin-flip symmetries; Section 5.11 tests symmetric MLPs in a single run with its own settings.
- The main-study pairwise model is correctly specified; Section 5.11 tests misspecified Hamiltonians (3- and 4-spin terms) in 1D only. Misspecification on the 2D Ising model near $`T_c`$ was not tested.
- Tabular $\alpha = 1$ adds 1,024 pseudo-counts, which dominates at $N = 100$ and $1,000$.
- Samples are exact and independent; real Monte Carlo data are correlated and can get trapped in a single ground-state sector.
- Results use 20 seeds (8 for $4 \times 4$ Ising) and are summarized mainly by medians; KL is heavy-tailed (quartiles are in the summary CSVs).
- E4 error shares depend on the chosen Bregman decomposition.
- E5 tests equal data splits only, three temperature pairs, and a grid average that weights log-spaced $T'$ points equally.

## 7 Conclusion

Rescaling logits by $`T_0/T'`$ is exact for a perfect model, but a good fit at $`T_0`$ does not guarantee good predictions at $T'$. Our initial hypothesis (that extrapolating colder is always worse) does not hold in general: in raw KL, the harder direction depends on $`T_0`$ for all three models (heating is worse after cold training; cooling is worse after hot training). The second-order formula $`\frac{1}{2}\mathrm{Var}_{p_{T'}}[r \cdot d]`$ predicts KL well when errors are small, but misses rare states with large errors.

A lightly smoothed pairwise model containing the true energy beat the tabular and plain MLP models at every finite-data grid point, though it still degraded when heated from limited cold data. Follow-up tests (Sections 5.11, 5.12) showed that much of this advantage came from symmetry: an MLP made invariant to spin flips and translations closed most of the gap and even beat the pairwise model in some cases ($3 \times 3$ lattice, 1D chain at cold $`T_0`$), while the pairwise model stayed ahead on the $4 \times 4$ lattice and after hot training. When the true Hamiltonian is changed, a wrong structural assumption costs more than the variance it saves: a 3-spin term causes spin-flip-invariant models to fail at low $T'$ ($`\mathrm{KL} \approx \ln 2`$, independent of $N$), and a 4-spin term leaves the pairwise model with a bias floor that does not shrink with $N$. Finally, in the settings tested, training on two temperatures was no reliable substitute for a single well-chosen temperature.

## Reproducing the results

```
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the sanity checks, E1–E5, the symmetry and misspecification runs, the 2D Ising runs ($3 \times 3$ with 20 seeds, $4 \times 4$ with 8), the ground-split check, and all figure scripts, stopping at the first failure. Random seeds are fixed.

**Devices.** The MLP trains on GPU when PyTorch detects one, and on CPU otherwise (set `SOFTMAX_DEVICE=cpu` to force CPU). Initial weights are always drawn on CPU so every device starts identically. The tabular and pairwise models use NumPy and are identical across devices. Results are reproducible per device, though not bit-for-bit identical between CPU and GPU: moving the full run from CPU to GPU changed the median KL on the main grid by at most 8% in any cell, and in the symmetry/2D tables by under 1% typically (43% at worst; the tables in Sections 5.11 and 5.12 show the CPU run).

**Which numbers are in this report.** The tables and prose in Sections 5 and 6 come from the CPU run. The `results/` and `figures/` folders hold the later GPU run (`run_all.py` on an RTX 3050 laptop GPU, PyTorch 2.14, CUDA 12.6), while the CPU outputs are archived in `cpu_backup/` (`results/sanity_checks.csv` is the GPU version; the CPU version is `cpu_backup/sanity_checks_cpu.csv`).

**Run time.**

| Step                  | CPU                                                            | GPU                                                                       |
| --------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `sanity.py`           | part of about 20 min for the original study (16 logical cores) | 3.3 min                                                                   |
| `run_experiments.py`  | (same)                                                         | 4.5 min                                                                   |
| `run_symmetry.py`     | not timed                                                      | 131 min in the full run; about 25 min expected from profiling (see below) |
| `run_ising2d.py 3 20` | 1.8 min                                                        | 1.9 min                                                                   |
| `run_ising2d.py 4 8`  | 48 min                                                         | 17 min                                                                    |
| Whole `run_all.py`    | not run end to end                                             | 158 min                                                                   |

**Why `run_symmetry.py` took 131 minutes.** Profiling could not reproduce this slowdown. One Part B system (3-spin, $K = 0.1$; $`4\, T_0 \times 3\, N`$, six models) took 199 s on GPU, meaning all six Part B systems should take ~20 minutes and Part A ~5 minutes (~25 minutes total). In that profile, 47% of the time was spent in `numpy.linalg.solve` inside the Newton fits (mostly the 375-parameter `poly4` model at finite $N$), and most of the rest was the small MLPs (2–3 s per fit on GPU). The 131-minute full run is therefore not explained by the code; timestamps show the delay happened in Part B overnight, suggesting a suspended or throttled laptop (unverified).

| File                     | Contents                           | Output                                                 |
| ------------------------ | ---------------------------------- | ------------------------------------------------------ |
| `core.py`                | systems, models, metrics, settings | –                                                      |
| `sanity.py`              | section 4.7                        | `results/sanity_*.csv`                                 |
| `run_experiments.py`     | E1–E5, sensitivity, box system     | `results/e*.csv`, `sensitivity.csv`, `box_summary.csv` |
| `run_symmetry.py`        | section 5.11                       | `results/sym_a_summary.csv`, `sym_b_summary.csv`       |
| `run_ising2d.py L seeds` | section 5.12                       | `results/ising2d_L{3,4}_summary.csv`                   |
| `ground_split_check.py`  | section 6.4                        | `results/ground_split_estimate.csv`                    |
| `make_figures.py`        | figures                            | `figures/fig1`–`fig9`                                  |

## References

1. D. H. Ackley, G. E. Hinton, T. J. Sejnowski. A learning algorithm for Boltzmann machines. _Cognitive Science_ 9, 147–169 (1985). [doi:10.1207/s15516709cog0901_7](https://doi.org/10.1207/s15516709cog0901_7)
2. G. Hinton, O. Vinyals, J. Dean. Distilling the knowledge in a neural network (2015). [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
3. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. On calibration of modern neural networks. _ICML_, PMLR 70, 1321–1330 (2017). [Proceedings](https://proceedings.mlr.press/v70/guo17a.html)
4. R. W. Zwanzig. High-temperature equation of state by a perturbation method. I. Nonpolar gases. _J. Chem. Phys._ 22, 1420 (1954). [doi:10.1063/1.1740409](https://doi.org/10.1063/1.1740409)
5. A. M. Ferrenberg, R. H. Swendsen. New Monte Carlo technique for studying phase transitions. _Phys. Rev. Lett._ 61, 2635–2638 (1988). [Record](https://inspirehep.net/literature/270327)
6. M. R. Shirts, J. D. Chodera. Statistically optimal analysis of samples from multiple equilibrium states. _J. Chem. Phys._ 129, 124105 (2008). [doi:10.1063/1.2978177](https://doi.org/10.1063/1.2978177)
7. G. Torlai, R. G. Melko. Learning thermodynamics with Boltzmann machines. _Phys. Rev. B_ 94, 165134 (2016). [arXiv:1606.02718](https://arxiv.org/abs/1606.02718)
8. A. Morningstar, R. G. Melko. Deep learning the Ising model near criticality. _JMLR_ 18(163), 1–17 (2018). [Journal](https://jmlr.org/papers/v18/17-527.html)
9. D. Wu, L. Wang, P. Zhang. Solving statistical mechanics using variational autoregressive networks. _Phys. Rev. Lett._ 122, 080602 (2019). [arXiv:1809.10606](https://arxiv.org/abs/1809.10606)
10. F. Noé, S. Olsson, J. Köhler, H. Wu. Boltzmann generators: sampling equilibrium states of many-body systems with deep learning. _Science_ 365, eaaw1147 (2019). [doi:10.1126/science.aaw1147](https://doi.org/10.1126/science.aaw1147)
11. M. Dibak, L. Klein, A. Krämer, F. Noé. Temperature steerable flows and Boltzmann generators. _Phys. Rev. Research_ 4, L042005 (2022). [doi:10.1103/PhysRevResearch.4.L042005](https://doi.org/10.1103/PhysRevResearch.4.L042005)
12. Y. Wang, L. Herron, P. Tiwary. From data to noise to data for mixing physics across temperatures with generative artificial intelligence. _PNAS_ 119, e2203656119 (2022). [doi:10.1073/pnas.2203656119](https://doi.org/10.1073/pnas.2203656119)
