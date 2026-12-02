"""Exact Boltzmann systems, the two models, and metrics. Units: kB = 1."""
import os

import numpy as np
import torch

torch.set_num_threads(min(8, torch.get_num_threads()))   # fastest for these tiny nets

N_SPINS = 10
T0_LIST = [0.5, 1.0, 2.0, 4.0]
N_LIST = [100, 1_000, 10_000, 100_000]
N_SEEDS = 20
TP_GRID = np.unique(np.round(np.concatenate(
    [np.geomspace(0.2, 10.0, 25), T0_LIST]), 6))

# device for MLP training: SOFTMAX_DEVICE=cpu|cuda overrides; default cuda if available
DEVICE = os.environ.get("SOFTMAX_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

# MLP training settings (fixed budget; see README limitations)
HIDDEN = 32
STEPS = 1500
LR = 0.02


# ---------------------------------------------------------------- systems
def ising_states(n=N_SPINS):
    bits = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
    return 2.0 * bits - 1.0


def ising_energy(spins, J=1.0):
    return -J * np.sum(spins * np.roll(spins, -1, axis=1), axis=1)


SPINS = ising_states()
E_ISING = ising_energy(SPINS)
E_BOX = np.arange(1, 21, dtype=float) ** 2      # particle in a box, n = 1..20

# pairwise model: one coupling per spin pair i < j (45 for 10 spins)
PAIR_INDEX = np.triu_indices(N_SPINS, k=1)
PHI = SPINS[:, PAIR_INDEX[0]] * SPINS[:, PAIR_INDEX[1]]      # (1024, 45)
PAIR_PSEUDO = 1.0       # TOTAL pseudo-count over all states; keeps couplings finite


def logsumexp(a, axis=-1):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def log_softmax(a):
    return a - logsumexp(a)[..., None]


def log_boltzmann(E, T):
    return log_softmax(-E / T)


def boltzmann(E, T):
    return np.exp(log_boltzmann(E, T))


# ---------------------------------------------------------------- data
def rng_for(*keys):
    return np.random.default_rng(np.random.SeedSequence([int(k) for k in keys]))


def sample_counts(p, n, key):
    """Counts of n exact i.i.d. samples, one row per seed. n=None: exact p."""
    if n is None:
        return np.tile(p, (N_SEEDS, 1))
    return np.stack([rng_for(*key, n, s).multinomial(n, p / p.sum())
                     for s in range(N_SEEDS)]).astype(float)


# ---------------------------------------------------------------- models
def fit_tabular(counts, alpha):
    """Maximum-likelihood logits with additive smoothing (alpha=0: -inf if unseen)."""
    with np.errstate(divide="ignore"):
        l = np.log(counts + alpha)
    return l - logsumexp(l)[..., None]


def fit_mlp(targets, betas=(1.0,), weights=(1.0,), seed=0,
            hidden=HIDDEN, steps=STEPS, lr=LR, orbit=None, states=None):
    """Train one independent MLP per row, all in one batched pass.

    targets: list (one per training temperature) of (n_models, 1024) frequency
    arrays. betas[i] = T_ref / T_i multiplies the logits for dataset i, and
    weights[i] is that dataset's share of the loss. Returns float64 logits at
    T_ref, shape (n_models, 1024).

    orbit: optional (G, 1024) int array; orbit[g, k] is the index of g(state k)
    for a symmetry group. The logit is averaged over the group, so the network
    is exactly invariant (l(g s) = l(s)). None leaves the network unchanged.
    """
    gen = torch.Generator().manual_seed(seed)
    dev = DEVICE
    x = torch.tensor(SPINS if states is None else states, dtype=torch.float32, device=dev)
    t = [torch.tensor(a, dtype=torch.float32, device=dev) for a in targets]
    orb = None if orbit is None else torch.as_tensor(orbit, dtype=torch.long, device=dev)
    m = t[0].shape[0]
    sizes = [x.shape[1], hidden, hidden, 1]
    W, B = [], []
    for i, o in zip(sizes[:-1], sizes[1:]):
        bound = i ** -0.5
        W.append(((torch.rand(m, i, o, generator=gen) * 2 - 1) * bound).to(dev).requires_grad_())
        B.append(((torch.rand(m, 1, o, generator=gen) * 2 - 1) * bound).to(dev).requires_grad_())
    opt = torch.optim.Adam(W + B, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    xb = x.expand(m, -1, -1)

    def forward():
        h = xb
        for k in range(len(W)):
            h = torch.baddbmm(B[k], h, W[k])
            if k < len(W) - 1:
                h = torch.tanh(h)
        h = h.squeeze(-1)
        if orb is not None:
            h = h[:, orb].mean(1)          # (m, G, 1024) -> (m, 1024)
        return h

    for _ in range(steps):
        out = forward()
        # sum over models (independent), weighted mean over temperatures
        loss = sum(-w * (ti * torch.log_softmax(b * out, -1)).sum()
                   for ti, b, w in zip(t, betas, weights))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return forward().double().cpu().numpy()


def fit_tabular_joint(counts, betas, pseudo, tol=1e-9, max_iter=200):
    """Max-likelihood energy table from several temperatures (damped Newton).

    counts: list of 1-D count arrays; pseudo[i]: pseudo-count per state added to
    dataset i (at least one dataset must have no zero entries afterwards).
    Returns (logits at T_ref, max |gradient|).
    """
    c = [ci + a for ci, a in zip(counts, pseudo)]
    n_tot = sum(ci.sum() for ci in c)
    K = len(c[0])

    def loss(l):
        return -sum(ci @ log_softmax(b * l) for ci, b in zip(c, betas)) / n_tot

    # start from the lowest-beta (hottest) dataset
    i0 = int(np.argmin(betas))
    l = np.log(c[i0] / c[i0].sum()) / betas[i0]
    f, damp = loss(l), 1e-6
    for _ in range(max_iter):
        # Hessian = diag(h) + U diag(s) U^T, with the constant column fixing the
        # shift mode; solved in O(K) with the Woodbury identity.
        g, h, U, s, diag_low = np.zeros(K), np.zeros(K), [np.full(K, 1.0 / K)], [1.0], 1.0 / K ** 2
        for ci, b in zip(c, betas):
            q = np.exp(log_softmax(b * l))
            ni = ci.sum()
            g += b * (ni * q - ci) / n_tot
            w = ni * b * b / n_tot
            h += w * q
            U.append(q)
            s.append(-w)
            diag_low = diag_low - w * q * q
        if np.max(np.abs(g)) < tol:
            break
        U, s = np.stack(U, 1), np.array(s)
        full_diag = h + diag_low
        while True:
            # Levenberg damping scaled by the diagonal (states have very different mass)
            D = h + damp * (full_diag + 1e-12)
            Dg, DU = g / D, U / D[:, None]
            step = Dg - DU @ np.linalg.solve(np.diag(1 / s) + U.T @ DU, U.T @ Dg)
            step = np.clip(step, -5, 5)
            f_new = loss(l - step)
            if f_new <= f + 1e-15:
                l, f, damp = l - step, f_new, max(damp / 10, 1e-10)
                break
            damp *= 10
            if damp > 1e12:
                return l, float(np.max(np.abs(g)))
    return l, float(np.max(np.abs(g)))


def fit_pairwise(datasets, betas=(1.0,), pseudo_total=PAIR_PSEUDO, tol=1e-11, max_iter=500,
                 phi=None):
    """Max-likelihood couplings for logits l(s) = sum_{i<j} J_ij s_i s_j.

    datasets: list of 1-D count (or exact-probability) arrays, one per training
    temperature; betas[i] = T_ref / T_i. pseudo_total is spread evenly over all
    states and split between datasets. Convex, solved by damped Newton.
    Returns (logits at T_ref, couplings J, max |gradient|).
    phi: optional (1024, n_features) feature matrix replacing PHI (e.g. to add
    three- and four-spin terms); the model is then l = phi @ J.
    """
    PHI_ = PHI if phi is None else phi
    c = [d + pseudo_total / (len(datasets) * len(d)) for d in datasets]
    n_tot = sum(ci.sum() for ci in c)

    def loss(J):
        l = PHI_ @ J
        return -sum(ci @ log_softmax(b * l) for ci, b in zip(c, betas)) / n_tot

    J = np.zeros(PHI_.shape[1])
    f, damp = loss(J), 1e-6
    for _ in range(max_iter):
        l = PHI_ @ J
        g = np.zeros_like(J)
        H = np.zeros((len(J), len(J)))
        for ci, b in zip(c, betas):
            q = np.exp(log_softmax(b * l))
            w = ci.sum() / n_tot
            mu = PHI_.T @ q
            g += w * b * (mu - PHI_.T @ (ci / ci.sum()))
            H += w * b * b * ((PHI_.T * q) @ PHI_ - np.outer(mu, mu))
        if np.max(np.abs(g)) < tol:
            break
        while damp < 1e12:
            D = damp * (np.diag(H) + 1e-12)
            step = np.clip(np.linalg.solve(H + np.diag(D), g), -2, 2)
            f_new = loss(J - step)
            if f_new <= f + 1e-15:
                J, f, damp = J - step, f_new, max(damp / 10, 1e-10)
                break
            damp *= 10
        else:
            break
    return PHI_ @ J, J, float(np.max(np.abs(g)))


def fit_pairwise_batch(counts, pseudo_total=PAIR_PSEUDO, phi=None):
    """fit_pairwise for each row of counts. Returns (logits, max |gradient|)."""
    out = [fit_pairwise([c], pseudo_total=pseudo_total, phi=phi) for c in counts]
    return np.stack([o[0] for o in out]), max(o[2] for o in out)


# ---------------------------------------------------------------- metrics
def evaluate(E, logits, T0, Tp):
    """Compare softmax(logits * T0/Tp) with the true p_Tp.

    logits: (..., n_states). Returns a dict of arrays plus logp, logq.
    """
    r = T0 / Tp
    logp = log_boltzmann(E, Tp)
    p = np.exp(logp)
    logq = log_softmax(r * logits)
    q = np.exp(logq)
    finite = np.isfinite(logits).all(-1)
    with np.errstate(invalid="ignore"):
        kl = np.where(finite, np.sum(p * (logp - logq), -1), np.inf)
        # d(s) = logit error relative to -E/T0; its constant offset drops out
        d = np.where(finite[..., None], logits + E / T0, 0.0)
    dc = d - np.sum(p * d, -1, keepdims=True)
    pred = np.where(finite, 0.5 * r ** 2 * np.sum(p * dc ** 2, -1), np.nan)
    mean_E, var_E = p @ E, p @ E ** 2 - (p @ E) ** 2
    q_mean = q @ E
    q_var = np.sum(q * (E - q_mean[..., None]) ** 2, -1)
    return dict(
        r=r, kl=kl, pred=pred,
        tv=0.5 * np.sum(np.abs(p - q), -1),
        E_err=q_mean - mean_E,
        C_err=(q_var - var_E) / Tp ** 2,
        kl_uniform=float(np.sum(p * (logp + np.log(len(E))))),
        logp=logp, logq=logq,
    )
