"""Dawid-Skene label model: one latent truth per item, one confusion matrix per study.

Each study answers none / weak / strong (or is missing) for an item; given the truth, studies are independent.
P(truth) has one prior per stratum (biotype). Curated sites are anchors: their truth is fixed at 1, so they inform
what a true pair looks like in each study, but not the prior. Pseudo-count 1 keeps every rate away from 0.
"""
import numpy as np

N_CAT = 3


def fit(R, anchors, strata=None, iters=1000, tol=1e-7, prior=1.0, theta=None, pi=None):
    """R: items x studies, values 0..N_CAT-1, -1 missing. anchors: bool, truth fixed at 1.

    With `theta` and `pi` given, nothing is fitted: returns the posterior under those parameters.
    Returns (posterior, pi per stratum, theta [studies, truth, response]).
    """
    R = np.asarray(R)
    n, k = R.shape
    anchors = np.asarray(anchors, bool)
    strata = np.zeros(n, int) if strata is None else np.asarray(strata)
    ns = strata.max() + 1
    obs = R >= 0
    onehot = np.stack([(R == c) & obs for c in range(N_CAT)], -1).astype(float)      # n, k, c
    fixed = theta is not None
    if not fixed:
        strong = (R == N_CAT - 1).sum(1)
        q = np.where(anchors, 1.0, np.select([strong >= 2, strong == 1], [0.9, 0.5], 0.01))
    for _ in range(1 if fixed else iters):
        if not fixed:
            free = ~anchors
            pi = np.array([np.clip(q[free & (strata == s)].mean() if (free & (strata == s)).any() else .5, 1e-6, 1 - 1e-6)
                           for s in range(ns)])
            t1 = prior + np.einsum("i,ikc->kc", q, onehot)
            t0 = prior + np.einsum("i,ikc->kc", 1 - q, onehot)
            theta = np.stack([t0 / t0.sum(1, keepdims=True), t1 / t1.sum(1, keepdims=True)], 1)    # k, 2, c
        l1 = np.log(pi[strata]) + np.einsum("ikc,kc->i", onehot, np.log(theta[:, 1]))
        l0 = np.log(1 - pi[strata]) + np.einsum("ikc,kc->i", onehot, np.log(theta[:, 0]))
        qn = 1 / (1 + np.exp(np.clip(l0 - l1, -700, 700)))
        qn[anchors] = 1.0
        if fixed:
            return qn, pi, theta
        done = np.abs(qn - q).max() < tol
        q = qn
        if done:
            break
    return q, pi, theta
