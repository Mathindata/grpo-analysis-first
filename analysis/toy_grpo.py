"""Toy checks for GRPO with binary rewards.

1. Exact expected-update weight w_G(p) for mean-only and std-normalized advantages.
2. Monte Carlo check of E[g] = w_G(p) * p(1-p) (Bernoulli policy in logit form).
3. Toy softmax policy with a shared skill direction: GRPO variants vs SFT.
Run: python toy_grpo.py
"""
import numpy as np
from scipy.stats import binom


def w_exact(p, G, mode):
    """Expected update = w_G(p) * grad p. mode: 'mean', 'std_pop', 'std_sample'."""
    if mode == "mean":
        return (G - 1) / G
    def s(k):
        ph = k / G
        pop = np.sqrt(ph * (1 - ph))
        return pop * np.sqrt(G / (G - 1)) if mode == "std_sample" else pop
    total = 0.0
    for m, w in zip(np.arange(G), binom.pmf(np.arange(G), G - 1, p)):
        a1 = 0.0 if m + 1 == G else (1 - (m + 1) / G) / s(m + 1)
        a0 = 0.0 if m == 0 else -(m / G) / s(m)
        total += w * (a1 - a0)
    return total


def advantages(r, mode, eps=1e-4):
    c = r - r.mean(1, keepdims=True)
    if mode == "mean":
        return c
    sd = r.std(1, ddof=1 if mode == "std_sample" else 0, keepdims=True)
    return c / (sd + eps)


def monte_carlo_check(G=8, N=400_000, seed=0):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for p in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95]:
        r = (rng.random((N, G)) < p).astype(float)
        for mode in ["mean", "std_pop", "std_sample"]:
            g = (advantages(r, mode) * (r - p)).mean(1)
            z = (g.mean() - w_exact(p, G, mode) * p * (1 - p)) / (g.std() / np.sqrt(N))
            worst = max(worst, abs(z))
    return worst


def make_task(seed, Q=3000, K=4, d=32):
    rg = np.random.default_rng(seed)
    u = np.zeros(d); u[0] = 1.0
    Phi = rg.normal(size=(Q, K, d)) * 0.6
    skill = rg.uniform(0.0, 2.5, size=Q)
    Phi[:, 0, :] += skill[:, None] * u          # answer 0 is correct
    Phi[:, 1, :] += rg.normal(size=(Q, d)) * 0.4
    return Phi


def probs(theta, Phi):
    z = Phi @ theta
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def run(method, seed, lr, steps=300, B=64, G=8, Qtr=2000):
    Phi = make_task(seed)
    rg = np.random.default_rng(seed + 100)
    d = Phi.shape[2]
    theta = rg.normal(size=d) * 0.3
    theta[0] = 0.6
    tr, te = Phi[:Qtr], Phi[Qtr:]
    keep = np.arange(Qtr)
    if method == "std_filter":
        p0 = probs(theta, tr)[:, 0]
        k = (rg.random((Qtr, 8)) < p0[:, None]).sum(1)
        keep = np.where((k > 0) & (k < 8))[0]
    acc0 = probs(theta, te)[:, 0].mean()
    for _ in range(steps):
        q = rg.choice(keep, B)
        P = probs(theta, tr[q])
        mean_phi = (P[:, :, None] * tr[q]).sum(1)
        if method == "sft":
            g = (tr[q, 0, :] - mean_phi).mean(0)
        else:
            a = np.array([rg.choice(4, G, p=P[i]) for i in range(B)])
            r = (a == 0).astype(float)
            A = advantages(r, "mean" if method == "mean" else "std_sample")
            grad_logpi = tr[q][np.arange(B)[:, None], a, :] - mean_phi[:, None, :]
            g = (A[:, :, None] * grad_logpi).mean(1).mean(0)
        theta = theta + lr * g
    return probs(theta, te)[:, 0].mean() - acc0


if __name__ == "__main__":
    print("max |z|, Monte Carlo vs exact:", round(monte_carlo_check(), 2))
    for G in [4, 8, 16, 64]:
        print(f"G={G}: w(p->0) = {w_exact(1e-6, G, 'std_pop'):.3f}, sqrt(G-1) = {np.sqrt(G - 1):.3f}")
    for method in ["mean", "std", "std_filter", "sft"]:
        for lr in [0.1, 0.3, 1.0]:
            gains = [run(method, s, lr) for s in range(5)]
            print(f"{method:10s} lr={lr:<4} gain={np.mean(gains):.4f} sd={np.std(gains):.4f}")
