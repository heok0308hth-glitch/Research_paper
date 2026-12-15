"""E1. How good is the cosine law of Proposition 2, and is it the same for the
rank-1 probes the method actually uses (Proposition 3)?

Proposition 2 of v5:  E cos(g_k, g) = (1 + (P-1)/k)^(-1/2) + o(1).
Refinement tested here (delta method on S = sum_j a_j^2, a_j = <g,z_j>/|g|):
    E cos ~= f(k) [1 - kappa (P-1)(P-1+4k) / (8 k (k+P-1)^2)],   f(k) = (1+(P-1)/k)^(-1/2)
    kappa = Var(a^2) = E a^4 - 1   (2 for Gaussian-like a; up to 8 for a rank-1
    probe against a rank-1 gradient, where a is a product of two Gaussians).
For P >> k the factor is 1 - kappa/(8k); at k = 1 the exact Gaussian value is
sqrt(2/pi) = 0.798 of the closed form.
"""
import json
import math
import sys

import numpy as np

rng = np.random.default_rng(20261215)


def f_closed(k, P):
    return 1.0 / math.sqrt(1.0 + (P - 1) / k)


def f_refined(k, P, kappa):
    c = P - 1
    return f_closed(k, P) * (1.0 - kappa * c * (c + 4 * k) / (8.0 * k * (k + c) ** 2))


def cos_dense(g, k, trials, gauss=False):
    P = g.size
    out = np.empty(trials)
    for t in range(trials):
        Z = rng.standard_normal((k, P)) if gauss else rng.choice([-1.0, 1.0], (k, P))
        a = Z @ g
        e = a @ Z / k
        out[t] = e @ g / (np.linalg.norm(e) * np.linalg.norm(g))
    return out


def cos_rank1(GA, GB, k, trials):
    """socket probes (w s^T, s' v^T) with Rademacher factors, gradient (GA, GB)."""
    d, r = GA.shape
    gn = math.sqrt((GA ** 2).sum() + (GB ** 2).sum())
    out = np.empty(trials)
    for t in range(trials):
        w = rng.choice([-1.0, 1.0], (k, d))
        s = rng.choice([-1.0, 1.0], (k, r))
        s2 = rng.choice([-1.0, 1.0], (k, r))
        v = rng.choice([-1.0, 1.0], (k, d))
        a = np.einsum("ki,ij,kj->k", w, GA, s) + np.einsum("ki,ij,kj->k", s2, GB, v)
        eA = np.einsum("k,ki,kj->ij", a, w, s) / k
        eB = np.einsum("k,ki,kj->ij", a, s2, v) / k
        dot = (eA * GA).sum() + (eB * GB).sum()
        out[t] = dot / (math.sqrt((eA ** 2).sum() + (eB ** 2).sum()) * gn)
    return out


def kappa_of(samples):
    a = samples / math.sqrt(np.mean(samples ** 2))
    return float(np.mean(a ** 4) - 1.0)


def socket_grad(d, r, rank):
    """gradient of a socket whose two blocks have the given rank."""
    GA = sum(np.outer(rng.standard_normal(d), rng.standard_normal(r)) for _ in range(rank))
    GB = sum(np.outer(rng.standard_normal(r), rng.standard_normal(d)) for _ in range(rank))
    return GA, GB


def main():
    res = {"dense": [], "rank1": []}
    # --- dense probes, diffuse gradient: closed form vs refined (kappa = 2)
    for P in [128, 1024, 4096]:
        g = rng.standard_normal(P)
        for k in [1, 6, 24, 96, 384]:
            trials = 3000 if k * P <= 400000 else 800
            c = cos_dense(g, k, trials)
            row = dict(P=P, k=k, mc=float(c.mean()), se=float(c.std() / math.sqrt(trials)),
                       closed=f_closed(k, P), refined=f_refined(k, P, 2.0))
            res["dense"].append(row)
            print("dense P=%5d k=%4d  MC %.4f+-%.4f  closed %.4f (%+.1f%%)  refined %.4f (%+.1f%%)" % (
                P, k, row["mc"], row["se"], row["closed"], 100 * (row["closed"] / row["mc"] - 1),
                row["refined"], 100 * (row["refined"] / row["mc"] - 1)), flush=True)
    # --- rank-1 socket probes against socket gradients of rank 1, 2, 8 (d=64, r=8, P=1024)
    d, r = 64, 8
    P = 2 * d * r
    for rank in [1, 2, 8]:
        GA, GB = socket_grad(d, r, rank)
        # kappa of the directional derivative under the rank-1 family
        w = rng.choice([-1.0, 1.0], (40000, d)); s = rng.choice([-1.0, 1.0], (40000, r))
        s2 = rng.choice([-1.0, 1.0], (40000, r)); v = rng.choice([-1.0, 1.0], (40000, d))
        a = np.einsum("ki,ij,kj->k", w, GA, s) + np.einsum("ki,ij,kj->k", s2, GB, v)
        kap = kappa_of(a)
        g = np.concatenate([GA.ravel(), GB.ravel()])
        for k in [1, 6, 32, 192]:
            trials = 3000 if k <= 32 else 1000
            c1 = cos_rank1(GA, GB, k, trials)
            cd = cos_dense(g, k, trials)
            row = dict(rank=rank, kappa=kap, k=k, rank1=float(c1.mean()), rank1_se=float(c1.std() / math.sqrt(trials)),
                       dense=float(cd.mean()), dense_se=float(cd.std() / math.sqrt(trials)),
                       closed=f_closed(k, P), refined_k2=f_refined(k, P, 2.0), refined_kap=f_refined(k, P, kap))
            res["rank1"].append(row)
            print("rank-%d kappa=%.2f k=%3d  rank1 %.4f  dense %.4f  closed %.4f  refined(kappa) %.4f" % (
                rank, kap, k, row["rank1"], row["dense"], row["closed"], row["refined_kap"]), flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
