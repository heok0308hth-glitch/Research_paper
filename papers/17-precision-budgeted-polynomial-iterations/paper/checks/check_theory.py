"""First-order polar response (Theorem 1 of the revision), the square/rectangular
upper bounds, and a rectangular counterexample to the square constant."""
import json, numpy as np
from kernel import polar
rng = np.random.default_rng(1)
out = {}

def first_order(M, E):
    U, s, Vt = np.linalg.svd(M, full_matrices=False); V = Vt.T
    F = U.T @ E @ V
    W = 1.0 / (s[:, None] + s[None, :])
    t1 = U @ (W * (F - F.T)) @ V.T
    t2 = (np.eye(M.shape[0]) - U @ U.T) @ E @ V @ np.diag(1 / s) @ V.T
    return t1 + t2, t1, t2

# (1) finite-difference check of the two-term formula
fd = []
for (m, n) in [(32, 32), (48, 16), (128, 32)]:
    for ell in [1e-1, 1e-2]:
        U, _ = np.linalg.qr(rng.standard_normal((m, n))); V, _ = np.linalg.qr(rng.standard_normal((n, n)))
        M = (U * np.geomspace(1, ell, n)) @ V.T
        E = rng.standard_normal((m, n)); E /= np.linalg.norm(E, 2)
        pred, _, _ = first_order(M, E)
        for h in [1e-6, 1e-7]:
            num = (polar(M + h * E) - polar(M - h * E)) / (2 * h)
            fd.append({"m": m, "n": n, "ell": ell, "h": h,
                       "rel_resid": float(np.linalg.norm(num - pred) / np.linalg.norm(num))})
out["finite_difference"] = fd

# (2) Schur bound: ||W o X||_2 <= max_i W_ii ||X||_2 for the Cauchy matrix W
worst = 0.0
for _ in range(2000):
    n = rng.integers(2, 20); s = np.sort(np.exp(rng.uniform(np.log(1e-4), 0, n)))[::-1]
    W = 1 / (s[:, None] + s[None, :]); X = rng.standard_normal((n, n))
    worst = max(worst, np.linalg.norm(W * X, 2) / (W.diagonal().max() * np.linalg.norm(X, 2)))
out["schur_ratio_max_should_be_le_1"] = float(worst)

# (3) square vs rectangular first-order constant: sup ||D polar[E]|| * sigma_min / ||E||
def sup_ratio(m, n, trials=3000, steps=200):
    best = 0.0
    for _ in range(trials // 100):
        U, _ = np.linalg.qr(rng.standard_normal((m, n))); V, _ = np.linalg.qr(rng.standard_normal((n, n)))
        s = np.ones(n)
        M = (U * s) @ V.T
        E = rng.standard_normal((m, n))
        f = lambda E: np.linalg.norm(first_order(M, E)[0], 2) / np.linalg.norm(E, 2)
        cur = f(E)
        for k in range(steps):                     # random-search hill climbing
            Ep = E + 0.3 * rng.standard_normal((m, n)) * np.linalg.norm(E) / np.sqrt(m * n)
            v = f(Ep)
            if v > cur: E, cur = Ep, v
        best = max(best, cur)
    return best
out["first_order_sup_square_4x4"] = float(sup_ratio(4, 4))
out["first_order_sup_rect_6x3"] = float(sup_ratio(6, 3))
out["sqrt2"] = float(np.sqrt(2)); out["sqrt5_over_2"] = float(np.sqrt(5) / 2)

# (4) explicit rectangular counterexample, finite t (non-asymptotic)
Q = np.eye(3)[:, :2]
E = np.zeros((3, 2)); E[0, 1] = 1.0; E[2, 0] = 1.0       # e1 e2^T + e3 e1^T
ce = []
for t in [1e-1, 1e-2, 1e-3]:
    B = Q + t * E
    lhs = np.linalg.norm(polar(B) - polar(Q), 2)
    sB = np.linalg.svd(B, compute_uv=False).min()
    li = 2 * np.linalg.norm(B - Q, 2) / (1.0 + sB)
    ce.append({"t": t, "polar_diff": float(lhs), "square_bound": float(li), "ratio": float(lhs / li)})
out["rect_counterexample"] = ce

# (5) symmetric perturbation leaves the polar factor unchanged
U, _ = np.linalg.qr(rng.standard_normal((16, 16))); V, _ = np.linalg.qr(rng.standard_normal((16, 16)))
s = np.geomspace(1, 1e-2, 16); M = (U * s) @ V.T
D = np.diag(rng.uniform(-1e-3, 1e-3, 16)); Es = U @ D @ V.T
out["symmetric_E_polar_change"] = float(np.linalg.norm(polar(M + Es) - polar(M), 2))
out["symmetric_E_norm"] = float(np.linalg.norm(Es, 2))
print(json.dumps(out, indent=1))
json.dump(out, open("out_theory.json", "w"), indent=1)
