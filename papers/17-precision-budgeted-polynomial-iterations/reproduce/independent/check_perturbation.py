"""Check 2 of Appendix J: the perturbation theory of Theorem 1 and Remark 1.

  (a) the two-term formula against central finite differences
  (b) the Hadamard/Cauchy bound of Proposition 1
  (c) the first-order constant of the rectangular case: numeric supremum
  (d) the finite-t ratios of the Remark 1 example (the numbers quoted in Appendix B)

    python3 check_perturbation.py  ->  results_perturbation.json
"""
import json
import math
import os

import numpy as np
from scipy.optimize import minimize

import indep_polar as ip

rs = np.random.RandomState(7)
out = {}


# ------------------------------------------------------------------ (a) finite differences
def fd_residual(m, n, ell, t=1e-6, seed=0):
    r = np.random.RandomState(seed)
    # M with prescribed spectrum, orthonormal factors
    Q1 = np.linalg.qr(r.randn(m, n))[0]
    Q2 = np.linalg.qr(r.randn(n, n))[0]
    s = np.logspace(0.0, math.log10(ell), n)
    M = (Q1 * s) @ Q2.T
    E = r.randn(m, n)
    E *= 1e-3 * s[-1] * min(m, n) / np.linalg.norm(E, 2) * 0.5
    numeric = (ip.polar(M + t * E) - ip.polar(M - t * E)) / (2 * t)
    analytic, t1, t2 = ip.first_order(M, E)
    return float(np.linalg.norm(numeric - analytic) / np.linalg.norm(analytic))


fd = {}
T_GRID = (3e-3, 1e-3, 3e-4, 1e-4)
for (m, n) in ((32, 32), (48, 16), (128, 32)):
    for ell in (1e-1, 1e-2):
        # the central difference is roundoff-limited at small t and truncation- limited at
        # large t; take the best step of a small ladder and report that residual
        vals = []
        for s in range(3):
            vals.append(min(fd_residual(m, n, ell, t=t, seed=s) for t in T_GRID))
        fd["%dx%d_l%g" % (m, n, ell)] = dict(min=min(vals), max=max(vals),
                                             median=float(np.median(vals)),
                                             steps=list(T_GRID))
out["finite_differences"] = fd

# ------------------------------------------------------------------ (b) the Cauchy bound
worst = 0.0
for trial in range(2000):
    n = int(rs.randint(4, 40))
    s = np.sort(rs.uniform(0.05, 1.0, n))
    W = 1.0 / (s[:, None] + s[None, :])
    X = rs.randn(n, n)
    ratio = np.linalg.norm(W * X, 2) / (np.max(np.diag(W)) * np.linalg.norm(X, 2))
    worst = max(worst, ratio)
out["cauchy_bound"] = dict(trials=2000, max_ratio=float(worst),
                           diag_max=float(np.max(np.diag(1.0 / (2 * np.sort(rs.uniform(0.05, 1, 20)))))),
                           note="||W o X||_2 / (max_i W_ii ||X||_2); Proposition 1 needs <= 1")

# ------------------------------------------------------------------ (c) the first-order constant
def rect_operator(m, n):
    """D polar(Q)[E] for Q with orthonormal columns, as a linear map on E."""
    Q = np.linalg.qr(rs.randn(m, n))[0]
    Im = np.eye(m)

    def D(E):
        F = Q.T @ E
        t1 = Q @ (0.5 * (F - F.T))
        t2 = (Im - Q @ Q.T) @ E
        return t1 + t2

    return D


def sup_ratio(D, m, n, method="hill", n_start=6):
    best = 0.0
    for _ in range(n_start):
        E = rs.randn(m, n)
        E /= np.linalg.norm(E, 2)
        if method == "hill":
            step = 0.3
            cur = np.linalg.norm(D(E), 2)
            for _ in range(4000):
                dE = rs.randn(m, n)
                cand = E + step * dE
                cand /= np.linalg.norm(cand, 2)
                val = np.linalg.norm(D(cand), 2)
                if val > cur:
                    E, cur = cand, val
                else:
                    step *= 0.999
        else:                                     # Nelder-Mead in 2mn coordinates
            def neg(vec):
                A = vec.reshape(m, n)
                nrm = np.linalg.norm(A, 2)
                if nrm == 0:
                    return 0.0
                return -np.linalg.norm(D(A / nrm), 2)

            res = minimize(neg, E.ravel(), method="Nelder-Mead",
                           options=dict(maxiter=20000, xatol=1e-10, fatol=1e-12))
            cur = -res.fun
        best = max(best, cur)
    return float(best)


first_order = {}
for (m, n) in ((4, 4), (6, 3)):
    D = rect_operator(m, n)
    first_order["%dx%d_hill" % (m, n)] = sup_ratio(D, m, n, "hill")
for (m, n) in ((4, 2), (6, 3), (8, 4)):
    D = rect_operator(m, n)
    first_order["%dx%d_neldermead" % (m, n)] = sup_ratio(D, m, n, "nm", n_start=2)
out["first_order_constant"] = first_order
out["first_order_note"] = ("square case: the operator is (e_ij - e_ji)/2, spectral norm 1; "
                           "proved rectangular bound: sqrt(2) = 1.4142")

# ------------------------------------------------------------------ (d) Remark 1, finite t
t_ratios = {}
for t in (1e-1, 1e-2, 1e-3):
    M = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    E = t * (np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
             + np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]]))
    diff = ip.spectral_norm(ip.polar(M + E) - ip.polar(M))
    # sigma_min(M + E): the pseudo-inverse's spectral norm is 1 / sigma_min, so invert it
    smin_pert = 1.0 / ip.spectral_norm(np.linalg.pinv(M + E))
    bound = 2.0 * ip.spectral_norm(E) / (1.0 + smin_pert)
    sq = 2.0 * ip.spectral_norm(E) / 1.0            # square-case bound, ell = 1
    fo, t1, t2 = ip.first_order(M, E)
    t_ratios["t%g" % t] = dict(measured=float(diff), bound=float(bound),
                               ratio=float(diff / bound), square_bound=float(sq),
                               ratio_square=float(diff / sq),
                               first_order=float(ip.spectral_norm(fo)),
                               first_order_ratio=float(ip.spectral_norm(fo) / ip.spectral_norm(E)))
out["remark1"] = t_ratios
out["remark1_sqrt5_over_2"] = float(math.sqrt(5.0) / 2.0)

# a symmetric perturbation must not move the polar factor
Q = np.linalg.qr(rs.randn(64, 16))[0]
U, _, Vt = np.linalg.svd(Q, full_matrices=False)
D = np.diag(rs.randn(16))
D *= 9.9e-4 / np.linalg.norm(D, 2)
E = U @ D @ Vt
out["symmetric_perturbation"] = dict(norm=float(np.linalg.norm(E, 2)),
                                     change=float(np.linalg.norm(ip.polar(Q + E) - ip.polar(Q), 2)))

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_perturbation.json")
with open(path, "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)

print("finite differences, relative residual")
for k, v in fd.items():
    print("  %-18s %.2e .. %.2e" % (k, v["min"], v["max"]))
print("Cauchy bound: max ratio %.3f over 2000 trials (must be <= 1)" % worst)
print("first-order constant: " + ", ".join("%s %.4f" % (k, v) for k, v in first_order.items()))
print("Remark 1: ratio to the Li bound and to the square-case bound 2||E||/ell")
for k, v in t_ratios.items():
    print("  t=%s  to Li bound %.4f, to 2||E||/ell %.4f, first order %.4f"
          % (k[1:], v["ratio"], v["ratio_square"], v["first_order_ratio"]))
print("  first-order ratio sqrt(5)/2 = %.4f" % out["remark1_sqrt5_over_2"])
print("symmetric perturbation of norm %.1e moves the polar factor by %.1e"
      % (out["symmetric_perturbation"]["norm"], out["symmetric_perturbation"]["change"]))
print("wrote", path)
