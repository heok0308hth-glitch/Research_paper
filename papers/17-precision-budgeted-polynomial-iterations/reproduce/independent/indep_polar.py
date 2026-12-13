"""Independent re-implementation of the paper's definitions (Appendix J).

Written from the descriptions in the paper (Section 2, Section 3, Appendix B), reusing no
code from the measurement scripts in ``../scripts``.  NumPy/SciPy only; every function here
is used by one of the three check scripts, each of which writes one JSON file.

    python3 indep_polar.py            # self-test on the definitions
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------------------
# 1. The storage map q_p(x) of equation (2) and the hardware grids it should reproduce
# ---------------------------------------------------------------------------------------
def qbits(x, p):
    """Round-to-nearest-even to p significant bits, exponent unlimited: q_p of (2)."""
    x = np.asarray(x, dtype=float)
    m, e = np.frexp(x)
    scale = float(2 ** (p - 1))
    return np.ldexp(np.rint(m * scale) / scale, e)


def hardware(x, name):
    """Cast to a real hardware grid in its normal range (ml_dtypes for the 8- and 4-bit
    formats, NumPy for the two binary16 formats)."""
    import ml_dtypes
    x = np.asarray(x, dtype=float)
    table = {
        "bfloat16": ml_dtypes.bfloat16,
        "float16": np.float16,
        "float32": np.float32,
        "e4m3": ml_dtypes.float8_e4m3fn,
        "e5m2": ml_dtypes.float8_e5m2,
        "e2m1": ml_dtypes.float4_e2m1fn,
    }
    return x.astype(table[name]).astype(float)


FORMAT = {  # normal range and p-index of each grid
    "e2m1": dict(p=3, lo=1.0, hi=5.9),
    "e5m2": dict(p=4, lo=2.0 ** -14, hi=57344.0),
    "e4m3": dict(p=5, lo=2.0 ** -6, hi=448.0),
    "bfloat16": dict(p=9, lo=2.0 ** -126, hi=2.0 ** 127),
    "float16": dict(p=12, lo=2.0 ** -14, hi=65504.0),
    "float32": dict(p=25, lo=2.0 ** -126, hi=2.0 ** 128),
}


def check_formats(n_sample=200000, seed=0):
    """Pointwise comparison of q_p with each hardware grid, and the cast rms."""
    rs = np.random.RandomState(seed)
    out = {"samples_per_format": n_sample}
    for name, f in FORMAT.items():
        u = rs.uniform(np.log(f["lo"]), np.log(f["hi"]), n_sample)
        x = np.exp(u)
        q = qbits(x, f["p"])
        hw = hardware(x, name)
        rel = np.abs(q - hw) / np.abs(hw)
        out[name] = dict(
            p=f["p"], max_rel=float(rel.max()), n_mismatch=int((rel > 0).sum()),
            frac_exact=float(np.mean(rel == 0)),
        )
    # the grid just below E2M1 in index, for contrast
    u = rs.uniform(np.log(1.0), np.log(5.9), n_sample)
    x = np.exp(u)
    out["e2m1_minus_one_index"] = float(np.mean(np.abs(qbits(x, 2) - hardware(x, "e2m1")) == 0))

    # rms of the relative cast error against u/sqrt(3), u = 2^-p
    cast = {}
    for p in (4, 5, 8, 11):
        x = np.exp(rs.uniform(np.log(2.0 ** -20), 0.0, 400000))
        rel = (x - qbits(x, p)) / x
        uu = 2.0 ** -p
        cast["p%d" % p] = dict(
            rms_over_u_root3=float(np.sqrt(np.mean(rel ** 2)) / (uu / math.sqrt(3.0))),
            max_rel_over_2mpp=float(np.max(np.abs(rel)) / 2.0 ** (1 - p)),
            u_root3=uu / math.sqrt(3.0),
        )
    out["cast_rms"] = cast
    out["cast_rms_closed_form"] = float(math.sqrt(3.0 / (2.0 * math.log(2.0))))
    return out


# ---------------------------------------------------------------------------------------
# 2. The reference design: a minimax quintic on the current window, greedily iterated
# ---------------------------------------------------------------------------------------
def minimax_quintic(lo, hi, tol=1e-15, n_grid=4001):
    """Minimax odd quintic p(x) = ax + bx^3 + cx^5 for the target 1 on [lo, hi].

    Equioscillation at four points (lo, q, r, hi) with alternating sign, q and r the
    interior extrema of p - 1; the exchange is the classical one and it is iterated to
    convergence.  Returns (a, b, c, E) with E the achieved max error on a dense grid.
    """
    if 1.0 - 5e-6 <= lo / hi:            # window collapsed: Hermite/Pade at the edge
        u = hi
        return 15.0 / 8.0 / u, -10.0 / 8.0 / u ** 3, 3.0 / 8.0 / u ** 5, 0.0
    q, r = 0.25 * lo + 0.75 * hi, 0.75 * lo + 0.25 * hi
    E = np.inf
    for _ in range(200):
        prev = E
        A = np.array([[lo, lo ** 3, lo ** 5, 1.0],
                      [q, q ** 3, q ** 5, -1.0],
                      [r, r ** 3, r ** 5, 1.0],
                      [hi, hi ** 3, hi ** 5, -1.0]])
        a, b, c, E = np.linalg.solve(A, np.ones(4))
        # the interior extrema of p - 1 are the roots of p' = a + 3b x^2 + 5c x^4
        disc = 9.0 * b * b - 20.0 * a * c
        if disc <= 0 or c == 0:
            break
        root = np.sqrt(disc)
        cand = np.sqrt(np.maximum(0.0, (-3.0 * b + np.array([-1.0, 1.0]) * root) / (10.0 * c)))
        cand = np.sort(cand)
        if not (lo < cand[0] < cand[1] < hi):
            break
        q, r = float(cand[0]), float(cand[1])
        if abs(prev - E) <= tol:
            break
    xs = np.linspace(lo, hi, n_grid)
    err = np.max(np.abs(a * xs + b * xs ** 3 + c * xs ** 5 - 1.0))
    return float(a), float(b), float(c), float(err)


def reference_design(l0, K, cushion=0.02, safety=1.01):
    """The reference design of Section 2 and the design window of each round."""
    l, u = float(l0), 1.0
    coefs, windows = [], []
    for t in range(K):
        lo = max(l, cushion * u)
        a, b, c, _ = minimax_quintic(lo, u)
        if cushion * u > l:                       # rescale so the two edges average to 1
            pl = a * l + b * l ** 3 + c * l ** 5
            pu = a * u + b * u ** 3 + c * u ** 5
            r = 2.0 / (pl + pu)
            a, b, c = a * r, b * r, c * r
        if t < K - 1:                             # safety factor on every step but the last
            a, b, c = a / safety, b / safety ** 3, c / safety ** 5
        coefs.append((a, b, c))
        windows.append((lo, u))
        l = a * l + b * l ** 3 + c * l ** 5
        u = 2.0 - l
    return coefs, windows


def orbit(coefs, x):
    x = np.asarray(x, dtype=float)
    traj = [x.copy()]
    for a, b, c in coefs:
        x = a * x + b * x ** 3 + c * x ** 5
        traj.append(x.copy())
    return traj


def exact_error(coefs, l0, n_grid=4001):
    grid = np.logspace(math.log10(l0), 0.0, n_grid)
    return float(np.max(np.abs(orbit(coefs, grid)[-1] - 1.0)))


def sensitivity_curve(coefs, l0, n_grid=4001):
    """S(t) for every prefix (equation (4)), by the forward-mode recursion."""
    grid = np.logspace(math.log10(l0), 0.0, n_grid)
    traj = orbit(coefs, grid)
    running = np.zeros(n_grid)
    curve = []
    for t, (a, b, c) in enumerate(coefs, start=1):
        d = np.abs(a + 3.0 * b * traj[t - 1] ** 2 + 5.0 * c * traj[t - 1] ** 4)
        running = np.maximum(running * d, d)
        curve.append(float(running.max()))
    return curve


def sbar(curve):
    best, out = 0.0, []
    for s in curve:
        best = max(best, s)
        out.append(best)
    return out


# ---------------------------------------------------------------------------------------
# 3. The kernel of (1) in the storage model, and the polar factor
# ---------------------------------------------------------------------------------------
def polar(A):
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    return U @ Vt


def kernel(A, coefs, p):
    X = qbits(A, p)
    for a, b, c in coefs:
        G = X @ X.T
        Bm = qbits(b * G + c * (G @ G), p)
        X = qbits(a * X + Bm @ X, p)
    return X


def spectral_norm(D):
    return float(np.linalg.svd(D, compute_uv=False)[0])


def make_matrix(d, ell, seed, kind="logspace"):
    """M = Q1 diag(s) Q2^T with s_max = 1 and s_min = ell; returns M and polar(M)."""
    rs = np.random.RandomState(seed)
    Q1 = np.linalg.qr(rs.randn(d, d))[0]
    Q2 = np.linalg.qr(rs.randn(d, d))[0]
    if kind == "logspace":
        s = np.logspace(0.0, math.log10(ell), d)
    elif kind == "plateau":
        s = np.ones(d)
        s[d // 2:] = ell
    else:
        raise ValueError(kind)
    M = (Q1 * s) @ Q2.T
    return M, Q1 @ Q2.T


def floor_measured(M, ref, coefs, p):
    X = kernel(M, coefs, p)
    return spectral_norm(polar(X) - ref)


# ---------------------------------------------------------------------------------------
# 4. The two-term formula of Theorem 1 (for the perturbation checks)
# ---------------------------------------------------------------------------------------
def first_order(M, E):
    """The right-hand side of (4): the two-term first-order response of the polar factor."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    V = Vt.T
    F = U.T @ E @ V
    W = 1.0 / (s[:, None] + s[None, :])
    t1 = U @ (W * (F - F.T)) @ V.T
    t2 = E @ np.linalg.pinv(np.sqrt(M.T @ M)) if False else None
    # (I - U U^T) E (M^T M)^{-1/2}
    Minv = (V / s) @ V.T                    # (M^T M)^{-1/2}
    t2 = (E - U @ (U.T @ E)) @ Minv
    return t1 + t2, t1, t2


if __name__ == "__main__":
    l0, K = 1e-3, 6
    co, win = reference_design(l0, K)
    curve = sensitivity_curve(co, l0)
    print("design at ell=1e-3, K=6")
    print("  windows   :", [(round(a, 5), round(b, 5)) for a, b in win])
    print("  E_K       : %.4e" % exact_error(co, l0))
    print("  S(t)      :", ["%.4g" % v for v in curve])
    print("  Sbar(K)   : %.4g" % max(curve))
    co7, _ = reference_design(1e-3, 7)
    c7 = sensitivity_curve(co7, 1e-3)
    print("  K=7 curve :", ["%.4g" % v for v in c7])
    print("  terminal  : %.4g" % c7[-1])
    M, ref = make_matrix(64, 1e-3, 0)
    print("  floor q8 K=6: %.4f" % floor_measured(M, ref, co, 8))
