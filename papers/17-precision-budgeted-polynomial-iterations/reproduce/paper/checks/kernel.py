"""Shared pieces: the storage kernel q_p as printed in the manuscript, hardware
roundings via ml_dtypes, a Polar-Express-style design generator, and the
orbit sensitivity S(K)."""
import numpy as np
import ml_dtypes as mld

def q(x, p):
    """q(x,p) = ldexp(round(mant(x) 2^(p-1)) 2^(1-p), exp(x)), mant from frexp in [0.5,1)."""
    m, e = np.frexp(x)
    return np.ldexp(np.round(m * 2.0 ** (p - 1)) * 2.0 ** (1 - p), e)

HW = {
    "E2M1": mld.float4_e2m1fn,
    "E5M2": mld.float8_e5m2,
    "E4M3": mld.float8_e4m3fn,
    "bf16": mld.bfloat16,
    "fp16": np.float16,
}

def hw_round(x, name):
    """Round float64 -> format -> float64 (single rounding, round-to-nearest-even)."""
    if name == "fp32":
        return x.astype(np.float32).astype(np.float64)
    return x.astype(HW[name]).astype(np.float64)

# ---------------- design generator (greedy minimax odd quintics) -------------
def optimal_quintic(l, u, iters=100):
    """Odd quintic a x + b x^3 + c x^5 minimising max_[l,u] |1 - p| (Remez)."""
    if u - l < 1e-6 * u:                  # degenerate window: osculating Newton-type step
        return 15 / 8, -10 / 8, 3 / 8
    q1, q2 = l + (u - l) / 4.0, l + 3.0 * (u - l) / 4.0
    for _ in range(iters):
        xs = np.array([l, q1, q2, u])
        sg = np.array([1.0, -1.0, 1.0, -1.0])        # p(x_i) + sg_i E = 1
        A = np.stack([xs, xs ** 3, xs ** 5, sg], axis=1)
        try:
            a, b, c, E = np.linalg.solve(A, np.ones(4))
        except np.linalg.LinAlgError:
            return 15 / 8, -10 / 8, 3 / 8
        disc = (3 * b) ** 2 - 4 * (5 * c) * a
        if disc <= 0:
            break
        ys = np.sort([(-3 * b - np.sqrt(disc)) / (10 * c), (-3 * b + np.sqrt(disc)) / (10 * c)])
        if ys[0] <= 0:
            break
        n1, n2 = np.sqrt(ys)
        n1, n2 = min(max(n1, l), u), min(max(n2, l), u)
        if abs(n1 - q1) + abs(n2 - q2) < 1e-15:
            q1, q2 = n1, n2
            break
        q1, q2 = n1, n2
    return a, b, c

def design(ell, K, cushion=0.02, safety=1.01):
    """Greedy design on [ell,1]; safety factor on all steps except the last."""
    l, u, co = ell, 1.0, []
    for _ in range(K):
        a, b, c = optimal_quintic(max(l, cushion * u), u)
        pl = a * l + b * l ** 3 + c * l ** 5
        pu = a * u + b * u ** 3 + c * u ** 5
        r = 2.0 / (pl + pu)
        a, b, c = a * r, b * r, c * r
        co.append((a, b, c))
        l = a * l + b * l ** 3 + c * l ** 5
        u = 2.0 - l
    out = [(a / safety, b / safety ** 3, c / safety ** 5) for (a, b, c) in co[:-1]] + [co[-1]]
    return out

def p_eval(co, x):
    a, b, c = co
    return a * x + b * x ** 3 + c * x ** 5

def dp_eval(co, x):
    a, b, c = co
    return a + 3 * b * x ** 2 + 5 * c * x ** 4

def sensitivity(des, ell, npts=400):
    """S(t) for every prefix t of the design, following eq. (2)."""
    sig = np.geomspace(ell, 1.0, npts)
    xs = [sig]
    for co in des:
        xs.append(p_eval(co, xs[-1]))
    S = []
    for K in range(1, len(des) + 1):
        d = np.stack([np.abs(dp_eval(des[l], xs[l])) for l in range(K)])  # l = 0..K-1
        best = np.zeros_like(sig)
        prod = np.ones_like(sig)
        for j in range(K - 1, -1, -1):     # suffix products prod_{l=j}^{K-1}
            prod = prod * d[j]
            best = np.maximum(best, prod)
        S.append(best.max())
    return np.array(S)

def polar(M):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt

def logspace_matrix(d, ell, rng, n=None):
    n = d if n is None else n
    U, _ = np.linalg.qr(rng.standard_normal((d, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.geomspace(1.0, ell, n)
    return (U * s) @ V.T, U @ V.T

def run_kernel(M, des, rnd):
    """Storage-model step of the manuscript: A = X X^T (exact), B = rnd(bA + cA^2),
    X <- rnd(aX + BX); input cast X0 = rnd(M/||M||_2)."""
    X = rnd(M / np.linalg.norm(M, 2))
    for (a, b, c) in des:
        A = X @ X.T
        B = rnd(b * A + c * (A @ A))
        X = rnd(a * X + B @ X)
    return X
