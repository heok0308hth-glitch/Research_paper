import json, numpy as np
from scipy.optimize import minimize
from kernel import q, hw_round
rng = np.random.default_rng(3)
out = {}
x = np.exp(rng.uniform(np.log(1.0), np.log(5.9), 200000))
out["E2M1_normal_range_match"] = {p: float(np.mean(q(x, p) == hw_round(x, "E2M1"))) for p in [2, 3]}
# sup of ||Q skew(F) + P||_2 / ||Q F + P||_2 over E, m=2n (orthonormal Q): first-order constant
def neg(v, m, n):
    E = v.reshape(m, n); F = E[:n]; P = E[n:]
    D = np.vstack([(F - F.T) / 2, P])
    return -np.linalg.norm(D, 2) / np.linalg.norm(E, 2)
best = {}
for (m, n) in [(4, 2), (6, 3), (8, 4)]:
    b = 0
    for t in range(40):
        r = minimize(neg, rng.standard_normal(m * n), args=(m, n), method="Nelder-Mead",
                     options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-12})
        b = max(b, -r.fun)
    best[f"{m}x{n}"] = float(b)
out["rect_first_order_sup_search"] = best
print(json.dumps(out, indent=1)); json.dump(out, open("out_extra.json", "w"), indent=1)
