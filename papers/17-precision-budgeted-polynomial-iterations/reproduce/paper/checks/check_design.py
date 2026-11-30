"""Re-implementation of the design and of the kernel floor; native-format kernels."""
import json, numpy as np
from kernel import design, sensitivity, logspace_matrix, run_kernel, q, hw_round, polar
out = {}
d7 = design(1e-3, 7)
out["design_ell1e-3_K7"] = [list(map(float, c)) for c in d7]
S7 = sensitivity(d7, 1e-3)
out["S_prefixes_ell1e-3_K7"] = S7.tolist()
d6 = design(1e-3, 6)
S6 = sensitivity(d6, 1e-3)
out["S_prefixes_ell1e-3_K6"] = S6.tolist()
out["Sbar_6"] = float(S6.max())
d2 = design(1e-2, 6)
S2 = sensitivity(d2, 1e-2)
out["S_prefixes_ell1e-2_K6"] = S2.tolist()
# exact error E_K on [ell,1]
def EK(des, ell):
    x = np.geomspace(ell, 1, 20000)
    for (a, b, c) in des: x = a * x + b * x ** 3 + c * x ** 5
    return float(np.max(np.abs(x - 1)))
out["E6_ell1e-3"] = EK(d6, 1e-3)
# design upper edges at ell = 1e-2 (image of [ell,1] under each prefix)
x = np.geomspace(1e-2, 1, 20000); edges = [1.0]
for co in design(1e-2, 6):
    x = co[0] * x + co[1] * x ** 3 + co[2] * x ** 5; edges.append(float(x.max()))
out["upper_edges_ell1e-2_K6"] = edges

# floors: d = 64, ell = 1e-3, K = 6; kernel q_p (float64 products) vs hardware rounding
rows = []
for seed in range(4):
    rng = np.random.default_rng(100 + seed)
    M, P = logspace_matrix(64, 1e-3, rng)
    for name, rnd in [("q8", lambda z: q(z, 8)), ("q9", lambda z: q(z, 9)),
                      ("bf16", lambda z: hw_round(z, "bf16")),
                      ("q5", lambda z: q(z, 5)), ("E4M3", lambda z: hw_round(z, "E4M3"))]:
        X = run_kernel(M, d6, rnd)
        Uq, _, Vqt = np.linalg.svd(X, full_matrices=False)
        rows.append({"seed": seed, "kernel": name,
                     "err": float(np.linalg.norm(X - P, 2)),
                     "suberr": float(np.linalg.norm(Uq @ Vqt - P, 2))})
out["floors_d64_ell1e-3_K6"] = rows
summ = {}
for k in ["q8", "q9", "bf16", "q5", "E4M3"]:
    v = [r["err"] for r in rows if r["kernel"] == k]
    summ[k] = {"median_err": float(np.median(v)), "min": float(min(v)), "max": float(max(v))}
out["floors_summary"] = summ
out["law_pred_p8"] = out["E6_ell1e-3"] + 0.142 * 2 ** -8 * out["Sbar_6"]
out["law_pred_p9"] = out["E6_ell1e-3"] + 0.142 * 2 ** -9 * out["Sbar_6"]
print(json.dumps({k: v for k, v in out.items() if k != "floors_d64_ell1e-3_K6"}, indent=1))
json.dump(out, open("out_design.json", "w"), indent=1)
