"""Check 3 of Appendix J: the design, the sensitivity curve, and the floor of the kernel.

  (a) the reference design from my own Remez exchange, its window, E_K and S(t)
  (b) the floor of the kernel at d = 64, ell = 1e-3, in the paper's grids and in two
      hardware grids
  (c) the two-term law evaluated with my own E_K and Sbar(K)

    python3 check_design_floor.py  ->  results_design.json
"""
import json
import math
import os

import numpy as np

import indep_polar as ip

out = {}

# --------------------------------------------------------------------------- (a) the design
design = {}
for l0, K in ((1e-3, 7), (1e-2, 6), (1e-3, 6)):
    co, win = ip.reference_design(l0, K)
    curve = ip.sensitivity_curve(co, l0)
    design["l%g_K%d" % (l0, K)] = dict(
        ell=l0, K=K,
        windows=[[float(a), float(b)] for a, b in win],
        upper_edges=[float(b) for a, b in win],
        coefficients=[[float(v) for v in c] for c in co],
        E_K=ip.exact_error(co, l0),
        S=[float(v) for v in curve],
        Sbar=[float(v) for v in ip.sbar(curve)],
        peak=float(max(curve)),
        peak_at=int(np.argmax(curve)) + 1,
        terminal=float(curve[-1]),
    )
out["design"] = design

# --------------------------------------------------------------------------- (b) the floors
def cast_hw(name):
    return lambda x: ip.hardware(x, name)


def kernel_output(M, co, cast):
    X = cast(M)
    for a, b, c in co:
        G = X @ X.T
        Bm = cast(b * G + c * (G @ G))
        X = cast(a * X + Bm @ X)
    return X


def kernel_floor(M, ref, co, cast):
    """Total error ||X_K - UV^T||_2 and the subspace part ||polar(X_K) - UV^T||_2."""
    X = kernel_output(M, co, cast)
    return (ip.spectral_norm(X - ref),
            ip.spectral_norm(ip.polar(X) - ref))


co6, _ = ip.reference_design(1e-3, 6)
co5, _ = ip.reference_design(1e-3, 5)
co7, _ = ip.reference_design(1e-3, 7)

rows = []
for name, co, p, n_mat, cast in (
    ("q8, K=5", co5, 8, 6, lambda x: ip.qbits(x, 8)),
    ("q8, K=6", co6, 8, 6, lambda x: ip.qbits(x, 8)),
    ("q8 on the q9 matrices, K=6", co6, 8, 4, lambda x: ip.qbits(x, 8)),
    ("q8, K=7", co7, 8, 6, lambda x: ip.qbits(x, 8)),
    ("q11, K=6", co6, 11, 6, lambda x: ip.qbits(x, 11)),
    ("q9, K=6", co6, 9, 4, lambda x: ip.qbits(x, 9)),
    ("hardware bf16, K=6", co6, 9, 4, cast_hw("bfloat16")),
    ("q5, K=6", co6, 5, 4, lambda x: ip.qbits(x, 5)),
    ("hardware E4M3, K=6", co6, 5, 4, cast_hw("e4m3")),
):
    vals = []
    subs = []
    for seed in range(n_mat):
        M, ref = ip.make_matrix(64, 1e-3, seed)
        e, s = kernel_floor(M, ref, co, cast)
        vals.append(e)
        subs.append(s)
    rows.append(dict(name=name, p=p, matrices=n_mat,
                     median=float(np.median(vals)),
                     min=float(min(vals)), max=float(max(vals)),
                     sub_median=float(np.median(subs)),
                     sub_min=float(min(subs)), sub_max=float(max(subs)),
                     values=[float(v) for v in vals]))
out["floors"] = rows

# the hardware bf16 cast must reproduce q9 bit for bit
M, ref = ip.make_matrix(64, 1e-3, 0)
x = ip.qbits(M, 9)
out["bf16_equals_q9"] = dict(
    max_abs_diff=float(np.max(np.abs(ip.hardware(M, "bfloat16") - x))))

# --------------------------------------------------------------------------- (c) the law
EK6 = design["l0.001_K6"]["E_K"]
SB6 = design["l0.001_K6"]["Sbar"][-1]
law = {"c": 0.142, "E_K": EK6, "Sbar6": SB6, "rows": []}
for K, co, row_key, term_key in ((5, co5, "q8, K=5", None),
                                 (6, co6, "q8, K=6", None),
                                 (7, co7, "q8, K=7", None)):
    d = design["l0.001_K%d" % K] if "l0.001_K%d" % K in design else None
    if d is None:
        co_, _ = ip.reference_design(1e-3, K)
        EK = ip.exact_error(co_, 1e-3)
        curve = ip.sensitivity_curve(co_, 1e-3)
    else:
        EK, curve = d["E_K"], d["S"]
    sbar_k = max(curve)
    pred = EK + 0.142 * 2.0 ** -8 * sbar_k
    term = EK + 0.142 * 2.0 ** -8 * max(1.0, curve[-1])
    meas = [r for r in rows if r["name"] == row_key][0]["median"]
    law["rows"].append(dict(K=K, E_K=EK, Sbar=sbar_k, predicted=float(pred),
                            measured=float(meas), ratio=float(pred / meas),
                            terminal_predicted=float(term),
                            terminal_ratio=float(term / meas)))
out["law"] = law

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_design.json")
with open(path, "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)

for key in ("l0.001_K7", "l0.001_K6", "l0.01_K6"):
    d = design[key]
    print("%s: S(t) = %s" % (key, ["%.4g" % v for v in d["S"]]))
    print("   Sbar(6) = %.4g  E_K = %.3e  peak %.4g at t = %d  edges %s"
          % (d["Sbar"][min(5, len(d["Sbar"]) - 1)], d["E_K"], d["peak"], d["peak_at"],
             ["%.2f" % v for v in d["upper_edges"]]))
print("\nerror at d = 64, ell = 1e-3 (median [min, max]), total / subspace")
for r in rows:
    print("  %-32s %.4f [%.4f, %.4f]   sub %.4f [%.4f, %.4f]  over %d matrices"
          % (r["name"], r["median"], r["min"], r["max"], r["sub_median"],
             r["sub_min"], r["sub_max"], r["matrices"]))
print("bf16 == q9: max |difference| = %.1e" % out["bf16_equals_q9"]["max_abs_diff"])
print("\ntwo-term law at p = 8 with my E_K and Sbar")
for r in law["rows"]:
    print("  K=%d  E_K %.3e  Sbar %.4g  predicted %.3f  measured %.3f  ratio %.2f"
          % (r["K"], r["E_K"], r["Sbar"], r["predicted"], r["measured"], r["ratio"]))
    print("        terminal-value variant %.1e (ratio %.3f)"
          % (r["terminal_predicted"], r["terminal_ratio"]))
print("wrote", path)
