#!/usr/bin/env python3
"""
Pilot 32c - which channel of Theorem 1 makes the floor larger on rectangular matrices?

Pilot 32 measures that the two-term law with the published c = 0.142 under-predicts the floor
on rectangular (m > n) matrices by a median factor of about 2.3, while it is accurate to
about 1.2x on square ones.  Theorem 1 says where a shape dependence can come from: the first
term lives inside range(U) and exists for every shape, and the second, (I - UU^T) E (M^T M)^-1/2,
vanishes identically when M is square and is not damped at all when it is not, which is why
Proposition 1 carries 1 for square and sqrt(2) for rectangular matrices.

This script evaluates both terms on the actual cast perturbation of the cells pilot 32
measured, and asks the only question that separates a theory failure from a calibration
failure: does the two-term first-order formula reproduce the measured subspace error on the
rectangular cells, with no fitted constant at all?

  term1      U (W o (F - F^T)) V^T          with F = U^T E V, W_ij = 1/(sigma_i + sigma_j)
  term2      (I - U U^T) E (M^T M)^-1/2
  first      ||term1||_2, ||term1 + term2||_2, both to first order in E
  measured   ||polar(X_K) - polar(M)||_2 at the same cell

A ratio near one for "first" on both shapes means the proved formula is shape-correct and
only the scalar law (which sees the design through S_bar and nothing else) is not.  A ratio
that stays near 2.3 on rectangles would mean the floor is not first order in the cast at
these sizes, which would contradict Observation 1 and is worth knowing before submission.

Cells are the floor-dominated ones of pilot 32 (the strata of pilot 32b); nothing is refitted.

Usage
    OMP_NUM_THREADS=1 python3 pilot32c_inrange_outrange.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pilot7_pert_aware_design import pe_coeffs, mat_run, q  # noqa: E402
from pilot32_law_rectangular import make_rect, polar_of  # noqa: E402
from pilot32b_analyze import classify  # noqa: E402

SRC = os.path.join(HERE, "pilot32_results.json")
OUT = os.path.join(HERE, "pilot32c_results.json")


def terms(co, M, p):
    """The two terms of Theorem 1 at the input cast, and the measured subspace error."""
    nrm = np.linalg.norm(M, 2)
    X0 = M / nrm
    E = q(X0, p) - X0
    U, s, Vt = np.linalg.svd(X0, full_matrices=False)
    V = Vt.T
    F = U.T @ E @ V
    W = 1.0 / (s[:, None] + s[None, :])
    t1 = U @ ((W * (F - F.T)) @ V.T)
    Minv = (V / s) @ V.T                       # (M^T M)^-1/2, M normalized so this is exact
    t2 = (np.eye(X0.shape[0]) - U @ U.T) @ E @ Minv
    full = t1 + t2
    with np.errstate(over="ignore", invalid="ignore"):
        X = mat_run(co, M, p)
        sub = float(np.linalg.norm(polar_of(X) - polar_of(X0), 2))
    return dict(term1=float(np.linalg.norm(t1, 2)), term2=float(np.linalg.norm(t2, 2)),
                first=float(np.linalg.norm(full, 2)),
                first_inrange=float(np.linalg.norm(t1, 2)), measured=sub,
                nE=float(np.linalg.norm(E, 2)), ell=float(s[-1]),
                sig_ratio=float(s[0] / s[-1]))


def main():
    R = json.load(open(SRC))
    cells = [c for c in R["cells"] if classify(c) == "floor"]
    cache = {}
    rows = []
    for c in cells:
        M, _ = make_rect(c["m"], c["n"], c["L"], c["seed"])
        key = (c["L"], c["K"])
        if key not in cache:
            cache[key] = pe_coeffs(c["L"], c["K"], 0.02, 1.01)[0]
        r = terms(cache[key], M, c["p"])
        r.update(m=c["m"], n=c["n"], L=c["L"], p=c["p"], K=c["K"], seed=c["seed"])
        r["ratio_first"] = r["first"] / r["measured"] if r["measured"] > 0 else float("inf")
        r["ratio_term1"] = r["term1"] / r["measured"] if r["measured"] > 0 else float("inf")
        r["ratio_term2_over_term1"] = r["term2"] / r["term1"] if r["term1"] > 0 else float("inf")
        r["rect"] = c["m"] > c["n"]
        rows.append(r)

    def agg(sel, label):
        v = [r for r in rows if sel(r)]
        if not v:
            return None
        f = np.array([r["ratio_first"] for r in v])
        t = np.array([r["ratio_term1"] for r in v])
        d = np.array([r["ratio_term2_over_term1"] for r in v])
        return dict(label=label, cells=len(v), first_median=float(np.median(f)),
                    first_min=float(f.min()), first_max=float(f.max()),
                    first_within_10pct=float(np.mean(np.abs(f - 1) <= 0.10)),
                    term1_median=float(np.median(t)), term2_over_term1_median=float(np.median(d)))

    summary = dict(
        all=agg(lambda r: True, "all"),
        square=agg(lambda r: not r["rect"], "square"),
        rectangular=agg(lambda r: r["rect"], "rectangular"),
        rect128x32=agg(lambda r: (r["m"], r["n"]) == (128, 32), "128x32"),
        rect128x64=agg(lambda r: (r["m"], r["n"]) == (128, 64), "128x64"),
        rect256x64=agg(lambda r: (r["m"], r["n"]) == (256, 64), "256x64"),
        rect256x128=agg(lambda r: (r["m"], r["n"]) == (256, 128), "256x128"),
        square64=agg(lambda r: (r["m"], r["n"]) == (64, 64), "64x64"),
        square128=agg(lambda r: (r["m"], r["n"]) == (128, 128), "128x128"))
    out = dict(design=dict(terms="Theorem 1 at the input cast, no fitted constant",
                           cells="floor-dominated cells of pilot32"),
               summary=summary, rows=rows)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    os.replace(tmp, OUT)

    print(f"{'group':<11s} {'cells':>5s} {'first/meas':>11s} {'range':>17s} "
          f"{'within10%':>9s} {'term1/meas':>10s} {'term2/term1':>11s}")
    for k, v in summary.items():
        if not v:
            continue
        print(f"{v['label']:<11s} {v['cells']:5d} {v['first_median']:11.3f} "
              f"{v['first_min']:7.3f}-{v['first_max']:<9.3f} {v['first_within_10pct']:9.2f} "
              f"{v['term1_median']:10.3f} {v['term2_over_term1_median']:11.3f}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
