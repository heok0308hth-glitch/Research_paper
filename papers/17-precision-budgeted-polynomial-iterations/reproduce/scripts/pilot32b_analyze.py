#!/usr/bin/env python3
"""
Pilot 32b - the stratified reading of pilot32_results.json.

Pilot 32 measures the two-term law on square and rectangular spectra.  A raw median over
all its cells mixes three regimes that the law was never meant to cover, so this script
sorts the cells before any ratio is quoted:

  diverged     the kernel's output is not finite or its spectral error exceeds 1, i.e. the
               iterate has left the design window (p = 4 at small l, and the saturated
               p = 5 row of the reference cell).  Not a statement about the law.
  unconverged  E_K > 1e-2: the exact-arithmetic design has not converged at that (l, K), so
               the linearisation behind the law is invalid by construction.  This removes
               l = 1e-4 at K = 5, 6, where E_K is 0.78 and 0.39.
  exact        E_K > c u S_bar: the prediction is the truncation error, and the ratio then
               measures the difference between a supremum over [l, 1] and a maximum over
               the spectrum of one matrix, not the floor constant.
  floor        the remaining cells: E_K <= c u S_bar (the floor term dominates).

For the last group, and separately for square and rectangular shapes, it reports the
predicted/measured ratio of the published law, the implied constant (err - E_K)/(u S_bar),
and the mean of the cast's own spectral norm ||E||_2 / u, which is the quantity the law's
single scalar c must absorb if it is shape-free.  The last column repeats the ratio with
||E||_2 in place of u.

Output: pilot32b_analysis.json.  Input is read, never modified.

Usage
    python3 pilot32b_analyze.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "pilot32_results.json")
OUT = os.path.join(HERE, "pilot32b_analysis.json")
C = 0.142
EK_MAX = 1e-2


def classify(r):
    if not np.isfinite(r["err"]) or r["err"] > 1.0:
        return "diverged"
    if r["EK"] > EK_MAX:
        return "unconverged"
    if C * r["u"] * r["Sbar"] < r["EK"]:
        return "exact"
    return "floor"


def stats(rows):
    if not rows:
        return None
    pm = np.array([r["pred_over_meas"] for r in rows], float)
    r_impl = np.array([max(r["err"] - r["EK"], 0.0) / (r["u"] * r["Sbar"]) for r in rows], float)
    r_norm = np.array([max(r["err"] - r["EK"], 0.0) / (r["nE"] * r["Sbar"]) for r in rows], float)
    ne = np.array([r["nE"] / r["u"] for r in rows], float)
    return dict(
        cells=len(rows),
        pred_over_meas=dict(median=float(np.median(pm)), min=float(pm.min()), max=float(pm.max()),
                            within_1_6=float(np.mean((pm >= 1 / 1.6) & (pm <= 1.6))),
                            within_2=float(np.mean((pm >= 0.5) & (pm <= 2.0)))),
        implied_c=dict(median=float(np.median(r_impl)), p10=float(np.percentile(r_impl, 10)),
                       p90=float(np.percentile(r_impl, 90))),
        implied_c_over_norm=dict(median=float(np.median(r_norm)),
                                 p10=float(np.percentile(r_norm, 10)),
                                 p90=float(np.percentile(r_norm, 90))),
        cast_norm_over_u=dict(median=float(np.median(ne)), min=float(ne.min()), max=float(ne.max())))


def main():
    R = json.load(open(SRC))
    cells = R["cells"]
    for r in cells:
        r["stratum"] = classify(r)
    strata = {}
    for s in ("diverged", "unconverged", "exact", "floor"):
        rows = [r for r in cells if r["stratum"] == s]
        strata[s] = stats(rows)

    by_shape = {}
    for shape in sorted({(r["m"], r["n"]) for r in cells}):
        for s in ("floor", "exact", "diverged"):
            rows = [r for r in cells if (r["m"], r["n"]) == shape and r["stratum"] == s]
            if rows:
                by_shape.setdefault(f"{shape[0]}x{shape[1]}", {})[s] = stats(rows)

    floor = [r for r in cells if r["stratum"] == "floor"]
    sq = [r for r in floor if r["m"] == r["n"]]
    rc = [r for r in floor if r["m"] > r["n"]]
    s_sq, s_rc = stats(sq), stats(rc)
    transfer = dict(
        square_cells=len(sq), rectangular_cells=len(rc),
        pred_over_meas_square=s_sq["pred_over_meas"]["median"] if s_sq else None,
        pred_over_meas_rectangular=s_rc["pred_over_meas"]["median"] if s_rc else None,
        implied_c_square=s_sq["implied_c"]["median"] if s_sq else None,
        implied_c_rectangular=s_rc["implied_c"]["median"] if s_rc else None,
        ratio_rect_over_square=(s_rc["implied_c"]["median"] / s_sq["implied_c"]["median"])
        if (s_sq and s_rc) else None,
        norm_square=s_sq["cast_norm_over_u"]["median"] if s_sq else None,
        norm_rectangular=s_rc["cast_norm_over_u"]["median"] if s_rc else None)

    out = dict(c=C, ek_max=EK_MAX, n_cells=len(cells), strata=strata,
               by_shape=by_shape, transfer=transfer)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    os.replace(tmp, OUT)

    print(f"{'stratum':<12s} {'cells':>5s} {'pred/meas med':>13s} {'range':>16s} "
          f"{'in1.6':>6s} {'impl c':>8s} {'c/||E||':>8s} {'||E||/u':>8s}")
    for s, v in strata.items():
        if not v:
            continue
        print(f"{s:<12s} {v['cells']:5d} {v['pred_over_meas']['median']:13.3f} "
              f"{v['pred_over_meas']['min']:7.3f}-{v['pred_over_meas']['max']:<8.3f} "
              f"{v['pred_over_meas']['within_1_6']:6.2f} {v['implied_c']['median']:8.3f} "
              f"{v['implied_c_over_norm']['median']:8.3f} "
              f"{v['cast_norm_over_u']['median']:8.3f}")
    print("\nfloor-dominated, by shape")
    print(f"{'shape':<10s} {'cells':>5s} {'pred/meas':>10s} {'impl c':>8s} "
          f"{'c/||E||':>8s} {'||E||/u':>8s} {'in1.6':>6s}")
    for sh, d in by_shape.items():
        v = d.get("floor")
        if not v:
            continue
        print(f"{sh:<10s} {v['cells']:5d} {v['pred_over_meas']['median']:10.3f} "
              f"{v['implied_c']['median']:8.3f} {v['implied_c_over_norm']['median']:8.3f} "
              f"{v['cast_norm_over_u']['median']:8.3f} {v['pred_over_meas']['within_1_6']:6.2f}")
    print("\ntransfer:", json.dumps(transfer, indent=1))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
