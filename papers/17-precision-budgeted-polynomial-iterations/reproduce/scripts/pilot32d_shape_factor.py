#!/usr/bin/env python3
"""
Pilot 32d - the shape factor of Empirical law 1, evaluated on the pilot32 cells.

Pilot 32 measures the two-term law err ~ E_K + c u Sbar on square and on rectangular
spectra and finds that the scalar law is optimistic on rectangular shapes (pilot32b:
implied c 0.331 rectangular against 0.173 square).  The prescription adopted on 2026-12-09
adds one measured shape factor to the law,

    err ~ E_K + c u Sbar (1 + lam * 1[m > n]),

leaving c = 0.142 for square shapes and lam = ratio - 1, where ratio is the
rectangular/square ratio of the implied constants measured in pilot32b.  This script
takes the floor-dominated cells of pilot32 (the stratum defined in pilot32b_analyze.py,
123 cells), multiplies the prediction of the rectangular cells by (1 + lam), and reports
the coverage of the amended law.  It reads pilot32_results.json and
pilot32b_analysis.json and writes nothing else.

Usage
    python3 pilot32d_shape_factor.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "pilot32_results.json")
B = os.path.join(HERE, "pilot32b_analysis.json")
OUT = os.path.join(HERE, "pilot32d_analysis.json")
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


def stats(ratios):
    a = np.array(ratios, float)
    if a.size == 0:
        return None
    return dict(
        cells=int(a.size),
        median=float(np.median(a)),
        min=float(a.min()),
        max=float(a.max()),
        within_1_6=float(np.mean((a >= 1 / 1.6) & (a <= 1.6))),
        within_2=float(np.mean((a >= 0.5) & (a <= 2.0))),
    )


def main():
    R = json.load(open(SRC))
    Bs = json.load(open(B))
    lam = Bs["transfer"]["ratio_rect_over_square"] - 1.0
    cells = R["cells"]
    floor = []
    for r in cells:
        if classify(r) != "floor":
            continue
        f = 1.0 + lam if r["m"] > r["n"] else 1.0
        floor.append(dict(rect=r["m"] > r["n"], m=r["m"], n=r["n"],
                          pred_amended=r["pred"] * f, meas=r["err"],
                          ratio_amended=r["pred"] * f / r["err"],
                          ratio_published=r["pred_over_meas"]))
    sq = [d for d in floor if not d["rect"]]
    rc = [d for d in floor if d["rect"]]
    out = dict(
        lam=lam,
        c=C,
        n_floor=len(floor),
        amended=dict(all=stats([d["ratio_amended"] for d in floor]),
                     square=stats([d["ratio_amended"] for d in sq]),
                     rectangular=stats([d["ratio_amended"] for d in rc])),
        published=dict(all=stats([d["ratio_published"] for d in floor]),
                       square=stats([d["ratio_published"] for d in sq]),
                       rectangular=stats([d["ratio_published"] for d in rc])),
        implied_c_rect_over_square=Bs["transfer"]["ratio_rect_over_square"],
    )
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    os.replace(tmp, OUT)
    print(f"lambda = {lam:.4f}")
    for k in ("square", "rectangular", "all"):
        a = out["amended"][k]
        p = out["published"][k]
        print(f"{k:<12s} {a['cells']:4d} amended med {a['median']:.3f} "
              f"[{a['min']:.3f},{a['max']:.3f}] in1.6 {a['within_1_6']:.3f} | "
              f"published med {p['median']:.3f} in1.6 {p['within_1_6']:.3f}")


if __name__ == "__main__":
    main()
