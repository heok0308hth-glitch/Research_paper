#!/usr/bin/env python3
"""
Pilot 32 - does the two-term law transfer from square to rectangular matrices?

Every synthetic cell that calibrated and validated the law err ~ E_K + 0.142 u S_bar(K)
has a square momentum: the family of Section 6.1 is d x d with d in {32, 64, 128}.  The
matrices Muon actually orthogonalizes are rectangular (128 x 32 in the MLP replay of
Section 6.3, 128 x 128 and 344 x 128 inside the Transformer), and the one place where
rectangles enter the law is a table of 500 real momenta at three precisions.

That leaves one question a reviewer can ask of the central calibrated claim: is the
constant 0.142 a property of the precision and the spectrum, or a property of the square
shape on which it was fitted?  Theorem 1 answers the same question for the proved bound:
the in-range term is not damped pair by pair, the out-of-range term is not damped at all,
and the two add in orthogonal column spaces, so the square constant 1 becomes sqrt(2) for
m > n (Proposition 1).

This script measures the calibrated counterpart.  For each shape, on the reference design
(cushion 0.02, safety 1.01) at K = 5 and K = 6, it records

  * the measured spectral error err = ||X_K - polar(M)||_2,
  * the exact-arithmetic error E_K and the prefix-maximal sensitivity S_bar(K),
  * the two-term prediction E_K + c u S_bar(K) with the published c = 0.142,
  * err / (u S_bar), the quantity whose median is c when the law holds,
  * the subspace error and the proved rectangular bound suberr <= sqrt(2) ||E||_2 / l
    with E the input cast, so the tightness of Proposition 1 is measured, not only the
    hand example of Remark 1.

Two shapes are square and serve as the control (the same generating code as the earlier
pilots, so the control cells must land on the published ratios); four are rectangular with
aspect ratios 2, 4 and 2, 4 again at 256 rows.  Two seeds per cell, so a cell is a shape,
an l, a p, a K and a seed.

The kernel is the published one: q_p keeps p-1 significant bits (u = 2^-p), products are
accumulated in float64, the cast and every step are rounded.  Nothing is fitted here; c is
read from the paper.  Output is pilot32_results.json, and no wall-clock value is written
into it, so the file is a function of the seeds alone.

Usage
    OMP_NUM_THREADS=1 python3 pilot32_law_rectangular.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pilot7_pert_aware_design import pe_coeffs, stats, mat_run, q  # noqa: E402

OUT = os.path.join(HERE, "pilot32_results.json")
C = 0.142
SHAPES = ((64, 64), (128, 128), (128, 32), (128, 64), (256, 64), (256, 128))
LS = (1e-2, 1e-3, 1e-4)
PS = (4, 5, 8, 11, 16)
KS = (5, 6)
SEEDS = (1, 2)
GRID = np.logspace(-4, 0, 1500)          # wide enough for l down to 1e-4


def make_rect(m, n, L, seed=1):
    """M = U Sigma V^T with Sigma log-uniform on [L, 1]; ref = polar(M) = U V^T."""
    rs = np.random.RandomState(seed)
    U, _ = np.linalg.qr(rs.randn(m, n))
    V, _ = np.linalg.qr(rs.randn(n, n))
    M = (U * np.logspace(0, np.log10(L), n)) @ V.T
    return M, U @ V.T


def polar_of(X):
    U, _, Vt = np.linalg.svd(X, full_matrices=False)
    return U @ Vt


def cell(m, n, L, p, K, seed, cache):
    M, ref = make_rect(m, n, L, seed)
    key = (L, K)
    if key not in cache:
        co, _ = pe_coeffs(L, K, 0.02, 1.01)
        grid = GRID[GRID >= L]
        cache[key] = (co, stats(co, grid, K))
    co, (EK, Sbar, Sterm) = cache[key]
    X0 = M / np.linalg.norm(M, 2)
    E = q(X0, p) - X0
    nE = float(np.linalg.norm(E, 2))
    ell = float(np.linalg.svd(X0, compute_uv=False)[-1])
    u = 2.0 ** -p
    rec = dict(m=m, n=n, L=L, p=p, K=K, seed=seed, u=u, EK=EK,
               Sbar=Sbar, Sterm=Sterm, nE=nE, ell=ell,
               bound_sq=nE / ell, bound_rect=np.sqrt(2.0) * nE / ell)
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            X = mat_run(co, M, p)
            err = float(np.linalg.norm(X - ref, 2))
            sub = float(np.linalg.norm(polar_of(X) - ref, 2)) if np.isfinite(err) else float("inf")
    except Exception:
        err, sub = float("inf"), float("inf")
    rec["err"] = err
    rec["suberr"] = sub
    rec["pred"] = EK + C * u * Sbar
    rec["pred_over_meas"] = rec["pred"] / err if np.isfinite(err) and err > 0 else float("inf")
    rec["err_over_uS"] = err / (u * Sbar) if np.isfinite(err) else float("inf")
    rec["sub_over_bound_rect"] = sub / rec["bound_rect"] if np.isfinite(sub) else float("inf")
    rec["sub_over_bound_sq"] = sub / rec["bound_sq"] if np.isfinite(sub) else float("inf")
    rec["rect"] = m > n
    return rec


def summarize(cells):
    out = {}
    for key, sel in (
        ("all", lambda r: True),
        ("square", lambda r: r["m"] == r["n"]),
        ("rectangular", lambda r: r["m"] > r["n"]),
    ):
        rows = [r for r in cells if sel(r) and np.isfinite(r["err"])]
        if not rows:
            continue
        pm = np.array([r["pred_over_meas"] for r in rows], float)
        es = np.array([r["err_over_uS"] for r in rows], float)
        sb = np.array([r["sub_over_bound_rect"] for r in rows], float)
        sq = np.array([r["sub_over_bound_sq"] for r in rows], float)
        out[key] = dict(
            cells=len(rows),
            pred_over_meas=dict(median=float(np.median(pm)), min=float(pm.min()),
                                max=float(pm.max()),
                                within_1_6=float(np.mean((pm >= 1 / 1.6) & (pm <= 1.6))),
                                within_2=float(np.mean((pm >= 0.5) & (pm <= 2.0)))),
            err_over_uS=dict(median=float(np.median(es)), p10=float(np.percentile(es, 10)),
                             p90=float(np.percentile(es, 90))),
            sub_over_bound_rect=dict(median=float(np.median(sb)), max=float(sb.max()),
                                     frac_within=float(np.mean(sb <= 1.0))),
            sub_over_bound_sq=dict(median=float(np.median(sq)), max=float(sq.max()),
                                   frac_within=float(np.mean(sq <= 1.0))))
    by_shape = {}
    for (m, n) in SHAPES:
        rows = [r for r in cells if r["m"] == m and r["n"] == n and np.isfinite(r["err"])]
        if not rows:
            continue
        pm = np.array([r["pred_over_meas"] for r in rows], float)
        es = np.array([r["err_over_uS"] for r in rows], float)
        sb = np.array([r["sub_over_bound_rect"] for r in rows], float)
        by_shape[f"{m}x{n}"] = dict(
            cells=len(rows), pred_over_meas_median=float(np.median(pm)),
            pred_over_meas_min=float(pm.min()), pred_over_meas_max=float(pm.max()),
            err_over_uS_median=float(np.median(es)),
            suberr_over_rect_bound_median=float(np.median(sb)),
            suberr_over_rect_bound_max=float(sb.max()))
    return out, by_shape


def main():
    cache = {}
    cells = []
    for (m, n) in SHAPES:
        for L in LS:
            for K in KS:
                for p in PS:
                    for seed in SEEDS:
                        cells.append(cell(m, n, L, p, K, seed, cache))
    summary, by_shape = summarize(cells)
    R = dict(design=dict(c=C, design="cushion 0.02, safety 1.01", shapes=[list(s) for s in SHAPES],
                         L=list(LS), p=list(PS), K=list(KSS:=KS), seeds=list(SEEDS),
                         grid_points=int(GRID.size),
                         kernel="q_p keeps p-1 bits (u=2^-p), float64 accumulation, cast "
                                "and every step rounded"),
               summary=summary, by_shape=by_shape, cells=cells)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=1, sort_keys=True)
    os.replace(tmp, OUT)

    print(f"{'group':<12s} {'cells':>5s} {'pred/meas med':>14s} {'range':>17s} "
          f"{'in1.6':>6s} {'err/uS med':>11s} {'sub/rect bnd':>13s}")
    for k, v in summary.items():
        pm = v["pred_over_meas"]
        print(f"{k:<12s} {v['cells']:5d} {pm['median']:14.3f} "
              f"{pm['min']:8.3f}-{pm['max']:.3f} {pm['within_1_6']:6.2f} "
              f"{v['err_over_uS']['median']:11.3f} "
              f"{v['sub_over_bound_rect']['median']:13.3f}")
    print()
    print(f"{'shape':<10s} {'cells':>5s} {'pred/meas med':>13s} {'range':>16s} "
          f"{'err/uS':>8s} {'sub/rect':>9s}")
    for k, v in by_shape.items():
        print(f"{k:<10s} {v['cells']:5d} {v['pred_over_meas_median']:13.3f} "
              f"{v['pred_over_meas_min']:7.3f}-{v['pred_over_meas_max']:<8.3f} "
              f"{v['err_over_uS_median']:8.3f} {v['suberr_over_rect_bound_median']:9.3f}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
