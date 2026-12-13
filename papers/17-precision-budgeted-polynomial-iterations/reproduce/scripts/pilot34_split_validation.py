#!/usr/bin/env python3
"""
Pilot 34 - is 0.142 a fit or a validation?  Split-sample check of the two-term law.

Empirical law 1 carries one constant, c = 0.142, fitted on the 192-condition design family,
and the paper then quotes the residual of the same 192 conditions as its accuracy ("within a
factor 1.6").  A reviewer can call that a residual rather than a validation, and the paper's
own out-of-family number (median 0.42 of the measurement on held-out shapes and spectra) does
not settle the question of how the law behaves on conditions of the *same* family it was not
fitted on.

This script answers exactly that, using the stored cells of pilot6 (192 conditions: l in
{1e-2, 1e-3}, d in {64, 128}, p in {8, 11}, K = 2..9, reference design; each cell stores the
measured err, the exact error E_K, u and the prefix-maximal sensitivity S).

Three questions, one script:

  fit        what objective reproduces the published 0.142?  Reported for four candidates so
             the choice is visible rather than assumed.
  holdout    five-fold cross-validation: fit c on four folds, evaluate on the fifth, and also
             evaluate the published c = 0.142 unchanged on every fold.  Per fold: median and
             range of predicted/measured and the fraction of cells within 1.6x, which is the
             accuracy the paper claims.
  stability  how far c moves across folds, and how much of the residual is c and how much is
             the cell-to-cell spread of (err - E_K)/(u S).

Cells whose measured error is not finite or not positive, or whose prediction is not positive,
are excluded and counted; nothing is imputed.

Usage
    python3 pilot34_split_validation.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "pilot6_results.json")
OUT = os.path.join(HERE, "pilot34_results.json")
C_PAPER = 0.142
FOLDS = 5
SEED = 20261209


def ratio(c, cells):
    """predicted/measured for every cell at constant c (floor term only where E_K is tiny)."""
    return np.array([(r["EK"] + c * r["u"] * r["S"]) / r["err"] for r in cells], float)


def fit_log(cells):
    """least squares in log space, i.e. the objective that matches a multiplicative claim."""
    from scipy.optimize import minimize_scalar

    def obj(logc):
        c = np.exp(logc)
        p = np.array([r["EK"] + c * r["u"] * r["S"] for r in cells], float)
        m = np.array([r["err"] for r in cells], float)
        return float(np.sum((np.log(p) - np.log(m)) ** 2))

    res = minimize_scalar(obj, bounds=(np.log(1e-4), np.log(10.0)), method="bounded")
    return float(np.exp(res.x))


def fit_rel(cells):
    """least squares on the relative error of the prediction."""
    from scipy.optimize import minimize_scalar

    def obj(logc):
        c = np.exp(logc)
        p = np.array([r["EK"] + c * r["u"] * r["S"] for r in cells], float)
        m = np.array([r["err"] for r in cells], float)
        return float(np.sum(((p - m) / m) ** 2))

    res = minimize_scalar(obj, bounds=(np.log(1e-4), np.log(10.0)), method="bounded")
    return float(np.exp(res.x))


def main():
    D = json.load(open(SRC))
    cells, dropped = [], 0
    for r in D["data"]:
        e, ek, u, s = r.get("err"), r.get("EK"), r.get("u"), r.get("S_prefix_run")
        if e is None or ek is None or not np.isfinite(e) or e <= 0 or not np.isfinite(ek):
            dropped += 1
            continue
        if not (u > 0) or not (s > 0) or not np.isfinite(s):
            dropped += 1
            continue
        cells.append(dict(err=float(e), EK=float(ek), u=float(u), S=float(s),
                          L=r["L"], d=r["d"], p=r["p"], K=r["K"]))
    n = len(cells)

    fits = dict(
        log_least_squares=fit_log(cells),
        relative_least_squares=fit_rel(cells),
        median_implied=float(np.median([(r["err"] - r["EK"]) / (r["u"] * r["S"]) for r in cells])),
        published=C_PAPER)

    # deterministic folds: shuffle with a fixed seed, then cut
    rs = np.random.RandomState(SEED)
    idx = rs.permutation(n)
    fold_of = np.empty(n, int)
    fold_of[idx] = np.arange(n) % FOLDS

    folds = []
    for f in range(FOLDS):
        tr = [cells[i] for i in range(n) if fold_of[i] != f]
        te = [cells[i] for i in range(n) if fold_of[i] == f]
        c_hat = fit_log(tr)
        r_hat = ratio(c_hat, te)
        r_pub = ratio(C_PAPER, te)
        folds.append(dict(fold=f, n_train=len(tr), n_test=len(te), c_fit=c_hat,
                          test_pred_over_meas=dict(
                              median=float(np.median(r_hat)), min=float(r_hat.min()),
                              max=float(r_hat.max()),
                              within_1_6=float(np.mean((r_hat >= 1 / 1.6) & (r_hat <= 1.6)))),
                          published_c_on_test=dict(
                              median=float(np.median(r_pub)), min=float(r_pub.min()),
                              max=float(r_pub.max()),
                              within_1_6=float(np.mean((r_pub >= 1 / 1.6) & (r_pub <= 1.6))))))

    all_c = np.array([f["c_fit"] for f in folds], float)
    all_md = np.array([f["test_pred_over_meas"]["median"] for f in folds], float)
    all_cov = np.array([f["test_pred_over_meas"]["within_1_6"] for f in folds], float)
    r_all_pub = ratio(C_PAPER, cells)
    implied = np.array([(r["err"] - r["EK"]) / (r["u"] * r["S"]) for r in cells], float)
    out = dict(n_cells=n, dropped=dropped, folds=FOLDS, seed=SEED,
               fits={k: float(v) for k, v in fits.items()},
               in_sample_c_published=dict(
                   median=float(np.median(r_all_pub)), min=float(r_all_pub.min()),
                   max=float(r_all_pub.max()),
                   within_1_6=float(np.mean((r_all_pub >= 1 / 1.6) & (r_all_pub <= 1.6)))),
               implied_c_spread=dict(median=float(np.median(implied)),
                                     p10=float(np.percentile(implied, 10)),
                                     p90=float(np.percentile(implied, 90)),
                                     min=float(implied.min()), max=float(implied.max())),
               cv=dict(c_fit_mean=float(all_c.mean()), c_fit_sd=float(all_c.std(ddof=1)),
                       c_fit_min=float(all_c.min()), c_fit_max=float(all_c.max()),
                       test_median_mean=float(all_md.mean()),
                       test_median_worst=float(np.max(np.abs(np.log(all_md)))),
                       coverage_mean=float(all_cov.mean()), coverage_min=float(all_cov.min())),
               folds_detail=folds)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    os.replace(tmp, OUT)

    print(f"cells {n} (dropped {dropped})")
    print("\nfits that could reproduce the published constant:")
    for k, v in fits.items():
        print(f"  {k:<24s} {v:.4f}")
    print("\npublished c on all {} cells: pred/meas median {:.3f}, range {:.3f}-{:.3f}, within 1.6x {:.1%}"
          .format(n, *[out["in_sample_c_published"][k] for k in ("median", "min", "max", "within_1_6")]))
    print("implied c spread: median {:.3f}, p10 {:.3f}, p90 {:.3f}"
          .format(*[out["implied_c_spread"][k] for k in ("median", "p10", "p90")]))
    print(f"\n{FOLDS}-fold cross-validation (fit on 4 folds, evaluate on the 5th)")
    print(f"{'fold':>4s} {'c_fit':>8s} {'test med':>9s} {'range':>15s} {'within1.6':>10s} {'pub c med':>10s}")
    for f in folds:
        t = f["test_pred_over_meas"]
        print(f"{f['fold']:4d} {f['c_fit']:8.4f} {t['median']:9.3f} "
              f"{t['min']:7.3f}-{t['max']:<7.3f} {t['within_1_6']:10.2f} "
              f"{f['published_c_on_test']['median']:10.3f}")
    cv = out["cv"]
    print(f"c across folds: {cv['c_fit_mean']:.4f} +- {cv['c_fit_sd']:.4f} "
          f"[{cv['c_fit_min']:.4f}, {cv['c_fit_max']:.4f}]  "
          f"coverage mean {cv['coverage_mean']:.2f} min {cv['coverage_min']:.2f}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
