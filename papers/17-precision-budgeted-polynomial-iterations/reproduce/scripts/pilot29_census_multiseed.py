#!/usr/bin/env python3
"""
Pilot 29 - the window census of pilot 28, repeated on independent seeds.

Pilot 28's census (`--stage window`) recorded, for every clamp of a 120-step run, the ratio
of the estimated sigma_max to the certified upper edge of that round.  That run was one
seed, so the headline "the third E2M1 round sits 17% above its edge on 99.8% of calls" had
no seed-level spread behind it: a reader could not tell a property of the kernel from a
property of that one initialization (mock review, round 9, W22).

This script repeats the same census on five disjoint training seeds (0-4) for the four
clamped conditions of pilot 28, and reports, per condition and round:

  * the per-seed fraction of clamps above 1.01 (and above 1.1), summarized across seeds as
    mean +- sd, min-max, and the list itself;
  * the pooled fraction over all clamps of all seeds, with a Wilson 95% interval of the
    call-level rate (the interval is what a per-call estimate supports; the seed-to-seed
    spread is reported separately, and the script says so);
  * the per-seed median ratio, summarized the same way, the pooled median of all ratios, and
    the median excess (ratio - 1);
  * the number of clamps at which the clamp fired (binds) per run and in total.

Nothing else is changed from pilot 28: the same 0.805M-parameter Transformer, the same kernel
and the same 120 steps, so seed 0 must reproduce pilot 28's census exactly, and the script
checks that against pilot28_results.json before writing.  Per-call ratios are kept in
pilot29_ratios.npz so any pooled statistic can be recomputed without rerunning training.

Usage
    OMP_NUM_THREADS=1 python3 pilot29_census_multiseed.py --workers 2
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pilot28_transformer_train as P28  # noqa: E402

OUT = os.path.join(HERE, "pilot29_results.json")
NPZ = os.path.join(HERE, "pilot29_ratios.npz")
P28_RES = os.path.join(HERE, "pilot28_results.json")
if not os.path.exists(P28_RES):
    # the package keeps the results in results/, beside scripts/; the consistency check
    # still finds pilot 28's census there.
    P28_RES = os.path.normpath(os.path.join(HERE, "..", "results", "pilot28_results.json"))
CONDS = ("bf16_clamp", "e4m3_k4_clamp", "e5m2_k4_clamp", "fp4_k4_clamp")
STEPS = 120
SEEDS = (0, 1, 2, 3, 4)
THRESH = (1.01, 1.1)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def run_one(job):
    cond, seed = job
    t0 = time.perf_counter()
    sink = []
    r = P28.train_run(cond, seed, steps=STEPS, eval_every=0, record_delta=False,
                      window_log=sink)
    per = {}
    for tt, ratio in sink:
        per.setdefault(tt, []).append(ratio)
    rounds = {}
    for tt, v in sorted(per.items()):
        v = np.array(v, float)
        rounds[str(tt)] = dict(n=int(v.size), mean=float(v.mean()), median=float(np.median(v)),
                               max=float(v.max()), min=float(v.min()),
                               frac_gt=float(np.mean(v > THRESH[0])),
                               frac_gt_11=float(np.mean(v > THRESH[1])))
    rec = dict(cond=cond, seed=seed, steps=STEPS, steps_run=r["steps_run"],
               finished=r["finished"], clamps=r["clamps"], binds=r["clamp_binds"],
               final_val_loss=r["final_val_loss"], rounds=rounds,
               ratios={str(tt): [float(x) for x in v] for tt, v in per.items()})
    # The wall-clock time is printed, not stored: every field of the JSON has to be a
    # function of the seed, so that a re-run reproduces the file byte for byte.
    rec["wall_printed"] = round(time.perf_counter() - t0, 1)
    return rec


def load():
    if os.path.exists(OUT):
        with open(OUT) as f:
            return json.load(f)
    return {"runs": {}, "design": dict(steps=STEPS, seeds=list(SEEDS), conds=list(CONDS),
                                       thresh=list(THRESH),
                                       model="pilot28 CFG (4 layers, d_model 128, 4 heads, "
                                             "d_ff 344, B 16 x T 32), Tiny Shakespeare",
                                       ratio_estimator="warm-started 4-iteration power "
                                                       "estimate of sigma_max / the certified "
                                                       "upper edge of that round",
                                       python=sys.version.split()[0],
                                       numpy=np.__version__)}


def save(R):
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=1, sort_keys=True)
    os.replace(tmp, OUT)


def save_npz(R):
    """Write one array per (run, round).  Merges with an existing file so a resumed run
    never drops the ratios of the runs finished in an earlier session."""
    arrs = {}
    if os.path.exists(NPZ):
        with np.load(NPZ) as z:
            arrs = {k: z[k] for k in z.files}
    for k, r in R["runs"].items():
        for tt, v in r.get("ratios", {}).items():
            arrs[f"{k}_r{tt}"] = np.array(v, float)
    np.savez_compressed(NPZ, **arrs)
    return len(arrs)


def attach_ratios(R):
    """Put the per-call ratios back on the runs from the npz after a reload from JSON."""
    if not os.path.exists(NPZ):
        return R
    z = np.load(NPZ)
    for k, r in R["runs"].items():
        have = {kk[len(k) + 2:]: [float(x) for x in z[kk]] for kk in z.files
                if kk.startswith(k + "_r")}
        if have:
            r["ratios"] = have
    return R


def summarize(R):
    attach_ratios(R)
    runs = list(R["runs"].values())
    out = {}
    for cond in CONDS:
        rows = sorted([r for r in runs if r["cond"] == cond], key=lambda r: r["seed"])
        if not rows:
            continue
        per_round = {}
        for tt in sorted({tt for r in rows for tt in r["rounds"]}, key=int):
            cells = [r["rounds"][tt] for r in rows if tt in r["rounds"]]
            if not cells:
                continue
            allv = np.concatenate([np.array(r["ratios"][tt], float) for r in rows
                                   if tt in r.get("ratios", {})]) if all(
                tt in r.get("ratios", {}) for r in rows) else None
            fr = np.array([c["frac_gt"] for c in cells])
            md = np.array([c["median"] for c in cells])
            k = int(sum(round(c["frac_gt"] * c["n"]) for c in cells))
            n = int(sum(c["n"] for c in cells))
            lo, hi = wilson(k, n)
            rec = dict(
                seeds=len(cells), calls=n,
                frac_per_seed=[round(float(x), 6) for x in fr],
                frac_mean=float(fr.mean()), frac_sd=float(fr.std(ddof=1)) if fr.size > 1 else 0.0,
                frac_min=float(fr.min()), frac_max=float(fr.max()),
                frac_pooled=float(k / n) if n else None, frac_pooled_ci=[lo, hi],
                median_per_seed=[round(float(x), 6) for x in md],
                median_mean=float(md.mean()), median_sd=float(md.std(ddof=1)) if md.size > 1 else 0.0,
                median_min=float(md.min()), median_max=float(md.max()),
            )
            if allv is not None:
                rec.update(median_pooled=float(np.median(allv)),
                           mean_pooled=float(allv.mean()),
                           max_all=float(allv.max()),
                           n_calls=float(allv.size))
            rec["excess_pooled"] = rec["median_pooled"] - 1.0 if "median_pooled" in rec else None
            per_round[tt] = rec
        run_all = []
        for r in rows:
            n = sum(c["n"] for c in r["rounds"].values())
            k = sum(round(c["frac_gt"] * c["n"]) for c in r["rounds"].values())
            run_all.append(k / n if n else 0.0)
        run_all = np.array(run_all)
        k_tot = sum(round(c["frac_gt"] * c["n"]) for r in rows for c in r["rounds"].values())
        n_tot = sum(c["n"] for r in rows for c in r["rounds"].values())
        lo, hi = wilson(k_tot, n_tot)
        out[cond] = dict(seeds=[r["seed"] for r in rows], steps=STEPS,
                         calls=n_tot, clamps=sum(r["clamps"] for r in rows),
                         binds=sum(r["binds"] for r in rows),
                         binds_per_run=[r["binds"] for r in rows],
                         frac_above_all=float(k_tot / n_tot) if n_tot else None,
                         frac_above_all_ci=[lo, hi],
                         frac_per_seed=dict(zip([str(r["seed"]) for r in rows],
                                                [round(float(x), 6) for x in run_all])),
                         frac_seed_mean=float(run_all.mean()),
                         frac_seed_sd=float(run_all.std(ddof=1)) if run_all.size > 1 else 0.0,
                         frac_seed_min=float(run_all.min()), frac_seed_max=float(run_all.max()),
                         diverged=sum(not r["finished"] for r in rows),
                         rounds=per_round)
    # consistency with pilot 28's single-seed census
    chk = None
    if os.path.exists(P28_RES):
        with open(P28_RES) as f:
            old = json.load(f).get("window_census", {})
        s0 = {r["cond"]: r for r in runs if r["seed"] == 0}
        chk = {}
        for cond, o in old.items():
            if cond not in s0:
                chk[cond] = "missing in pilot29"
                continue
            diffs = []
            for tt, ov in o["rounds"].items():
                nv = s0[cond]["rounds"].get(tt)
                if nv is None:
                    diffs.append(0.0)
                    continue
                diffs.append(max(abs(nv["median"] - ov["median"]),
                                 abs(nv["frac_gt"] - ov.get("frac_gt_101", ov.get("frac_gt", 0.0)))))
            chk[cond] = dict(max_abs_diff=float(max(diffs)),
                             binds_match=int(s0[cond]["binds"] == o["binds"]),
                             n_match=int(s0[cond]["clamps"] == o["clamps"]))
    out["_consistency_with_pilot28"] = chk
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--resummarize", action="store_true")
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.seeds.split("-"))
    seeds = tuple(range(lo, hi + 1))
    conds = tuple(a.conds.split(","))
    R = load()
    if a.resummarize:
        todo = []
    else:
        todo = [(c, s) for c in conds for s in seeds if f"{c}_s{s}" not in R["runs"]
                or R["runs"][f"{c}_s{s}"]["steps"] != STEPS]
    if not todo and not a.resummarize and R.get("summary"):
        print("all runs present; pass --resummarize to rebuild the summary")
    print(f"runs to do: {len(todo)} (workers {a.workers}, steps {STEPS})", flush=True)
    if a.workers <= 1:
        for job in todo:
            r = run_one(job)
            R["runs"][f"{r['cond']}_s{r['seed']}"] = r
            print(f"  {r['cond']:>14} s{r['seed']}  binds {r['binds']:5d}/{r['clamps']:6d}  "
                  f"{r['wall_printed']:.1f}s", flush=True)
            r.pop("wall_printed", None)
            save(R)
    else:
        import multiprocessing as mp
        with mp.Pool(a.workers) as pool:
            for r in pool.imap_unordered(run_one, todo):
                R["runs"][f"{r['cond']}_s{r['seed']}"] = r
                print(f"  {r['cond']:>14} s{r['seed']}  binds {r['binds']:5d}/{r['clamps']:6d}  "
                      f"{r['wall_printed']:.1f}s", flush=True)
                r.pop("wall_printed", None)
                save(R)
    R["summary"] = summarize(R)
    n_arrays = save_npz(R)
    for r in R["runs"].values():
        r.pop("ratios", None)          # kept in the npz, not duplicated in the JSON
    R["design"]["npz_arrays"] = n_arrays
    save(R)
    S = R["summary"]
    print(f"\n{'condition':>14} {'seeds':>5} {'calls':>7} {'binds':>7} "
          f"{'frac>1.01 mean+-sd':>21} {'range':>15} {'pooled [95%]':>26}")
    for c, s in S.items():
        if c.startswith("_"):
            continue
        print(f"{c:>14} {len(s['seeds']):5d} {s['calls']:7d} {s['binds']:7d} "
              f"{s['frac_seed_mean']:10.4f} +- {s['frac_seed_sd']:.4f} "
              f" {s['frac_seed_min']:.4f}-{s['frac_seed_max']:.4f} "
              f" {s['frac_above_all']:.4f} [{s['frac_above_all_ci'][0]:.4f},"
              f"{s['frac_above_all_ci'][1]:.4f}]")
    print()
    for c, s in S.items():
        if c.startswith("_"):
            continue
        for tt, r in s["rounds"].items():
            print(f"  {c:>14} r{int(tt) + 1}: median {r['median_mean']:.4f} "
                  f"[{r['median_min']:.4f},{r['median_max']:.4f}]  "
                  f">1.01 {r['frac_mean']:.4f}+-{r['frac_sd']:.4f} per seed, "
                  f"pooled {r['frac_pooled']:.4f}")
    print("\nconsistency with pilot28:", json.dumps(S.get("_consistency_with_pilot28")))
    print("wrote", OUT, "and", os.path.basename(NPZ))


if __name__ == "__main__":
    main()
