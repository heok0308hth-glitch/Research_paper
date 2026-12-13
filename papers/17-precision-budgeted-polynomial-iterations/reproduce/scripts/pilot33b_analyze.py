#!/usr/bin/env python3
"""
Pilot 33b - the 601-1,000 column of the horizon census on three seeds (item W27).

pilot30 recorded the 601-1,000 step range on seed 0 only, because a 1,200-step run of the
four-round formats does not fit in the per-process limit here.  pilot33 added seeds 1 and 2
of the 1,000-step leg for E4M3 and E5M2.  This script pools the three seeds and writes the
numbers a table would quote, and it checks that the added runs are the same experiment:

  1. prefix check.  The first 120 steps of each new run must reproduce pilot29's stored
     per-call ratios for that condition and seed exactly (pilot29 ran 120 steps from the
     same initialisation).  Any drift would mean the new runs are not the same trajectory.
  2. seed check.  seed 0 of each condition is read from pilot30's own file, untouched.

Reported per condition and per round: the median ratio and the fraction of clamps above
1.01, per seed and pooled over three seeds (mean +- sd of the per-seed values), over the
601-1,000 step range.

Usage
    python3 pilot33b_analyze.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P30 = os.path.join(HERE, "pilot30_results.json")
P30Z = os.path.join(HERE, "pilot30_ratios.npz")
P29Z = os.path.join(HERE, "pilot29_ratios.npz")
P33 = os.path.join(HERE, "pilot33_results.json")
OUT = os.path.join(HERE, "pilot33b_analysis.json")
STEPS = 1000
SEGMENT = (601, 1000)
CONDS = ("e4m3_k4_clamp", "e5m2_k4_clamp")


def seg_slice(arr, steps):
    per = len(arr) // steps
    idx = np.arange(len(arr)) // per + 1
    return arr[(idx >= SEGMENT[0]) & (idx <= SEGMENT[1])]


def main():
    runs = {}
    r30 = json.load(open(P30))["runs"]
    with np.load(P30Z) as z:
        for cond in CONDS:
            key = f"{cond}_s0_t{STEPS}"
            rec = {tt: np.array(z[f"{key}_r{tt}"], float) for tt in ("0", "1", "2", "3")
                   if f"{key}_r{tt}" in z.files}
            rec["steps"] = r30[key]["steps"]
            runs[(cond, 0)] = rec
    r33 = json.load(open(P33))["runs"]
    for cond in CONDS:
        for seed in (1, 2):
            key = f"{cond}_s{seed}_t{STEPS}"
            d = json.load(open(os.path.join(HERE, f"pilot33_ratios_{cond}_s{seed}.json")))[key]
            rec = {tt: np.array(v, float) for tt, v in d.items()}
            rec["steps"] = r33[key]["steps"]
            runs[(cond, seed)] = rec
            np.savez_compressed(os.path.join(HERE, f"pilot33_ratios_{cond}_s{seed}.npz"),
                                **{f"{key}_r{tt}": v for tt, v in rec.items()
                                   if isinstance(v, np.ndarray)})

    prefix = {}
    with np.load(P29Z) as z:
        for cond in CONDS:
            for seed in (1, 2):
                for tt in ("0", "1", "2", "3"):
                    k29, k33 = f"{cond}_s{seed}_r{tt}", f"{cond}_s{seed}_t{STEPS}_r{tt}"
                    if k29 not in z.files or (cond, seed) not in runs:
                        continue
                    a = np.array(z[k29], float)
                    b = runs[(cond, seed)][tt][:len(a)]
                    prefix[f"{cond}_s{seed}_r{tt}"] = dict(
                        n=int(a.size),
                        max_abs_diff=float(np.max(np.abs(a - b))) if a.size else None)
    prefix_ok = bool(prefix) and all(v["max_abs_diff"] == 0.0 for v in prefix.values())

    summary = {}
    for cond in CONDS:
        per_round = {}
        for tt in ("0", "1", "2", "3"):
            seeds = []
            for seed in (0, 1, 2):
                if (cond, seed) not in runs or tt not in runs[(cond, seed)]:
                    continue
                v = seg_slice(runs[(cond, seed)][tt], runs[(cond, seed)]["steps"])
                seeds.append(dict(seed=seed, n=int(v.size), median=float(np.median(v)),
                                  frac_gt=float(np.mean(v > 1.01)), max=float(v.max())))
            if not seeds:
                continue
            md = np.array([s["median"] for s in seeds], float)
            fr = np.array([s["frac_gt"] for s in seeds], float)
            pooled = np.concatenate([
                seg_slice(runs[(cond, s["seed"])][tt], runs[(cond, s["seed"])]["steps"])
                for s in seeds])
            per_round[tt] = dict(
                seeds=len(seeds), per_seed=seeds,
                median_mean=float(md.mean()),
                median_sd=float(md.std(ddof=1)) if md.size > 1 else 0.0,
                median_min=float(md.min()), median_max=float(md.max()),
                frac_mean=float(fr.mean()),
                frac_sd=float(fr.std(ddof=1)) if fr.size > 1 else 0.0,
                frac_min=float(fr.min()), frac_max=float(fr.max()),
                pooled_median=float(np.median(pooled)),
                pooled_frac_gt=float(np.mean(pooled > 1.01)),
                pooled_calls=int(pooled.size),
                pooled_max=float(pooled.max()))
        summary[cond] = per_round

    out = dict(segment=list(SEGMENT), steps=STEPS,
               note="rounds are the kernel's step index r0..r3, i.e. round 1..4 in the paper",
               prefix_check=prefix, prefix_all_zero=prefix_ok, summary=summary)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    os.replace(tmp, OUT)

    print(f"prefix check against pilot29 (first 120 steps): "
          f"{'OK, all diffs 0.0' if prefix_ok else 'MISMATCH'} ({len(prefix)} combos)")
    print("\n601-1,000 step range, three seeds (seed 0 from pilot30, 1-2 from pilot33)")
    print(f"{'condition':>14s} {'round':>5s} {'seeds':>5s} {'median mean+-sd':>18s} "
          f"{'>1.01 mean+-sd':>17s} {'pooled med':>10s} {'pooled >1.01':>12s}")
    for cond, rounds in summary.items():
        for tt in sorted(rounds, key=int):
            s = rounds[tt]
            print(f"{cond:>14s} {int(tt) + 1:5d} {s['seeds']:5d} "
                  f"{s['median_mean']:9.4f}+-{s['median_sd']:<7.4f} "
                  f"{s['frac_mean']:9.4f}+-{s['frac_sd']:<7.4f} "
                  f"{s['pooled_median']:10.4f} {s['pooled_frac_gt']:12.4f}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
