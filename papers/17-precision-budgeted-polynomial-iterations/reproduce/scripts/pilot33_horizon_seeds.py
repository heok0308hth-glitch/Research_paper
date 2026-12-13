#!/usr/bin/env python3
"""
Pilot 33 - the missing seeds of the 1,000-step leg (the open item W27).

The horizon census reports the 601-1,000 step range on one seed for the two four-round
formats, because a 1,200-step run of those conditions takes about five minutes, past the
per-process limit of this environment.  The 1,000-step run itself is shorter than that
limit, so the single-seed range can be made a three-seed one without changing anything
else: same model, same kernel, same conditions, same seeds 1 and 2 that every other leg
already uses, same train_run of pilot 28.

This script runs only the missing (condition, seed, 1,000) jobs and writes them to
pilot33_results.json.  pilot30_results.json is opened read-only: its seed-0 run stays byte
identical, so the existing record of the experiment is not rewritten, and the pooled
three-seed numbers are computed by pilot33b_analyze.py from the two files.

Usage
    OMP_NUM_THREADS=1 python3 pilot33_horizon_seeds.py --cond e4m3_k4_clamp --seed 1
    python3 pilot33_horizon_seeds.py --resummarize
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pilot30_long_horizon_census as P30  # noqa: E402

OUT = os.path.join(HERE, "pilot33_results.json")
STEPS = 1000
CONDS = ("e4m3_k4_clamp", "e5m2_k4_clamp")
SEEDS = (1, 2)


def load():
    if os.path.exists(OUT):
        with open(OUT) as f:
            return json.load(f)
    return {"runs": {}, "design": dict(
        steps=STEPS, conds=list(CONDS), seeds=list(SEEDS),
        note="missing seeds of pilot30's 1,000-step leg; every other field comes from "
             "pilot28.train_run unchanged",
        model="pilot28 CFG (4 layers, d_model 128, 4 heads, d_ff 344, B 16 x T 32), "
              "Tiny Shakespeare",
        ratio_estimator="warm-started 4-iteration power estimate of sigma_max / the certified "
                        "upper edge of that round")}


def save(R):
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=1, sort_keys=True)
    os.replace(tmp, OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default=None, choices=list(CONDS))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resummarize", action="store_true")
    a = ap.parse_args()
    R = load()
    todo = [] if a.resummarize else [
        (c, s) for c in ([a.cond] if a.cond else CONDS)
        for s in ([a.seed] if a.seed is not None else SEEDS)
        if f"{c}_s{s}_t{STEPS}" not in R["runs"]]
    print(f"runs to do: {len(todo)} at {STEPS} steps", flush=True)
    for cond, seed in todo:
        t0 = time.perf_counter()
        rec = P30.run_one((cond, seed, STEPS))
        R["runs"][f"{cond}_s{seed}_t{STEPS}"] = {k: v for k, v in rec.items() if k != "ratios"}
        # per-call ratios, kept in the same layout pilot30 used for the npz
        npz = {f"{cond}_s{seed}_t{STEPS}": {tt: v for tt, v in rec["ratios"].items()}}
        with open(os.path.join(HERE, f"pilot33_ratios_{cond}_s{seed}.json"), "w") as f:
            json.dump(npz, f)
        save(R)
        print(f"  saved {cond} s{seed} ({time.perf_counter() - t0:.1f}s, not stored)", flush=True)
    print("wrote", os.path.basename(OUT))


if __name__ == "__main__":
    main()
