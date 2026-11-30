#!/usr/bin/env python3
"""
Pilot 31 - the same training run at a different momentum.

Section 6.4 says that the loss is blind to the arithmetic while the certified window is not:
the four formats end within 0.02 of each other, and yet the E2M1 third round sits 17% outside
its edge on 99.7% of clamps.  A reader can answer that with "your hyperparameters", so this
script repeats the experiment with one hyperparameter moved and nothing else:

    momentum 0.90 instead of 0.95, the four clamped conditions of pilot 30 plus E2M1 without
    the clamp, seeds 0-2, 600 steps, the same model, corpus, kernel and estimator.

Nothing is retrained for the baseline.  The 0.95 rows are pilot 30's 600-step runs (same
conditions, same seeds, same steps, the same census with the same step mapping), and the
E2M1-without-clamp row is pilot 28's, so the comparison isolates the momentum exactly.

For each run the script records the validation loss, the precision-only error delta of the
sampled momentum (as pilot 28 does), and the census over the whole run: per round the median
ratio of the estimated sigma_max to the certified edge, the fraction of calls above 1.01 and
the largest ratio seen.  Loss is pooled per condition as mean +- sd over the seeds and the
census is pooled over all calls of the condition, so "the loss is flat and the window is not"
is read off one row per condition.

The JSON holds no wall clock: every field is a function of the condition and the seed.  The
run is resumable per condition and seed, and --resummarize rebuilds the summary from the runs
already in the file.

Usage
    OMP_NUM_THREADS=1 python3 pilot31_momentum_ablation.py --seeds 0-2 --workers 2
    python3 pilot31_momentum_ablation.py --resummarize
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

OUT = os.path.join(HERE, "pilot31_results.json")
MOM_BASE = 0.95                # pilot 28's value, the baseline rows
MOM_ALT = 0.90                 # the one thing this script changes
CONDS = ("bf16_clamp", "e4m3_k4_clamp", "e5m2_k4_clamp", "fp4_k4_clamp", "fp4_k4")
SEEDS = (0, 1, 2)
STEPS = 600
THRESH = 1.01


def _find(name):
    local = os.path.join(HERE, name)
    return local if os.path.exists(local) else os.path.normpath(
        os.path.join(HERE, "..", "results", name))


P30_RES = _find("pilot30_results.json")
P28_RES = _find("pilot28_results.json")


def _stats(v):
    v = np.asarray(v, float)
    if v.size == 0:
        return None
    return dict(n=int(v.size), median=float(np.median(v)), mean=float(v.mean()),
                max=float(v.max()), frac_gt=float(np.mean(v > THRESH)))


def run_one(job):
    cond, seed, mom = job
    t0 = time.perf_counter()
    # train_run reads the module constant for the momentum recursion, so the ablation sets
    # it here, immediately before the call: nothing else in pilot 28 is touched
    P28.MOM = mom
    sink = []
    r = P28.train_run(cond, seed, steps=STEPS, eval_every=100, record_delta=True,
                      window_log=sink)
    P28.MOM = MOM_BASE
    per = {}
    for tt, ratio in sink:
        per.setdefault(tt, []).append(ratio)
    census = {str(tt): _stats(v) for tt, v in sorted(per.items())}
    # a run that diverges ends in a non-finite loss; JSON has no NaN, so it is stored as
    # null and the step it stopped at carries the information
    def finite(x):
        return float(x) if x is not None and np.isfinite(x) else None
    rec = dict(mode=cond, seed=seed, momentum=mom, steps_run=r["steps_run"],
               finished=r["finished"], div_step=r["div_step"], clamps=r["clamps"],
               binds=r["clamp_binds"], final_val_loss=finite(r["final_val_loss"]),
               final_val_ppl=finite(r["final_val_ppl"]),
               delta_mean=finite(r["delta_mean"]), delta_max=finite(r["delta_max"]),
               delta_n=r["delta_n"], val_curve=r["val_curve"], census=census)
    print(f"  {cond:>14} s{seed} mom {mom:.2f}  runs {r['steps_run']:4d}  loss "
          f"{r['final_val_loss']:.4f}  delta {r['delta_mean']:.4f}  "
          f"binds {r['clamp_binds']:6d}/{r['clamps']:6d}  {time.perf_counter() - t0:.1f}s",
          flush=True)
    return rec


def load():
    if os.path.exists(OUT):
        with open(OUT) as f:
            return json.load(f)
    return {"runs": {}, "design": dict(
        change="momentum 0.95 -> 0.90, everything else as in pilot 28/30",
        conds=list(CONDS), seeds=list(SEEDS), steps=STEPS, momentum=MOM_ALT,
        baseline_momentum=MOM_BASE,
        threshold=THRESH,
        model="pilot28 CFG (4 layers, d_model 128, 4 heads, d_ff 344, B 16 x T 32), "
              "Tiny Shakespeare",
        caster="none: the kernel and the estimator are pilot 28's",
        python=sys.version.split()[0], numpy=np.__version__)}


def save(R):
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=1, sort_keys=True)
    os.replace(tmp, OUT)


def summarize(R):
    """Per condition: the loss and delta over the seeds, and the census over all calls."""
    base30 = {}
    if os.path.exists(P30_RES):
        with open(P30_RES) as f:
            S = json.load(f).get("summary", {})
        base30 = {c: s for c, s in S.get("t600", {}).items()}
    base28 = {}
    if os.path.exists(P28_RES):
        with open(P28_RES) as f:
            base28 = json.load(f)
    runs = list(R["runs"].values())
    out = {}
    for cond in CONDS:
        rows = sorted([r for r in runs if r["mode"] == cond], key=lambda r: r["seed"])
        if not rows:
            continue
        loss = np.array([r["final_val_loss"] for r in rows if r["final_val_loss"] is not None],
                        float)
        dl = np.array([r["delta_mean"] for r in rows
                       if r["finished"] and r["delta_mean"] is not None], float)
        finished = [r["finished"] for r in rows]
        div_at = [r["div_step"] for r in rows] if not all(finished) else []
        rounds = {}
        for tt in sorted({tt for r in rows for tt in r["census"]}, key=int):
            n = sum(r["census"].get(tt, {}).get("n", 0) for r in rows)
            med = [r["census"][tt]["median"] for r in rows if tt in r["census"]]
            fr = [r["census"][tt]["frac_gt"] for r in rows if tt in r["census"]]
            mx = [r["census"][tt]["max"] for r in rows if tt in r["census"]]
            rounds[tt] = dict(n=int(n),
                              median_mean=float(np.mean(med)),
                              median_per_seed=[round(float(x), 6) for x in med],
                              frac_mean=float(np.mean(fr)),
                              frac_per_seed=[round(float(x), 6) for x in fr],
                              frac_pooled=float(sum(f * r["census"][tt]["n"]
                                                    for f, r in zip(fr, rows)
                                                    if tt in r["census"]) / max(n, 1)),
                              max=float(np.max(mx)))
        row = dict(seeds=[r["seed"] for r in rows], finished=finished,
                   div_step=div_at,
                   steps_run=[r["steps_run"] for r in rows],
                   loss=[round(float(x), 6) for x in loss] if loss.size else [],
                   loss_mean=float(loss.mean()) if loss.size else None,
                   loss_sd=float(loss.std(ddof=1)) if loss.size > 1 else 0.0,
                   delta_mean=[round(float(x), 6) for x in dl],
                   delta_mean_of_mean=float(dl.mean()) if dl.size else None,
                   delta_runs=int(dl.size),
                   clamps=int(sum(r["clamps"] for r in rows)),
                   binds=int(sum(r["binds"] for r in rows)),
                   rounds=rounds)
        b = base30.get(cond)
        if b is not None:
            row["baseline_momentum_095"] = dict(
                source="pilot30 600-step leg (same four conditions, same seeds)",
                steps=600, seeds=b["seeds"],
                loss_mean=float(np.mean(b["final_val_loss"])),
                loss_sd=float(np.std(b["final_val_loss"], ddof=1)),
                losses=[round(x, 6) for x in b["final_val_loss"]],
                clamps=b["calls"],
                rounds={tt: dict(median=x["median_mean"], frac=x["frac_mean"],
                                 frac_pooled=x["frac_gt"], n=x["n"],
                                 max=x["max"])
                        for tt, x in b["rounds"].items()})
        elif cond in ("bf16_clamp", "e5m2_k4_clamp", "fp4_k4_clamp"):
            pass
        bb = base28.get("runs", {})
        if cond == "fp4_k4" and bb:
            keys = [f"fp4_k4_s{s}" for s in SEEDS if f"fp4_k4_s{s}" in bb]
            if keys:
                row["baseline_momentum_095"] = dict(
                    source="pilot28 (same condition, same seeds, five seeds in the paper)",
                    steps=600, seeds=[bb[k]["seed"] for k in keys],
                    loss_mean=float(np.mean([bb[k]["final_val_loss"] for k in keys])),
                    loss_sd=float(np.std([bb[k]["final_val_loss"] for k in keys], ddof=1)),
                    losses=[round(bb[k]["final_val_loss"], 6) for k in keys],
                    finished=[bb[k]["finished"] for k in keys],
                    clamps=int(sum(bb[k]["clamps"] for k in keys)),
                    rounds={})
        out[cond] = row
    R["summary"] = out
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--resummarize", action="store_true")
    a = ap.parse_args()
    parts = [int(v) for v in a.seeds.split("-")]
    seeds = tuple(range(parts[0], parts[-1] + 1))
    conds = tuple(a.conds.split(","))
    R = load()
    todo = [] if a.resummarize else [
        (c, s, MOM_ALT) for c in conds for s in seeds
        if f"{c}_s{s}_mom{MOM_ALT}" not in R["runs"]]
    print(f"runs to do: {len(todo)} (momentum {MOM_ALT}, workers {a.workers})", flush=True)
    if a.workers <= 1:
        for job in todo:
            rec = run_one(job)
            R["runs"][f"{rec['mode']}_s{rec['seed']}_mom{rec['momentum']}"] = rec
            save(R)
    elif todo:
        import multiprocessing as mp
        with mp.Pool(a.workers) as pool:
            for rec in pool.imap_unordered(run_one, todo):
                R["runs"][f"{rec['mode']}_s{rec['seed']}_mom{rec['momentum']}"] = rec
                save(R)
    R = summarize(R)
    save(R)

    print(f"\n{'condition':>14} {'momentum':>9} {'loss':>16} {'delta':>8} {'round 3':>22}")
    def lm(s):
        return ("      n/a" if s["loss_mean"] is None
                else f"{s['loss_mean']:9.4f}")
    for cond, s in R["summary"].items():
        r3 = s["rounds"].get("2") or {}
        b = s.get("baseline_momentum_095", {})
        dl = ("        ---" if s["delta_mean_of_mean"] is None
              else f"{s['delta_mean_of_mean']:11.4f}")
        r3s = ("        ---" if not r3 else
               f"{r3.get('median_mean', float('nan')):10.4f}"
               f" /{100 * r3.get('frac_pooled', float('nan')):5.2f}%")
        print(f"{cond:>14} {MOM_ALT:9.2f} {lm(s)}+-{s['loss_sd']:.4f} {dl} {r3s}")
        if b:
            print(f"{'':>14} {MOM_BASE:9.2f} {b['loss_mean']:9.4f}+-{b['loss_sd']:.4f} "
                  f"{'':>8} {b['rounds'].get('2', {}).get('median', float('nan')):10.4f}"
                  f" /{100 * b['rounds'].get('2', {}).get('frac_pooled', float('nan')):5.2f}%"
                  f"   (baseline, {b['source'].split(' (')[0]})")
    print("\nper round, pooled over all calls of the condition (momentum "
          f"{MOM_ALT}):")
    for cond, s in R["summary"].items():
        print(f"  {cond:>14} " + "  ".join(
            f"r{int(tt) + 1}: {x['median_mean']:.3f}/{100 * x['frac_pooled']:.2f}%"
            for tt, x in sorted(s["rounds"].items(), key=lambda kv: int(kv[0]))))
    print("wrote", os.path.basename(OUT))


if __name__ == "__main__":
    main()
