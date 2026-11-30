#!/usr/bin/env python3
"""
Pilot 30 - the window census past 120 steps.

Pilots 28 and 29 recorded, for every clamp of a run, the ratio of the estimated sigma_max
to the certified upper edge of that round.  Both stopped at 120 steps, a quarter of the 600
the Transformer is trained for, which leaves the one open question a reader can ask of the
census: does the third E2M1 round stay outside its edge once training has moved on, or is
the 17% excess a property of the first hundred steps that decays?  A mock review recorded
that horizon as W24.

This script runs the same census over the full training length and past it:

    600 steps  x seeds 0, 1, 2 x the four clamped conditions of pilot 28   (the training run)
    1200 steps x seeds 0, 1, 2 x the same four conditions                  (twice the training run)

Nothing about the model, the kernel, the conditions or the estimator changes: the script
imports pilot28_transformer_train and calls its train_run, exactly as pilot29 does, so

  * the first 120 steps of seed 0 must reproduce pilot29's per-call ratios exactly, and
  * the first 600 steps of the 1200-step runs must reproduce the 600-step runs exactly.

Both are checked against the stored data and written into the JSON, which makes the whole
set one experiment rather than three.

Per condition, per round and per step range, the script reports the median ratio, the
fraction of clamps above 1.01 and above 1.1, the largest ratio seen, and the call count,
pooled over all seeds of the leg and also seed by seed.  The step ranges are 1-120 (pilot
29's horizon), 121-300, 301-600 and 601-1200, so a drift or a saturation shows as a
difference between the columns rather than inside one pooled number.

Per-call ratios go to pilot30_ratios.npz (one array per run and round, in step order, so
the ranges are slices) and are not duplicated in the JSON.  The arrays are stored as
float32, a thousand times finer than the four decimals any statistic is quoted to, which
keeps the file at a few megabytes; every quoted number is computed in float64 beforehand
and agrees with a recomputation from the npz to six decimals.  No wall-clock time is written
to any output file: the wall-clock print exists so a user can size a run, and every field
of pilot30_results.json is a function of the seeds.

Usage
    OMP_NUM_THREADS=1 python3 pilot30_long_horizon_census.py --steps 600 --seeds 0-2 --workers 2
    OMP_NUM_THREADS=1 python3 pilot30_long_horizon_census.py --steps 1200 --seeds 0-2 --workers 2
    python3 pilot30_long_horizon_census.py --resummarize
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

OUT = os.path.join(HERE, "pilot30_results.json")
NPZ = os.path.join(HERE, "pilot30_ratios.npz")


def _find(name):
    """The package keeps results beside scripts/; the working tree keeps them in the same
    directory as the script.  Both layouts are supported."""
    local = os.path.join(HERE, name)
    if os.path.exists(local):
        return local
    return os.path.normpath(os.path.join(HERE, "..", "results", name))


P29_RES = _find("pilot29_results.json")
P29_NPZ = _find("pilot29_ratios.npz")
CONDS = ("bf16_clamp", "e4m3_k4_clamp", "e5m2_k4_clamp", "fp4_k4_clamp")
LEGS = (600, 1000, 1200)        # the legs run: the training length, and past it
SEEDS = {600: (0, 1, 2), 1000: (0,), 1200: (0, 1, 2)}
THRESH = (1.01, 1.1)
SEGMENTS = ((1, 120), (121, 300), (301, 600), (601, 1200))
MATS_PER_STEP = 28          # four layers x (W_Q, W_K, W_V, W_O, W_up, W_gate, W_down)
EVAL_EVERY = 100


def with_steps(sink, steps_run, clamps):
    """Attach the step to every (round, ratio) that train_run's window_log collected.

    train_run hands one list to every kernel call and polar_kernel appends (round, ratio);
    one step updates 28 matrices, each appending one entry per round, so a step contributes
    exactly clamps/steps_run entries in a fixed order and the entry index divided by that
    count is the 0-based step.  Both counts come from the run itself and are checked, so a
    partial last step would fail here instead of shifting the ranges silently.
    """
    if len(sink) != clamps or clamps % max(steps_run, 1):
        raise RuntimeError(f"{len(sink)} logged ratios against {clamps} clamps over "
                           f"{steps_run} steps")
    per = clamps // steps_run
    return [(i // per + 1, tt, ratio) for i, (tt, ratio) in enumerate(sink)]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _stats(v):
    v = np.asarray(v, float)
    if v.size == 0:
        return None
    k = int(np.sum(v > THRESH[0]))
    k11 = int(np.sum(v > THRESH[1]))
    lo, hi = wilson(k, v.size)
    return dict(n=int(v.size), median=float(np.median(v)), mean=float(v.mean()),
                min=float(v.min()), max=float(v.max()),
                frac_gt=k / v.size, frac_gt_ci=[lo, hi], frac_gt_11=k11 / v.size)


def run_one(job):
    cond, seed, steps = job
    t0 = time.perf_counter()
    sink = []
    r = P28.train_run(cond, seed, steps=steps, eval_every=EVAL_EVERY,
                      record_delta=False, window_log=sink)
    rows = with_steps(sink, r["steps_run"], r["clamps"])
    by_round = {}
    for step, tt, ratio in rows:
        by_round.setdefault(tt, []).append((step, ratio))
    rounds, segs = {}, {}
    for tt, pr in sorted(by_round.items()):
        vals = np.array([x[1] for x in pr], float)
        st = np.array([x[0] for x in pr], int)
        rounds[str(tt)] = _stats(vals)
        for a, b in SEGMENTS:
            if a > steps:
                continue
            m = (st >= a) & (st <= min(b, steps))
            s = _stats(vals[m])
            if s is not None:
                segs.setdefault(f"{a}-{b}", {})[str(tt)] = s
    rec = dict(cond=cond, seed=seed, steps=steps, steps_run=r["steps_run"],
               finished=r["finished"], div_step=r["div_step"], clamps=r["clamps"],
               binds=r["clamp_binds"], muon_calls=r["muon_calls"],
               final_val_loss=r["final_val_loss"], val_curve=r["val_curve"],
               rounds=rounds, segments=segs,
               ratios={str(tt): [float(x[1]) for x in pr] for tt, pr in by_round.items()})
    # printed, never stored: every stored field has to be a function of the seed
    print(f"  {cond:>14} s{seed} t{steps:<5d} binds {r['clamp_binds']:7d}/{r['clamps']:7d}  "
          f"loss {r['final_val_loss']:.4f}  {time.perf_counter() - t0:.1f}s", flush=True)
    return rec


def load():
    if os.path.exists(OUT):
        with open(OUT) as f:
            R = json.load(f)
        # the design block is a statement of the experiment, so it follows the constants
        # above rather than whatever the file was written with on an earlier pass
        R.setdefault("design", {})["legs"] = list(LEGS)
        R["design"]["seeds"] = {str(k): list(v) for k, v in SEEDS.items()}
        R["design"]["conds"] = list(CONDS)
        return R
    return {"runs": {}, "design": dict(
        legs=list(LEGS), seeds={str(k): list(v) for k, v in SEEDS.items()},
        conds=list(CONDS), thresh=list(THRESH), segments=[list(s) for s in SEGMENTS],
        model="pilot28 CFG (4 layers, d_model 128, 4 heads, d_ff 344, B 16 x T 32), "
              "Tiny Shakespeare",
        ratio_estimator="warm-started 4-iteration power estimate of sigma_max / the "
                        "certified upper edge of that round",
        python=sys.version.split()[0], numpy=np.__version__)}


def save(R):
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=1, sort_keys=True)
    os.replace(tmp, OUT)


def save_npz(R):
    arrs = {}
    if os.path.exists(NPZ):
        with np.load(NPZ) as z:
            arrs = {k: z[k] for k in z.files}
    for k, r in R["runs"].items():
        for tt, v in r.get("ratios", {}).items():
            arrs[f"{k}_r{tt}"] = np.array(v, np.float32)
    np.savez_compressed(NPZ, **arrs)
    return len(arrs)


def attach_ratios(R):
    if not os.path.exists(NPZ):
        return R
    with np.load(NPZ) as z:
        for k, r in R["runs"].items():
            have = {kk[len(k) + 2:]: [float(x) for x in z[kk]] for kk in z.files
                    if kk.startswith(k + "_r")}
            if have:
                r["ratios"] = have
    return R


def _pool(rows, tt, seg=None):
    """Concatenate one round of several runs, optionally restricted to a step range."""
    out = []
    for r in rows:
        if tt not in r.get("ratios", {}):
            continue
        v = np.array(r["ratios"][tt], float)
        if seg is None:
            out.append(v)
        else:
            a, b = seg
            # each round's array is in step order with a fixed number of entries per step
            per = v.size / max(r["steps_run"], 1)
            idx = np.arange(v.size) // per + 1
            out.append(v[(idx >= a) & (idx <= min(b, r["steps"]))])
    if not out:
        return None
    return np.concatenate(out)


def summarize(R):
    attach_ratios(R)
    runs = list(R["runs"].values())
    S = {}
    for steps in LEGS:
        leg = {}
        for cond in CONDS:
            rows = sorted([r for r in runs if r["cond"] == cond and r["steps"] == steps],
                          key=lambda r: r["seed"])
            if not rows:
                continue
            per_round = {}
            for tt in sorted({tt for r in rows for tt in r["rounds"]}, key=int):
                allv = _pool(rows, tt)
                if allv is None:
                    continue
                per_seed = [(r["rounds"][tt]["frac_gt"], r["rounds"][tt]["n"])
                            for r in rows if tt in r["rounds"]]
                fr = np.array([a for a, _ in per_seed], float)
                md = np.array([r["rounds"][tt]["median"] for r in rows if tt in r["rounds"]])
                st = _stats(allv)
                st.update(seeds=len(per_seed),
                          frac_per_seed=[round(float(a), 6) for a in fr],
                          frac_mean=float(fr.mean()),
                          frac_sd=float(fr.std(ddof=1)) if fr.size > 1 else 0.0,
                          median_per_seed=[round(float(x), 6) for x in md],
                          median_mean=float(md.mean()),
                          median_sd=float(md.std(ddof=1)) if md.size > 1 else 0.0,
                          median_min=float(md.min()), median_max=float(md.max()),
                          excess=float(np.median(allv)) - 1.0)
                per_round[tt] = st
            segs = {}
            for a, b in SEGMENTS:
                if a > steps:
                    continue
                b = min(b, steps)
                pr = {}
                for tt in per_round:
                    allv = _pool(rows, tt, (a, b))
                    s = _stats(allv)
                    if s is not None:
                        pr[tt] = dict(n=s["n"], median=s["median"], max=s["max"],
                                      frac_gt=s["frac_gt"], frac_gt_11=s["frac_gt_11"])
                if pr:
                    segs[f"{a}-{b}"] = pr
            k_tot = int(sum(round(r["rounds"][tt]["frac_gt"] * r["rounds"][tt]["n"])
                            for r in rows for tt in r["rounds"]))
            n_tot = int(sum(r["rounds"][tt]["n"] for r in rows for tt in r["rounds"]))
            lo, hi = wilson(k_tot, n_tot)
            # the deepest range, per seed as well as pooled: the one part of the table a
            # reader checks against the seed count, so its spread is stored, not inferred
            deep = {}
            for a, b in SEGMENTS:
                if a > steps:
                    continue
                b2 = min(b, steps)
                for tt in per_round:
                    md, fr = [], []
                    for r in rows:
                        v = np.array(r.get("ratios", {}).get(tt, []), float)
                        if v.size == 0:
                            continue
                        per = v.size / max(r["steps_run"], 1)
                        idx = np.arange(v.size) // per + 1
                        m = (idx >= a) & (idx <= b2)
                        if m.any():
                            md.append(float(np.median(v[m])))
                            fr.append(float(np.mean(v[m] > THRESH[0])))
                    if md:
                        deep.setdefault(f"{a}-{b2}", {})[tt] = dict(
                            median_per_seed=[round(x, 6) for x in md],
                            median_mean=float(np.mean(md)),
                            median_sd=float(np.std(md, ddof=1)) if len(md) > 1 else 0.0,
                            frac_per_seed=[round(x, 6) for x in fr],
                            frac_mean=float(np.mean(fr)),
                            frac_sd=float(np.std(fr, ddof=1)) if len(fr) > 1 else 0.0)
            leg[cond] = dict(steps=steps, seeds=[r["seed"] for r in rows],
                             calls=n_tot, clamps=sum(r["clamps"] for r in rows),
                             binds=sum(r["binds"] for r in rows),
                             binds_per_run=[r["binds"] for r in rows],
                             finished=[r["finished"] for r in rows],
                             final_val_loss=[r["final_val_loss"] for r in rows],
                             frac_above_all=k_tot / n_tot if n_tot else None,
                             frac_above_all_ci=[lo, hi],
                             segments_seed=deep,
                             rounds=per_round, segments=segs)
        if leg:
            S[f"t{steps}"] = leg
    # ---- the two checks that make this one experiment with pilot 28/29
    checks = {}
    if os.path.exists(P29_RES):
        with open(P29_RES) as f:
            p29 = json.load(f).get("runs", {})
        z29 = None
        if os.path.exists(P29_NPZ):
            z29 = np.load(P29_NPZ)
        per_round, per_call = {}, {}
        # every seed that both data sets hold, not just seed 0: the 600-step legs of seeds
        # 1 and 2 are the same experiment as the five-seed census if their first 120 steps
        # are pilot 29's runs for those seeds, call for call.
        for key in [f"{c}_s{s}" for c in CONDS for s in range(5)]:
            old = p29.get(key)
            new = R["runs"].get(f"{key}_t600")
            if old is None or new is None or "1-120" not in new.get("segments", {}):
                continue
            d, dm = [], []
            for tt, o in old["rounds"].items():
                seg = new["segments"]["1-120"].get(tt)
                if seg is None:
                    continue
                d.append(max(abs(seg["median"] - o["median"]),
                             abs(seg["frac_gt"] - o["frac_gt"])))
                dm.append(int(seg["n"] == o["n"]))
            cd = None
            if z29 is not None and "ratios" in new:
                diffs = []
                for tt in old["rounds"]:
                    o = np.array(z29[f"{key}_r{tt}"], float)
                    n = np.array(new["ratios"][tt], float)
                    per = n.size / new["steps_run"]
                    m = (np.arange(n.size) // per + 1) <= 120
                    if o.size == int(m.sum()):
                        # both sides at the precision the archive stores, so a float32
                        # copy of an identical float64 value shows as 0.0 and not as 1e-8
                        diffs.append(float(np.max(np.abs(n[m].astype(np.float32)
                                                         - o.astype(np.float32))))
                                     if o.size else 0.0)
                cd = max(diffs) if diffs else None
            per_round[key] = dict(max_abs_diff_rounds=float(max(d)) if d else None,
                                  n_match=all(dm) if dm else None,
                                  clamps_per_step_match=int(
                                      new["clamps"] // new["steps_run"]
                                      == old["clamps"] // old["steps_run"]))
            per_call[key] = dict(max_abs_diff_per_call=cd,
                                 calls_compared=int(sum(
                                     len(z29[f"{key}_r{tt}"]) for tt in old["rounds"]
                                     if z29 is not None)))
        checks["pilot29_first120"] = dict(per_round=per_round, per_call=per_call)
    # every pair of runs of one condition and seed where one is a prefix of the other:
    # the shorter run must appear inside the longer one, call for call and range for range.
    pref = {}
    pairs = {}
    for cond in CONDS:
        for r in runs:
            if r["cond"] == cond:
                pairs.setdefault((cond, r["seed"]), True)
    for cond, seed in sorted(pairs):
        rs = sorted([r for r in runs if r["cond"] == cond and r["seed"] == seed],
                    key=lambda r: r["steps"])
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                a, b = rs[i], rs[j]
                if a["steps"] >= b["steps"] or "ratios" not in a:
                    continue
                sa = a["steps_run"]
                dd = []
                for seg, per_round in a.get("segments", {}).items():
                    x0, y0 = (int(v) for v in seg.split("-"))
                    if y0 > sa:
                        continue
                    for tt, x in per_round.items():
                        y = b.get("segments", {}).get(seg, {}).get(tt)
                        if y is None:
                            continue
                        dd.append(max(abs(x["median"] - y["median"]),
                                      abs(x["frac_gt"] - y["frac_gt"])))
                pc = []
                for tt, arr in a["ratios"].items():
                    n = np.array(b.get("ratios", {}).get(tt, []), np.float32)
                    m = np.array(arr, np.float32)
                    if n.size == 0:
                        continue
                    per = n.size / b["steps_run"]
                    k = int(np.sum((np.arange(n.size) // per + 1) <= sa))
                    if k == m.size:
                        pc.append(float(np.max(np.abs(n[:k] - m))))
                pref.setdefault(cond, {})[f"s{seed}:{a['steps']}_of_{b['steps']}"] = dict(
                    max_abs_diff_segments=float(max(dd)) if dd else None,
                    max_abs_diff_per_call=float(max(pc)) if pc else None,
                    calls_compared=int(sum(len(v) for v in a["ratios"].values())))
    checks["prefix"] = pref
    R["checks"] = checks
    R["summary"] = S
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--resummarize", action="store_true")
    a = ap.parse_args()
    parts = [int(v) for v in a.seeds.split("-")]
    lo, hi = (parts[0], parts[-1])
    seeds = tuple(range(lo, hi + 1))
    conds = tuple(a.conds.split(","))
    R = load()
    todo = [] if a.resummarize else [
        (c, s, a.steps) for c in conds for s in seeds
        if f"{c}_s{s}_t{a.steps}" not in R["runs"]
        or R["runs"][f"{c}_s{s}_t{a.steps}"]["steps"] != a.steps]
    print(f"runs to do: {len(todo)} at {a.steps} steps (workers {a.workers})", flush=True)
    if a.workers <= 1:
        for job in todo:
            rec = run_one(job)
            R["runs"][f"{rec['cond']}_s{rec['seed']}_t{rec['steps']}"] = rec
            save(R)
    elif todo:
        import multiprocessing as mp
        with mp.Pool(a.workers) as pool:
            for rec in pool.imap_unordered(run_one, todo):
                R["runs"][f"{rec['cond']}_s{rec['seed']}_t{rec['steps']}"] = rec
                save(R)
    n = save_npz(R)          # before the summary, which reads the per-call ratios back
    R = summarize(R)
    for r in R["runs"].values():
        r.pop("ratios", None)
    R["design"]["npz_arrays"] = n
    save(R)

    print(f"\n{'cond':>14} {'steps':>6} {'seeds':>5} {'calls':>8} {'>1.01 pooled':>12} "
          f"{'per seed':>22} {'median r3':>18}")
    for leg, S in R["summary"].items():
        for cond, s in S.items():
            r3 = s["rounds"].get("2", {})
            print(f"{cond:>14} {s['steps']:6d} {len(s['seeds']):5d} {s['calls']:8d} "
                  f"{s['frac_above_all']:12.5f} "
                  f"{s['rounds'].get('2', {}).get('frac_mean', float('nan')):9.5f}"
                  f"+-{s['rounds'].get('2', {}).get('frac_sd', float('nan')):.5f} "
                  f"{r3.get('median_mean', float('nan')):.4f}"
                  f"[{r3.get('median_min', float('nan')):.4f},"
                  f"{r3.get('median_max', float('nan')):.4f}]")
    print()
    for leg, S in R["summary"].items():
        for cond, s in S.items():
            for tt in ("2",):
                if tt not in s["rounds"]:
                    continue
                print(f"  {cond:>14} {leg} round 3: " + "  ".join(
                    f"{a}-{b}: med {s['segments'][f'{a}-{b}'][tt]['median']:.4f} "
                    f"gt1.01 {s['segments'][f'{a}-{b}'][tt]['frac_gt']:.4f}"
                    for a, b in SEGMENTS if f"{a}-{b}" in s["segments"]
                    and tt in s["segments"][f"{a}-{b}"]))
    print("\nchecks:", json.dumps(R["checks"], sort_keys=True)[:1200])
    print("wrote", os.path.basename(OUT), "and", os.path.basename(NPZ))


if __name__ == "__main__":
    main()
