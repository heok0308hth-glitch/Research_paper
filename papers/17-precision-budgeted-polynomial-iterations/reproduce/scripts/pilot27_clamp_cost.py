#!/usr/bin/env python3
"""
Pilot 27 - what the window clamp costs, and how few power iterations it can get away with.

The paper offers the certified-window clamp (pilot 23) as the alternative to a larger safety
factor: over 210,000 Muon calls at s = 1.01 no run left its window.  A reviewer asked the
missing number - the price.  The clamp has to estimate sigma_max of every intermediate X
after every Newton-Schulz round, six times per call, and nothing in the paper says what that
costs or how accurate the estimate has to be.

Modes, all with the same kernel, data, model, seeds and divergence definition as pilot 25:

  none    the shipped point (s = 1.01), no clamp                     the reference
  pi1     warm-start power iteration, 1 iteration  (2 mat-vecs per clamp)
  pi2     warm-start power iteration, 2 iterations (4 mat-vecs)
  pi4     warm-start power iteration, 4 iterations (8 mat-vecs)     pilot 23's estimator
  gersh   Gershgorin: max row sum of |X|, O(mn) with no mat-vec
  frob    Frobenius: ||X||_F >= sigma_max, O(mn) with no mat-vec

The vector of a warm iteration is kept per layer across rounds and steps, which is what an
implementation would do; a cold restart from a uniform vector is the case we do not run.

Stage `accuracy` asks how far each estimator is from the true sigma_max (one SVD per
sampled X, no training), stage `census` asks how many of 25 runs leave the window, and
stage `cost` asks what the estimator adds: FLOPs per call counted from the layer shapes and
Newton-Schulz round, and wall-clock per training step measured on this machine (written to
pilot27_timing.json, not to the deterministic results file).

    python3 pilot27_clamp_cost.py --stage accuracy
    python3 pilot27_clamp_cost.py --stage census --workers 2
    python3 pilot27_clamp_cost.py --stage cost
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pilot21_loss_phase_and_scheduler import (  # noqa: E402
    CUSH, ELL0, get_data, layers_of, loss_and_grads, norm_est, preset, quant,
)
from pilot7_pert_aware_design import pe_coeffs  # noqa: E402

RES = os.path.join(HERE, "pilot27_results.json")
TIM = os.path.join(HERE, "pilot27_timing.json")
STEPS = 400
SEEDS = tuple(range(25))
TASKS = ("digits", "diabetes")
MODES = ("none", "pi1", "pi2", "pi4", "gersh", "frob")
K_DEF, LR = 6, 0.01
DIV_THR = 1e3


def load():
    if os.path.exists(RES):
        with open(RES) as f:
            return json.load(f)
    return {"runs": {}}


def save(R):
    R["census"] = analyse(R["runs"])
    tmp = RES + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=1, sort_keys=True)
    os.replace(tmp, RES)


# ---------------------------------------------------------------- the estimators
def est_pi(X, iters, v):
    """Power iteration from a carried vector; returns (estimate, vector)."""
    m, n = X.shape
    if n <= m:
        if v is None or v.size != n:
            v = np.ones(n) / np.sqrt(n)
        for _ in range(iters):
            w = X @ v
            nw = np.linalg.norm(w) + 1e-300
            w /= nw
            v = X.T @ w
            v /= np.linalg.norm(v) + 1e-300
        return float(np.linalg.norm(X @ v)), v
    if v is None or v.size != m:
        v = np.ones(m) / np.sqrt(m)
    for _ in range(iters):
        w = X.T @ v
        w /= np.linalg.norm(w) + 1e-300
        v = X @ w
        v /= np.linalg.norm(v) + 1e-300
    return float(np.linalg.norm(X.T @ v)), v


def est_gersh(X):
    """Gershgorin on XX^T would need a product; the row-sum bound on X itself is used."""
    return float(np.abs(X).sum(1).max())


def est_frob(X):
    return float(np.sqrt((X ** 2).sum()))


def estimate(mode, X, state):
    if mode == "pi1":
        return est_pi(X, 1, state.get("v")) + (1,)
    if mode == "pi2":
        return est_pi(X, 2, state.get("v")) + (1,)
    if mode == "pi4":
        return est_pi(X, 4, state.get("v")) + (1,)
    if mode == "gersh":
        return est_gersh(X), state.get("v"), 0
    if mode == "frob":
        return est_frob(X), state.get("v"), 0
    raise ValueError(mode)


# ---------------------------------------------------------------- one run
def run_census(task, mode, seed, steps=STEPS, K=K_DEF, lr=LR):
    Xtr, ytr, Xva, yva = get_data(task, seed)
    rs = np.random.RandomState(1000 + seed)
    Ws, W5, dims = layers_of(task, rs)
    b5 = np.zeros(W5.shape[0])
    ms = [np.zeros_like(W) for W in Ws]
    aW5 = np.zeros_like(W5); vW5 = np.zeros_like(W5)
    ab5 = np.zeros_like(b5); vb5 = np.zeros_like(b5)
    co, cast_fmt, step_fmts, safety = preset("e5m2", K)
    _, win = pe_coeffs(ELL0, K, CUSH, safety)
    state = [dict(v=None) for _ in Ws]
    div, reason, div_step, div_layer, calls = False, "completed", None, None, 0
    clamps = binds = 0
    shrink = 0.0
    t = -1
    for t in range(steps):
        idx = rs.choice(len(ytr), min(256, len(ytr)), replace=False)
        loss, gs, dW5, db5 = loss_and_grads(task, Ws, W5, b5, Xtr[idx], ytr[idx])
        for l, (W, g) in enumerate(zip(Ws, gs)):
            ms[l] = 0.95 * ms[l] + g
            upd = g + 0.95 * ms[l]
            nev = norm_est(upd)
            X = quant(upd / nev, cast_fmt)
            for tt, ((a, b, c), fmt) in enumerate(zip(co, step_fmts)):
                A = X @ X.T
                B = quant(b * A + c * (A @ A), fmt)
                X = quant(a * X + B @ X, fmt)
                if mode != "none":
                    ub = win[min(tt + 1, len(win) - 1)][1]
                    tp, v, _ = estimate(mode, X, state[l])
                    state[l]["v"] = v
                    clamps += 1
                    if tp > ub:
                        binds += 1
                        shrink += float(tp / ub)
                        X = X * (ub / tp)
            calls += 1
            step_lr = lr * 0.2 * np.sqrt(max(W.shape))
            W -= step_lr * X
            if not np.all(np.isfinite(W)) or np.abs(W).max() > DIV_THR:
                div, reason, div_step, div_layer = True, "weight_blowup", t, l
                break
        if div:
            break
        aW5 = 0.9 * aW5 + 0.1 * dW5; vW5 = 0.999 * vW5 + 0.001 * dW5 ** 2
        W5 -= 3e-3 * (aW5 / (1 - 0.9 ** (t + 1))) / (np.sqrt(vW5 / (1 - 0.999 ** (t + 1))) + 1e-8)
        ab5 = 0.9 * ab5 + 0.1 * db5; vb5 = 0.999 * vb5 + 0.001 * db5 ** 2
        b5 -= 3e-3 * (ab5 / (1 - 0.9 ** (t + 1))) / (np.sqrt(vb5 / (1 - 0.999 ** (t + 1))) + 1e-8)
        if not np.isfinite(loss):
            div, reason, div_step, div_layer = True, "nonfinite_loss", t, len(Ws) - 1
            break
    return {"task": task, "mode": mode, "seed": seed, "safety": float(safety),
            "layers": len(Ws), "steps_run": (div_step + 1 if div else t + 1),
            "finished": not div, "stop_reason": reason, "div_step": div_step,
            "div_layer": div_layer, "calls": calls, "final_loss": float(loss),
            "clamps": clamps, "binds": binds,
            "mean_shrink_on_bind": (float(shrink / binds) if binds else None)}


def _work(a):
    return run_census(*a)


def collect(tasks, modes, seeds, workers, limit=None):
    R = load()
    todo = [(tk, md, sd) for tk in tasks for md in modes for sd in seeds
            if f"{tk}_{md}_s{sd}" not in R["runs"]]
    print(f"  runs to do: {len(todo)} (workers {workers})", flush=True)
    if limit:
        todo = todo[:limit]
        print(f"  this batch: {len(todo)}", flush=True)
    if not todo:
        return R
    if workers <= 1:
        for i, a in enumerate(todo):
            r = run_census(*a)
            R["runs"][f"{r['task']}_{r['mode']}_s{r['seed']}"] = r
            print(f"  [{i + 1}/{len(todo)}] {r['task']:>8} {r['mode']:>5} s{r['seed']:<2} "
                  f"{'OK  ' if r['finished'] else 'DIV '} step {r['steps_run']:5d} "
                  f"binds {r['binds']:4d}", flush=True)
            save(R)
    else:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(_work, todo)):
                R["runs"][f"{r['task']}_{r['mode']}_s{r['seed']}"] = r
                print(f"  [{i + 1}/{len(todo)}] {r['task']:>8} {r['mode']:>5} s{r['seed']:<2} "
                      f"{'OK  ' if r['finished'] else 'DIV '} step {r['steps_run']:5d} "
                      f"binds {r['binds']:4d}", flush=True)
                save(R)
    return R


def wilson(k, n, z=1.959963984540054):
    if n <= 0:
        return (None, None)
    p = k / n
    dd = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / dd
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd
    return (max(0.0, c - h), min(1.0, c + h))


def analyse(runs):
    out = {}
    for tk in TASKS:
        for md in MODES:
            keys = [k for k in runs if runs[k]["task"] == tk and runs[k]["mode"] == md]
            if not keys:
                continue
            rows = [runs[k] for k in sorted(keys, key=lambda x: runs[x]["seed"])]
            n = len(rows)
            k = sum(not r["finished"] for r in rows)
            calls = sum(r["calls"] for r in rows)
            clamps = sum(r["clamps"] for r in rows)
            binds = sum(r["binds"] for r in rows)
            lo, hi = wilson(k, calls)
            out[f"{tk}_{md}"] = {
                "runs": n, "diverged": k, "run_rate": k / n, "run_ci95": list(wilson(k, n)),
                "calls": calls, "hazard_per_call": k / calls if calls else None,
                "hazard_ci95": [lo, hi],
                "clamps": clamps, "binds": binds,
                "bind_rate": binds / clamps if clamps else None,
                "mean_shrink_on_bind": float(np.mean([r["mean_shrink_on_bind"] for r in rows
                                                      if r["mean_shrink_on_bind"]]))
                if any(r["mean_shrink_on_bind"] for r in rows) else None,
                "final_loss_median": float(np.median([r["final_loss"] for r in rows])),
                "div_seeds": [r["seed"] for r in rows if not r["finished"]]}
    return out


# ---------------------------------------------------------------- stages
def stage_accuracy():
    """How far is each estimator from the true sigma_max on real intermediates?"""
    print("=" * 112)
    print("[accuracy] estimator / true sigma_max on intermediates of a real training run")
    print("=" * 112)
    out = {}
    for task in TASKS:
        Xtr, ytr, Xva, yva = get_data(task, 0)
        rs = np.random.RandomState(1000)
        Ws, W5, dims = layers_of(task, rs)
        b5 = np.zeros(W5.shape[0])
        ms = [np.zeros_like(W) for W in Ws]
        co, cast_fmt, step_fmts, safety = preset("e5m2", K_DEF)
        state = [dict(v=None) for _ in Ws]
        rec = {md: [] for md in ("pi1", "pi2", "pi4", "gersh", "frob")}
        use = {md: [] for md in rec}
        nmat = 0
        for t in range(40):
            idx = rs.choice(len(ytr), min(256, len(ytr)), replace=False)
            loss, gs, dW5, db5 = loss_and_grads(task, Ws, W5, b5, Xtr[idx], ytr[idx])
            for l, (W, g) in enumerate(zip(Ws, gs)):
                ms[l] = 0.95 * ms[l] + g
                upd = g + 0.95 * ms[l]
                X = quant(upd / norm_est(upd), cast_fmt)
                for tt, ((a, b, c), fmt) in enumerate(zip(co, step_fmts)):
                    A = X @ X.T
                    B = quant(b * A + c * (A @ A), fmt)
                    X = quant(a * X + B @ X, fmt)
                    true = float(np.linalg.norm(X, 2))
                    for md in ("pi1", "pi2", "pi4"):
                        tp, v, _ = estimate(md, X, state[l])
                        state[l]["v"] = v
                        use[md].append(tp / true)
                    rec["gersh"].append(est_gersh(X) / true)
                    rec["frob"].append(est_frob(X) / true)
                    nmat += 1
                W -= 0.002 * X
        for md in ("pi1", "pi2", "pi4"):
            rec[md] = use[md]
        out[task] = {md: dict(n=len(rec[md]), median=float(np.median(rec[md])),
                              lo=float(np.min(rec[md])), hi=float(np.max(rec[md])),
                              frac_below_1=float(np.mean(np.array(rec[md]) < 1.0)),
                              frac_within_5=float(np.mean(np.abs(np.array(rec[md]) - 1) < 0.05)))
                     for md in rec}
        print(f"\n  {task}: {nmat} intermediates, estimator / true sigma_max")
        print(f"  {'estimator':>9} {'median':>8} {'span':>16} {'< 1 (unsafe)':>13} "
              f"{'within 5%':>10}")
        for md in ("pi1", "pi2", "pi4", "gersh", "frob"):
            v = out[task][md]
            print(f"  {md:>9} {v['median']:8.3f} {v['lo']:7.3f}-{v['hi']:8.3f} "
                  f"{v['frac_below_1'] * 100:12.1f}% {v['frac_within_5'] * 100:9.1f}%")
    R = load()
    R["accuracy"] = out
    save(R)
    print("\nwrote", RES)


def stage_cost():
    """FLOPs per call from the shapes, and wall-clock per step on this machine."""
    print("=" * 112)
    print("[cost] FLOPs per Muon call, and wall-clock per training step")
    print("=" * 112)
    R = load()
    out = {"flops": {}, "wall": {}}
    MUL = {"none": 0, "pi1": 4, "pi2": 8, "pi4": 16, "gersh": 2, "frob": 2}
    for task in TASKS:
        Ws, W5, dims = layers_of(task, np.random.RandomState(1000))
        body = 0.0
        for W in Ws:
            m, n = W.shape
            body += K_DEF * (4.0 * m * m * n + 2.0 * m ** 3)
        est = {}
        for md in MODES:
            est[md] = 0.0
            if md == "none":
                continue
            for W in Ws:
                m, n = W.shape
                # per clamp: MUL[md] * m * n multiply-adds (2 flops each) x K clamps per call
                est[md] += K_DEF * 2.0 * MUL[md] * m * n
        out["flops"][task] = dict(
            body_per_call=body,
            **{md: dict(per_call=est[md], ratio=(est[md] / body if body else None))
               for md in MODES if md != "none"})
        print(f"\n  {task}: layers {[W.shape for W in Ws]}")
        print(f"    Newton-Schulz body per call (6 rounds x (2m2n + 2m3 + 2m2n)): "
              f"{body / 1e6:.2f} MFLOP")
        for md in MODES:
            if md == "none":
                continue
            e = out["flops"][task][md]
            print(f"    {md:>5}: {e['per_call'] / 1e6:7.3f} MFLOP  "
                  f"({e['ratio'] * 100:5.2f}% of the body)")

    # wall-clock: 200 steps requested, 3 seeds, time divided by the steps actually run
    print(f"\n  end-to-end wall-clock per training step (200 steps, 3 seeds, steps actually run)")
    for task in TASKS:
        for md in MODES:
            ts = []
            for sd in (0, 1, 2):
                t0 = time.perf_counter()
                r = run_census(task, md, sd, steps=200)
                ts.append((time.perf_counter() - t0) / r["steps_run"])
            out["wall"][f"{task}_{md}"] = float(np.median(ts))
            print(f"    {task:>8} {md:>5}: {np.median(ts) * 1e3:7.2f} ms/step", flush=True)
    base = {tk: out["wall"][f"{tk}_none"] for tk in TASKS}
    for tk in TASKS:
        for md in MODES:
            if md == "none":
                continue
            out["wall"][f"{tk}_{md}_overhead"] = (out["wall"][f"{tk}_{md}"] / base[tk]) - 1.0
    print()
    for tk in TASKS:
        print(f"    {tk}: " + "  ".join(
            f"{md} {out['wall'][f'{tk}_{md}_overhead'] * 100:+.1f}%"
            for md in MODES if md != "none"))

    # the estimator's own time, measured inside the loop (wrapped call, 3 seeds)
    print(f"\n  the estimator's own time per training step, measured in the loop")
    global estimate
    orig_est = estimate
    acc = {"t": 0.0, "n": 0}

    def _timed(mode, X, state):
        t0 = time.perf_counter()
        r = orig_est(mode, X, state)
        acc["t"] += time.perf_counter() - t0
        acc["n"] += 1
        return r

    for task in TASKS:
        for md in ("pi1", "pi2", "pi4", "gersh", "frob"):
            per = []
            for sd in (0, 1, 2):
                acc["t"] = 0.0
                acc["n"] = 0
                estimate = _timed
                r = run_census(task, md, sd, steps=200)
                estimate = orig_est
                per.append(acc["t"] / r["steps_run"])
            out["wall"][f"{task}_{md}_est_per_step"] = float(np.median(per))
            print(f"    {task:>8} {md:>5}: {np.median(per) * 1e3:6.3f} ms/step "
                  f"({np.median(per) / out['wall'][f'{task}_{md}'] * 100:4.1f}% of that "
                  f"mode's own step)", flush=True)

    # component timing: one Newton-Schulz round against one clamp, same matrix
    print(f"\n  component wall-clock: one round of the body against one clamp (200 reps)")
    comp = {}
    rs = np.random.RandomState(7)
    co, cast_fmt, step_fmts, safety = preset("e5m2", K_DEF)
    for shape in ((128, 128), (128, 64), (64, 64), (64, 10)):
        X = quant(rs.randn(*shape) / np.sqrt(shape[0]), cast_fmt)
        st = dict(v=None)
        t0 = time.perf_counter()
        for _ in range(200):
            A = X @ X.T
            B = quant(0.5 * A + 0.1 * (A @ A), cast_fmt)
            Y = quant(0.4 * X + B @ X, cast_fmt)
        t_round = (time.perf_counter() - t0) / 200
        row = dict(round_ms=t_round * 1e3)
        for md in ("pi1", "pi2", "pi4", "gersh", "frob"):
            t0 = time.perf_counter()
            for _ in range(200):
                tp, v, _ = estimate(md, X, st)
                st["v"] = v
            t_est = (time.perf_counter() - t0) / 200
            row[md] = dict(est_ms=t_est * 1e3, ratio_to_round=t_est / t_round)
        comp[f"{shape[0]}x{shape[1]}"] = row
        print(f"    {shape[0]:>3}x{shape[1]:<3}: round {row['round_ms']:6.3f} ms  " + "  ".join(
            f"{md} {row[md]['est_ms']:5.3f} ms ({row[md]['ratio_to_round'] * 100:5.1f}% of a round)"
            for md in ("pi1", "pi2", "pi4", "gersh", "frob")))
    out["components"] = comp
    with open(TIM, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("\nwrote", TIM)


def report(R):
    print("\n" + "=" * 112)
    print("the clamp census: 400 steps, 25 seeds, s = 1.01, divergence per run and per call")
    print("=" * 112)
    for k in sorted(R["census"]):
        c = R["census"][k]
        hz = c["hazard_per_call"] or 0.0
        print(f"  {k:>16}: {c['diverged']:2d}/{c['runs']:2d} runs  calls {c['calls']:6d}  "
              f"hazard {100 * hz:.4f}%  binds {c['binds']:6d}/{c['clamps']:6d} "
              f"({100 * (c['bind_rate'] or 0):5.1f}%)  shrink x{c['mean_shrink_on_bind'] or 0:.2f}"
              f"  loss {c['final_loss_median']:.4g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="census")
    ap.add_argument("--seeds", default="0-24")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.stage == "accuracy":
        stage_accuracy()
        return
    if a.stage == "cost":
        stage_cost()
        return
    lo, hi = (int(x) for x in a.seeds.split("-"))
    R = collect(TASKS, MODES, tuple(range(lo, hi + 1)), a.workers, a.limit or None)
    R["design"] = {"steps": STEPS, "seeds": [0, 24], "K": K_DEF, "lr": LR, "safety": 1.01,
                   "divergence": "a weight above 1e3 in magnitude, or a weight, loss or "
                                 "update that stops being finite",
                   "clamp": "after every Newton-Schulz round, the state is scaled into the "
                            "certified window when the estimate exceeds its upper edge",
                   "estimator": {"pi1/pi2/pi4": "power iteration, warm-started per layer "
                                                "across rounds and steps",
                                 "gersh": "max row sum of |X|",
                                 "frob": "||X||_F"},
                   "python": sys.version.split()[0], "numpy": np.__version__}
    save(R)
    report(R)
    print("\nwrote", RES)


if __name__ == "__main__":
    main()
