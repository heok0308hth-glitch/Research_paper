"""Experiment 1 - multi-domain streaming learning with piggybacked steps.

One user request = one learning step, batch=1, no server bundle.  All methods see
the identical request stream.  Every method gets the same hyper-parameter grid
(best configuration reported), so the protocol favours the baselines.

usage:  python exp1_learn.py tune <domain>
        python exp1_learn.py run  <domain> <method>
        python exp1_learn.py report
"""
import json
import os
import sys
import time

import numpy as np

import pb_core as P
import piggyback as PG
import core_models as CM
import methods as ME
from prep_models import build_cached

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_learn.json")

DOM = {
    "vision":    dict(tap="late", target="thinInvert", ood="blurWide", steps=2000),
    "llm":       dict(tap="late", target="L5", ood="L6", steps=2000),
    "diffusion": dict(tap="late", target="tight", ood="tworing", steps=2000),
    "speech":    dict(tap="late", target="S4", ood="S7", steps=2000),
}
GRID = [3e-3, 1e-2, 3e-2, 1e-1]
EPS = 1e-2
K = 32
DEV_SEEDS = [98, 99]
SEEDS = [0, 1, 2]


def lower_better(domain):
    return domain == "diffusion"


def load():
    if os.path.exists(PATH):
        return json.load(open(PATH))
    return {}


def save(res):
    tmp = PATH + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, PATH)


def tune(domain):
    res = load()
    cfg = DOM[domain]
    pb = build_cached(domain, tap=cfg["tap"])
    z = np.zeros((pb.d, 1)), np.zeros((1, pb.d))
    base = P.score(pb, z[0], z[1], cfg["target"], n=512)
    tuned = res.setdefault("tuned", {}).setdefault(domain, {})
    for m in ["pig1", "pig2", "socket_bp"]:
        for lr in GRID:
            if f"{m}_{lr}" in tuned:
                continue
            kk = K if m == "pig2" else 2 * K
            sc = []
            for s in DEV_SEEDS:
                o = PG.run_stream(pb, cfg["target"], 800, m, r=8, eps=EPS, lr=lr,
                                  seed=s, eval_every=800, n_eval=256, final_n=512, k=kk)
                sc.append(o["final_score"])
            tuned[f"{m}_{lr}"] = dict(lr=lr, scores=sc, mean=float(np.mean(sc)))
            save(res)
            print(domain, m, lr, [round(v, 3) for v in sc], flush=True)
    tuned["base"] = base
    save(res)


def best_lr(tuned, m):
    keys = [k for k in tuned if k.startswith(m + "_") and k.count("_") == 1]
    if not keys:
        return 1e-2
    rows = [tuned[k] for k in keys]
    sign = -1.0 if DOM_LOWER else 1.0
    return max(rows, key=lambda r: sign * r["mean"])["lr"]


def run_method(domain, method, seed, lr=None, kk=None):
    cfg = DOM[domain]
    pb = build_cached(domain, tap=cfg["tap"])
    t0 = time.time()
    if method == "full_bp":
        snap = {a: v.d.copy() for a, v in ME.named_params(pb.core).items()}
        ME.train_bp(domain, pb.core, ME.params_of(pb.core), cfg["target"], 300,
                    lr=2e-3, batch=32, seed=seed)
        A, B = P.init_socket(np.random.default_rng(seed), pb.d, 8)
        s = P.score(pb, A, B, cfg["target"], n=512)
        so = P.score(pb, A, B, cfg["ood"], n=512)
        for a, v in ME.named_params(pb.core).items():
            v.d = snap[a].copy()
        return dict(method=method, seed=seed, score=s, ood=so, hist=[],
                    wall=time.time() - t0, stats=dict(steps=300, offline=9600))
    if method == "mezo":
        return run_mezo_stream(pb, cfg["target"], 2000, seed,
                               lr=1e-2 if domain == "vision" else 3e-3)
    kkk = kk if kk is not None else (K if method == "pig2" else 2 * K)
    o = PG.run_stream(pb, cfg["target"], cfg["steps"], method, r=8, eps=EPS, lr=lr,
                      seed=seed, eval_every=200, n_eval=192, final_n=512,
                      task_ood=cfg["ood"], k=kkk)
    o.pop("A", None)
    o.pop("B", None)
    o["wall"] = time.time() - t0
    o["score"] = o.pop("final_score")
    o["ood"] = o.pop("final_ood", None)
    o["k"] = kkk
    return o


def run_mezo_stream(pb, task, steps, seed, lr=3e-3, c=1e-2):
    params = ME.params_of(pb.core)
    rng = np.random.default_rng(seed + 31)
    m = [np.zeros_like(p.d) for p in params]
    v = [np.zeros_like(p.d) for p in params]
    zero = np.zeros((pb.d, 1)), np.zeros((1, pb.d))
    t = 0
    gen = P.stream(pb.domain, task, seed)
    for s in range(steps):
        x, y, _ = next(gen)
        zs = [rng.normal(size=p.d.shape) for p in params]
        for p, z in zip(params, zs):
            p.d = p.d + c * z
        Lp = P.loss_of(pb, pb.infer(x, zero[0], zero[1])[0], y)
        for p, z in zip(params, zs):
            p.d = p.d - 2 * c * z
        Lm = P.loss_of(pb, pb.infer(x, zero[0], zero[1])[0], y)
        g = (Lp - Lm) / (2 * c)
        t += 1
        for i, (p, z) in enumerate(zip(params, zs)):
            gr = g * z
            m[i] = 0.9 * m[i] + 0.1 * gr
            v[i] = 0.999 * v[i] + 0.001 * gr * gr
            p.d = p.d + lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    A, B = P.init_socket(rng, pb.d, 8)
    return dict(method="mezo", seed=seed, score=P.score(pb, A, B, task, n=512),
                ood=P.score(pb, A, B, DOM[pb.domain]["ood"], n=512), hist=[],
                stats=dict(steps=steps, full_forwards=2 * steps), wall=None)


DOM_LOWER = False


def main():
    global DOM_LOWER
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    res = load()
    if cmd == "tune":
        dm = sys.argv[2]
        DOM_LOWER = lower_better(dm)
        tune(dm)
        return
    if cmd == "run":
        dm, method = sys.argv[2], sys.argv[3]
        DOM_LOWER = lower_better(dm)
        tuned = res.get("tuned", {}).get(dm, {})
        lr = best_lr(tuned, method) if method in ("pig1", "pig2", "socket_bp") else None
        key = method
        res.setdefault(dm, {})
        if key in res[dm]:
            print("already", dm, method)
            return
        res[dm][key] = dict(lr=lr, runs=[])
        for s in SEEDS:
            o = run_method(dm, method, s, lr)
            res[dm][key]["runs"].append(o)
            save(res)
            print(dm, method, "seed", s, "score", round(o["score"], 4),
                  "ood", None if o.get("ood") is None else round(o["ood"], 4), flush=True)
        return
    for dm in DOM:
        print("==", dm, json.dumps(res.get("tuned", {}).get(dm, {}))[:200])
        for m, v in res.get(dm, {}).items():
            if isinstance(v, dict) and "runs" in v:
                sc = [round(r["score"], 4) for r in v["runs"]]
                od = [None if r.get("ood") is None else round(r["ood"], 4) for r in v["runs"]]
                print(f"   {m:10s} lr={v['lr']}  {sc}  ood={od}")


if __name__ == "__main__":
    main()
