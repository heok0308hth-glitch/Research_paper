"""Experiment 17 - the MeZO baseline at MeZO's own setting.

The v1 manuscript ran MeZO on the whole backbone with the same Adam learning-rate
grid as every other method ({3e-3, 1e-2, 3e-2, 1e-1}).  Adam normalises each
coordinate by its own RMS, so a cosine-0.003 estimate applied through Adam walks
every parameter at the step size: the baseline diverged (LLM 0.019, diffusion
0.191, speech 0.269, all below no adaptation) and the manuscript read that as
"no progress".  MeZO's own protocol is ZO-SGD with a small learning rate
(1e-7 to 1e-6 on OPT-class models).  This script re-runs the baseline that way.

  mezo_zosgd   theta <- theta - lr * ((L+ - L-)/(2 eps)) * z     (ZO-SGD)
  mezo_adam    the v1 protocol, kept for comparison              (Adam)

The learning rate (and the perturbation radius) is chosen on the two
development seeds 98/99 from a decade grid that contains lr = 0, so "does
nothing" is inside the grid; the reported numbers are seven seeds 0-6.

usage: python exp17_mezo_review.py            -> results_mezo_review.json
       python exp17_mezo_review.py tune <dm>
"""
import json
import os
import sys
import time

import numpy as np

import pb_core as P
import methods as ME
from prep_models import build_cached

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_mezo_review.json")

DOM = {
    "vision":    dict(target="thinInvert", ood="blurWide"),
    "llm":       dict(target="L5", ood="L6"),
    "diffusion": dict(target="tight", ood="tworing"),
    "speech":    dict(target="S4", ood="S7"),
}
LRS = [0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
CS = [1e-2, 1e-3]
DEV_SEEDS = [98, 99]
SEEDS = [0, 1, 2, 3, 4, 5, 6]
STEPS = 2000


def load():
    if os.path.exists(PATH):
        return json.load(open(PATH))
    return {}


def save(res):
    tmp = PATH + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, PATH)


def snapshot(pb):
    return [(p, p.d.copy()) for p in ME.params_of(pb.core)]


def restore(snap):
    for p, d in snap:
        p.d = d.copy()


def run_mezo(pb, task, steps, seed, lr, c, opt, snap=None):
    """MeZO on the whole backbone, two full forwards per request."""
    if snap is not None:
        restore(snap)
    params = ME.params_of(pb.core)
    rng = np.random.default_rng(seed + 31)
    zero = np.zeros((pb.d, 1)), np.zeros((1, pb.d))
    if opt == "adam":
        m = [np.zeros_like(p.d) for p in params]
        v = [np.zeros_like(p.d) for p in params]
    gen = P.stream(pb.domain, task, seed)
    t = 0
    hist = []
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
        # MeZO restores theta before the update: theta += eps z (back to centre).
        # Without this the perturbation is applied 2,000 times and the backbone
        # random-walks away from its pretrained weights, which is what the v1
        # baseline did.
        for p, z in zip(params, zs):
            p.d = p.d + c * z
        t += 1
        if opt == "zosgd":
            for p, z in zip(params, zs):
                p.d = p.d - lr * g * z
        else:
            for i, (p, z) in enumerate(zip(params, zs)):
                gr = g * z
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                p.d = p.d + lr * (m[i] / (1 - 0.9 ** t)) / (
                    np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        if (s + 1) % max(1, steps // 10) == 0:
            hist.append(float(np.mean([Lp, Lm])))
    A, B = P.init_socket(rng, pb.d, 8)
    out = dict(score=float(P.score(pb, A, B, task, n=512)),
               ood=float(P.score(pb, A, B, DOM[pb.domain]["ood"], n=512)),
               lr=lr, c=c, opt=opt, seed=seed, loss_hist=hist)
    if snap is not None:
        restore(snap)
    return out


def tune(dm, res):
    pb = build_cached(dm, tap="late")
    snap = snapshot(pb)
    tuned = res.setdefault("tuned", {}).setdefault(dm, {})
    for opt in ["zosgd", "adam"]:
        for c in CS:
            for lr in LRS:
                key = "%s_c%g_lr%g" % (opt, c, lr)
                if key in tuned:
                    continue
                sc, od = [], []
                for s in DEV_SEEDS:
                    o = run_mezo(pb, DOM[dm]["target"], STEPS, s, lr, c, opt, snap)
                    sc.append(o["score"])
                    od.append(o["ood"])
                tuned[key] = dict(lr=lr, c=c, opt=opt, scores=sc, oods=od,
                                  mean=float(np.mean(sc)),
                                  ood_mean=float(np.mean(od)))
                save(res)
                print(dm, key, "dev %.4f/%.4f" % (sc[0], sc[1]),
                      "mean %.4f" % np.mean(sc), flush=True)


def main():
    res = load()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "tune":
        tune(sys.argv[2], res)
        return
    only = sys.argv[2] if len(sys.argv) > 2 else None
    for dm in DOM:
        if only and dm != only:
            continue
        pb = build_cached(dm, tap="late")
        snap = snapshot(pb)
        tuned = res.setdefault("tuned", {}).setdefault(dm, {})
        if not tuned:
            tune(dm, res)
        best = {}
        for opt in ["zosgd", "adam"]:
            rows = [v for k, v in tuned.items() if v["opt"] == opt]
            sign = -1.0 if dm == "diffusion" else 1.0
            b = max(rows, key=lambda r: sign * r["mean"])
            best[opt] = b
            print(dm, opt, "best lr", b["lr"], "c", b["c"],
                  "dev %.4f" % b["mean"], "-> 7 seeds", flush=True)
            out = res.setdefault(dm, {}).setdefault(opt, {})
            if "runs" in out and len(out["runs"]) == len(SEEDS):
                continue
            out.update(lr=b["lr"], c=b["c"])
            out["runs"] = []
            for s in SEEDS:
                t0 = time.time()
                o = run_mezo(pb, DOM[dm]["target"], STEPS, s, b["lr"], b["c"], opt, snap)
                o["wall"] = time.time() - t0
                out["runs"].append(o)
                save(res)
                print("   seed", s, "score %.4f" % o["score"],
                      "ood %.4f" % o["ood"], flush=True)
        for opt in ["zosgd", "adam"]:
            r = res[dm][opt]
            sc = [x["score"] for x in r["runs"]]
            od = [x["ood"] for x in r["runs"]]
            r["mean"] = float(np.mean(sc))
            r["std"] = float(np.std(sc))
            r["ood_mean"] = float(np.mean(od))
            r["ood_std"] = float(np.std(od))
            save(res)
            print(dm, opt, "mean %.4f +- %.4f  ood %.4f +- %.4f"
                  % (r["mean"], r["std"], r["ood_mean"], r["ood_std"]))


if __name__ == "__main__":
    main()
