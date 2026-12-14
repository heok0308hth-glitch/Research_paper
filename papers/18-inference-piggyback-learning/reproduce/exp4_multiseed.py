"""Experiment 4 - five-to-seven seed statistics for the main table.

The learning runs of exp1 were done on three seeds (0,1,2) with the learning
rate chosen on two held-out development seeds (98,99).  Here the same protocol
is extended to seeds 0..6 and summarised with mean, standard deviation and a
95% Student-t confidence interval, so the spread of the single request stream
is visible rather than hidden behind one number.

usage: python exp4_multiseed.py <domain> <seed>
       python exp4_multiseed.py summary
"""
import json
import os
import sys

import numpy as np

import exp1_learn as E1

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_learn.json")
SUMPATH = os.path.join(HERE, "results_summary.json")
METHODS = ["noadapt", "pig1", "pig2", "socket_bp", "full_bp", "mezo"]
SEEDS = [0, 1, 2, 3, 4, 5, 6]


def best_lr(tuned, m, lower):
    keys = [k for k in tuned if k.startswith(m + "_") and k.count("_") == 1]
    if not keys:
        return 1e-2
    rows = [tuned[k] for k in keys]
    sign = -1.0 if lower else 1.0
    return max(rows, key=lambda r: sign * r["mean"])["lr"]


def add_run(domain, method, seed):
    res = E1.load()
    dm = domain
    lower = E1.lower_better(dm)
    tuned = res.get("tuned", {}).get(dm, {})
    lr = best_lr(tuned, method, lower) if method in ("pig1", "pig2", "socket_bp") else None
    entry = res.setdefault(dm, {}).setdefault(method, dict(lr=lr, runs=[]))
    entry["lr"] = lr
    have = [int(r.get("_seed", i)) for i, r in enumerate(entry["runs"])]
    if seed in have:
        print("skip", domain, method, seed)
        return
    o = E1.run_method(dm, method, seed, lr)
    o["_seed"] = seed
    entry["runs"].append(o)
    entry["runs"].sort(key=lambda r: r.get("_seed", 0))
    E1.save(res)
    print(dm, method, "seed", seed, "score", round(o["score"], 4),
          "ood", None if o.get("ood") is None else round(o["ood"], 4), flush=True)


def t95(n):
    return {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}.get(n, 1.96)


def summary():
    res = E1.load()
    out = {}
    for dm in E1.DOM:
        out[dm] = {}
        for m in METHODS:
            runs = res.get(dm, {}).get(m, {}).get("runs", [])
            if not runs:
                continue
            sc = np.array([r["score"] for r in runs], float)
            od = np.array([r["ood"] for r in runs if r.get("ood") is not None], float)
            n = len(sc)
            rec = dict(n=n, mean=float(sc.mean()), std=float(sc.std(ddof=1)) if n > 1 else 0.0,
                       seeds=[round(float(v), 6) for v in sc],
                       ci95=float(t95(n) * sc.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                       lr=res[dm][m].get("lr"))
            if od.size:
                rec.update(ood_mean=float(od.mean()),
                           ood_std=float(od.std(ddof=1)) if od.size > 1 else 0.0,
                           ood_seeds=[round(float(v), 6) for v in od])
            out[dm][m] = rec
            print("%-10s %-10s n=%d  %.4f +- %.4f (ci95 %.4f)  ood %.4f +- %.4f" % (
                dm, m, n, rec["mean"], rec["std"], rec["ci95"],
                rec.get("ood_mean", float("nan")), rec.get("ood_std", float("nan"))))
    json.dump(out, open(SUMPATH, "w"), indent=1)
    print("saved", SUMPATH)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        add_run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
