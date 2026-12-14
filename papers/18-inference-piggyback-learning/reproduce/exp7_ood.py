"""Experiment 7 - is the OOD loss the price of adaptation, or of a runaway socket?

Two regularisers are compared on the vision and LLM streams:

  weight decay   A <- (1 - lam) A after every step (decoupled, no loss term)
  norm cap       project the socket onto ||A B||_F <= tau, or ||A B||_2 <= tau

For each setting the in-distribution and out-of-distribution scores are recorded
every 200 requests, so the id-ood frontier can be drawn rather than asserted.

usage: python exp7_ood.py <domain> <config> <seed>
       python exp7_ood.py summary
"""
import json
import os
import sys

import numpy as np

import pb_core as P
import piggyback as PG
import exp1_learn as E1
from prep_models import build_cached

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_ood.json")

CFG = {
    "vision": dict(k=64, lr=0.1, eps=1e-2,
                   variants={"none": dict(),
                             "wd1e-4": dict(wdecay=1e-4),
                             "wd1e-3": dict(wdecay=1e-3),
                             "fro25": dict(cap=25.0, cap_kind="fro"),
                             "fro100": dict(cap=100.0, cap_kind="fro"),
                             "fro400": dict(cap=400.0, cap_kind="fro"),
                             "spec5": dict(cap=5.0, cap_kind="spec"),
                             "spec20": dict(cap=20.0, cap_kind="spec")}),
    "llm": dict(k=32, lr=1e-2, eps=1e-2,
                variants={"none": dict(),
                          "wd1e-3": dict(wdecay=1e-3),
                          "wd1e-2": dict(wdecay=1e-2),
                          "fro4": dict(cap=4.0, cap_kind="fro"),
                          "fro12": dict(cap=12.0, cap_kind="fro"),
                          "spec1": dict(cap=1.0, cap_kind="spec"),
                          "spec4": dict(cap=4.0, cap_kind="spec")}),
}
SEEDS = [0, 1, 2, 3, 4]


def load():
    return json.load(open(PATH)) if os.path.exists(PATH) else {}


def save(d):
    json.dump(d, open(PATH + ".tmp", "w"), indent=1)
    os.replace(PATH + ".tmp", PATH)


def one(domain, var, seed):
    c = CFG[domain]
    pb = build_cached(domain, tap="late")
    kw = dict(c["variants"][var])
    o = PG.run_stream(pb, E1.DOM[domain]["target"], 2000, "pig2", r=8,
                      eps=c["eps"], lr=c["lr"], seed=seed, eval_every=200,
                      n_eval=192, final_n=512, k=c["k"], task_ood=E1.DOM[domain]["ood"],
                      gh="struct", **kw)
    M = o["A"] @ o["B"]
    return dict(seed=seed, score=o["final_score"], ood=o["final_ood"],
                norm_fro=float(np.linalg.norm(M)),
                norm_spec=float(np.linalg.svd(M, compute_uv=False)[0]),
                hist=[dict(step=h["step"], score=h["score"],
                           ood=h.get("score_ood")) for h in o["hist"]])


def main():
    res = load()
    if sys.argv[1] == "summary":
        for dm in res:
            for var, ent in res[dm].items():
                sc = [r["score"] for r in ent["runs"]]
                od = [r["ood"] for r in ent["runs"]]
                nf = [r["norm_fro"] for r in ent["runs"]]
                print("%-8s %-8s n=%d  id %.4f  ood %.4f  |M|_F %.1f" % (
                    dm, var, len(sc), np.mean(sc), np.mean(od), np.mean(nf)))
        return
    dm, var, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    ent = res.setdefault(dm, {}).setdefault(var, dict(runs=[]))
    if any(r["seed"] == seed for r in ent["runs"]):
        print("skip")
        return
    o = one(dm, var, seed)
    ent["runs"].append(o)
    save(res)
    print(dm, var, seed, round(o["score"], 4), round(o["ood"], 4),
          round(o["norm_fro"], 2), flush=True)


if __name__ == "__main__":
    main()
