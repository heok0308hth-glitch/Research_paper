"""Re-run the main-table protocol (exp1/exp4: 2,000 requests, seeds 0-6, the
dev-tuned learning rates of results_learn.json) for estimators the published
Table 2 does not contain:

  pig2s   two-point, rank-1 structured probes (the estimator the cost claims are
          about; Table 2 of v5 used dense probes, piggyback.run_stream gh='dense')
  pig1s   one-point + control variate, rank-1 structured, k=64 (65 rows)
  jvp     forward-mode ghost (exact directional derivatives), rank-1, k=32
  jvp64   same, k=64
  sbp     socket backpropagation at a given learning rate (the v5 selection
          code never tuned it: exp4.best_lr drops keys with two underscores)

usage: python run_toys.py <repro_dir> <domain> <method> <seeds,comma> [lr]
"""
import json
import os
import sys
import time

REPRO = os.path.abspath(sys.argv[1])
sys.path.insert(0, REPRO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import pb_core as P  # noqa: E402
import piggyback as PG  # noqa: E402
import jvp_ghost as JG  # noqa: E402
from prep_models import build_cached  # noqa: E402

DOM = {
    "llm": dict(target="L5", ood="L6", lr=0.01),
    "diffusion": dict(target="tight", ood="tworing", lr=0.003),
    "speech": dict(target="S4", ood="S7", lr=0.003),
}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

MODE = {"jvp": None}
orig_struct = PG.ghost_step_struct


def dispatch(pb, x, y, A, B, eps, rng, mode="two", k=1, geom="rad"):
    if MODE["jvp"]:
        return JG.ghost_step_jvp(pb, x, y, A, B, eps, rng, "jvp", k, geom)
    return orig_struct(pb, x, y, A, B, eps, rng, mode, k, geom)


PG.ghost_step_struct = dispatch


def main():
    dm, method = sys.argv[2], sys.argv[3]
    seeds = [int(s) for s in sys.argv[4].split(",")]
    cfg = DOM[dm]
    lr = float(sys.argv[5]) if len(sys.argv) > 5 else cfg["lr"]
    pb = build_cached(dm, tap="late")
    path = os.path.join(OUT, "toys_%s_%s_lr%g.json" % (dm, method, lr))
    res = json.load(open(path)) if os.path.exists(path) else {"runs": []}
    done = {r["seed"] for r in res["runs"]}
    for s in seeds:
        if s in done:
            continue
        t0 = time.time()
        if method == "pig2d":                      # the published Table-2 estimator
            MODE["jvp"] = False
            o = PG.run_stream(pb, cfg["target"], 2000, "pig2", r=8, eps=1e-2, lr=lr,
                              seed=s, eval_every=200, n_eval=192, final_n=512,
                              task_ood=cfg["ood"], k=32)
        elif method == "sbp":
            o = PG.run_stream(pb, cfg["target"], 2000, "socket_bp", r=8, eps=1e-2, lr=lr,
                              seed=s, eval_every=200, n_eval=192, final_n=512,
                              task_ood=cfg["ood"], k=32)
        else:
            MODE["jvp"] = method.startswith("jvp")
            base = "pig1" if method == "pig1s" else "pig2"
            kk = {"pig2s": 32, "pig1s": 64, "jvp": 32, "jvp64": 64}[method]
            o = PG.run_stream(pb, cfg["target"], 2000, base, r=8, eps=1e-2, lr=lr,
                              seed=s, eval_every=200, n_eval=192, final_n=512,
                              task_ood=cfg["ood"], k=kk, gh="struct")
        res["runs"].append(dict(seed=s, score=o["final_score"], ood=o.get("final_ood"),
                                curve=[(e["step"], e["score"]) for e in o["hist"]],
                                wall=time.time() - t0))
        res["meta"] = dict(domain=dm, method=method, lr=lr, steps=2000, eps=1e-2)
        json.dump(res, open(path + ".tmp", "w"), indent=1)
        os.replace(path + ".tmp", path)
        print(dm, method, lr, "seed", s, "score %.4f ood %s  %.0fs"
              % (o["final_score"], o.get("final_ood"), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
