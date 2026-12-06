"""Experiment 9 - one-sided FZOO (N-FUSE style) vs antithetic two-point (IP-ZTL).

N-FUSE (Bocha, 2025, under review) estimates the direction with a one-sided
loss difference over B perturbation slots; IP-ZTL uses the symmetric two-point
difference.  This experiment isolates that choice: same backbone, same socket,
same request stream, same learning-rate protocol, same seed set.  Three arms:

  fzoo1      one-sided, baseline = the loss of the user's own answer (the
             strongest possible one-sided variant: the baseline is free)
  pig2       antithetic two-point, same probe count k        (2k ghost rows)
  pig2_half  antithetic two-point, k/2 probes                (k ghost rows,
             i.e. the same ghost-evaluation budget as fzoo1)

It also measures the single-step direction error of both estimators against the
exact socket gradient on a warmed socket (cosine and directional-derivative
relative error), so the convergence difference can be attributed.

usage: python exp9_nfuse_ablation.py run <domain> <arm> <seed>
       python exp9_nfuse_ablation.py dir <domain>
       python exp9_nfuse_ablation.py summary
"""
import json
import os
import sys

import numpy as np

import pb_core as P
import piggyback as PG
from prep_models import build_cached
import exp1_learn as E1

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_nfuse.json")
ARMS = ["fzoo1", "pig2", "pig2_half"]
SEEDS = [0, 1, 2, 3, 4, 5, 6]
K = 32
EPS = 1e-2


PARTDIR = os.path.join(HERE, "results_parts", "exp9")


def _part(domain, arm, seed):
    return os.path.join(PARTDIR, "%s__%s__%d.json" % (domain, arm, seed))


def load():
    """the aggregate, plus every finished per-seed part file (race-free under
    two worker processes)"""
    d = json.load(open(PATH)) if os.path.exists(PATH) else {}
    if os.path.isdir(PARTDIR):
        for fn in sorted(os.listdir(PARTDIR)):
            if not fn.endswith(".json"):
                continue
            p = os.path.join(PARTDIR, fn)
            try:
                rec = json.load(open(p))
            except Exception:
                continue
            dm, arm = rec["domain"], rec["arm"]
            e = d.setdefault(dm, {}).setdefault(arm, dict(runs=[]))
            have = [int(r["_seed"]) for r in e["runs"]]
            if rec["run"]["_seed"] not in have:
                e["runs"].append(rec["run"])
                e["runs"].sort(key=lambda r: r["_seed"])
    return d


def save(d):
    tmp = PATH + ".%d.tmp" % os.getpid()
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, PATH)


def arm_params(arm):
    """(method name for run_stream, probe count)"""
    if arm == "fzoo1":
        return "pig1", K
    if arm == "pig2":
        return "pig2", K
    if arm == "pig2_half":
        return "pig2", K // 2
    raise KeyError(arm)


def lr_for(domain, arm):
    """the same tuned grid as table 1; the one-sided arm gets pig1's value"""
    base = E1.load().get("tuned", {}).get(domain, {})
    key = "pig2" if arm.startswith("pig2") else "pig1"
    rows = [v for k, v in base.items() if k.startswith(key + "_") and k.count("_") == 1]
    if not rows:
        return 1e-2
    lower = domain == "diffusion"
    sign = -1.0 if lower else 1.0
    return max(rows, key=lambda r: sign * float(r["mean"]))["lr"]


def run_one(domain, arm, seed):
    os.makedirs(PARTDIR, exist_ok=True)
    if os.path.exists(_part(domain, arm, seed)):
        print("skip", domain, arm, seed)
        return
    res = load()
    entry = res.setdefault(domain, {}).setdefault(arm, dict(runs=[]))
    have = [int(r["_seed"]) for r in entry["runs"]]
    if seed in have:
        print("skip", domain, arm, seed)
        return
    method, kk = arm_params(arm)
    cfg = E1.DOM[domain]
    pb = build_cached(domain, tap=cfg["tap"])
    lr = lr_for(domain, arm)
    import time
    t0 = time.time()
    o = PG.run_stream(pb, cfg["target"], cfg["steps"], method, r=8, eps=EPS, lr=lr,
                      seed=seed, eval_every=100, n_eval=192, final_n=512,
                      task_ood=cfg["ood"], k=kk, gh="stream")
    o.pop("A", None)
    o.pop("B", None)
    o["_seed"] = seed
    o["lr"] = lr
    o["wall"] = time.time() - t0
    o["k"] = kk
    o["rows_per_request"] = float(kk if method == "pig1" else 2 * kk)
    json.dump(dict(domain=domain, arm=arm, run=o), open(_part(domain, arm, seed), "w"), indent=1)
    entry["runs"].append(o)
    entry["runs"].sort(key=lambda r: r["_seed"])
    save(res)
    print("%-9s %-9s seed %d  score %.4f  cost %.0f rows  (%.1fs)" %
          (domain, arm, seed, o["final_score"], o["rows_per_request"], o.get("wall", 0)),
          flush=True)


def direction(domain):
    """single-step direction error of the two estimators, warmed socket."""
    res = load()
    out = res.setdefault("direction", {})
    cfg = E1.DOM[domain]
    pb = build_cached(domain, tap=cfg["tap"])
    warm = PG.run_stream(pb, cfg["target"], 400, "socket_bp", r=8, eps=EPS, lr=1e-2,
                         seed=7, eval_every=10 ** 9, n_eval=8, final_n=8)
    A, B = warm["A"], warm["B"]
    samples = []
    for i in range(60):
        gen = P.stream(domain, cfg["target"], 8000 + i)
        x, y, _ = next(gen)
        dA, dB, _ = P.exact_grad(pb, x, y, A, B)
        samples.append((x, y, np.concatenate([dA.ravel(), dB.ravel()])))
    rows = []
    for eps in [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]:
        acc = {m: dict(cos=[], err=[]) for m in ("one", "two")}
        rng = np.random.default_rng(11)
        for (x, y, g) in samples:
            for mode in ("one", "two"):
                kk = K
                eA, eB, _ = PG.ghost_step_stream(pb, x, y, A, B, eps, rng, mode=mode, k=kk)
                est = np.concatenate([eA.ravel(), eB.ravel()])
                acc[mode]["cos"].append(float(est @ g / (np.linalg.norm(est) * np.linalg.norm(g) + 1e-30)))
                Dtrue = float(np.sum(g * est) / (np.linalg.norm(est) ** 2 + 1e-30))
                acc[mode]["err"].append(float(np.linalg.norm(est - g) / (np.linalg.norm(g) + 1e-30)))
        rows.append(dict(eps=eps,
                         cos_one=float(np.mean(acc["one"]["cos"])),
                         cos_two=float(np.mean(acc["two"]["cos"])),
                         rel_one=float(np.mean(acc["one"]["err"])),
                         rel_two=float(np.mean(acc["two"]["err"]))))
        print(domain, eps, "cos one %.4f two %.4f  relerr one %.4f two %.4f" %
              (rows[-1]["cos_one"], rows[-1]["cos_two"],
               rows[-1]["rel_one"], rows[-1]["rel_two"]), flush=True)
    out[domain] = dict(rows=rows, k=K)
    save(res)


def t95(n):
    return {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}.get(n, 1.96)


def summary():
    res = load()
    out = {}
    print("%-10s %-9s  n  final        r200     r500    r1000   rows/req" %
          ("domain", "arm"))
    for dm in E1.DOM:
        out[dm] = {}
        for arm in ARMS:
            runs = res.get(dm, {}).get(arm, {}).get("runs", [])
            if not runs:
                continue
            sc = np.array([r["final_score"] for r in runs], float)
            n = len(sc)

            def at(step):
                vals = []
                for r in runs:
                    h = [e for e in r["hist"] if e["step"] <= step]
                    vals.append(h[-1]["score"] if h else r["final_score"])
                return float(np.mean(vals))
            rec = dict(n=n, mean=float(sc.mean()),
                       std=float(sc.std(ddof=1)) if n > 1 else 0.0,
                       ci95=float(t95(n) * sc.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                       at200=at(200), at500=at(500), at1000=at(1000),
                       rows_per_request=float(np.mean([r["rows_per_request"] for r in runs])),
                       seeds=[round(float(v), 6) for v in sc])
            out[dm][arm] = rec
            print("%-10s %-9s %2d  %.4f±%.4f  %.4f  %.4f  %.4f  %.1f" %
                  (dm, arm, n, rec["mean"], rec["std"], rec["at200"], rec["at500"],
                   rec["at1000"], rec["rows_per_request"]))
    res["summary"] = out
    save(res)
    print("saved", PATH)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run_one(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif cmd == "dir":
        direction(sys.argv[2])
    else:
        summary()
