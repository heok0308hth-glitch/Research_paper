"""Experiment 11 - Echo-Guided Ghost Probe.

The estimator reuse the direction it already knows.  Slot 1 of every request is
an antithetic pair along e_t, the unit leading rank-one component of the EMA of
past estimates; the other k-2 slots are random rank-1 pairs.  The combination

    g = D_e e + P_perp g_rand,   P_perp = I - e e^T

is unbiased for any e: E[D_e e] = <g,e> e exactly, and E[P_perp g_rand] =
P_perp g because the random probes are isotropic.  What changes is the
variance: the e component is measured with zero estimation error, the other
P-1 directions keep the random-probe variance.  Cost is unchanged (k ghost
evaluations, 2(k-1) rows) and the extra memory is two d x r matrices plus r x d.

Scenarios
  style    vision style transfer, 1600 requests
  sparse   LLM, label on 20% of requests only
  drift    LLM L5 for 800 requests, then L3 for 800

usage: python exp11_echo_probe.py run <scenario> <arm> <seed>
       python exp11_echo_probe.py summary
"""
import json
import os
import sys
import time

import numpy as np

import pb_core as P
import pig_extra as X
from prep_models import build_cached
import exp1_learn as E1

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_echo.json")
PARTDIR = os.path.join(HERE, "results_parts", "exp11")
ARMS = ["rand", "echo"]
SEEDS = [0, 1, 2, 3, 4]
K = 32
EPS = 1e-2
STEPS = 1600

SCEN = {
    "style": dict(domain="vision", tasks=["thinInvert"], ood="blurWide", lr=0.1, p_signal=1.0),
    "sparse": dict(domain="llm", tasks=["L5"], ood="L6", lr=0.01, p_signal=0.2),
    "drift": dict(domain="llm", tasks=["L5", "L3"], ood="L6", lr=0.01, p_signal=1.0,
                  switch_at=800),
}


def part(scen, arm, seed):
    return os.path.join(PARTDIR, "%s__%s__%d.json" % (scen, arm, seed))


def load():
    d = json.load(open(PATH)) if os.path.exists(PATH) else {}
    if os.path.isdir(PARTDIR):
        for fn in sorted(os.listdir(PARTDIR)):
            if not fn.endswith(".json"):
                continue
            try:
                rec = json.load(open(os.path.join(PARTDIR, fn)))
            except Exception:
                continue
            e = d.setdefault(rec["scenario"], {}).setdefault(rec["arm"], dict(runs=[]))
            if rec["run"]["_seed"] not in [r["_seed"] for r in e["runs"]]:
                e["runs"].append(rec["run"])
                e["runs"].sort(key=lambda r: r["_seed"])
    return d


def save(d):
    tmp = PATH + ".%d.tmp" % os.getpid()
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, PATH)


def run_one(scen, arm, seed):
    if os.path.exists(part(scen, arm, seed)):
        print("skip", scen, arm, seed)
        return
    os.makedirs(PARTDIR, exist_ok=True)
    cfg = SCEN[scen]
    pb = build_cached(cfg["domain"], tap="late")
    rng = np.random.default_rng(seed + 999)
    ema = [np.zeros((pb.d, 8)), np.zeros((8, pb.d))]
    p_sig = cfg["p_signal"]
    sig_rng = np.random.default_rng(4242 + seed)

    if arm == "rand":
        def step(pb_, x, y, A, B, r):
            if sig_rng.random() >= p_sig:
                return np.zeros_like(A), np.zeros_like(B), dict(signal=False)
            return X.random_step(pb_, x, y, A, B, EPS, r, K)
    else:
        def step(pb_, x, y, A, B, r):
            if sig_rng.random() >= p_sig:
                return np.zeros_like(A), np.zeros_like(B), dict(signal=False)
            return X.echo_step(pb_, x, y, A, B, EPS, r, K, ema)

    t0 = time.time()
    o = X.run_custom(pb, cfg["tasks"], STEPS, step, cfg["lr"], seed=seed,
                     eval_every=50, n_eval=192, final_n=512,
                     ood_task=cfg["ood"], switch_at=cfg.get("switch_at"))
    o["_seed"] = seed
    o["scenario"] = scen
    o["arm"] = arm
    o["wall"] = time.time() - t0
    json.dump(dict(scenario=scen, arm=arm, run=o), open(part(scen, arm, seed), "w"), indent=1)
    print("%-7s %-5s seed %d  final %.4f  ood %.4f (%.0fs)" %
          (scen, arm, seed, o["final_score"], o.get("final_ood", float("nan")), o["wall"]),
          flush=True)


def t95(n):
    return {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}.get(n, 1.96)


def summarize_run(scen, r):
    """final score, plus the recovery time after the drift switch and the score
    just before it"""
    h = r["hist"]
    out = dict(final=r["final_score"])
    if scen == "drift":
        sw = [e for e in h if e["task"] == 0]
        post = [e for e in h if e["task"] == 1]
        if sw and post:
            pre = sw[-1]["score"]
            best = max(e["score"] for e in post)
            target = pre * 0.5 + best * 0.5          # halfway back up
            rec = next((e["step"] - post[0]["step"] for e in post if e["score"] >= target), None)
            out["pre_switch"] = pre
            out["post_best"] = best
            out["recover_steps"] = rec
    return out


def align(domain, task, seed=0, warm=400, n=60, k=K):
    """how well does the EMA direction track the true socket gradient, and what
    does that buy in one-step cosine?  Measured against the exact socket
    gradient on a warmed socket."""
    pb = build_cached(domain, tap="late")
    import piggyback as PG
    o = PG.run_stream(pb, task, warm, "socket_bp", r=8, eps=EPS, lr=1e-2, seed=7,
                      eval_every=10 ** 9, n_eval=8, final_n=8)
    A, B = o["A"], o["B"]
    rng = np.random.default_rng(5)
    ema = [np.zeros((pb.d, 8)), np.zeros((8, pb.d))]
    cos_e, cos_rand, cos_echo = [], [], []
    for i in range(n):
        x, y, _ = next(P.stream(domain, task, 9000 + i))
        dA, dB, _ = P.exact_grad(pb, x, y, A, B)
        g = np.concatenate([dA.ravel(), dB.ravel()])
        gn = np.linalg.norm(g) + 1e-30
        e = X.lead_rank1(ema[0], ema[1])
        if e is not None:
            w, s, s2, v = e[0]
            ev = np.concatenate([(np.outer(w, s) / e[1]).ravel(),
                                 (np.outer(s2, v) / e[1]).ravel()])
            cos_e.append(float(ev @ g / gn))
        eA, eB, _ = X.random_step(pb, x, y, A, B, EPS, rng, k, ema=None)
        v1 = np.concatenate([eA.ravel(), eB.ravel()])
        cos_rand.append(float(v1 @ g / (np.linalg.norm(v1) * gn + 1e-30)))
        hA, hB, _ = X.echo_step(pb, x, y, A, B, EPS, rng, k, ema)
        v2 = np.concatenate([hA.ravel(), hB.ravel()])
        cos_echo.append(float(v2 @ g / (np.linalg.norm(v2) * gn + 1e-30)))
        ema[0] = 0.9 * ema[0] + 0.1 * hA
        ema[1] = 0.9 * ema[1] + 0.1 * hB
    res = load()
    out = res.setdefault("align", {})
    out[domain] = dict(cos_e=float(np.mean(cos_e)), cos_e_std=float(np.std(cos_e)),
                       cos_rand=float(np.mean(cos_rand)), cos_rand_std=float(np.std(cos_rand)),
                       cos_echo=float(np.mean(cos_echo)), cos_echo_std=float(np.std(cos_echo)),
                       k=k, n=n)
    save(res)
    print(domain, out[domain])


def summary():
    d = load()
    out = {}
    for scen in SCEN:
        out[scen] = {}
        print("==", scen)
        for arm in ARMS:
            runs = d.get(scen, {}).get(arm, {}).get("runs", [])
            if not runs:
                continue
            rows = [summarize_run(scen, r) for r in runs]
            fin = np.array([x["final"] for x in rows], float)
            n = len(fin)
            rec = dict(n=n, mean=float(fin.mean()),
                       std=float(fin.std(ddof=1)) if n > 1 else 0.0,
                       ci95=float(t95(n) * fin.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                       seeds=[round(float(v), 6) for v in fin])
            if "recover_steps" in rows[0]:
                rs = [x["recover_steps"] for x in rows if x.get("recover_steps") is not None]
                rec["pre_switch"] = float(np.mean([x["pre_switch"] for x in rows]))
                rec["recover_steps"] = float(np.mean(rs)) if rs else None
                rec["recover_seeds"] = rs
            out[scen][arm] = rec
            extra = ""
            if "recover_steps" in rows[0]:
                extra = "  pre %.3f  recover %s" % (rec["pre_switch"], rec["recover_seeds"])
            print("  %-5s n=%d  %.4f +- %.4f%s" %
                  (arm, n, rec["mean"], rec["std"], extra))
    d["summary"] = out
    save(d)
    print("saved", PATH)


if __name__ == "__main__":
    if sys.argv[1] == "align":
        align(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "thinInvert")
    elif sys.argv[1] == "run":
        run_one(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        summary()
