"""Experiment 10 - where the learning signal comes from, and how little of it is needed.

The reviewer's sharpest question is "during inference, where is the label?".
LLM next-token prediction is self-supervised (the context is the label), but for
a classifier the honest answer is "from the user, rarely, sometimes only one
bit".  This experiment measures that channel:

  full      the label on every request                        (upper bound)
  label50   the label on 50% of requests
  label20   the label on 20% of requests
  bin50     one bit ("right"/"wrong") on 50% of requests
  bin20     one bit on 20% of requests

A one-bit "right" is as good as a label, because the predicted class *is* the
label.  A one-bit "wrong" carries no label at all, so the step falls back to an
entropy objective on that request - which the same ghost branch evaluates.

usage: python exp10_weak_feedback.py run <domain> <arm> <seed>
       python exp10_weak_feedback.py summary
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
import piggyback as PG

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_weak.json")
PARTDIR = os.path.join(HERE, "results_parts", "exp10")
ARMS = ["full", "label50", "label20", "bin50", "bin20"]
SEEDS = [0, 1, 2, 3, 4]
K = 32
EPS = 1e-2
STEPS = 2000


def part(domain, arm, seed):
    return os.path.join(PARTDIR, "%s__%s__%d.json" % (domain, arm, seed))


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
            e = d.setdefault(rec["domain"], {}).setdefault(rec["arm"], dict(runs=[]))
            if rec["run"]["_seed"] not in [r["_seed"] for r in e["runs"]]:
                e["runs"].append(rec["run"])
                e["runs"].sort(key=lambda r: r["_seed"])
    return d


def save(d):
    tmp = PATH + ".%d.tmp" % os.getpid()
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, PATH)


def _rows(L):
    L = np.asarray(L)
    return L.reshape(-1, L.shape[-1])


def _ce_mask(L, y, mask):
    L = _rows(L)
    yy = np.asarray(y).reshape(-1)
    m = mask.reshape(-1)[:L.shape[0]]
    if not m.any():
        return 0.0
    mx = L.max(1, keepdims=True)
    lse = np.log(np.exp(L - mx).sum(1, keepdims=True))
    lp = (L - mx - lse)[np.arange(yy.size), yy]
    return float(-(lp * m).sum() / m.sum())


def _scale_norm(L):
    """unit-scale logits per row: the same trick EVA-0 uses to keep a
    probability objective from saturating on large-logit models"""
    m = L.mean(1, keepdims=True)
    s = L.std(1, keepdims=True) + 1e-9
    return (L - m) / s


def _ent_mask(L, mask):
    L = _scale_norm(_rows(L))
    m = mask.reshape(-1)[:L.shape[0]]
    if not m.any():
        return 0.0
    z = L - L.max(1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(1, keepdims=True)
    h = -(p * np.log(p + 1e-12)).sum(1)
    return float((h * m).sum() / m.sum())


def _unl_mask(L, pred, mask):
    """unlikelihood of the token the user just called wrong"""
    L = _scale_norm(_rows(L))
    m = mask.reshape(-1)[:L.shape[0]]
    if not m.any():
        return 0.0
    z = L - L.max(1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(1, keepdims=True)
    pp = p[np.arange(L.shape[0]), pred.reshape(-1)[:L.shape[0]]]
    return float(((-np.log(np.clip(1.0 - pp, 1e-9, 1.0))) * m).sum() / m.sum())


def make_step(arm, pb, rng_signal):
    """returns step_fn(pb, x, y, A, B, rng) for the arm.

    The feedback channel is per prediction: one label per request for a
    classifier, one bit per token for the LLM (each token is a prediction).
    Tokens with no feedback drop out of the loss."""
    p_sig = {"full": 1.0, "label50": 0.5, "label20": 0.2, "bin50": 0.5, "bin20": 0.2}[arm]
    binary = arm.startswith("bin")

    def step(pb_, x, y, A, B, rng):
        h = pb_.prefix(x)
        logits = _rows(pb_.tail(h + (h @ A) @ B))
        nrow = logits.shape[0]
        yy = np.asarray(y).reshape(-1)
        mask = (rng_signal.random(nrow) < p_sig)
        if not mask.any():
            return np.zeros_like(A), np.zeros_like(B), dict(signal=False)
        if not binary:
            fn = lambda L: _ce_mask(L, yy, mask)
        else:
            pred = logits.argmax(1)
            right = (pred == yy)
            fn = (lambda L: _ce_mask(L, pred, mask & right) +
                  _unl_mask(L, pred, mask & ~right))
        return X.random_step(pb_, x, y, A, B, EPS, rng, K, loss_fn=fn)
    return step


def run_one(domain, arm, seed):
    if os.path.exists(part(domain, arm, seed)):
        print("skip", domain, arm, seed)
        return
    os.makedirs(PARTDIR, exist_ok=True)
    cfg = E1.DOM[domain]
    pb = build_cached(domain, tap=cfg["tap"])
    tuned = E1.load().get("tuned", {}).get(domain, {})
    rows = [v for k, v in tuned.items() if k.startswith("pig2_") and k.count("_") == 1]
    lower = domain == "diffusion"
    lr = (max(rows, key=lambda r: (-1 if lower else 1) * float(r["mean"]))["lr"] if rows else 1e-2)
    rng_signal = np.random.default_rng(10_000 + seed)
    step = make_step(arm, pb, rng_signal)
    t0 = time.time()
    o = X.run_custom(pb, [cfg["target"]], STEPS, step, lr, seed=seed,
                     eval_every=100, n_eval=192, final_n=512, ood_task=cfg["ood"])
    o["_seed"] = seed
    o["lr"] = lr
    o["arm"] = arm
    o["wall"] = time.time() - t0
    json.dump(dict(domain=domain, arm=arm, run=o), open(part(domain, arm, seed), "w"), indent=1)
    print("%-9s %-8s seed %d  %.4f  ood %.4f  (%.0fs)" %
          (domain, arm, seed, o["final_score"], o.get("final_ood", float("nan")), o["wall"]),
          flush=True)


def t95(n):
    return {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}.get(n, 1.96)


def summary():
    d = load()
    out = {}
    for dm in ("vision", "llm"):
        out[dm] = {}
        print("==", dm)
        for arm in ARMS:
            runs = d.get(dm, {}).get(arm, {}).get("runs", [])
            if not runs:
                continue
            sc = np.array([r["final_score"] for r in runs], float)
            od = np.array([r["final_ood"] for r in runs if r.get("final_ood") is not None], float)
            n = len(sc)
            rec = dict(n=n, mean=float(sc.mean()),
                       std=float(sc.std(ddof=1)) if n > 1 else 0.0,
                       ci95=float(t95(n) * sc.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                       seeds=[round(float(v), 6) for v in sc],
                       at500=float(np.mean([([e for e in r["hist"] if e["step"] <= 500][-1]["score"]
                                             if r["hist"] else r["final_score"]) for r in runs])))
            if od.size:
                rec["ood_mean"] = float(od.mean())
                rec["ood_std"] = float(od.std(ddof=1)) if od.size > 1 else 0.0
            out[dm][arm] = rec
            print("  %-8s n=%d  %.4f +- %.4f  (at500 %.4f)  ood %.4f" %
                  (arm, n, rec["mean"], rec["std"], rec["at500"], rec.get("ood_mean", float("nan"))))
    d["summary"] = out
    save(d)
    print("saved", PATH)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run_one(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        summary()
