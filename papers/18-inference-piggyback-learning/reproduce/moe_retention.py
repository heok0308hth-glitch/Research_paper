"""Base-domain retention of the MoE sockets (paper §5.11).

`exp15_moe_prefetch.py` records, for an L5-target run, the target accuracy and
the L6 (far) accuracy, but not the accuracy on the base task L1 after the socket
has moved.  The manuscript quotes exactly that quantity ("base retention 0.594
against 0.410"), so this script re-runs the recorded arm (lr 0.003, seeds 0-4,
2,000 requests) and evaluates L1 through the adapted socket.

Nothing here changes a protocol: the loop, the streaming step, the seeds and the
learning rate are copied from `exp15_moe_prefetch.run`, and the target accuracy
it reproduces is printed next to the stored value as a check.

usage: python moe_retention.py [nruns]
writes: results_moe_retention.json
"""
import json
import os
import sys

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "thermal-zero-learning"))
sys.path.insert(0, "/workspace/work/thermal-zero-learning")

import exp15_moe_prefetch as E15  # noqa: E402
import core_models as CM  # noqa: E402

VARIANTS = ["global", "expert1", "expert1p", "expert2", "expert1k8"]
LR = 0.003
NSEED = int(sys.argv[1]) if len(sys.argv) > 1 else 5
STEPS = 2000


def run_arm(variant, lr, seed, steps=STEPS):
    cfg = E15.VARIANTS[variant]
    mo = E15.load_model()
    rng = np.random.default_rng(seed + 4242)
    rand = np.random.default_rng(seed + 9090)
    stats = dict(active=0, applied=0, missed=0, steps=0)
    if cfg["kind"] == "global":
        A = (rng.normal(0, 1 / np.sqrt(E15.D), (E15.D, cfg["r"]))).astype(np.float32)
        B = np.zeros((cfg["r"], E15.D), np.float32)
        opt = E15.Adam({"A": A, "B": B}, lr)
        socks = None
        glob = (A, B)
    elif cfg["kind"] == "expert":
        socks = []
        opts = []
        for _ in range(E15.E):
            A = (rng.normal(0, 1 / np.sqrt(E15.D), (E15.D, cfg["r"]))).astype(np.float32)
            B = np.zeros((cfg["r"], E15.D), np.float32)
            socks.append((A, B))
            opts.append(E15.Adam({"A": A, "B": B}, lr))
        glob = None
    else:
        raise SystemExit("no-adapt arm has no socket")
    gen = CM.llm_batch
    tgt_task = cfg.get("target", "L5")
    trace = []
    for s in range(steps):
        x, y = gen(np.random.default_rng(seed * 100000 + s), tgt_task, 1)
        if cfg["kind"] == "global":
            dA, dB, info = E15.global_step(mo, x, y, A, B, 1e-2, rng, cfg["k"])
            pr = opt.step({"A": A, "B": B}, {"A": dA, "B": dB})
            A, B = pr["A"], pr["B"]
            glob = (A, B)
        else:
            grads, info = E15.expert_step(mo, x, y, socks, 1e-2, rng, cfg["k"],
                                          cfg.get("p_res", 1.0), rand)
            for e in range(E15.E):
                if grads[e] is None:
                    continue
                pr = opts[e].step({"A": socks[e][0], "B": socks[e][1]},
                                  {"A": grads[e][0], "B": grads[e][1]})
                socks[e] = (pr["A"], pr["B"])
            stats["active"] += info["active"]
            stats["applied"] += info["applied"]
            stats["missed"] += info["missed"]
        stats["steps"] += 1
        if s % 250 == 0 or s == steps - 1:
            trace.append([s, float(E15.eval_acc(mo, tgt_task, socks, glob)[1])])
    tgt = E15.eval_acc(mo, tgt_task, socks, glob)
    base = E15.eval_acc(mo, "L1", socks, glob)
    far = E15.eval_acc(mo, "L6", socks, glob)
    return dict(variant=variant, lr=lr, seed=seed, steps=steps, target=tgt_task,
                target_acc=tgt[1], target_loss=tgt[0],
                base_acc=base[1], base_loss=base[0],
                far_acc=far[1], far_loss=far[0],
                stats=stats, trace=trace)


def main():
    stored = json.load(open(os.path.join(HERE, "results_moe.json")))
    ref = {}
    for v in VARIANTS:
        vals = [r["target_acc"] for r in stored[v] if abs(r["lr"] - LR) < 1e-12]
        ref[v] = float(np.mean(vals)) if vals else None
    mo0 = E15.load_model()
    l1_0 = E15.eval_acc(mo0, "L1", None, None)
    l6_0 = E15.eval_acc(mo0, "L6", None, None)
    out = {"lr": LR, "seeds": list(range(NSEED)), "steps": STEPS,
           "frozen": {"L1_acc": l1_0[1], "L1_loss": l1_0[0],
                      "L6_acc": l6_0[1], "L6_loss": l6_0[0]},
           "runs": {}, "stored_target_mean": ref}
    print("frozen L1 %.4f L6 %.4f" % (l1_0[1], l6_0[1]), flush=True)
    for v in VARIANTS:
        rows = []
        for s in range(NSEED):
            r = run_arm(v, LR, s)
            rows.append(r)
            print("%-10s seed %d base %.4f target %.4f (stored mean %.4f) far %.4f"
                  % (v, s, r["base_acc"], r["target_acc"], ref[v], r["far_acc"]),
                  flush=True)
        out["runs"][v] = rows
        b = [r["base_acc"] for r in rows]
        t = [r["target_acc"] for r in rows]
        out.setdefault("summary", {})[v] = {
            "base_mean": float(np.mean(b)), "base_sd": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
            "target_mean": float(np.mean(t)), "target_sd": float(np.std(t, ddof=1)) if len(t) > 1 else 0.0,
            "n": len(rows)}
        json.dump(out, open(os.path.join(HERE, "results_moe_retention.json"), "w"), indent=1)
    print("written results_moe_retention.json")


if __name__ == "__main__":
    main()
