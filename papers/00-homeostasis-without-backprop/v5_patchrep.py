"""v5_patchrep.py -- is the 0.215 vs 0.004 patch gap chaos or a change of data?

The old E15 row (single run, 8 test windows) scored W4A4 patch at 0.215; the seeded
row (16 windows) scores seed 0 at 0.004.  Two candidate causes:

  * run-to-run instability at the stability boundary (same inputs, different output)
  * a different model state: the old row damaged the weights, restored only mlp.f2
    and damaged them again (``rebase()``), so every other matrix was quantised twice
  * a different evaluation set (8 vs 16 windows)

This script fits the same patch seed on the same training/validation windows under
each variant and scores it on both window sets, and repeats one fit to test whether
the same input reproduces the same number.

  python3 v5_patchrep.py --variant single --fit 0
  python3 v5_patchrep.py --variant double --fit 0
"""
import argparse
import gc
import json
import os
import time

import numpy as np

import bio_lib as B
import bio_lib3 as B3
import pilot02_bio as P2
import pilot03_bio as P3
import pilot04_v3 as P4

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
V5 = os.path.join(RES, "v5")
os.makedirs(V5, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def rec(c0, cd, ch):
    return P2.rec(c0, cd, ch)


def dataset(model="distilgpt2"):
    s = P4.SEEDS[0]
    lm = B3.load3(model)
    ids = B.text_ids(lm)
    n = len(ids)
    al = B.text_ids(lm, path=B.ALICE)
    te16 = B.windows(ids, 16, 128, start=int(n * 0.55), stride=997)
    te8 = B.windows(ids, 8, 128, start=int(n * 0.55), stride=997)
    D = dict(tr=B.windows(ids, 12, 128, start=int(n * s["tr"]), stride=353),
             va=B.windows(ids, 4, 128, start=int(n * s["va"]), stride=991),
             te=te16, evB=B.windows(al, 6, 128, start=int(len(al) * s["al"]), stride=991))
    assert [w[0] for w in te8] == [w[0] for w in te16[:8]]
    return lm, D, te8, te16


def one(model, variant, name="w4a4"):
    lm, D, te8, te16 = dataset(model)
    ce0_16 = B.eval_text(lm, te16)
    ce0_8 = B.eval_text(lm, te8)
    P3.apply_dmg(lm, name)
    if variant == "double":
        # what rebase() did in the E15 loop: quantise the already quantised weights again
        P3.apply_dmg(lm, name)
    ce_d_16 = B.eval_text(lm, te16)
    ce_d_8 = B.eval_text(lm, te8)
    p, o = P2.train_patch(lm, D, r=8, steps=1200, seed=P4.SEEDS[0]["seed"])
    q16 = [B3.window_ces(lm, p, w) for w in te16]
    q8 = [B3.window_ces(lm, p, w) for w in te8]
    pat16 = float(np.mean([q[1] for q in q16]))
    pat8 = float(np.mean([q[1] for q in q8]))
    row = dict(variant=variant, dmg=name, seed=P4.SEEDS[0]["seed"],
               ce_clean_16=ce0_16, ce_clean_8=ce0_8, ce_dmg_16=ce_d_16, ce_dmg_8=ce_d_8,
               pat16=pat16, pat8=pat8,
               rec16=rec(ce0_16, ce_d_16, pat16), rec8=rec(ce0_8, ce_d_8, pat8),
               t_best=o["t_best"], va_best=o["va_best"],
               hist=[h["va"] for h in o["hist"]][:4])
    del p, o, lm
    gc.collect()
    B.M.trim()
    log("patchrep", variant, "ce_dmg8", round(ce_d_8, 4), "ce_dmg16", round(ce_d_16, 4),
        "rec8", round(row["rec8"], 4), "rec16", round(row["rec16"], 4), "t_best", row["t_best"])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="single")
    ap.add_argument("--model", default="distilgpt2")
    a = ap.parse_args()
    path = os.path.join(V5, "patchrep.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    key = a.variant
    out.setdefault(key, []).append(one(a.model, a.variant))
    B.jdump(out, path)
    log("wrote", path)


if __name__ == "__main__":
    main()
