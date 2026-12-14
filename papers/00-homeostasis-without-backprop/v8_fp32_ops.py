"""v8_fp32_ops.py -- E-A follow-up: the same certificate stored in int8 and in fp32.

The v7 pass recorded the fp32 weight-space numbers only (no forward passes), so the
paper could not say what int8 storage costs in *recovery*. This script re-runs the
three operators of the v7 pairs9 task with both certificate formats and evaluates the
CE of every arm, so int8 minus fp32 is measured, not inferred.

  python3 v8_fp32_ops.py --model smollm2

Writes results/v8/ea_fp32_vs_int8_<model>.json:
  {model, clean, rows: {dmg: {ce_dmg, dCE, in_topk, arms:
      {op: {int8: {ce, rec}, fp32: {ce, rec}, diff}}}}}
"""
import argparse
import gc
import json
import os
import time

import numpy as np

import bio_lib as B
import bio_lib3 as B3
import pilot03_bio as P3
import v7_ea_ops2 as EA          # sets DMG3['w4'], K, OPS, cert cache

V8 = os.path.join(EA.HERE, "results", "v8")
os.makedirs(V8, exist_ok=True)
T0 = time.time()
K = EA.K
OPS = EA.OPS


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="smollm2")
    ap.add_argument("--dmg", default="w4,w3g32,w4a4")
    a = ap.parse_args()
    model = a.model
    path = os.path.join(V8, f"ea_fp32_vs_int8_{model}.json")
    out = {}
    if os.path.exists(path):
        out = json.load(open(path))
    out.setdefault("model", model)
    out.setdefault("rows", {})
    ref = json.load(open(os.path.join(EA.V7, f"ea_pairs9_{model}.json")))
    comp = ref["comp"]
    k = K
    lm = B3.load3(model)
    te, cal = EA.eval_sets(lm)
    if "clean" not in out:
        out["clean"] = B.eval_text(lm, te)
    ce0 = out["clean"]
    EA.ensure_certs("pairs9", model, comp, lm, cal, k)
    NL = lm.NL
    for dmg in a.dmg.split(","):
        if dmg in out["rows"]:
            continue
        lm2 = B3.load3(model)
        P3.apply_dmg(lm2, dmg)
        ce_d = B.eval_text(lm2, te)
        Wt = [B.get_W(lm2, l, comp).copy() for l in range(NL)]
        row = dict(dmg=dmg, ce_dmg=ce_d, dCE=ce_d - ce0, arms={})
        for op in OPS:
            row["arms"][op] = {}
            for mode in ("int8", "fp32"):
                for l in range(NL):
                    c = EA.get_cert("pairs9", model, comp, l, None, None, k)
                    B.set_W(lm2, l, comp, EA.op_apply(op, Wt[l], c, k, mode))
                    del c
                B3.clean_kv(lm2)
                ce = B.eval_text(lm2, te)
                rec = (ce_d - ce) / (ce_d - ce0) if abs(ce_d - ce0) > 1e-9 else None
                row["arms"][op][mode] = dict(ce=ce, rec=rec)
                log(model, dmg, op, mode, round(ce, 4),
                    None if rec is None else round(rec, 4))
                for l in range(NL):
                    B.set_W(lm2, l, comp, Wt[l])
                gc.collect()
            r8 = row["arms"][op]["int8"]["rec"]
            r32 = row["arms"][op]["fp32"]["rec"]
            row["arms"][op]["diff"] = (None if (r8 is None or r32 is None) else r8 - r32)
            row["arms"][op]["dce_diff"] = row["arms"][op]["int8"]["ce"] - row["arms"][op]["fp32"]["ce"]
        B3.set_act(None)
        B3.clean_kv(lm2)
        out["rows"][dmg] = row
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        log("saved", dmg)
        del lm2, Wt
        gc.collect()
        B.M.trim()
    log("done", path)


if __name__ == "__main__":
    main()
