"""v5_e23.py -- weight-space audit of the blueprint surgery (review v3 item 4).

The separation experiment (E23) showed the int8/fp32 surgery costs +0.47/+0.50 nats
on a wound that itself costs 0.184 nats (mlp.down wounded, w4).  This script asks
what the surgery does to the weights: distance to the clean matrix before and after
the replacement, the reachable-block energy of the wound, and the rotation between
the certified and the observed top-256 subspace.

  python3 v5_e23.py            # all four states
  python3 v5_e23.py --state w4_f2
"""
import argparse
import gc
import json
import os
import time

import numpy as np

import bio_lib as B
import bio_lib2 as B2
import bio_lib3 as B3
import pilot03_bio as P3

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
V5 = os.path.join(RES, "v5")
os.makedirs(V5, exist_ok=True)
T0 = time.time()
K = 256


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def dmg_of(lm, kind, scope, comp):
    bits, g = (4, 128) if kind == "w4" else (3, 32)
    for c in B3.ALL_COMPS:
        cc = B3.comp_of(lm, c)
        if scope == "f2" and cc != comp:
            continue
        if scope == "other" and cc == comp:
            continue
        for l in range(lm.NL):
            B.set_W(lm, l, cc, B2.quant_group(B.get_W(lm, l, cc), bits, g))
    if scope in ("all", "other"):
        lm.wte = B3.quant_group_chunked(lm.wte, bits, g)


def subspace_rotation(Uc, Ud):
    """mean cos of principal angles between two orthonormal bases (k columns each)"""
    s = np.linalg.svd(Uc.T @ Ud, compute_uv=False)
    return float(np.mean(s))


def run_state(model, state, cf2, Xc, ce0, te, comp):
    lm = B3.load3(model)
    if state != "clean":
        kind, _, scope = state.partition("_")
        dmg_of(lm, kind, scope, comp)
    ce_d = B.eval_text(lm, te)
    NL = lm.NL
    d = {l: B.get_W(lm, l, comp).copy() for l in range(NL)}
    row = dict(state=state, ce_dmg=ce_d, dCE=ce_d - ce0, heals={}, layers=[])
    outs = {}
    for mode in ("int8", "fp32"):
        out = {}
        for l in range(NL):
            Xd = B3.svd32_fast(d[l], K)
            U2, s2, V2, _ = B2.bp_roundtrip(Xc[l][0][:, :K], Xc[l][1][:K],
                                            Xc[l][2][:K], mode)
            out[l] = B.heal_subspace(d[l], B.tri(Xd, K), dict(s=s2, U=U2, Vt=V2), K)
        outs[mode] = out
    for l in range(NL):
        W, Wd = cf2[l], d[l]
        E = Wd - W
        Uc, sc, Vc = Xc[l][0], Xc[l][1], Xc[l][2]
        Xd = B3.svd32_fast(Wd, K)
        rec_blk = Uc[:, :K].T @ E @ Vc[:K, :].T
        e_norm = float(np.linalg.norm(E))
        blk = float(np.linalg.norm(rec_blk))
        row["layers"].append(dict(
            l=l, w_norm=float(np.linalg.norm(W)), e_norm=e_norm,
            rel_norm=e_norm / float(np.linalg.norm(W)),
            itop=(blk ** 2 / e_norm ** 2) if e_norm > 1e-12 else 0.0,
            blk_norm=blk,
            rot=subspace_rotation(Uc[:, :K], Xd[0][:, :K]),
            dw_int8=float(np.linalg.norm(outs["int8"][l] - W)),
            dwd_int8=float(np.linalg.norm(outs["int8"][l] - Wd)),
            dw_fp32=float(np.linalg.norm(outs["fp32"][l] - W)),
            dwd_fp32=float(np.linalg.norm(outs["fp32"][l] - Wd)),
        ))
    for mode in ("int8", "fp32"):
        for l in range(NL):
            B.set_W(lm, l, comp, outs[mode][l])
        ce = B.eval_text(lm, te)
        row["heals"][mode] = dict(ce=ce, dCE=ce - ce_d,
                                  rec=(P3.rec(ce0, ce_d, ce) if abs(ce_d - ce0) > 1e-9 else None))
        for l in range(NL):
            B.set_W(lm, l, comp, d[l])
    del lm, d, outs
    gc.collect()
    B.M.trim()
    L = row["layers"]
    row["mean"] = dict(rel_norm=float(np.mean([x["rel_norm"] for x in L])),
                       itop=float(np.mean([x["itop"] for x in L])),
                       rot=float(np.mean([x["rot"] for x in L])),
                       dw_int8=float(np.mean([x["dw_int8"] for x in L])),
                       dwd_int8=float(np.mean([x["dwd_int8"] for x in L])),
                       dw_fp32=float(np.mean([x["dw_fp32"] for x in L])),
                       dwd_fp32=float(np.mean([x["dwd_fp32"] for x in L])))
    log("e23w", state, "dCE", round(ce_d - ce0, 3), {m: round(row["heals"][m]["dCE"], 3)
                                                    for m in row["heals"]},
        "dw_int8", round(row["mean"]["dw_int8"], 3), "dwd_int8", round(row["mean"]["dwd_int8"], 3),
        "itop", round(row["mean"]["itop"], 3), "rot", round(row["mean"]["rot"], 3))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="smollm2")
    ap.add_argument("--state", default="")
    ap.add_argument("--states", default="w4_f2,w4_all,w4_other,w3_f2")
    a = ap.parse_args()
    lm0 = B3.load3(a.model)
    ids = B.text_ids(lm0)
    n = len(ids)
    te = B.windows(ids, 8, 128, start=int(n * 0.55), stride=997)
    comp = B3.comp_of(lm0, "mlp.f2")
    ce0 = B.eval_text(lm0, te)
    cf2 = {l: B.get_W(lm0, l, comp).copy() for l in range(lm0.NL)}
    NL = lm0.NL
    del lm0
    gc.collect()
    B.M.trim()
    Xc = {l: B3.svd32_fast(cf2[l], K) for l in range(NL)}
    out = dict(model=a.model, comp=comp, clean=ce0, rows={})
    path = os.path.join(V5, f"e23_weight_{a.model}.json")
    if os.path.exists(path):
        out = json.load(open(path))
    states = [a.state] if a.state else a.states.split(",")
    for st in states:
        out["rows"][st] = run_state(a.model, st, cf2, Xc, ce0, te, comp)
        B.jdump(out, path)
    log("wrote", path)


if __name__ == "__main__":
    main()
