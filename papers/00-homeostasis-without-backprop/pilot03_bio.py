"""pilot03_bio.py -- pilot03: 마감 보강 실험.

세 개의 빈칸을 채운다 (DESIGN_BIO.md §10 / RESULTS_pilot02.md §10의 권고):

  E15  진짜 아픈 양자화·런타임 손상(W4A4, per-tensor A4, W3A4, INT3 g=32, KV4, KV3,
       W4A4+KV4, W4A4+norm-INT4)에서 **세 층위의 치유기**(LayerNorm 기준값 / int8 스펙트럼
       청사진 / 19번 무료 기울기 패치)가 각각·합성으로 얼마나 되돌리는가.
  E16  KV 캐시 비트 깊이: 비트 × 문맥 길이, 그리고 그 상처를 누가 고치는가.
  E17  통증 게이트의 타 도메인(Alice) 악화 차단: none / pain / benefit / pain+benefit /
       cusum+benefit.  건강 모델과 손상 모델 × Smith와 Alice.
  E18  2차원 ledger 법칙 rec = f(in_topk, gain_frac)을 pilot01에 적합하고 **새 손상·새 부품**에
       재적합 없이 적용해 K* 예측 오차를 1차원과 비교.
  E19  세 모델(distilgpt2 6층 / gpt2 12층 / SmolLM2-135M 30층) 비교표.

사용 예
  python3 pilot03_bio.py --exp E15 --dmgs w4a4
  python3 pilot03_bio.py --exp E16
  python3 pilot03_bio.py --exp E17 --state damaged
  python3 pilot03_bio.py --exp E18
  python3 pilot03_bio.py --exp E19 --model gpt2
결과는 results/pilot03_bio.json 에 실험별로 누적된다(1설정=1프로세스 = 메모리 안전).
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
import pilot02_bio as P2

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "pilot03_bio.json")
os.makedirs(RES, exist_ok=True)
T0 = time.time()

COMP2 = ("mlp.f2",)          # E15/E16 청사진 부품 (메모리: f1을 더하면 샌드박스가 죽는다)


def log(*a, **k):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def merge(key, val):
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    out[key] = val
    B.jdump(out, OUT)
    log("saved", key, OUT)


def rec(c0, cd, ch):
    return P2.rec(c0, cd, ch)


def setup(model="distilgpt2"):
    lm = B3.load3(model)
    ids = B.text_ids(lm)
    n = len(ids)
    D = dict(tr=B.windows(ids, 12, 128, start=int(n * 0.30), stride=353),
             va=B.windows(ids, 4, 128, start=int(n * 0.45), stride=991),
             te=B.windows(ids, 8, 128, start=int(n * 0.55), stride=997))
    al = B.text_ids(lm, path=B.ALICE)
    D["evB"] = B.windows(al, 6, 128, start=int(len(al) * 0.30), stride=991)
    log(model, "tokens", n)
    return lm, D


# ================================================================== damage specs
DMG3 = {
    "w4a4":     dict(w=(4, 128), act=(4, 128), wte=True, ln=None, kv=None),
    "w4a4_pt":  dict(w=(4, 128), act="tensor4", wte=True, ln=None, kv=None),
    "w3a4":     dict(w=(3, 32), act=(4, 128), wte=True, ln=None, kv=None),
    "w3g32":    dict(w=(3, 32), act=None, wte=True, ln=None, kv=None),
    "w4a4_kv4": dict(w=(4, 128), act=(4, 128), wte=True, ln=None, kv=(4, None)),
    "w4a4_ln4": dict(w=(4, 128), act=(4, 128), wte=True, ln=4, kv=None),
    "w4a4_ln2": dict(w=(4, 128), act=(4, 128), wte=True, ln="x2", kv=None),
    "kv4":      dict(w=None, act=None, wte=False, ln=None, kv=(4, None)),
    "kv3":      dict(w=None, act=None, wte=False, ln=None, kv=(3, None)),
}


def apply_dmg(lm, name):
    s = DMG3[name]
    if s["w"]:
        B3.damage_weights_all(lm, s["w"][0], s["w"][1], wte=s["wte"])
    if s["ln"] == "x2":
        B3.scale_norm_all(lm, 1.0)
    elif s["ln"]:
        B3.quant_norm_all(lm, s["ln"])
    if s["act"] == "tensor4":
        B3.set_act(4, 10 ** 9)          # per-tensor activation scale (naive kernel)
    elif s["act"]:
        B3.set_act(s["act"][0], s["act"][1])
    if s["kv"]:
        B3.damage_kv(lm, s["kv"][0], s["kv"][1])


def clear_dmg(lm):
    B3.set_act(None)
    B3.clean_kv(lm)


# ================================================================== E15
def E15(D, dmgs=tuple(DMG3), Ks=(64, 256), steps=1200, model="distilgpt2"):
    """세 층위 치유기를 각 손상에 대해 각각/합성으로 측정."""
    res = dict(model=model, clean=None, rows=[])
    for name in dmgs:
        lm = B3.load3(model)
        snap = B3.snap_norm_all(lm)
        keep = {c: {l: B.get_W(lm, l, c).copy() for l in range(lm.NL)} for c in COMP2}
        ce0 = B.eval_text(lm, D["te"])
        if res["clean"] is None:
            res["clean"] = ce0
        apply_dmg(lm, name)
        ce_d = B.eval_text(lm, D["te"])
        alice_d = B.eval_text(lm, D["evB"])
        # ---- accounting of the *weight* wound on the two blueprint components
        accs, Xc, Xd = [], {}, {}
        for c in COMP2:
            Xc[c], Xd[c] = {}, {}
            for l in range(lm.NL):
                Xc[c][l] = B3.svd32_fast(keep[c][l], max(Ks))
                Xd[c][l] = B3.svd32_fast(B.get_W(lm, l, c), max(Ks))
                accs.append(P2.account(keep[c][l], B.get_W(lm, l, c), Xc[c][l],
                                       Ks=(1, 4, 16, 64, 256)))
        row = dict(dmg=name, ce_dmg=ce_d, dCE=ce_d - ce0, alice_dmg=alice_d,
                   rel_norm=float(np.mean([a["rel_norm"] for a in accs])),
                   gain=float(np.mean([a["gain"] for a in accs])),
                   in_topk={k: float(np.mean([a["in_topk"][k] for a in accs]))
                            for k in accs[0]["in_topk"]},
                   m=keep["mlp.f2"][0].shape[0], n=keep["mlp.f2"][0].shape[1],
                   heals={})
        log("E15", name, "ce_dmg", round(ce_d, 4), "dCE", round(ce_d - ce0, 4),
            "in_topk", {k: round(v, 3) for k, v in row["in_topk"].items()}, flush=True)

        def rebase():
            for c in COMP2:
                for l in range(lm.NL):
                    B.set_W(lm, l, c, keep[c][l])
            B3.put_norm_all(lm, snap)
            apply_dmg(lm, name)

        def measure(tag):
            ce = B.eval_text(lm, D["te"])
            row["heals"][tag] = dict(ce=ce, rec=rec(ce0, ce_d, ce))
            log("E15", name, tag, round(ce, 4), "rec", row["heals"][tag]["rec"], flush=True)
            return ce

        # (H1) LayerNorm 기준값 항상성 — 인증된 게인 몇 개
        B3.put_norm_all(lm, snap)
        measure("ln")

        def bp_heal(K):
            """damaged -> 상위 K 청사진으로 치유 (int8 부호화).  바이트도 돌려준다."""
            out = {}
            nb = 0
            for c in COMP2:
                m, n = keep[c][0].shape
                nb += lm.NL * B2.bp_bytes(K, m, n, "int8")
                for l in range(lm.NL):
                    U2, s2, V2, _ = B2.bp_roundtrip(Xc[c][l][0][:, :K], Xc[c][l][1][:K],
                                                    Xc[c][l][2][:K], "int8")
                    out[(c, l)] = B.heal_subspace(B.get_W(lm, l, c), B.tri(Xd[c][l], K),
                                                  dict(s=s2, U=U2, Vt=V2), K)
            return out, nb

        def bp_put(out):
            for (c, l), W in out.items():
                B.set_W(lm, l, c, W)

        # (H2) int8 스펙트럼 청사진 (mlp.f1 + mlp.f2, 12행렬)
        healed = None
        for K in Ks:
            rebase()
            healed, nb = bp_heal(K)
            bp_put(healed)
            measure(f"bp{K}")
            row["heals"][f"bp{K}"]["bytes"] = nb
        # (H3) 무료 기울기 패치 (청사진 없음) — 메모리를 비우고 손상 상태로 돌아간다
        rebase()
        del keep, Xc, Xd, accs
        gc.collect(); B.M.trim()
        p, o = P2.train_patch(lm, D, r=8, steps=steps)
        row["heals"]["patch"] = dict(ce=o["ce_te"], rec=rec(ce0, ce_d, o["ce_te"]),
                                     t_best=o["t_best"], ce_B=o["ce_te_B"])
        log("E15", name, "patch", round(o["ce_te"], 4), "rec", row["heals"]["patch"]["rec"],
            "alice", round(o["ce_te_B"], 4), flush=True)
        del p, o
        gc.collect(); B.M.trim()
        # (H4) 청사진(K=Ks[-1]) + 패치
        K = Ks[-1]
        bp_put(healed)
        del healed
        gc.collect(); B.M.trim()
        p, o = P2.train_patch(lm, D, r=8, steps=steps)
        row["heals"][f"bp{K}+patch"] = dict(ce=o["ce_te"], rec=rec(ce0, ce_d, o["ce_te"]),
                                            t_best=o["t_best"], ce_B=o["ce_te_B"])
        log("E15", name, f"bp{K}+patch", round(o["ce_te"], 4), "rec",
            row["heals"][f"bp{K}+patch"]["rec"], flush=True)
        del p, o
        res["rows"].append(row)
        del lm, snap
        gc.collect(); B.M.trim()
    B3.set_act(None)
    return res


# ================================================================== E16
def E16(D, bits=(8, 4, 3), lens=(128, 512), steps=1200, model="distilgpt2"):
    """KV 캐시 비트 × 문맥 길이, 그리고 아픈 KV 손상을 누가 고치나."""
    lm = B3.load3(model)
    ids = B.text_ids(lm)
    n = len(ids)
    res = dict(model=model, rows=[], heal=[])
    for W in lens:
        te = B.windows(ids, 4, W, start=int(n * 0.55), stride=997)
        ce0 = B.eval_text(lm, te)
        res["rows"].append(dict(W=W, bits=32, ce=ce0, dCE=0.0))
        for b in bits:
            B3.damage_kv(lm, b)
            ce = B.eval_text(lm, te)
            B3.clean_kv(lm)
            res["rows"].append(dict(W=W, bits=b, ce=ce, dCE=ce - ce0))
            log("E16", f"W{W}", f"kv{b}", round(ce, 4), "d", round(ce - ce0, 4), flush=True)
    # 아픈 KV 손상(kv3)을 세 층위로 고쳐 본다 (128토큰 창)
    ce0 = B.eval_text(lm, D["te"])
    B3.damage_kv(lm, 3)
    ce_d = B.eval_text(lm, D["te"])
    p, o = P2.train_patch(lm, D, r=8, steps=steps)
    res["heal"].append(dict(mode="patch", ce=o["ce_te"], rec=rec(ce0, ce_d, o["ce_te"]),
                            ce_B=o["ce_te_B"]))
    log("E16 kv3 patch", round(o["ce_te"], 4), "rec", rec(ce0, ce_d, o["ce_te"]), flush=True)
    del p
    B3.clean_kv(lm)
    # 청사진: 가중치는 멀쩡하므로 회계가 0이어야 한다
    acc = []
    for c in COMP2:
        for l in range(lm.NL):
            W = B.get_W(lm, l, c)
            acc.append(P2.account(W, W.copy(), B3.svd32_fast(W, 64), Ks=(16, 64)))
    res["heal"].append(dict(mode="blueprint", ce=ce_d, rec=0.0,
                            in_topk={k: float(np.mean([a["in_topk"][k] for a in acc]))
                                     for k in acc[0]["in_topk"]}))
    log("E16 kv3 blueprint (no weight wound)", res["heal"][-1]["in_topk"], flush=True)
    del lm
    return res


# ================================================================== E17
def E17(D, state="damaged", steps=1200, model="distilgpt2"):
    """통증 게이트가 타 도메인 악화를 막는가.  state: damaged(w4a4) | healthy."""
    lm = B3.load3(model)
    if state == "damaged":
        mu, sd, ces_va = B3.healthy_reference(lm, D["va"])   # 손상 전에 기준값을 잰다
        apply_dmg(lm, "w4a4")
    else:
        mu, sd, ces_va = B3.healthy_reference(lm, D["va"])
    thr = mu + 3.0 * sd
    ce0 = B.eval_text(lm, D["te"])
    p, o = P2.train_patch(lm, D, r=8, steps=steps)
    seqs = {}
    for tag, wins in (("smith", D["te"]), ("alice", D["evB"])):
        seqs[tag] = [B3.window_ces(lm, p, w) for w in wins]
    del p, lm
    gc.collect(); B.M.trim()
    gl = {}
    for g in ("none", "pain", "benefit", "pain+benefit", "cusum+benefit"):
        gl[g] = {tag: B3.stream_run(v, gate=g, thr=thr, margin=0.0, mu=mu, sigma=sd,
                                    cusum_k=0.5, cusum_h=3.0, need=1)
                 for tag, v in seqs.items()}
    base = {tag: float(np.mean([s[0] for s in v])) for tag, v in seqs.items()}
    patched = {tag: float(np.mean([s[1] for s in v])) for tag, v in seqs.items()}
    res = dict(state=state, model=model, clean_te=ce0, ref=dict(mu=mu, sigma=sd, thr=thr,
                                                               va_ces=ces_va),
               base=base, patched=patched, t_best=o["t_best"], gates={},
               seqs={tag: [dict(ce_m=a, ce_p=b) for a, b in v] for tag, v in seqs.items()})
    for g, per in gl.items():
        res["gates"][g] = {tag: dict(ce=r["ce"], on=r["on_frac"],
                                     d_vs_model=r["ce"] - base[tag],
                                     d_vs_patched=r["ce"] - patched[tag])
                           for tag, r in per.items()}
        log("E17", state, g, {tag: (round(v["ce"], 4), round(v["on"], 3))
                              for tag, v in res["gates"][g].items()}, flush=True)
    B3.set_act(None)
    return res


# ================================================================== E18
def E18(D, comps=("attn.o", "attn.q", "mlp.f2"), Kgrid=(16, 64, 256), model="distilgpt2"):
    # Kgrid: log-spaced so K* can be interpolated
    """2차원 ledger 법칙의 held-out 채점: 새 부품(attn.o/attn.q)·새 손상(int3 g=32, gaink)."""
    lm = B3.load3(model)
    F = P2.dmg_fns()
    F["int3_g32"] = lambda W: B2.quant_group(W, 3, 32)
    F["gaink4"] = lambda W: B.dmg_spec(W, "gaink", 1.0, k=4)
    dmgs = ("q4", "q4sat", "int3_g32", "gaink4")
    ce0 = B.eval_text(lm, D["te"])
    res = dict(model=model, clean=ce0, rows=[])
    for comp in comps:
        for dmg in dmgs:
            s = P2.snap1(lm, comp)
            d = {l: F[dmg](s[l]) for l in range(lm.NL)}
            acc, Xc, Xd = [], {}, {}
            for l in range(lm.NL):
                Xc[l] = B3.svd32_fast(s[l], max(Kgrid))
                Xd[l] = B3.svd32_fast(d[l], max(Kgrid))
                acc.append(P2.account(s[l], d[l], Xc[l], Ks=tuple(Kgrid)))
            P2.put(lm, comp, d)
            ce_d = B.eval_text(lm, D["te"])
            row = dict(comp=comp, dmg=dmg, ce_dmg=ce_d,
                       rel_norm=float(np.mean([a["rel_norm"] for a in acc])),
                       gain=float(np.mean([a["gain"] for a in acc])),
                       in_topk={k: float(np.mean([a["in_topk"][k] for a in acc])) for k in Kgrid},
                       items=[])
            for K in Kgrid:
                out = {}
                for l in range(lm.NL):
                    out[l] = B.heal_subspace(d[l], B.tri(Xd[l], K),
                                             dict(s=Xc[l][1][:K], U=Xc[l][0][:, :K],
                                                  Vt=Xc[l][2][:K]), K)
                P2.put(lm, comp, out)
                ce = B.eval_text(lm, D["te"])
                P2.put(lm, comp, d)
                row["items"].append(dict(K=K, ce=ce, rec=rec(ce0, ce_d, ce)))
            res["rows"].append(row)
            P2.put(lm, comp, s)
            log("E18", comp, dmg, "ce_dmg", round(ce_d, 4),
                "in_topk", {k: round(v, 3) for k, v in row["in_topk"].items()},
                "rec", [None if it["rec"] is None else round(it["rec"], 3) for it in row["items"]],
                flush=True)
            del s, d, Xc, Xd, acc
            gc.collect(); B.M.trim()
    del lm
    return res


# ================================================================== E19
def E19(D, model="distilgpt2", steps=1200, tags=None):
    """세 모델 핵심 비교표: 온건한 실무 4비트 + 아픈 3비트/활성 4비트에서 세 층위 치유."""
    lm0 = B3.load3(model)
    comp = B3.comp_of(lm0, "mlp.f2")
    ce0 = B.eval_text(lm0, D["te"])
    org = sum(int(np.prod(B.get_W(lm0, l, B3.comp_of(lm0, c)).shape)) for c in B3.ALL_COMPS
              for l in range(lm0.NL))
    org += int(np.prod(lm0.wte.shape))
    keep = {l: B.get_W(lm0, l, comp).copy() for l in range(lm0.NL)}
    snapn = B3.snap_norm_all(lm0)
    K, m, n = 256, keep[0].shape[0], keep[0].shape[1]
    Xc = {l: B.svd32(keep[l], K) for l in range(lm0.NL)}
    NL = lm0.NL
    res = dict(model=model, NL=NL, D=lm0.D, V=lm0.V, comp=comp, clean=ce0,
               org_bytes=org * 4, rows={}, ln=[])
    del lm0
    gc.collect(); B.M.trim()
    sel = tags or (("w4", 4, 128, None), ("w3", 3, 32, None), ("w4a4", 4, 128, (4, 128)))
    for tag, wb, wg, ab in sel:
        lm = B3.load3(model)
        B3.damage_weights_all(lm, wb, wg, wte=True)
        if ab:
            B3.set_act(ab[0], ab[1])
        ce_d = B.eval_text(lm, D["te"])
        d = {l: B.get_W(lm, l, comp).copy() for l in range(NL)}
        row = dict(ce_dmg=ce_d, dCE=ce_d - ce0)
        Xd = {l: B.svd32(d[l], K) for l in range(NL)}
        acc = [P2.account(keep[l], d[l], Xc[l], Ks=(16, 64, 256)) for l in range(NL)]
        row["in_topk"] = {k: float(np.mean([a["in_topk"][k] for a in acc])) for k in (16, 64, 256)}
        row["rel_norm"] = float(np.mean([a["rel_norm"] for a in acc]))
        # (H1) norm setpoints
        B3.put_norm_all(lm, snapn)
        row["ln"] = rec(ce0, ce_d, B.eval_text(lm, D["te"]))
        # (H2) int8 blueprints on the one component
        out = {}
        for l in range(NL):
            U2, s2, V2, _ = B2.bp_roundtrip(Xc[l][0][:, :K], Xc[l][1][:K], Xc[l][2][:K], "int8")
            out[l] = B.heal_subspace(d[l], B.tri(Xd[l], K), dict(s=s2, U=U2, Vt=V2), K)
        P2.put(lm, comp, out)
        ce_bp = B.eval_text(lm, D["te"])
        row["bp256"] = dict(rec=rec(ce0, ce_d, ce_bp), bytes=NL * B2.bp_bytes(K, m, n, "int8"))
        # (H3) free-gradient patch on the damaged model (no blueprint)
        P2.put(lm, comp, d)
        p, o = P2.train_patch(lm, D, r=8, steps=steps)
        row["patch"] = dict(rec=rec(ce0, ce_d, o["ce_te"]), ce=o["ce_te"], t_best=o["t_best"])
        del p
        gc.collect(); B.M.trim()
        # (H4) blueprint then patch
        P2.put(lm, comp, out)
        p, o = P2.train_patch(lm, D, r=8, steps=steps)
        row["bp256+patch"] = dict(rec=rec(ce0, ce_d, o["ce_te"]), ce=o["ce_te"])
        del p
        res["rows"][tag] = row
        log("E19", model, tag, "ce_dmg", round(ce_d, 4), "in_topk256", round(row["in_topk"][256], 3),
            "ln", row["ln"], "bp", row["bp256"]["rec"], "patch", row["patch"]["rec"],
            "bp+patch", row["bp256+patch"]["rec"], flush=True)
        del lm, Xd, out, acc, d
        gc.collect(); B.M.trim()
    # LayerNorm gain wound (×2) and the setpoint heal, in bytes
    if tags and "w4" not in [t[0] for t in sel]:
        return res
    lm = B3.load3(model)
    for key in ("n1", "n2"):
        snap = B2.snap_ln(lm, key)
        B2.put_ln(lm, key, B2.dmg_ln(lm, key, 1.0))
        ce_d = B.eval_text(lm, D["te"])
        B2.put_ln(lm, key, snap)
        ce_h = B.eval_text(lm, D["te"])
        nb = lm.NL * snap[0][1].size * 4
        res["ln"].append(dict(key=key, gamma=1.0, ce_dmg=ce_d, ce_heal=ce_h,
                              rec=rec(ce0, ce_d, ce_h), bytes=nb))
        log("E19", model, "ln", key, "dmg", round(ce_d, 3), "heal", round(ce_h, 4),
            "bytes", nb, flush=True)
    del lm
    return res


# ================================================================== E20 (online living self-healing)
def lm_max_pos(lm):
    return None if getattr(lm, "wpe", None) is None else int(lm.wpe.shape[0])


def norms_differ(lm, snap):
    """인증된 기준값과 현재 게인이 다른가 (치유가 실제로 무언가를 바꾸는가)."""
    for k in ("n1", "n2"):
        for l, g, _b in snap[k]:
            cur = lm.layers[l][k][0]
            if cur.shape != g.shape or not np.array_equal(cur, g):
                return True
    return not np.array_equal(lm.lnf[0], snap["lnf"][0])


def E20(D, chunk=32, replay=4, steps_per_chunk=20, lr=0.02, model="distilgpt2",
        pre=192, n_healthy=192, n_dam=384, n_alice=256, dmg="w4a4_ln2", arms=None,
        flush=True):
    """실시간 스트림 자가치유 시계열 (Online Living Self-Healing).

    모델은 **하나의 연속 스트림**을 실제 KV 캐시와 함께 32토큰씩 읽는다.
    앞 `pre` 토큰은 문맥으로만 쓰고(채점하지 않음), 그 뒤부터 채점한다.
    `inject = pre + n_healthy` 토큰에서 런타임 손상이 가중치에 주입된다.

    arm:
      raw        : 치유 없음 (대조군)
      nogate     : 온라인 패치를 항상 적용 (게이트 없음)
      pain_only  : 통증 게이트만
      heal       : LN 기준값 항상성(1회) + 통증×이득 게이트를 통과한 온라인 패치
      heal_flush : heal + 손상 감지 시 오염된 KV 캐시 재구축
    """
    arms = arms or ("raw", "nogate", "pain_only", "heal")
    lm0 = B3.load3(model)
    mu, sd, _ = B3.healthy_reference(lm0, D["va"])
    thr = mu + 3.0 * sd
    ids = B.text_ids(lm0)
    a = int(len(ids) * 0.55)
    al = B.text_ids(lm0, path=B.ALICE)
    b = int(len(al) * 0.30)
    need_tok = pre + n_healthy + n_dam + n_alice
    mx = lm_max_pos(lm0)
    if mx is not None and need_tok > mx:
        n_dam -= (need_tok - mx)
        need_tok = pre + n_healthy + n_dam + n_alice
    stream = np.concatenate([ids[a:a + pre + n_healthy + n_dam], al[b:b + n_alice]])
    del lm0
    gc.collect(); B.M.trim()
    n_chunks = len(stream) // chunk
    pre_c = pre // chunk
    inj_c = (pre + n_healthy) // chunk
    sw_c = (pre + n_healthy + n_dam) // chunk
    out = dict(model=model, chunk=chunk, n_chunks=n_chunks, pre=pre, inj_tok=pre + n_healthy,
               switch_tok=pre + n_healthy + n_dam, pre_c=pre_c, inj_c=inj_c, sw_c=sw_c,
               steps_per_chunk=steps_per_chunk, lr=lr, replay=replay, damage=dmg,
               ref=dict(mu=mu, sigma=sd, thr=thr, source="D[va] 128-token windows"),
               arms={})

    def one(arm):
        lm = B3.load3(model)
        snap = B3.snap_norm_all(lm)
        st = B3.LiveStream(lm, stream, chunk)
        patch = None if arm == "raw" else B2.FastPatch(lm, r=8, seed=7)
        buf = []
        gate_on = False
        ln_done = False
        ln_t = None
        repairs = 0
        good = 0
        trail = []
        rows = []
        for t in range(n_chunks):
            if t == inj_c:
                apply_dmg(lm, dmg)
            o = st.next()
            if o is None or len(o[1]) < 2:
                break
            a0, tok, h = o
            if t < pre_c:
                del h
                continue
            hn = lm._norm(h, lm.lnf).astype(np.float32)
            z0 = (hn @ lm.wte.T).astype(np.float32)
            y = tok[1:]
            s0, c0 = B.ce_of_logits(z0[:-1], y)
            ce_m = s0 / c0
            ce_p = None
            dz = None
            if patch is not None:
                dz = patch.dz(hn[:-1])
                s1, c1 = B.ce_of_logits(z0[:-1] + dz, y)
                ce_p = s1 / c1
            use = patch is not None and gate_on
            ce_ap = ce_p if use else ce_m
            # --- 충격 청크에서 토큰 단위 감지 지연
            lat = None
            if t == inj_c:
                sm = z0[:-1] - np.max(z0[:-1], -1, keepdims=True)
                e = np.exp(sm)
                lse = np.max(z0[:-1], -1) + np.log(e.sum(-1))
                nll = -z0[:-1][np.arange(len(y)), y] + lse
                cum = np.cumsum(nll) / np.arange(1, len(nll) + 1)
                hit = np.nonzero(cum > thr)[0]
                lat = int(hit[0]) + 1 if len(hit) else len(nll)
            rows.append(dict(t=t, tok=int(a0), ce_m=ce_m, ce_p=ce_p, ce=ce_ap, on=bool(use),
                             repairs=repairs, ln_t=ln_t,
                             ln_done=bool(ln_done), lat=lat,
                             phase=("healthy" if t < inj_c else
                                    ("damaged" if t < sw_c else "alice"))))
            # ---------------------------------------------------- causal state update
            trail.append(ce_m)
            if len(trail) > 4:
                trail.pop(0)
            pain = (ce_m > thr) or (np.mean(trail) > thr)
            if pain and arm in ("heal", "pain_only", "heal_flush"):
                changed = norms_differ(lm, snap)
                B3.put_norm_all(lm, snap)          # 18.4KB 기준값 (멱등)
                if changed:
                    if not ln_done:
                        ln_t = t
                    ln_done = True
                    repairs += 1
                    if flush and arm == "heal_flush":
                        pos_keep = st.pos
                        st = B3.LiveStream(lm, stream, chunk)
                        while st.pos < pos_keep:
                            st.next()
            ben = ce_p is not None and ce_p < ce_m
            good = good + 1 if ben else 0
            if arm == "heal" or arm == "heal_flush":
                gate_on = bool(pain and good >= 1)
            elif arm == "pain_only":
                gate_on = bool(pain)
            elif arm == "nogate":
                gate_on = True
            else:
                gate_on = False
            if patch is not None:
                buf.append(B2.Cache(hn[:-1].copy(), z0[:-1].copy(), y.copy()))
                if len(buf) > replay:
                    buf.pop(0)
                for k in range(steps_per_chunk):
                    patch.step(buf[k % len(buf)], lr=lr)
            del h, hn, z0, dz
        B3.set_act(None)
        del st, lm, buf, patch, snap
        gc.collect(); B.M.trim()
        return rows

    for arm in arms:
        rows = one(arm)

        def seg(name, key="ce"):
            rs = [r[key] for r in rows if r["phase"] == name]
            return float(np.mean(rs)) if rs else None
        dm = [r for r in rows if r["phase"] == "damaged"]
        sm = [r for r in rows if r["phase"] == "alice"]
        summ = dict(
            healthy=seg("healthy"), healthy_model=seg("healthy", "ce_m"),
            damaged=seg("damaged"), damaged_model=seg("damaged", "ce_m"),
            alice=seg("alice"), alice_model=seg("alice", "ce_m"),
            on_frac=float(np.mean([r["on"] for r in rows if r["phase"] != "healthy"])),
            shock=next((r["ce"] for r in rows if r["t"] == inj_c), None),
            shock_model=next((r["ce_m"] for r in rows if r["t"] == inj_c), None),
            lat=next((r["lat"] for r in rows if r["lat"] is not None), None),
            first4=float(np.mean([r["ce"] for r in dm[:4]])) if dm else None,
            last8=float(np.mean([r["ce"] for r in dm[-8:]])) if dm else None,
            alice_on=float(np.mean([r["on"] for r in sm])) if sm else None,
            ln_t=next((r["ln_t"] for r in rows if r["ln_t"] is not None), None),
            repairs=rows[-1]["repairs"] if rows else 0,
            cache_mb=st.cache_bytes() / 1e6 if False else None)
        out["arms"][arm] = dict(rows=rows, summary=summ)
        log("E20", arm, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()},
            flush=True)
    return out


# ================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--dmgs", default="")
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--state", default="damaged")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--key", default="")
    ap.add_argument("--steps_per_chunk", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--dmg", default="w4a4_ln2")
    ap.add_argument("--arms", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--comps", default="")
    ap.add_argument("--kgrid", default="16,64,128,256")
    ap.add_argument("--pre", type=int, default=192)
    ap.add_argument("--n_healthy", type=int, default=192)
    ap.add_argument("--n_dam", type=int, default=384)
    ap.add_argument("--n_alice", type=int, default=256)
    a = ap.parse_args()
    lm, D = setup(a.model)
    del lm
    gc.collect(); B.M.trim()
    if a.exp == "E16":
        merge("E16", E16(D, steps=a.steps, model=a.model))
    elif a.exp == "E15":
        dmgs = tuple(x for x in a.dmgs.split(",") if x) or tuple(DMG3)
        merge("E15" + ("_" + a.key if a.key else ""),
              E15(D, dmgs=dmgs, steps=a.steps, model=a.model))
    elif a.exp == "E17":
        merge(f"E17_{a.state}", E17(D, state=a.state, steps=a.steps, model=a.model))
    elif a.exp == "E18":
        if a.comps:
            merge("E18" + ("_" + a.key if a.key else ""),
                  E18(D, comps=tuple(x for x in a.comps.split(",") if x),
                      Kgrid=tuple(int(x) for x in a.kgrid.split(",")), model=a.model))
        else:
            merge("E18", E18(D, model=a.model))
    elif a.exp == "E19":
        tags = None
        if a.tag:
            tags = tuple(t for t in (("w4", 4, 128, None), ("w3", 3, 32, None),
                                     ("w4a4", 4, 128, (4, 128))) if t[0] == a.tag)
        merge(f"E19_{a.model}" + (f"_{a.tag}" if a.tag else ""),
              E19(D, model=a.model, steps=a.steps, tags=tags))
    elif a.exp == "E20":
        merge("E20" + ("_" + a.key if a.key else ""),
              E20(D, steps_per_chunk=a.steps_per_chunk, lr=a.lr, model=a.model,
                  chunk=a.chunk, dmg=a.dmg, arms=tuple(x for x in a.arms.split(",") if x) or None,
                  pre=a.pre, n_healthy=a.n_healthy, n_dam=a.n_dam, n_alice=a.n_alice))
    else:
        raise SystemExit(a.exp)


if __name__ == "__main__":
    main()
