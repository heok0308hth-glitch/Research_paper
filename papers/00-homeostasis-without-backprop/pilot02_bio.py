"""pilot02_bio.py -- pilot02: 청사진 압축 / z0 캐시 가속 / 실무형 PTQ / K* 사전 예측 / |Δz| 게이트.

사용 예
  python3 pilot02_bio.py --exp E10 --comps mlp.f2
  python3 pilot02_bio.py --exp E11
  python3 pilot02_bio.py --exp E12w            # 그룹와이즈 INT4/INT3/AWQ (mlp.f1, mlp.f2)
  python3 pilot02_bio.py --exp E12x            # wte + LayerNorm
  python3 pilot02_bio.py --exp E13
  python3 pilot02_bio.py --exp E14
  python3 pilot02_bio.py --exp TIMING
결과는 results/pilot02_bio.json 에 실험별로 누적된다(프로세스 분리 = 메모리 안전).
"""
import argparse
import gc
import json
import os
import time

import numpy as np

import bio_lib as B
import bio_lib2 as B2

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "pilot02_bio.json")
os.makedirs(RES, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def merge(key, val):
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    out[key] = val
    B.jdump(out, OUT)
    log("saved", key, OUT)


def rec(c0, cd, ch):
    d = cd - c0
    return None if d <= 1e-9 else (cd - ch) / d


# ------------------------------------------------------------------ data
def setup(model="distilgpt2"):
    lm = B.load(model)
    ids = B.text_ids(lm)
    n = len(ids)
    D = dict(
        tr=B.windows(ids, 12, 128, start=int(n * 0.30), stride=353),
        va=B.windows(ids, 4, 128, start=int(n * 0.45), stride=991),
        te=B.windows(ids, 8, 128, start=int(n * 0.55), stride=997),
    )
    al = B.text_ids(lm, path=B.ALICE)
    D["evB"] = B.windows(al, 6, 128, start=int(len(al) * 0.30), stride=991)
    log(model, "tokens", n)
    return lm, D


def snap1(lm, comp):
    return {l: B.get_W(lm, l, comp).copy() for l in range(lm.NL)}


def put(lm, comp, d):
    for l in range(lm.NL):
        B.set_W(lm, l, comp, d[l])


# 손상 (모두 실무형/거친 것 구분)
def dmg_fns():
    return {
        "q4":          lambda W: B.dmg_q4(W),
        "q4sat":       lambda W: B.dmg_q4(W, 0.5),
        "gint4_g128":  lambda W: B2.quant_group(W, 4, 128),
        "gint4_g32":   lambda W: B2.quant_group(W, 4, 32),
        "int3_g128":   lambda W: B2.quant_group(W, 3, 128),
        "gint8_g128":  lambda W: B2.quant_group(W, 8, 128),
        "gain50":      lambda W: B.dmg_gain(W, 0, 50.0),
        "spec_gain":   lambda W: B.dmg_spec(W, "gain", 3.0),
        "spec_dir":    lambda W: B.dmg_spec(W, "dir", 3.0),
        "ablate":      lambda W: np.zeros_like(W),
    }


# ------------------------------------------------------------------ spectral state
def dstate(lm, comp, dmg, dmgf, Kmax=384):
    """Clean/damaged weight snapshots + top-Kmax triplets + exact accounting scalars."""
    s = snap1(lm, comp)
    d = {l: dmgf(s[l]) for l in range(lm.NL)}
    Xc, Xd, acc = {}, {}, []
    for l in range(lm.NL):
        Xc[l] = B.svd32(s[l], Kmax)
        Xd[l] = B.svd32(d[l], Kmax)
        acc.append(account(s[l], d[l], Xc[l]))
    return dict(s=s, d=d, Xc=Xc, Xd=Xd, acc=acc)


def account(W, Wd, Xc, Ks=(1, 2, 4, 8, 16, 32, 64, 128, 256, 384)):
    E = (Wd.astype(np.float64) - W.astype(np.float64))
    tot = float((E * E).sum())
    U, s, Vt = Xc
    M = (U.T.astype(np.float64) @ E) @ Vt.T.astype(np.float64)
    dg = np.diag(M)
    Km = U.shape[1]
    return dict(rel_norm=float(np.linalg.norm(E) / np.linalg.norm(W)),
                gain=float((dg * dg).sum() / max(tot, 1e-30)),
                in_topk={int(k): float((M[:k, :k] ** 2).sum() / max(tot, 1e-30))
                         for k in Ks if k <= Km})


def heal_w(lm, comp, st, K, mode="fp32", cert_mode="fp32", shared=None):
    """subspace heal with a blueprint stored in `cert_mode` (per layer)."""
    out = {}
    for l in range(lm.NL):
        Uc, sc, Vc = st["Xc"][l]
        K_l = K[l] if isinstance(K, (list, tuple)) else K
        U2, s2, V2, nb = B2.bp_roundtrip(Uc[:, :K_l], sc[:K_l], Vc[:K_l], cert_mode)
        if shared is None:
            W2 = B.heal_subspace(st["d"][l], B.tri(st["Xd"][l], K_l),
                                 dict(s=s2, U=U2, Vt=V2), K_l)
        else:
            Us, Vs = shared
            blk = B2.shared_component(U2, s2, V2, Us, Vs)
            top_obs = (st["Xd"][l][0][:, :K_l] * st["Xd"][l][1][:K_l]) @ st["Xd"][l][2][:K_l]
            W2 = (st["d"][l] - top_obs + blk).astype(np.float32)
        out[l] = W2
    return out


# ------------------------------------------------------------------ E10: 청사진 압축
def E10(lm, D, comp="mlp.f2", dmgs=("q4", "q4sat", "gint4_g128", "gint4_g32"),
        Ks=(16, 64, 128, 256, 384)):
    ce0 = B.eval_text(lm, D["te"])
    F = dmg_fns()
    res = dict(comp=comp, clean=ce0, rows=[], overlap={}, alloc={})
    s_clean = snap1(lm, comp)
    m = lm.layers[0][B.COMPONENTS[comp]][0].shape[0]
    n = lm.layers[0][B.COMPONENTS[comp]][0].shape[1]
    log("E10 shapes", m, n, "clean", round(ce0, 4))
    for dmg in dmgs:
        st = dstate(lm, comp, dmg, F[dmg])
        put(lm, comp, st["d"])
        ce_d = B.eval_text(lm, D["te"])
        row = dict(dmg=dmg, ce_dmg=ce_d, ce_per_layer=[], items=[], alloc={})
        # 손상 후 층별 CE(참고: 어느 층이 아픈가)
        for l in range(lm.NL):
            dd = dict(st["d"])
            dd[l] = st["s"][l]
            put(lm, comp, dd)
            row["ce_per_layer"].append(B.eval_text(lm, D["te"]))
            put(lm, comp, st["d"])
        row["acct"] = dict(
            rel_norm=float(np.mean([a["rel_norm"] for a in st["acc"]])),
            gain=float(np.mean([a["gain"] for a in st["acc"]])),
            in_topk={k: float(np.mean([a["in_topk"][k] for a in st["acc"]]))
                     for k in st["acc"][0]["in_topk"]})
        log("E10", dmg, "ce_dmg", round(ce_d, 3), "rss", round(B.M.rss_mb()), "in_topk", {k: round(v, 3) for k, v in row["acct"]["in_topk"].items()})
        # (a) 부호화 정밀도 × K
        for K in Ks:
            for mode in ("fp32", "int8", "int4"):
                W2 = heal_w(lm, comp, st, K, cert_mode=mode)
                put(lm, comp, W2)
                ce = B.eval_text(lm, D["te"])
                put(lm, comp, st["d"])
                row["items"].append(dict(kind="layer", K=K, mode=mode, ce=ce,
                                         rec=rec(ce0, ce_d, ce),
                                         bytes=lm.NL * B2.bp_bytes(K, m, n, mode)))
                log("E10", dmg, "K", K, mode, round(ce, 4))
        # (b) 층 간 기저 공유 (같은 K를 6층이 공유)
        for K in (64, 128):
            Us, _ = B2.shared_basis([st["Xc"][l][0][:, :K] for l in range(lm.NL)], K)
            Vs, _ = B2.shared_basis([st["Xc"][l][2][:K].T for l in range(lm.NL)], K)
            for mode in ("fp32",):
                W2 = heal_w(lm, comp, st, K, cert_mode=mode, shared=(Us, Vs))
                put(lm, comp, W2)
                ce = B.eval_text(lm, D["te"])
                put(lm, comp, st["d"])
                row["items"].append(dict(kind="shared", K=K, mode=mode, ce=ce,
                                         rec=rec(ce0, ce_d, ce),
                                         bytes=int(4 * (m * K + n * K + lm.NL * K * K))))
                log("E10", dmg, "shared K", K, mode, round(ce, 4))
            del Us, Vs
        # (c) 랭크 배분 (같은 총 바이트)
        tot = 6 * 256
        allocs = {
            "uniform_256": [256] * 6,
            "front": [512, 384, 256, 192, 128, 64],
            "back": [64, 128, 192, 256, 384, 512],
            "mid": [128, 256, 448, 448, 192, 64],
        }
        for name, al in allocs.items():
            assert sum(al) <= tot, name
            W2 = heal_w(lm, comp, st, al, cert_mode="fp32")
            put(lm, comp, W2)
            ce = B.eval_text(lm, D["te"])
            put(lm, comp, st["d"])
            row["alloc"][name] = dict(K=al, ce=ce, rec=rec(ce0, ce_d, ce),
                                      bytes=int(4 * sum(k * (m + n + 1) for k in al)))
            log("E10", dmg, "alloc", name, round(ce, 4))
        res["rows"].append(row)
        del st
        put(lm, comp, s_clean)                      # 다음 손상을 위해 원상 복구
    return res


def E10b(lm, D, comps=("mlp.f1", "mlp.f2", "attn.o"), K=64):
    """층 간 상위 K 부분공간 겹침 (정규화): 1.0이면 완전 공유 가능, 0이면 남남."""
    out = {}
    for comp in comps:
        U = {l: B.svd32(B.get_W(lm, l, comp), K)[0] for l in range(lm.NL)}
        V = {l: B.svd32(B.get_W(lm, l, comp), K)[2] for l in range(lm.NL)}
        pairs = []
        for i in range(lm.NL):
            for j in range(i + 1, lm.NL):
                pairs.append(dict(i=i, j=j, U=B2.overlap(U[i], U[j]), V=B2.overlap(V[i].T, V[j].T),
                                  adj=(j == i + 1)))
        out[comp] = dict(pairs=pairs,
                         mean_U=float(np.mean([p["U"] for p in pairs])),
                         mean_V=float(np.mean([p["V"] for p in pairs])),
                         mean_adj_U=float(np.mean([p["U"] for p in pairs if p["adj"]])),
                         mean_adj_V=float(np.mean([p["V"] for p in pairs if p["adj"]])))
        log("E10b", comp, {k: round(v, 3) for k, v in out[comp].items() if k != "pairs"})
        del U, V
    return out


# ------------------------------------------------------------------ E11: 가속 + 긴 스트림
def TIMING(lm, D, model="distilgpt2"):
    """스텝 비용 분해: 전방 / 로짓 → softmax → 기울기."""
    te = D["te"][:1]
    ids = np.asarray(te[0], np.int64)
    out = dict(model=model, V=lm.V, D=lm.D, NL=lm.NL)
    out["forward_h_ms"] = 1000 * B2.timeit(lambda: lm.forward_h(ids), n=5)
    h, _ = lm.forward_h(ids)
    hn = lm._norm(h, lm.lnf).astype(np.float32)
    out["logits_ms"] = 1000 * B2.timeit(lambda: lm.logits_f32(h), n=5)
    out["z0_ms"] = 1000 * B2.timeit(lambda: (hn @ lm.wte.T).astype(np.float32), n=5)
    c = B2.make_cache(lm, te)[0]
    p_old = B.ReadoutPatch(lm, r=8, seed=7)
    p_new = B2.FastPatch(lm, r=8, seed=7)
    y = np.asarray(te[0])
    out["step_old_ms"] = 1000 * B2.timeit(lambda: p_old.step(h, y), n=5)   # pilot01 경로(고정 h)
    out["step_cached_ms"] = 1000 * B2.timeit(lambda: p_new.step(c), n=5)
    out["eval_cached_ms"] = 1000 * B2.timeit(lambda: p_new.ce([c]), n=5)
    out["eval_forward_ms"] = 1000 * B2.timeit(lambda: B.eval_text(lm, te), n=3)
    out["rss_mb"] = float(B.M.rss_mb()) if hasattr(B, "M") else None
    out["dz_stats"] = p_new.dz_stats([c])
    del c
    log("TIMING", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items() if k != "dz_stats"})
    log("TIMING dz", out["dz_stats"])
    return out


def E12w(lm, D, comps=("mlp.f2", "mlp.f1"),
         dmgs=("gint4_g128", "gint4_g32", "int3_g128", "gint8_g128", "awq4_a0.5"),
         Ks=(8, 32, 64, 128, 256, 384)):
    ce0 = B.eval_text(lm, D["te"])
    res = dict(clean=ce0, rows=[])
    # AWQ 스케일은 손상 연산자만 볼 수 있다(청사진은 못 본다)
    stats = {c: B2.capture(lm, np.concatenate([np.asarray(w) for w in D["tr"]]), comps=(c,))
             for c in comps}
    for comp in comps:
        for dmg in dmgs:
            s = snap1(lm, comp)
            if dmg.startswith("awq4"):
                alpha = float(dmg.split("_a")[1])
                d = {l: B2.quant_awq(s[l], B2.awq_scale(stats[comp][comp][l], alpha), 4, 128)
                     for l in range(lm.NL)}
            else:
                f = {"gint4_g128": lambda W: B2.quant_group(W, 4, 128),
                     "gint4_g32": lambda W: B2.quant_group(W, 4, 32),
                     "int3_g128": lambda W: B2.quant_group(W, 3, 128),
                     "gint8_g128": lambda W: B2.quant_group(W, 8, 128)}[dmg]
                d = {l: f(s[l]) for l in range(lm.NL)}
            Xc = {l: B.svd32(s[l], 384) for l in range(lm.NL)}
            Xd = {l: B.svd32(d[l], 384) for l in range(lm.NL)}
            acc = [account(s[l], d[l], Xc[l]) for l in range(lm.NL)]
            stt = dict(s=s, d=d, Xc=Xc, Xd=Xd, acc=acc)
            put(lm, comp, d)
            ce_d = B.eval_text(lm, D["te"])
            row = dict(comp=comp, dmg=dmg, ce_dmg=ce_d,
                       acct=dict(rel_norm=float(np.mean([a["rel_norm"] for a in acc])),
                                 gain=float(np.mean([a["gain"] for a in acc])),
                                 in_topk={k: float(np.mean([a["in_topk"][k] for a in acc]))
                                          for k in acc[0]["in_topk"]}),
                       items=[])
            log("E12w", comp, dmg, "ce_dmg", round(ce_d, 3),
                "in_topk64", round(row["acct"]["in_topk"].get(64, 0), 3))
            for K in Ks:
                W2 = heal_w(lm, comp, stt, K, cert_mode="fp32")
                put(lm, comp, W2)
                ce = B.eval_text(lm, D["te"])
                put(lm, comp, d)
                m, n = s[0].shape
                row["items"].append(dict(K=K, ce=ce, rec=rec(ce0, ce_d, ce),
                                         bytes=lm.NL * B2.bp_bytes(K, m, n, "fp32")))
                log("E12w", comp, dmg, "K", K, round(ce, 4))
            res["rows"].append(row)
            del stt, Xc, Xd
            put(lm, comp, s)
    return res


def E12x(lm, D, Ks_wte=(4, 16, 64), gammas=(1.0,), ln_bits=4):
    """wte 손상과 LayerNorm gain 손상."""
    import scipy.sparse.linalg as sla
    ce0 = B.eval_text(lm, D["te"])
    res = dict(clean=ce0, wte=[], ln=[])
    # ---- wte int4
    W = lm.wte.copy()
    Wd = B2.quant_group(W, 4, 128)
    lm.wte = Wd.copy()
    ce_d = B.eval_text(lm, D["te"])
    log("E12x wte int4 ce_dmg", round(ce_d, 3))
    E = (Wd.astype(np.float64) - W.astype(np.float64))
    tot = float((E * E).sum())
    Uk, sk, Vtk = sla.svds(W.astype(np.float32), k=max(Ks_wte) + 4)
    o = np.argsort(-sk)
    Uk, sk, Vtk = Uk[:, o], sk[o], Vtk[o]
    Uk1, sk1, Vtk1 = sla.svds(Wd.astype(np.float32), k=max(Ks_wte) + 4)
    o = np.argsort(-sk1)
    Uk1, sk1, Vtk1 = Uk1[:, o], sk1[o], Vtk1[o]
    M = (Uk.T.astype(np.float64) @ E) @ Vtk.T.astype(np.float64)
    in_topk = {int(k): float((M[:k, :k] ** 2).sum() / tot) for k in Ks_wte}
    res["wte_acct"] = dict(rel_norm=float(np.linalg.norm(E) / np.linalg.norm(W)),
                           gain=float((np.diag(M) ** 2).sum() / tot), in_topk=in_topk)
    log("E12x wte acct", res["wte_acct"])
    scratch = np.empty_like(Wd)
    for K in Ks_wte:
        W2 = Wd.copy()
        np.matmul((Uk1[:, :K] * sk1[:K]).astype(np.float32), Vtk1[:K].astype(np.float32), out=scratch)
        W2 -= scratch
        np.matmul((Uk[:, :K] * sk[:K]).astype(np.float32), Vtk[:K].astype(np.float32), out=scratch)
        W2 += scratch
        lm.wte = W2
        ce = B.eval_text(lm, D["te"])
        res["wte"].append(dict(K=K, ce=ce, rec=rec(ce0, ce_d, ce),
                               bytes=B2.bp_bytes(K, W.shape[0], W.shape[1], "fp32"),
                               frac_of_wte=B2.bp_bytes(K, W.shape[0], W.shape[1], "fp32") / W.nbytes))
        log("E12x wte K", K, round(ce, 4))
        del W2
    del M, E, Uk, sk, Vtk, Uk1, sk1, Vtk1, scratch
    lm.wte = W.copy()
    # ---- LayerNorm gain
    for key in ("n1", "n2"):
        snap = B2.snap_ln(lm, key)
        for gamma in gammas:
            dmg = B2.dmg_ln(lm, key, gamma)
            B2.put_ln(lm, key, dmg)
            ce_d = B.eval_text(lm, D["te"])
            B2.put_ln(lm, key, snap)                      # 치유 = 기준값 복원
            ce_h = B.eval_text(lm, D["te"])
            bytes_ln = lm.NL * snap[0][1].size * 4
            res["ln"].append(dict(key=key, kind="gain", gamma=gamma, ce_dmg=ce_d, ce_heal=ce_h,
                                  rec=rec(ce0, ce_d, ce_h), bytes=bytes_ln,
                                  frac=bytes_ln / (2 * lm.NL * snap[0][1].size * 4)))
            log("E12x ln", key, "gamma", gamma, "dmg", round(ce_d, 3), "heal", round(ce_h, 4))
        dmgq = [(l, B2.quant_group(snap[l][1].reshape(-1, 1), ln_bits, snap[l][1].size).ravel(), snap[l][2])
                for l in range(lm.NL)]
        B2.put_ln(lm, key, dmgq)
        ce_d = B.eval_text(lm, D["te"])
        B2.put_ln(lm, key, snap)
        ce_h = B.eval_text(lm, D["te"])
        res["ln"].append(dict(key=key, kind="int4", bits=ln_bits, ce_dmg=ce_d, ce_heal=ce_h,
                              rec=rec(ce0, ce_d, ce_h), bytes_ln=lm.NL * snap[0][1].size * 4))
        log("E12x ln int4", key, "dmg", round(ce_d, 3), "heal", round(ce_h, 4))
    return res


# ------------------------------------------------------------------ E12full: 전체 모델 PTQ
ALL_COMPS = ("attn.q", "attn.k", "attn.v", "attn.o", "mlp.f1", "mlp.f2", "wte")


def _svd_wte(W, K):
    import scipy.sparse.linalg as sla
    U, s, Vt = sla.svds(W.astype(np.float32), k=min(K + 4, min(W.shape) - 1))
    o = np.argsort(-s)
    U, s, Vt = U[:, o], s[o], Vt[o]
    return (np.ascontiguousarray(U[:, :K], np.float32), np.ascontiguousarray(s[:K], np.float32),
            np.ascontiguousarray(Vt[:K], np.float32))


def get_all(lm, comp):
    if comp == "wte":
        return {0: lm.wte.copy()}
    return snap1(lm, comp)


def put_all(lm, comp, d):
    if comp == "wte":
        lm.wte = d[0].copy()
    else:
        put(lm, comp, d)


def E12full(lm, D, bits=4, g=128, Ks=(64, 256), heal_all_K=256):
    """실무형 PTQ: 모델 전체(36개 행렬 + wte)를 그룹와이즈 INT4로 양자화하고,
    부품별 청사진 치유 → 전체 치유.  메모리 때문에 상태는 부품별로만 산다."""
    comps = tuple(c for c in ALL_COMPS if c != "wte")   # wte는 E12x에서 따로(SVD 메모리)
    ce0 = B.eval_text(lm, D["te"])
    s_all = {c: get_all(lm, c) for c in comps}
    wte0 = lm.wte.copy()

    def q_of(c):
        return {l: B2.quant_group(s_all[c][l], bits, g) for l in s_all[c]}

    def damage():
        for c in comps:
            put_all(lm, c, q_of(c))
        lm.wte = B2.quant_group(wte0, bits, g)

    damage()
    ce_d = B.eval_text(lm, D["te"])
    org = sum(int(np.prod(s_all[c][l].shape)) for c in comps for l in s_all[c])
    org += int(np.prod(wte0.shape))
    res = dict(clean=ce0, ce_dmg=ce_d, bits=bits, g=g, org_params=org,
               org_bytes=org * 4, rows=[], combined={})
    log("E12full", f"int{bits}_g{g}", "ce_dmg", round(ce_d, 3), "org", round(org * 4 / 1e6, 1), "MB")
    Kmax = max(Ks)
    for c in comps:
        d = q_of(c)
        st = dict(s=s_all[c], d=d, Xc={}, Xd={}, acc=[])
        for l in s_all[c]:
            if c == "wte":
                st["Xc"][l] = _svd_wte(s_all[c][l], Kmax)
                st["Xd"][l] = _svd_wte(d[l], Kmax)
            else:
                st["Xc"][l] = B.svd32(s_all[c][l], Kmax)
                st["Xd"][l] = B.svd32(d[l], Kmax)
            st["acc"].append(account(s_all[c][l], d[l], st["Xc"][l],
                                     Ks=tuple(k for k in (1, 4, 16, 64, 256) if k <= Kmax)))
        m, n = s_all[c][0].shape
        row = dict(comp=c, m=m, n=n,
                   rel_norm=float(np.mean([a["rel_norm"] for a in st["acc"]])),
                   gain=float(np.mean([a["gain"] for a in st["acc"]])),
                   in_topk={k: float(np.mean([a["in_topk"][k] for a in st["acc"]]))
                            for k in st["acc"][0]["in_topk"]},
                   items=[])
        for K in Ks:
            if c == "wte":
                W2 = {0: B.heal_subspace(d[0], B.tri(st["Xd"][0], K),
                                         dict(s=st["Xc"][0][1][:K], U=st["Xc"][0][0][:, :K],
                                              Vt=st["Xc"][0][2][:K]), K)}
            else:
                W2 = heal_w_comp(st, K)
            put_all(lm, c, W2)
            ce = B.eval_text(lm, D["te"])
            put_all(lm, c, d)
            row["items"].append(dict(K=K, ce=ce, rec=rec(ce0, ce_d, ce),
                                     bytes=len(s_all[c]) * B2.bp_bytes(K, m, n, "fp32")))
            log("E12full", c, "K", K, round(ce, 4), "in_topk", {k: round(v, 3) for k, v in row["in_topk"].items()})
        res["rows"].append(row)
        del st, d
    # 전체 동시 치유 (상태는 부품별로 다시 계산 → 메모리 안전)
    damage()
    for c in comps:
        d = q_of(c)
        if c == "wte":
            Xc = _svd_wte(s_all[c][0], heal_all_K)
            Xd = _svd_wte(d[0], heal_all_K)
            W2 = {0: B.heal_subspace(d[0], B.tri(Xd, heal_all_K),
                                     dict(s=Xc[1][:heal_all_K], U=Xc[0][:, :heal_all_K],
                                          Vt=Xc[2][:heal_all_K]), heal_all_K)}
            del Xc, Xd
        else:
            st = dict(d=d, Xc={l: B.svd32(s_all[c][l], heal_all_K) for l in s_all[c]},
                      Xd={l: B.svd32(d[l], heal_all_K) for l in s_all[c]})
            W2 = heal_w_comp(st, heal_all_K)
            del st
        put_all(lm, c, W2)
        del d, W2
    ce = B.eval_text(lm, D["te"])
    tot_bytes = sum(len(s_all[c]) * B2.bp_bytes(heal_all_K, s_all[c][0].shape[0],
                                                s_all[c][0].shape[1], "fp32") for c in comps)
    res["combined"][str(heal_all_K)] = dict(ce=ce, rec=rec(ce0, ce_d, ce), bytes=tot_bytes,
                                            frac_of_org=tot_bytes / res["org_bytes"])
    log("E12full combined K", heal_all_K, round(ce, 4), "bytes", round(tot_bytes / 1e6, 2), "MB")
    for c in comps:
        put_all(lm, c, s_all[c])
    lm.wte = wte0.copy()
    res["wte_note"] = "wte도 int4로 손상되었고 이 실험에서는 치유하지 않는다(E12x 참조)"
    return res


def heal_w_comp(st, K):
    """heal_w without the lm/comp args (states dict already carries everything)."""
    out = {}
    for l in st["Xc"]:
        U2, s2, V2, nb = B2.bp_roundtrip(st["Xc"][l][0][:, :K], st["Xc"][l][1][:K],
                                         st["Xc"][l][2][:K], "fp32")
        out[l] = B.heal_subspace(st["d"][l], B.tri(st["Xd"][l], K),
                                 dict(s=s2, U=U2, Vt=V2), K)
    return out


# ------------------------------------------------------------------ E11: 긴 스트림 + 파레토
def patch_ce_forward(p, lm, wins):
    """패치 CE를 전방 패스로 평가(시험창은 캐시하지 않는다 = 메모리)."""
    tot, cnt = 0.0, 0
    for ids in wins:
        ids = np.asarray(ids, np.int64)
        h, _ = lm.forward_h(ids)
        hn = lm._norm(h, lm.lnf).astype(np.float32)
        z0 = (hn @ lm.wte.T).astype(np.float32)
        c = B2.Cache(hn[:-1], z0[:-1], ids[1:])
        s, n = B.ce_of_logits(p.logits(c), c.y)
        tot += s
        cnt += n
        del h, hn, z0, c
    return tot / cnt


def train_patch(lm, D, r=8, steps=1200, lr=0.02, seed=7, cap=None, mon_every=100,
                ortho_K=None, keep=None):
    """δ 패치 학습: 학습 12창 / 검증 4창으로 최적 스텝 선택, 시험 8창은 마지막에 1회."""
    ntr = int(os.environ.get("TRN", 6))
    caches = B2.make_cache(lm, D["tr"][:ntr], store="f16")
    vca = B2.make_cache(lm, D["va"][:2], store="f16")
    p = B2.FastPatch(lm, r=r, seed=seed, cap=cap)
    if ortho_K:
        sb = B.self_basis(lm, D["tr"], K=ortho_K)
        rng = np.random.default_rng(seed)
        Pm = np.eye(p.D, dtype=np.float32) - sb @ sb.T
        Q, _ = np.linalg.qr(Pm @ rng.standard_normal((p.D, r)).astype(np.float32))
        p.A = Q.astype(np.float32)
        del sb, Pm, Q
    best = (9e9, None, -1)
    hist = []
    for t in range(steps):
        p.step(caches[t % len(caches)], lr=lr if t < int(steps * 0.8) else lr * 0.25)
        if t % mon_every == 0 or t == steps - 1:
            v = p.ce(vca)
            hist.append(dict(t=t, va=v))
            if v < best[0]:
                best = (v, (p.A.copy(), p.C.copy()), t)
    if best[1] is not None:
        p.A, p.C = best[1]
    out = dict(r=r, steps=steps, cap=cap, ortho=bool(ortho_K), t_best=best[2], va_best=best[0],
               ce_te=patch_ce_forward(p, lm, D["te"]),
               ce_te_B=patch_ce_forward(p, lm, D["evB"]), hist=hist,
               dz=dict())
    del vca, caches
    gc.collect()
    B.M.trim()
    return p, out


def E11(lm, D, comp="mlp.f2", dmg="q4", steps=(120, 1200, 2400), Ks=(64, 256), stage="all"):
    ce0 = B.eval_text(lm, D["te"])
    F = dmg_fns()
    st = dstate(lm, comp, dmg, F[dmg], Kmax=256)
    put(lm, comp, st["d"])
    ce_d = B.eval_text(lm, D["te"])
    res = dict(comp=comp, dmg=dmg, clean=ce0, ce_dmg=ce_d, cfg=[], struct={})
    log("E11", dmg, "ce_dmg", round(ce_d, 3))
    # 구조만 (바이트 축)
    for K in Ks:
        W2 = heal_w(lm, comp, st, K)
        put(lm, comp, W2)
        ce = B.eval_text(lm, D["te"])
        m, n = st["s"][0].shape
        res["struct"][str(K)] = dict(ce=ce, rec=rec(ce0, ce_d, ce), bytes=lm.NL * B2.bp_bytes(K, m, n, "fp32"))
        log("E11 struct K", K, round(ce, 4))
        del W2
    # (a) 패치만, 스텝 축
    if stage in ("all", "patch"):
      put(lm, comp, st["d"])
      for s in steps:
        p, o = train_patch(lm, D, r=8, steps=s)
        o.update(dict(base="damaged", rec=rec(ce0, ce_d, o["ce_te"]),
                      dCE_B=o["ce_te_B"] - B.eval_text(lm, D["evB"])))
        res["cfg"].append(o)
        log("E11 patch steps", s, "te", round(o["ce_te"], 3), "rec",
            None if o["rec"] is None else round(o["rec"], 3))
        del p
      if os.environ.get("R16"):
          p, o = train_patch(lm, D, r=16, steps=steps[-1])
          o.update(dict(base="damaged", rec=rec(ce0, ce_d, o["ce_te"])))
          res["cfg"].append(o)
          log("E11 patch r16 te", round(o["ce_te"], 3))
          del p
    if stage == "patch":
        for kk in ("Xc", "Xd"):
            st[kk] = {}
        gc.collect(); B.M.trim()
    # (b) 구조 → 패치 (결합)
    for K in (Ks if stage in ("all", "struct") else ()):
        W2 = heal_w(lm, comp, st, K)
        put(lm, comp, W2)
        ce_s = B.eval_text(lm, D["te"])
        p, o = train_patch(lm, D, r=8, steps=1200)
        o.update(dict(base=f"struct_{K}", ce_struct=ce_s, rec=rec(ce0, ce_d, o["ce_te"])))
        res["cfg"].append(o)
        log("E11 struct", K, "then patch te", round(o["ce_te"], 3), "rec", round(o["rec"], 3))
        put(lm, comp, st["d"])
        del p, W2
    # (c) 건강 대조군
    if stage not in ("all", "healthy"):
        put(lm, comp, st["s"])
        return res
    put(lm, comp, st["s"])
    p, o = train_patch(lm, D, r=8, steps=1200)
    o.update(dict(base="healthy", rec=None, dCE_te=o["ce_te"] - ce0,
                  dCE_B=o["ce_te_B"] - B.eval_text(lm, D["evB"])))
    res["cfg"].append(o)
    log("E11 healthy patch dCE", round(o["dCE_te"], 4), "alice", round(o["dCE_B"], 4))
    put(lm, comp, st["s"])
    return res


# ------------------------------------------------------------------ E14: |Δz| 게이트
def E14(lm, D, comp="mlp.f2", dmg="q4", steps=600, rhos=(0.5, 1.0, 2.0, 4.0, 8.0)):
    ce0 = B.eval_text(lm, D["te"])
    F = dmg_fns()
    st = dstate(lm, comp, dmg, F[dmg], Kmax=256)
    out = dict(comp=comp, dmg=dmg, clean=ce0, rows=[], ortho=None)
    # --- 손상 모델
    put(lm, comp, st["d"])
    ce_d = B.eval_text(lm, D["te"])
    out["ce_dmg"] = ce_d
    p, o = train_patch(lm, D, r=8, steps=steps)
    caches = B2.make_cache(lm, D["tr"][:6])
    ref = o["dz"].get("med_norm")
    p.cap = None
    dstat = p.dz_stats(caches)
    ref = dstat["med_norm"]
    base_ce = p.ce(caches)
    out["dz_free"] = dstat
    out["ce_stream_free"] = base_ce
    log("E14 dz free", dstat)
    for rho in (0.5, 1.0, 2.0, 4.0, 8.0, None):
        p.cap = None if rho is None else rho * ref
        ds = p.dz_stats(caches)
        ou = dict(rho=rho, cap=p.cap, ce_te=patch_ce_forward(p, lm, D["te"]),
                  ce_stream=p.ce(caches), mean_abs=ds["mean_abs"], med_norm=ds["med_norm"],
                  max_norm=ds["max_norm"])
        ou["rec"] = rec(ce0, ce_d, ou["ce_te"])
        ou["dz_reduction"] = 1.0 - ds["med_norm"] / dstat["med_norm"]
        out["rows"].append(ou)
        log("E14 rho", rho, "te", round(ou["ce_te"], 3), "rec",
            None if ou["rec"] is None else round(ou["rec"], 3), "dzred", round(ou["dz_reduction"], 3))
    del caches, p
    # --- 건강 모델: 패치가 해를 주지 않아야 한다
    put(lm, comp, st["s"])
    ce0b = B.eval_text(lm, D["te"])
    p, o = train_patch(lm, D, r=8, steps=steps)
    caches = B2.make_cache(lm, D["tr"][:6])
    dstat = p.dz_stats(caches)
    ref = dstat["med_norm"]
    out["healthy"] = dict(dz_free=dstat, rows=[])
    for rho in (0.5, 1.0, 2.0, 4.0, 8.0, None):
        p.cap = None if rho is None else rho * ref
        ds = p.dz_stats(caches)
        ce_te = patch_ce_forward(p, lm, D["te"])
        out["healthy"]["rows"].append(dict(rho=rho, cap=p.cap, ce_te=ce_te, dCE=ce_te - ce0b,
                                           dz_reduction=1.0 - ds["med_norm"] / dstat["med_norm"],
                                           max_norm=ds["max_norm"]))
        log("E14 healthy rho", rho, "dCE", round(ce_te - ce0b, 4))
    del caches, p
    # --- ortho 게이트 대조 (pilot01 P6 재현 + 출력측 비교)
    put(lm, comp, st["d"])
    p, o = train_patch(lm, D, r=8, steps=steps, ortho_K=64)
    caches = B2.make_cache(lm, D["tr"][:6])
    ds = p.dz_stats(caches)
    out["ortho"] = dict(ce_te=o["ce_te"], rec=rec(ce0, ce_d, o["ce_te"]), dz=ds,
                        dz_reduction=1.0 - ds["med_norm"] / out["dz_free"]["med_norm"])
    log("E14 ortho", round(o["ce_te"], 3), "dzred", round(out["ortho"]["dz_reduction"], 3))
    put(lm, comp, st["s"])
    return out


# ------------------------------------------------------------------ E13: K* 사전 예측
def _rows_of(val):
    return val["rows"] if isinstance(val, dict) else val


def E13(lm, D, targets=(0.5, 0.7, 0.9)):
    """pilot01에서 적합한 pool 법칙 rec=f(in_topk)을 **재적합 없이** 새 손상에 적용해
    K*를 예측하고, pilot02의 실제 치유 곡선과 비교한다."""
    p1 = json.load(open(os.path.join(RES, "pilot01_bio.json")))
    pairs = []
    for comp, val in p1["E2"].items():
        for row in _rows_of(val):
            it = row["acct"]["in_topk"]
            it = {int(k): v for k, v in it.items()}
            for K, hv in row["heals"]["subspace"].items():
                K = int(K)
                if K not in it or hv["rec"] is None:
                    continue
                pairs.append((it[K], float(hv["rec"])))
    xs = np.array([p[0] for p in pairs]); ys = np.array([p[1] for p in pairs])
    m = (xs > 1e-4) & (ys > 1e-3) & (ys < 0.999)
    b, loga = np.polyfit(np.log(xs[m]), np.log(ys[m]), 1)
    a = float(np.exp(loga))
    pred = np.clip(a * np.power(np.maximum(xs, 0), b), 0, 1)
    r = float(np.corrcoef(pred, ys)[0, 1])
    rmse = float(np.sqrt(((pred - ys) ** 2).mean()))
    out = dict(law=dict(a=a, b=float(b), n=int(m.sum()), n_all=len(pairs), r=r, rmse=rmse), rows=[], targets=list(targets))
    log("E13 law", dict(a=round(a, 3), b=round(b, 3), r=round(r, 3), rmse=round(rmse, 3)))

    def f(x):
        return float(min(1.0, max(0.0, a * x ** b)))

    def kstar_pred(it):
        for K in sorted(it):
            if f(it[K]) >= 0:  # placeholder
                pass
        for t in targets:
            pass
        return None

    def kstar_from_pred(it, t):
        for K in sorted(it):
            if f(it[K]) >= t:
                return K
        return None

    def kstar_from_pred_cont(it, t):
        """격자에 스냅하지 않고 log K에서 in_topk를 선형보간해 f(in_topk)=t 를 푼다."""
        ks = sorted(it)
        for K in ks:
            if f(it[K]) >= t:
                i = ks.index(K)
                if i == 0:
                    return float(K)
                K0, K1 = ks[i - 1], K
                v0, v1 = f(it[K0]), f(it[K])
                if v1 == v0:
                    return float(K1)
                w = (t - v0) / (v1 - v0)
                return float(K0 + w * (K1 - K0))
        return None

    def _interp(pts, K, extrap=False):
        """log K 에서 선형 보간(pts: [(K, v)] 오름차순). 범위 밖이면 None(또는 끝값)."""
        pts = sorted(pts)
        ks = [p[0] for p in pts]
        if not pts or K is None:
            return None
        lk = np.log(max(K, 1e-9))
        if lk < np.log(ks[0]):
            return pts[0][1] if extrap else None
        if lk > np.log(ks[-1]):
            return pts[-1][1] if extrap else None
        i = int(np.searchsorted(ks, K) )
        if i < len(ks) and ks[i] == K:
            return pts[i][1]
        i = max(1, i)
        K0, v0 = pts[i - 1]
        K1, v1 = pts[i]
        w = (lk - np.log(max(K0, 1e-9))) / (np.log(max(K1, 1e-9)) - np.log(max(K0, 1e-9)))
        return v0 + w * (v1 - v0)

    def kstar_actual(items, t):
        pts = sorted([(i["K"], i["rec"]) for i in items
                      if i["kind"] == "layer" and i["mode"] == "fp32" and i["rec"] is not None])
        prev = None
        for K, rr in pts:
            if rr >= t:
                if prev is None:
                    return K
                (K0, r0) = prev
                if rr == r0:
                    return K
                return K0 + (t - r0) * (K - K0) / (rr - r0)
            prev = (K, rr)
        return None

    p2 = json.load(open(OUT))
    for src in ("E10",):
        for row in (p2.get(src) or {}).get("rows") or []:
            it = {int(k): v for k, v in row["acct"]["in_topk"].items()}
            for t in targets:
                kp = kstar_from_pred(it, t)
                ka = kstar_actual(row["items"], t)
                rec_at = None
                if kp is not None:
                    cand = [i for i in row["items"] if i["kind"] == "layer"
                            and i["mode"] == "fp32" and i["K"] >= kp]
                    if cand:
                        rec_at = min(cand, key=lambda i: i["K"])["rec"]
                kc = kstar_from_pred_cont(it, t)
                meas = [(i["K"], i["rec"]) for i in row["items"]
                        if i["kind"] == "layer" and i["mode"] == "fp32" and i["rec"] is not None]
                rec_meas_at_pred = _interp(meas, kc, extrap=True) if kc is not None else None
                law_at_actual = (_interp([(K, f(v)) for K, v in sorted(it.items())], ka, extrap=True)
                                 if ka is not None else None)
                out["rows"].append(dict(src=src, dmg=row["dmg"], target=t,
                                        K_pred=kp, K_pred_cont=kc, K_actual=ka,
                                        ratio_cont=(None if (kc is None or ka is None) else kc / ka),
                                        rec_meas_at_pred=rec_meas_at_pred,
                                        law_at_actual=law_at_actual,
                                        err_rec=(None if law_at_actual is None else law_at_actual - t),
                                        rec_at_pred=rec_at,
                                        ratio=(None if (kp is None or ka is None) else kp / ka),
                                        in_topk_needed=(None if kp is None else f(it[kp]))))
                log("E13", row["dmg"], "t", t, "K_pred", kp, "K_pred_cont", None if kc is None else round(kc, 1), "K_actual",
                    None if ka is None else round(ka, 1),
                    "rec@pred", None if rec_at is None else round(rec_at, 3))
    # 순서 일치 검사
    by = {}
    for r_ in out["rows"]:
        if r_["target"] == 0.5:
            by[r_["dmg"]] = (r_["K_pred"], r_["K_actual"])
    common = [(k, v[0], v[1]) for k, v in by.items() if v[0] is not None and v[1] is not None]
    if len(common) >= 3:
        pr = np.argsort([c[1] for c in common])
        ac = np.argsort([c[2] for c in common])
        out["order_agreement"] = float(np.corrcoef(pr, ac)[0, 1])
        log("E13 order agreement", round(out["order_agreement"], 3))
    out["by_dmg"] = {k: dict(K_pred=v[0], K_actual=v[1]) for k, v in by.items()}
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--comps", default="mlp.f2")
    ap.add_argument("--dmgs", default="")
    ap.add_argument("--Ks", default="")
    ap.add_argument("--steps", type=int, default=1200)
    args = ap.parse_args()
    lm, D = setup(args.model)
    if args.exp == "TIMING":
        merge("TIMING", TIMING(lm, D, args.model))
    elif args.exp == "E10":
        dm = tuple(args.dmgs.split(",")) if args.dmgs else ("q4", "q4sat", "gint4_g128", "gint4_g32")
        cur = (json.load(open(OUT)).get("E10") if os.path.exists(OUT) else None) or {}
        r = E10(lm, D, comp=args.comps, dmgs=dm,
                Ks=tuple(int(k) for k in args.Ks.split(",")) if getattr(args, "Ks", None) else (16, 64, 128, 256, 384))
        prev = cur.get("rows") or []
        cur.update(r)
        seen = {row["dmg"]: row for row in prev + r["rows"]}
        cur["rows"] = list(seen.values())
        cur["comp"] = args.comps
        merge("E10", cur)
    elif args.exp == "E10b":
        merge("E10b", E10b(lm, D))
    elif args.exp == "E12w":
        merge("E12w", E12w(lm, D))
    elif args.exp == "E12x":
        merge("E12x", E12x(lm, D))
    elif args.exp == "E12full":
        merge("E12full", E12full(lm, D, bits=int(os.environ.get("BITS", 4)),
                                  g=int(os.environ.get("GRP", 128))))
    elif args.exp == "E11":
        stp = tuple(int(x) for x in os.environ.get("STEPS", "120,1200").split(","))
        Ks_e = tuple(int(x) for x in os.environ.get("KS", "64,256").split(","))
        st_new = E11(lm, D, dmg=args.dmgs or "q4", stage=os.environ.get("STAGE", "all"),
                     steps=stp, Ks=Ks_e)
        key = f"{st_new['dmg']}"
        cur = (json.load(open(OUT)).get("E11") if os.path.exists(OUT) else None) or {}
        byd = cur.get("by_dmg") or {}
        old = byd.get(key) or {}
        old.update({k: v for k, v in st_new.items() if k != "cfg"})
        cfgs = {f"{c['base']}|r{c['r']}|s{c['steps']}": c for c in (old.get("cfg") or []) + st_new["cfg"]}
        old["cfg"] = list(cfgs.values())
        byd[key] = old
        cur["by_dmg"] = byd
        merge("E11", cur)
    elif args.exp == "E14":
        merge("E14", E14(lm, D, dmg=args.dmgs or "q4", steps=args.steps))
    elif args.exp == "E13":
        merge("E13", E13(lm, D))
    log("done")


if __name__ == "__main__":
    main()
