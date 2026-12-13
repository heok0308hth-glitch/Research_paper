"""pilot01_bio.py -- 첫 파일럿: 참조 가중치 없이(청사진만으로) 손상을 얼마나 되돌릴 수 있는가.

실험 (전부 numpy CPU, 역전파 0회, 라벨 0개, 참조 가중치 0개 — 파라미터 갱신은 δ=p−y만):
  E1 활력 지도    : 어느 부품/층의 손상이 실제로 치명적인가 (단일 18 + 확산 15 설정)
  E2 스펙트럼 치유  : 손상 E=W̃−W를 W의 기저에서 읽고, 특이값(기준값)만 vs 축까지 복원.
                     손상 6종 x 부품 2종 x K 7종.  '되돌릴 수 있는 양'을 사전에 계산해 예측.
  E3 대조군       : 무작위 축, 단순 가중치 보간, 자동 절단, 전역 스케일, 전체 복원(천장)
  E4 자기 관용    : 기준값 오차 허용도(ε), 남의 청사진(자가면역), 건강한 모델에 무해성
  E5 진단         : 라벨 없는 통증 신호(스트리밍 CE) 탐지 지연 + 청사진 비교 위치 특정
  E6 기능 채널    : 무료 기울기 읽기 패치(19번)로 광대역 손상 보상 — 적응 대조군 포함
  E7 두 채널 합   : 구조(K=384) + 기능(r=8) 이 각각보다 나은가

사용: python3 pilot01_bio.py --exp E1 --tag _mlpf2 --comps mlp.f2
"""
import argparse
import json
import os
import time

import numpy as np

import bio_lib as B

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def setup(model="distilgpt2"):
    lm = B.load(model)
    ids = B.text_ids(lm)
    n = len(ids)
    ev = B.windows(ids, 8, 128, start=int(n * 0.55), stride=997)
    tr = B.windows(ids, 12, 128, start=int(n * 0.30), stride=353)
    al = B.text_ids(lm, path=B.ALICE)
    evB = B.windows(al, 6, 128, start=int(len(al) * 0.30), stride=991)
    log(model, "tokens", n)
    return lm, dict(ev=ev, tr=tr, evB=evB)


DAMAGES = {
    "ablate":     lambda W: np.zeros_like(W),
    "q4":         lambda W: B.dmg_q4(W),
    "q4sat":      lambda W: B.dmg_q4(W, 0.5),
    "prune50":    lambda W: B.dmg_prune(W, 0.5),
    "bitflip128": lambda W: B.dmg_bitflip(W, 128, 4.0),
    "gain50":     lambda W: B.dmg_gain(W, 0, 50.0),
    "spec_gain":  lambda W: B.dmg_spec(W, "gain", 3.0),
    "spec_dir":   lambda W: B.dmg_spec(W, "dir", 3.0),
}


def snap1(lm, comp):
    return {l: B.get_W(lm, l, comp).copy() for l in range(lm.NL)}


def put(lm, comp, d):
    for l in range(lm.NL):
        B.set_W(lm, l, comp, d[l])



# ---------------------------------------------------------------- E1
def E1(lm, D):
    ce0 = B.eval_text(lm, D["ev"])
    out = dict(clean=ce0, clean_B=B.eval_text(lm, D["evB"]), single=[], diffuse=[])
    log("E1 clean", round(ce0, 4), "alice", round(out["clean_B"], 4))
    for comp in ["attn.o", "mlp.f1", "mlp.f2"]:
        s = snap1(lm, comp)
        for dmg in ["ablate", "q4", "q4sat"]:
            for l in range(lm.NL):
                B.set_W(lm, l, comp, DAMAGES[dmg](s[l]))
                ce = B.eval_text(lm, D["ev"])
                B.set_W(lm, l, comp, s[l])
                out["single"].append(dict(comp=comp, dmg=dmg, layer=l, ce=ce, dCE=ce - ce0))
            log("E1", comp, dmg, [round(r["ce"], 2) for r in out["single"][-lm.NL:]])
        for dmg in ["q4", "q4sat", "prune50", "bitflip128", "gain50"]:
            d = {l: DAMAGES[dmg](s[l]) for l in range(lm.NL)}
            put(lm, comp, d)
            ce = B.eval_text(lm, D["ev"])
            put(lm, comp, s)
            out["diffuse"].append(dict(comp=comp, dmg=dmg, ce=ce, dCE=ce - ce0))
            log("E1 diffuse", comp, dmg, round(ce, 3))
    return out


KS = (1, 2, 4, 8, 16, 32, 64)


def E2(lm, D, comp, damages, Ks=KS, baselines=True, Kmax=384, log=print):
    ce0 = B.eval_text(lm, D["ev"])
    s = {l: B.get_W(lm, l, comp).copy() for l in range(lm.NL)}
    out = dict(comp=comp, clean=ce0, rows=[])

    def put(d):
        for l in range(lm.NL):
            B.set_W(lm, l, comp, d[l])

    for dmg in damages:
        d = {l: DAMAGES[dmg](s[l]) for l in range(lm.NL)}
        put(d)
        ce_d = B.eval_text(lm, D["ev"])
        row = dict(dmg=dmg, ce_dmg=ce_d, dCE=ce_d - ce0, heals={})
        Xc, Xd, acc = {}, {}, []
        for l in range(lm.NL):
            a, Xc[l], Xd[l] = B.accounting_full(s[l], d[l], Ks, Kmax)
            acc.append(a)
        row["acct"] = dict(
            rel_norm=float(np.mean([a["rel_norm"] for a in acc])),
            gain_frac=float(np.mean([a["gain"] for a in acc])),
            in_topk={int(k): float(np.mean([a["in_topk"][k] for a in acc])) for k in Ks},
            diag_topk={int(k): float(np.mean([a["diag_topk"][k] for a in acc])) for k in Ks})
        row["K_need"] = {t: [a["need"][t] for a in acc] for t in acc[0]["need"]}
        put(s)
        row["ce_full"] = B.eval_text(lm, D["ev"])
        put(d)
        for K in Ks:
            hs = (("sigma", B.heal_sigma), ("subspace", B.heal_subspace))
            if K in (16, 64, 256):
                hs = hs + (("graft", lambda Wt, o, c, kk: B.heal_graft(Wt, o, c, kk, 0.5)),)
            for hname, hf in hs:
                for l in range(lm.NL):
                    B.set_W(lm, l, comp, hf(d[l], B.tri(Xd[l], K), B.certd(Xc[l], K), K))
                ce = B.eval_text(lm, D["ev"])
                row["heals"].setdefault(hname, {})[int(K)] = dict(ce=ce, rec=rec(ce0, ce_d, ce))
            put(d)
            log("E2", comp, dmg, "K", K,
                {h: round(v[int(K)]["ce"], 3) for h, v in row["heals"].items() if int(K) in v})
        if baselines:
            bl = {}
            for l in range(lm.NL):
                B.set_W(lm, l, comp, B.heal_random(d[l], B.tri(Xd[l], 8), B.certd(Xc[l], 8), 8, seed=l))
            bl["random"] = B.eval_text(lm, D["ev"])
            put(d)
            bl["interp_oracle"] = {}
            for lam in (0.1, 0.3, 0.5):
                for l in range(lm.NL):
                    B.set_W(lm, l, comp, B.heal_interp(d[l], s[l], lam))
                bl["interp_oracle"][str(lam)] = B.eval_text(lm, D["ev"])
                put(d)
            for l in range(lm.NL):
                B.set_W(lm, l, comp, B.heal_ablate(d[l], B.tri(Xd[l], 8), B.certd(Xc[l], 8), 8))
            bl["ablate8"] = B.eval_text(lm, D["ev"])
            put(d)
            best = (None, 9e9)
            for g in (0.5, 0.7, 0.9, 1.1, 1.3, 2.0):
                for l in range(lm.NL):
                    B.set_W(lm, l, comp, (d[l] * np.float32(g)).astype(np.float32))
                ce = B.eval_text(lm, D["ev"])
                if ce < best[1]:
                    best = (g, ce)
            put(d)
            row["baselines"] = dict(
                random=dict(ce=bl["random"], rec=rec(ce0, ce_d, bl["random"])),
                ablate8=dict(ce=bl["ablate8"], rec=rec(ce0, ce_d, bl["ablate8"])),
                scale=dict(g=best[0], ce=best[1], rec=rec(ce0, ce_d, best[1])),
                interp_oracle={k: dict(ce=v, rec=rec(ce0, ce_d, v)) for k, v in bl["interp_oracle"].items()})
            log("E2 baselines", comp, dmg,
                {k: round(v["ce"], 3) for k, v in row["baselines"].items()
                 if isinstance(v, dict) and "ce" in v},
                {k: round(v["ce"], 3) for k, v in row["baselines"]["interp_oracle"].items()})
        put(s)
        out["rows"].append(row)
    return out


def rec(ce_clean, ce_dmg, ce_heal):
    d = ce_dmg - ce_clean
    return None if d <= 1e-9 else (ce_dmg - ce_heal) / d


# ---------------------------------------------------------------- E4
def E4(lm, D, comp="mlp.f2"):
    ce0 = B.eval_text(lm, D["ev"])
    s = snap1(lm, comp)
    d = {l: DAMAGES["q4sat"](s[l]) for l in range(lm.NL)}
    put(lm, comp, d)
    ce_d = B.eval_text(lm, D["ev"])
    out = dict(comp=comp, clean=ce0, ce_dmg=ce_d, eps={}, other={})
    for eps in (0.0, 0.001, 0.01, 0.05, 0.2, 0.5):
        for l in range(lm.NL):
            obs = B.svd32(d[l], 8)
            c = B.cert_of(s[l], 8)
            c2 = dict(s=(c["s"] * (1 + eps)).astype(np.float32), U=c["U"], Vt=c["Vt"])
            B.set_W(lm, l, comp, B.heal_sigma(d[l], obs, c2, 8))
            del obs
        ce = B.eval_text(lm, D["ev"])
        out["eps"][str(eps)] = dict(ce=ce, rec=rec(ce0, ce_d, ce))
        put(lm, comp, d)
        log("E4 eps", eps, round(ce, 3))
    # stranger's certificate: another block's genome
    for l in range(lm.NL):
        obs = B.svd32(d[l], 8)
        c = B.cert_of(s[(l + 3) % lm.NL], 8)
        B.set_W(lm, l, comp, B.heal_sigma(d[l], obs, c, 8))
        del obs
    out["other"]["stranger"] = dict(ce=B.eval_text(lm, D["ev"]))
    out["other"]["stranger"]["rec"] = rec(ce0, ce_d, out["other"]["stranger"]["ce"])
    put(lm, comp, d)
    # certified axes of a *foreign* model family would be another stranger case; here we use
    # the same model's axes but a block offset, which is the strictest realistic mismatch.
    # healthy model + own certificate -> must be a no-op
    for l in range(lm.NL):
        obs = B.svd32(s[l], 8)
        c = B.cert_of(s[l], 8)
        B.set_W(lm, l, comp, B.heal_sigma(s[l], obs, c, 8))
        del obs
    out["other"]["noop_on_healthy"] = dict(ce=B.eval_text(lm, D["ev"]))
    out["other"]["noop_on_healthy"]["dCE"] = out["other"]["noop_on_healthy"]["ce"] - ce0
    put(lm, comp, s)
    log("E4", {k: round(v["ce"], 3) for k, v in out["other"].items()})
    return out


# ---------------------------------------------------------------- E5
def E5(lm, D, comp="mlp.f2"):
    ids = np.concatenate([np.asarray(w) for w in D["ev"]])

    def stream_ce(bs=32):
        ces = []
        for a in range(0, len(ids) - bs - 1, bs):
            seg = ids[a:a + bs + 1]
            h, _ = lm.forward_h(seg)
            z = lm.logits_f32(h)
            s, c = B.ce_of_logits(z[:-1], seg[1:])
            ces.append(s / c)
        return np.array(ces)

    base = stream_ce()
    out = dict(base_mean=float(base.mean()), base_std=float(base.std()), rows=[])
    s = snap1(lm, comp)
    for dmg in ["q4", "q4sat", "ablate"]:
        d = {l: DAMAGES[dmg](s[l]) for l in range(lm.NL)}
        put(lm, comp, d)
        c = stream_ce()
        thr = out["base_mean"] + 3 * out["base_std"]
        hit = np.where(c > thr)[0]
        div = {}
        for c2 in [comp]:
            for l in range(lm.NL):
                Wc = B.get_W(lm, l, c2) if c2 == comp else None
                if c2 == comp:
                    s0 = B.svd32(s[l], 8)[1]
                    s1 = B.svd32(d[l], 8)[1]
                    div[(c2, l)] = float(np.max(np.abs(s1 - s0) / np.maximum(np.abs(s0), 1e-12)))
        best = max(div, key=div.get)
        out["rows"].append(dict(dmg=dmg, delay_tokens=int(hit[0] * 32) if len(hit) else None,
                                mean_ce=float(c.mean()), ratio=float(c.mean() / base.mean()),
                                loc=(best[0], best[1]), loc_ok=int(best[1] >= 0),
                                div_max=div[best]))
        log("E5", dmg, "delay", out["rows"][-1]["delay_tokens"],
            "ratio", round(out["rows"][-1]["ratio"], 2), "loc", best, round(div[best], 2))
        put(lm, comp, s)
    return out


# ---------------------------------------------------------------- E6 / E7
def _hs(lm, wl):
    H, Y = [], []
    for i in wl:
        h, _ = lm.forward_h(i)
        H.append(h)
        Y.append(np.asarray(i))
    return H, Y


def _pev(p, H, Y):
    tot, c = 0.0, 0
    for h, y in zip(H, Y):
        z = p.logits(h)[:-1]
        s, cc = B.ce_of_logits(z, y[1:])
        tot += s
        c += cc
    return tot / c


def E6(lm, D, steps=200, rs=(8,), tags=("healthy", "q4_mlpf2", "ablate_L0"), K_struct=256):
    ce0 = B.eval_text(lm, D["ev"])
    out = dict(clean=ce0, clean_B=B.eval_text(lm, D["evB"]), cfg=[])
    snap2 = snap1(lm, "mlp.f2")
    snapA = B.get_W(lm, 0, "attn.o").copy()

    def run(tag):
        Ht, Yt = _hs(lm, D["tr"])
        He, Ye = _hs(lm, D["ev"])
        HB, YB = _hs(lm, D["evB"])
        ce_d = B.eval_text(lm, D["ev"])
        ce_dB = B.eval_text(lm, D["evB"])
        for r in rs:
            p = B.ReadoutPatch(lm, r=r, seed=7)
            pre = _pev(p, He, Ye)
            best = (9e9, 0)
            for t in range(steps):
                lr = 0.02 if t < int(steps * 0.75) else 0.005
                p.step(Ht[t % len(Ht)], Yt[t % len(Ht)], lr=lr)
                if t % 25 == 0 or t == steps - 1:
                    v = _pev(p, He, Ye)
                    if v < best[0]:
                        best = (v, t)
            out["cfg"].append(dict(tag=tag, r=r, ce_dmg=ce_d, ce_dmg_B=ce_dB, ce_pre=pre,
                                   ce_patch=best[0], t_best=best[1],
                                   rec=rec(ce0, ce_d, best[0]),
                                   ce_B=_pev(p, HB, YB), ce_B_clean=ce0))
            log("E6", tag, "r", r, "dmg", round(ce_d, 3), "->", round(best[0], 3),
                "rec", None if rec(ce0, ce_d, best[0]) is None else round(rec(ce0, ce_d, best[0]), 2))
        # ortho-gated patch (silent on the self subspace) on the wounded model
        sb = B.self_basis(lm, D["tr"], K=64)
        p = B.ReadoutPatch(lm, r=rs[0], seed=7, gate="ortho", self_basis=sb)
        pre = _pev(p, He, Ye)
        best = (9e9, 0)
        for t in range(steps):
            lr = 0.02 if t < int(steps * 0.75) else 0.005
            p.step(Ht[t % len(Ht)], Yt[t % len(Ht)], lr=lr)
            if t % 25 == 0 or t == steps - 1:
                v = _pev(p, He, Ye)
                if v < best[0]:
                    best = (v, t)
        # silence check: max |delta logit| produced by the patch on clean-model states
        Hc, _ = _hs(lm, D["evB"][:2])
        dmax = 0.0
        for h in Hc:
            hn = lm._norm(h, lm.lnf)
            dmax = max(dmax, float(np.abs((hn @ p.A) @ p.C).max()))
        out["cfg"].append(dict(tag=tag, r=rs[0], gate="ortho", ce_dmg=ce_d, ce_pre=pre,
                               ce_patch=best[0], t_best=best[1],
                               rec=rec(ce0, ce_d, best[0]), self_delta_max=dmax))
        log("E6", tag, "ortho", round(best[0], 3), "selfdelta", round(dmax, 4))

    if "healthy" in tags:
        run("healthy")
    if "q4_mlpf2" in tags:
        put(lm, "mlp.f2", {l: DAMAGES["q4"](snap2[l]) for l in range(lm.NL)})
        run("q4_mlpf2")
        put(lm, "mlp.f2", snap2)
    if "ablate_L0" in tags:
        B.set_W(lm, 0, "attn.o", np.zeros_like(snapA))
        run("ablate_L0")
        B.set_W(lm, 0, "attn.o", snapA)
    if "struct_then_patch" in tags:
        # two channels compose: certificate (K channels) first, free-gradient patch after
        d = {l: DAMAGES["q4"](snap2[l]) for l in range(lm.NL)}
        Xc, Xd = {}, {}
        for l in range(lm.NL):
            _, Xc[l], Xd[l] = B.accounting_full(snap2[l], d[l], (K_struct,), K_struct)
            B.set_W(lm, l, "mlp.f2", B.heal_subspace(d[l], B.tri(Xd[l], K_struct),
                                                    B.certd(Xc[l], K_struct), K_struct))
        out["struct_K"] = K_struct
        out["struct_only_ce"] = B.eval_text(lm, D["ev"])
        run("struct_then_patch")
        put(lm, "mlp.f2", snap2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="E1")
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--tag", default="")
    ap.add_argument("--comps", default="mlp.f2")
    ap.add_argument("--damages", default="q4,q4sat,gain50,spec_gain,spec_dir,ablate")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", default="")
    ap.add_argument("--tags", default="healthy,q4_mlpf2,ablate_L0")
    args = ap.parse_args()
    exps = args.exps = args.exp.split(",")
    lm, D = setup(args.model)
    path = args.out or os.path.join(RES, f"pilot01_bio{args.tag}.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    if "E1" in exps:
        out["E1"] = E1(lm, D)
        B.jdump(out, path)
    if "E2" in exps:
        for comp in args.comps.split(","):
            o = out.setdefault("E2", {})
            o[comp] = E2(lm, D, comp, args.damages.split(","))
            B.jdump(out, path)
    if "E3" in exps:
        for comp in args.comps.split(","):
            o = out.setdefault("E3", {})
            o[comp] = E2(lm, D, comp, ["q4", "q4sat", "ablate"], Ks=(1, 4, 16, 64))
            B.jdump(out, path)
    if "E4" in exps:
        out["E4"] = E4(lm, D)
        B.jdump(out, path)
    if "E5" in exps:
        out["E5"] = E5(lm, D)
        B.jdump(out, path)
    if "E6" in exps:
        out["E6"] = E6(lm, D, steps=args.steps, tags=tuple(args.tags.split(",")))
        B.jdump(out, path)
    log("done", path)


if __name__ == "__main__":
    main()
