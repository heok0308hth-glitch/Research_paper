"""pilot04_v3.py -- experiments demanded by review v1 (items 1-7) for paper 0 v3.

  E21  online, multi-stream: 5 streams per model (different books and start
       offsets), a healthy reference stream recorded on the *same* chunks, a
       cache-free control, a one-shot cache flush at injection, and the
       CUSUM^benefit gate actually running in the loop (catastrophic wound
       W4A4+2x norms and realistic wound weight-only W4).
  E22  offline multi-seed: Table 1 (8 damages), Table 2 (gate), Table 3 (3 models)
       with 3 seeds (disjoint train/val/test windows, patch seed) and 16 test
       windows instead of 8.  mean +/- SD across seeds.
  E23  blueprint-harm separation on SmolLM2-135M: damage on mlp.down alone vs on
       every other matrix vs whole model, blueprint int8 vs fp32, and the
       surgery applied to a healthy model.
  E24  audited facts: norm-setpoint bytes actually restored (both norms per layer
       plus the final norm), int8 encoded size, damage keys and patch steps
       actually used, the lawTestN list, and the online restored byte count.

One setting per process (memory).  Results accumulate in results/pilot04_bio.json.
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
import pilot03_bio as P3

# weight-only groupwise INT4 (what a deployment actually ships): no activation
# quantization, no norm damage.  The review found the code had no such key.
P3.DMG3["w4"] = dict(w=(4, 128), act=None, wte=True, ln=None, kv=None)
P3.DMG3["w4_ln2"] = dict(w=(4, 128), act=None, wte=True, ln="x2", kv=None)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "pilot04_bio.json")
os.makedirs(RES, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def dbg(msg):
    if os.environ.get("DBG"):
        try:
            rss = int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0]) // 1024
        except Exception:
            rss = -1
        log("DBG", msg, rss)


def merge(key, val):
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    out[key] = val
    B.jdump(out, OUT)
    log("saved", key, OUT)


def rec(c0, cd, ch):
    return P2.rec(c0, cd, ch)


# ------------------------------------------------------------------ data sets
# five streams per model: (first book, start fraction, second book, start fraction)
STREAMS = [
    dict(book="smith", start=0.55, book2="alice", start2=0.30),
    dict(book="smith", start=0.25, book2="alice", start2=0.55),
    dict(book="smith", start=0.70, book2="alice", start2=0.15),
    dict(book="alice", start=0.30, book2="smith", start2=0.55),
    dict(book="alice", start=0.62, book2="smith", start2=0.35),
]

ON_CFG = {
    # gpt2 family has a learned position table of 1024 entries
    "distilgpt2": dict(pre=192, n_healthy=192, n_dam=384, n_alice=256, chunk=32),
    "gpt2":       dict(pre=192, n_healthy=192, n_dam=384, n_alice=256, chunk=32),
    "smollm2":    dict(pre=768, n_healthy=384, n_dam=1024, n_alice=256, chunk=32),
}
ON_STEPS = {"distilgpt2": 20, "gpt2": 20, "smollm2": 10}


def book_ids(lm, which):
    return B.text_ids(lm) if which == "smith" else B.text_ids(lm, path=B.ALICE)


def stream_of(lm, spec, cfg):
    a = book_ids(lm, spec["book"])
    b = book_ids(lm, spec["book2"])
    def seg(ids, frac, n):
        s = int(len(ids) * frac)
        s = max(0, min(s, len(ids) - n))
        return ids[s:s + n]
    s1 = seg(a, spec["start"], cfg["pre"] + cfg["n_healthy"] + cfg["n_dam"])
    s2 = seg(b, spec["start2"], cfg["n_alice"])
    return np.concatenate([s1, s2])


# ------------------------------------------------------------------ online loop
class Arm:
    """One arm of the online protocol."""

    def __init__(self, name, damage=None, patch=False, gate="none", ln=False,
                 flush="none", cusum_base="stream"):
        self.name = name
        self.damage = damage          # None | 'w4a4_ln2' | 'w4' | ...
        self.patch = patch
        self.gate = gate              # none | always | pain | pain_benefit |
                                      # cusum_benefit | cusum_ref_benefit
        self.ln = ln                  # restore certified norm setpoints on pain
        self.flush = flush            # none | inj | repair
        self.cusum_base = cusum_base


def refill(lm, stream, chunk, pos_keep):
    st = B3.LiveStream(lm, stream, chunk)
    while st.pos < pos_keep:
        if st.next() is None:
            break
    return st


def run_arm(model, stream, cfg, arm, ref, steps, seed=7, lr=0.02, replay=4,
            cusum_k=0.5, cusum_h=3.0, nocache=False):
    """Run one arm over one stream.  `ref` = dict(mu, sigma, thr) from val windows.

    nocache=True scores every chunk on its own 32 tokens (no prefix, no cache): the
    control that separates "the wound as a function of the weights" from "the wound
    as it is written into the KV cache".
    """
    lm = B3.load3(model)
    snap = B3.snap_norm_all(lm)
    chunk = cfg["chunk"]
    pre_c = cfg["pre"] // chunk
    inj_c = (cfg["pre"] + cfg["n_healthy"]) // chunk
    sw_c = (cfg["pre"] + cfg["n_healthy"] + cfg["n_dam"]) // chunk
    n_chunks = len(stream) // chunk
    st = None if nocache else B3.LiveStream(lm, stream, chunk)
    patch = None
    if arm.patch:
        patch = B2.FastPatch(lm, r=8, seed=seed)
    buf = []
    trail = []
    S = 0.0
    mu_s = sd_s = thr_s = None
    gate_on = False
    ln_done = False
    ln_t = None
    repairs = 0
    rows = []
    for t in range(n_chunks):
        if t == inj_c and arm.damage:
            P3.apply_dmg(lm, arm.damage)
            if arm.flush == "inj" and not nocache:
                st = refill(lm, stream, chunk, st.pos)
        if nocache:
            a0 = t * chunk
            tok = stream[a0:a0 + chunk]
            h, _ = lm.forward_h(tok)
            pos_after = a0 + chunk
        else:
            o = st.next()
            if o is None or len(o[1]) < 2:
                break
            a0, tok, h = o
            pos_after = st.pos
        if len(tok) < 2:
            break
        if t < pre_c:
            del h
            continue
        hn = lm._norm(h, lm.lnf).astype(np.float32)
        z0 = (hn @ lm.wte.T).astype(np.float32)
        y = tok[1:]
        s0, c0 = B.ce_of_logits(z0[:-1], y)
        ce_m = s0 / c0
        ce_p = None
        if patch is not None:
            dz = patch.dz(hn[:-1])
            s1, c1 = B.ce_of_logits(z0[:-1] + dz, y)
            ce_p = s1 / c1
            del dz
        use = patch is not None and gate_on
        ce_ap = ce_p if use else ce_m
        lat = None
        if t == inj_c:
            sm = z0[:-1] - np.max(z0[:-1], -1, keepdims=True)
            e = np.exp(sm)
            lse = np.max(z0[:-1], -1) + np.log(e.sum(-1))
            nll = -z0[:-1][np.arange(len(y)), y] + lse
            cum = np.cumsum(nll) / np.arange(1, len(nll) + 1)
            hit = np.nonzero(cum > ref["thr"])[0]
            lat = int(hit[0]) + 1 if len(hit) else len(nll)
        phase = "healthy" if t < inj_c else ("damaged" if t < sw_c else "switch")
        rows.append(dict(t=t, tok=int(a0), ce_m=ce_m, ce_p=ce_p, ce=ce_ap, on=bool(use),
                         phase=phase, pain_pain=False, pain_cusum=False, S=S,
                         repairs=repairs, ln_done=bool(ln_done), lat=lat,
                         flush_tok=None))
        # ---- state update from the chunk just read (causal)
        trail.append(ce_m)
        if len(trail) > 4:
            trail.pop(0)
        if phase == "healthy":
            # stream self-calibration from the healthy phase (no damage seen yet)
            hs = [r["ce_m"] for r in rows if r["phase"] == "healthy"]
            mu_s = float(np.mean(hs))
            sd_s = float(np.std(hs)) if len(hs) > 1 else 1e-6
            sd_s = max(sd_s, 1e-3)
            thr_s = mu_s + 3.0 * sd_s
        base = (mu_s, sd_s) if arm.cusum_base == "stream" and mu_s is not None else (ref["mu"], ref["sigma"])
        S = max(0.0, S + (ce_m - base[0] - cusum_k * base[1]))
        pain_ref = bool(ce_m > ref["thr"] or np.mean(trail) > ref["thr"])
        pain_str = bool(thr_s is not None and (ce_m > thr_s or np.mean(trail) > thr_s))
        pain_cus = bool(S > cusum_h * base[1])
        ben = ce_p is not None and ce_p < ce_m
        if arm.gate == "none":
            gate_on = False
        elif arm.gate == "always":
            gate_on = True
        elif arm.gate == "pain":
            gate_on = pain_ref
        elif arm.gate == "pain_benefit":
            gate_on = bool(pain_ref and ben)
        elif arm.gate == "cusum_benefit":
            gate_on = bool(pain_cus and ben)
        elif arm.gate == "cusum_ref_benefit":
            gate_on = bool(pain_cus and ben)   # cusum_base already picks ref
        rows[-1]["pain_pain"] = pain_ref
        rows[-1]["pain_cusum"] = pain_cus
        rows[-1]["S"] = S
        if rows:
            rows[-1]["gate_on"] = bool(gate_on)
        if arm.ln and (pain_ref or pain_cus):
            changed = P3.norms_differ(lm, snap)
            B3.put_norm_all(lm, snap)
            if changed:
                if not ln_done:
                    ln_t = t
                ln_done = True
                repairs += 1
                if arm.flush == "repair":
                    st = refill(lm, stream, chunk, pos_after)
                    rows[-1]["flush_tok"] = int(st.pos)
        if patch is not None:
            buf.append(B2.Cache(hn[:-1].copy(), z0[:-1].copy(), y.copy()))
            if len(buf) > replay:
                buf.pop(0)
            for k in range(steps):
                patch.step(buf[k % len(buf)], lr=lr)
        del h, hn, z0
    B3.set_act(None)
    del st, lm, buf, patch, snap
    gc.collect()
    B.M.trim()

    def seg(name, key="ce"):
        v = [r[key] for r in rows if r["phase"] == name]
        return float(np.mean(v)) if v else None
    dm = [r for r in rows if r["phase"] == "damaged"]
    sm = [r for r in rows if r["phase"] == "switch"]
    tr = [r["ce"] for r in dm]
    slope = float(np.polyfit(np.arange(len(tr)), tr, 1)[0]) if len(tr) > 2 else None
    summ = dict(healthy=seg("healthy"), healthy_model=seg("healthy", "ce_m"),
                damaged=seg("damaged"), damaged_model=seg("damaged", "ce_m"),
                switch=seg("switch"), switch_model=seg("switch", "ce_m"),
                on_frac=float(np.mean([r["on"] for r in sm + dm])) if (sm or dm) else 0.0,
                on_frac_dam=float(np.mean([r["on"] for r in dm])) if dm else 0.0,
                shock=next((r["ce"] for r in rows if r["t"] == inj_c), None),
                shock_model=next((r["ce_m"] for r in rows if r["t"] == inj_c), None),
                lat=next((r["lat"] for r in rows if r["lat"] is not None), None),
                first4=float(np.mean([r["ce"] for r in dm[:4]])) if dm else None,
                last8=float(np.mean([r["ce"] for r in dm[-8:]])) if dm else None,
                last4=float(np.mean([r["ce"] for r in dm[-4:]])) if dm else None,
                slope=slope, repairs=rows[-1]["repairs"] if rows else 0,
                ln_t=next((r["t"] for r in rows if r["ln_done"]), None),
                mu_stream=mu_s, sd_stream=sd_s, thr_stream=thr_s,
                ce_trail=[round(r["ce"], 4) for r in rows])
    return dict(arm=dict(name=arm.name, damage=arm.damage, patch=arm.patch, gate=arm.gate,
                         ln=arm.ln, flush=arm.flush, cusum_base=arm.cusum_base,
                         steps_per_chunk=steps, seed=seed),
                summary=summ, rows=rows)


ARM_SETS = {
    "cat": [
        Arm("healthy"),
        Arm("healthy_nocache"),
        Arm("raw", damage="w4a4_ln2"),
        Arm("raw_flush", damage="w4a4_ln2", flush="inj"),
        Arm("raw_nocache", damage="w4a4_ln2"),
        Arm("heal", damage="w4a4_ln2", patch=True, gate="pain_benefit", ln=True),
        Arm("heal_flush", damage="w4a4_ln2", patch=True, gate="pain_benefit", ln=True,
            flush="repair"),
        Arm("cusum", damage="w4a4_ln2", patch=True, gate="cusum_benefit", ln=True),
        Arm("cusum_flush", damage="w4a4_ln2", patch=True, gate="cusum_benefit", ln=True,
            flush="repair"),
    ],
    "real": [
        Arm("healthy"),
        Arm("raw", damage="w4"),
        Arm("heal", damage="w4", patch=True, gate="pain_benefit", ln=True),
        Arm("cusum", damage="w4", patch=True, gate="cusum_benefit", ln=True),
        Arm("cusum_flush", damage="w4", patch=True, gate="cusum_benefit", ln=True,
            flush="repair"),
        Arm("cusum_ref", damage="w4", patch=True, gate="cusum_ref_benefit", ln=True,
            cusum_base="ref"),
    ],
    "mid": [
        Arm("healthy"),
        Arm("raw", damage="w4_ln2"),
        Arm("heal", damage="w4_ln2", patch=True, gate="pain_benefit", ln=True),
        Arm("cusum", damage="w4_ln2", patch=True, gate="cusum_benefit", ln=True),
        Arm("cusum_flush", damage="w4_ln2", patch=True, gate="cusum_benefit", ln=True,
            flush="repair"),
    ],
}


def E21(model="distilgpt2", which="cat", streams=(0, 1, 2, 3, 4), arms=None,
        n_dam=None, n_alice=None, only_arms=None):
    """Multi-stream online protocol.  A cache-free arm scores each chunk alone."""
    lm = B3.load3(model)
    cfg = dict(ON_CFG[model])
    if n_dam:
        cfg["n_dam"] = n_dam
    if n_alice:
        cfg["n_alice"] = n_alice
    mu, sd, _ = B3.healthy_reference(lm, B.windows(B.text_ids(lm), 4, 128,
                                                  start=int(len(B.text_ids(lm)) * 0.45),
                                                  stride=991))
    ref = dict(mu=mu, sigma=sd, thr=mu + 3.0 * sd)
    out = dict(model=model, which=which, cfg=cfg, ref=ref, streams=[], arms={},
               steps_per_chunk=ON_STEPS[model], damage=None)
    arms = arms or ARM_SETS[which]
    if only_arms:
        arms = [a for a in arms if a.name in only_arms]
    if model != "distilgpt2":
        drop = {"healthy_nocache"}
        if which == "real":
            drop.add("cusum_ref")
        arms = [a for a in arms if a.name not in drop]
    out["damage"] = sorted({a.damage for a in arms if a.damage})
    del lm
    gc.collect()
    B.M.trim()
    for si in streams:
        spec = STREAMS[si]
        lm0 = B3.load3(model)
        stream = stream_of(lm0, spec, cfg)
        del lm0
        gc.collect()
        B.M.trim()
        out["streams"].append(dict(idx=si, **spec, n_tok=int(len(stream))))
        for arm in arms:
            r = run_arm(model, stream, cfg, arm, ref, ON_STEPS[model],
                        nocache=arm.name.endswith("nocache"))
            r["stream"] = si
            out["arms"].setdefault(arm.name, []).append(r)
            s = r["summary"]
            log("E21", model, which, f"s{si}", arm.name,
                {k: (round(v, 3) if isinstance(v, float) else v)
                 for k, v in s.items() if k in ("healthy", "damaged", "switch", "last8",
                                                "on_frac", "lat", "slope", "repairs")})
    B3.set_act(None)
    return out


# ------------------------------------------------------------------ offline multi-seed
SEEDS = [
    dict(tr=0.30, va=0.45, te=0.55, al=0.30, seed=7, n_te=16),
    dict(tr=0.34, va=0.47, te=0.52, al=0.52, seed=11, n_te=16),
    dict(tr=0.26, va=0.43, te=0.60, al=0.12, seed=23, n_te=16),
]


def setup_seed(model, s):
    lm = B3.load3(model)
    ids = B.text_ids(lm)
    n = len(ids)
    al = B.text_ids(lm, path=B.ALICE)
    D = dict(tr=B.windows(ids, 12, 128, start=int(n * s["tr"]), stride=353),
             va=B.windows(ids, 4, 128, start=int(n * s["va"]), stride=991),
             te=B.windows(ids, s["n_te"], 128, start=int(n * s["te"]), stride=997),
             evB=B.windows(al, 6, 128, start=int(len(al) * s["al"]), stride=991))
    del lm
    gc.collect()
    B.M.trim()
    return D


def _row_strata(model, s, si, name):
    """One (seed, damage) row of Table 1 with a single model load."""
    D = setup_seed(model, s)
    lm = B3.load3(model)
    ce0 = B.eval_text(lm, D["te"])
    snap = B3.snap_norm_all(lm)
    keep = {l: B.get_W(lm, l, "mlp.f2").copy() for l in range(lm.NL)}
    Xc = {l: B3.svd32_fast(keep[l], 256) for l in range(lm.NL)}
    P3.apply_dmg(lm, name)
    ce_d = B.eval_text(lm, D["te"])
    d = {l: B.get_W(lm, l, "mlp.f2").copy() for l in range(lm.NL)}
    Xd = {l: B3.svd32_fast(d[l], 256) for l in range(lm.NL)}
    acc = [P2.account(keep[l], d[l], Xc[l], Ks=(256,)) for l in range(lm.NL)]
    row = dict(dmg=name, seed=si, clean=ce0, ce_dmg=ce_d, dCE=ce_d - ce0,
               in_topk={k: float(np.mean([a["in_topk"][k] for a in acc]))
                        for k in acc[0]["in_topk"]},
               rel_norm=float(np.mean([a["rel_norm"] for a in acc])), heals={})
    # (H1) certified norm setpoints
    B3.put_norm_all(lm, snap)
    row["heals"]["ln"] = dict(ce=B.eval_text(lm, D["te"]))
    row["heals"]["ln"]["rec"] = rec(ce0, ce_d, row["heals"]["ln"]["ce"])
    # (H2) rank-256 int8 blueprint on mlp.f2 (observed basis = damaged SVD)
    out = {}
    nb = 0
    for l in range(lm.NL):
        m, n = d[l].shape
        nb += B2.bp_bytes(256, m, n, "int8")
        U2, s2, V2, _ = B2.bp_roundtrip(Xc[l][0][:, :256], Xc[l][1][:256],
                                        Xc[l][2][:256], "int8")
        out[l] = B.heal_subspace(d[l], B.tri(Xd[l], 256), dict(s=s2, U=U2, Vt=V2), 256)
    for l in range(lm.NL):
        B.set_W(lm, l, "mlp.f2", out[l])
    row["heals"]["bp256"] = dict(ce=B.eval_text(lm, D["te"]), bytes=nb)
    row["heals"]["bp256"]["rec"] = rec(ce0, ce_d, row["heals"]["bp256"]["ce"])
    # (H3) patch alone, on the damaged weights
    for l in range(lm.NL):
        B.set_W(lm, l, "mlp.f2", d[l])
    dbg("before patch H3")
    p, o = P2.train_patch(lm, D, r=8, steps=1200, seed=s["seed"])
    dbg("after patch H3")
    row["heals"]["patch"] = dict(ce=o["ce_te"], rec=rec(ce0, ce_d, o["ce_te"]),
                                 t_best=o["t_best"], ce_alice=o["ce_te_B"])
    del p, o
    gc.collect()
    B.M.trim()
    # (H4) blueprint then a *fresh* patch on top (same seed)
    for l in range(lm.NL):
        B.set_W(lm, l, "mlp.f2", out[l])
    dbg("before patch H4")
    p, o = P2.train_patch(lm, D, r=8, steps=1200, seed=s["seed"])
    dbg("after patch H4")
    row["heals"]["bp256+patch"] = dict(ce=o["ce_te"], rec=rec(ce0, ce_d, o["ce_te"]))
    del p, o, lm, d, Xd, out, snap, acc, Xc, keep
    gc.collect()
    B.M.trim()
    log("E22", model, f"seed{si}", name, "dCE", round(ce_d - ce0, 3),
        {k: (None if row["heals"][k]["rec"] is None else round(row["heals"][k]["rec"], 3))
         for k in row["heals"]})
    return row


def E22_strata_one(model="distilgpt2", seed_ids=(0, 1, 2), dmgs=("w4a4",)):
    res = dict(model=model, seeds=[SEEDS[i] for i in seed_ids], rows={})
    for si in seed_ids:
        for name in dmgs:
            row = _row_strata(model, SEEDS[si], si, name)
            res["rows"].setdefault(name, []).append(row)
    return res


def _row_models(model, s, si, tag, wb, wg, ab):
    """One (model, damage, seed) row of Table 3 with a single model load."""
    D = setup_seed(model, s)
    lm = B3.load3(model)
    ce0 = B.eval_text(lm, D["te"])
    comp = B3.comp_of(lm, "mlp.f2")
    keep = {l: B.get_W(lm, l, comp).copy() for l in range(lm.NL)}
    snap = B3.snap_norm_all(lm)
    Xc = {l: B3.svd32_fast(keep[l], 256) for l in range(lm.NL)}
    B3.damage_weights_all(lm, wb, wg, wte=True)
    if ab:
        B3.set_act(ab[0], ab[1])
    ce_d = B.eval_text(lm, D["te"])
    d = {l: B.get_W(lm, l, comp).copy() for l in range(lm.NL)}
    Xd = {l: B3.svd32_fast(d[l], 256) for l in range(lm.NL)}
    acc = [P2.account(keep[l], d[l], Xc[l], Ks=(256,)) for l in range(lm.NL)]
    row = dict(tag=tag, seed=si, clean=ce0, ce_dmg=ce_d, dCE=ce_d - ce0,
               in_topk={k: float(np.mean([a["in_topk"][k] for a in acc]))
                        for k in acc[0]["in_topk"]},
               rel_norm=float(np.mean([a["rel_norm"] for a in acc])), heals={})
    B3.put_norm_all(lm, snap)
    row["heals"]["ln"] = dict(ce=B.eval_text(lm, D["te"]))
    row["heals"]["ln"]["rec"] = rec(ce0, ce_d, row["heals"]["ln"]["ce"])
    out = {}
    nb = 0
    for l in range(lm.NL):
        m, n = d[l].shape
        nb += B2.bp_bytes(256, m, n, "int8")
        U2, s2, V2, _ = B2.bp_roundtrip(Xc[l][0][:, :256], Xc[l][1][:256],
                                        Xc[l][2][:256], "int8")
        out[l] = B.heal_subspace(d[l], B.tri(Xd[l], 256), dict(s=s2, U=U2, Vt=V2), 256)
    for l in range(lm.NL):
        B.set_W(lm, l, comp, out[l])
    row["heals"]["bp256"] = dict(ce=B.eval_text(lm, D["te"]), bytes=nb)
    row["heals"]["bp256"]["rec"] = rec(ce0, ce_d, row["heals"]["bp256"]["ce"])
    for l in range(lm.NL):
        B.set_W(lm, l, comp, d[l])
    p, o = P2.train_patch(lm, D, r=8, steps=1200, seed=s["seed"])
    row["heals"]["patch"] = dict(ce=o["ce_te"], rec=rec(ce0, ce_d, o["ce_te"]),
                                 t_best=o["t_best"])
    del p, o, lm, d, Xd, out, snap, acc, Xc, keep
    gc.collect()
    B.M.trim()
    log("E22m", model, tag, f"seed{si}", "dCE", round(ce_d - ce0, 3),
        {k: (None if row["heals"][k]["rec"] is None else round(row["heals"][k]["rec"], 3))
         for k in row["heals"]})
    return row


E22M_TAGS = {"w4": (4, 128, None), "w3": (3, 32, None), "w4a4": (4, 128, (4, 128))}


def E22_models_one(models=("distilgpt2",), seed_ids=(0, 1, 2), tags=("w4", "w3", "w4a4")):
    res = dict(seeds=[SEEDS[i] for i in seed_ids], models={})
    for model in models:
        for tag in tags:
            wb, wg, ab = E22M_TAGS[tag]
            for si in seed_ids:
                row = _row_models(model, SEEDS[si], si, tag, wb, wg, ab)
                res["models"].setdefault(model, {}).setdefault(tag, []).append(row)
    return res


def E22_gate(model="distilgpt2", seed_ids=(0, 1, 2), states=("healthy", "damaged")):
    """Table 2 with seeds: five gates on the same patch, healthy and W4A4."""
    res = dict(model=model, seeds=[SEEDS[i] for i in seed_ids], rows={})
    for st in states:
        for si in seed_ids:
            s = SEEDS[si]
            D = setup_seed(model, s)
            lm = B3.load3(model)
            mu, sd, ces = B3.healthy_reference(lm, D["va"])
            if st == "damaged":
                P3.apply_dmg(lm, "w4a4")
            thr = mu + 3.0 * sd
            ce0 = B.eval_text(lm, D["te"])
            p, o = P2.train_patch(lm, D, r=8, steps=1200, seed=s["seed"])
            seqs = {}
            for tag, wins in (("smith", D["te"]), ("alice", D["evB"])):
                seqs[tag] = [B3.window_ces(lm, p, w) for w in wins]
            del p, lm
            gc.collect()
            B.M.trim()
            gl = {}
            for g in ("none", "pain", "benefit", "pain+benefit", "cusum+benefit"):
                gl[g] = {tag: B3.stream_run(v, gate=g, thr=thr, margin=0.0, mu=mu,
                                            sigma=sd, cusum_k=0.5, cusum_h=3.0, need=1)
                         for tag, v in seqs.items()}
            base = {tag: float(np.mean([x[0] for x in v])) for tag, v in seqs.items()}
            patched = {tag: float(np.mean([x[1] for x in v])) for tag, v in seqs.items()}
            row = dict(state=st, seed=si, clean_te=ce0, ref=dict(mu=mu, sigma=sd, thr=thr),
                       n_ref=len(ces), base=base, patched=patched, gates={})
            for g, per in gl.items():
                row["gates"][g] = {tag: dict(ce=r["ce"], on=r["on_frac"],
                                             d_vs_model=r["ce"] - base[tag],
                                             d_vs_patched=r["ce"] - patched[tag])
                                   for tag, r in per.items()}
            res["rows"].setdefault(st, []).append(row)
            log("E22g", model, st, f"seed{si}", {g: round(row["gates"][g]["smith"]["d_vs_model"], 3)
                                                for g in gl})
    return res


# ------------------------------------------------------------------ blueprint harm
def E23(model="smollm2", states=("clean", "w4_all", "w4_f2", "w4_other",
                                  "w3_all", "w3_f2", "w3_other")):
    """Is the blueprint's harm the surgery, the int8 certificate, or interaction?

    One state per model load (the sandbox kills a single process that holds two
    copies of a 30-layer model); the clean mlp.f2 and its top-256 triplets are kept.
    """
    lm0 = B3.load3(model)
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
    Xc = {l: B3.svd32_fast(cf2[l], 256) for l in range(NL)}
    res = dict(model=model, comp=comp, clean=ce0, rows={})

    def dmg_of(lm, kind, scope):
        bits, g = (4, 128) if kind == "w4" else (3, 32)
        for c in B3.ALL_COMPS:
            cc = B3.comp_of(lm, c)
            if scope == "f2" and cc != comp:
                continue
            if scope == "other" and cc == comp:
                continue
            for l in range(NL):
                B.set_W(lm, l, cc, B2.quant_group(B.get_W(lm, l, cc), bits, g))
        if scope in ("all", "other"):
            lm.wte = B3.quant_group_chunked(lm.wte, bits, g)

    for state in states:
        lm = B3.load3(model)
        if state != "clean":
            kind, _, scope = state.partition("_")
            dmg_of(lm, kind, scope)
        ce_d = B.eval_text(lm, te)
        row = dict(state=state, ce_dmg=ce_d, dCE=ce_d - ce0, heals={})
        d = {l: B.get_W(lm, l, comp).copy() for l in range(NL)}
        Xd = {l: B3.svd32_fast(d[l], 256) for l in range(NL)}
        acc = [P2.account(cf2[l], d[l], Xc[l], Ks=(256,)) for l in range(NL)]
        row["in_topk"] = {str(k): float(np.mean([a["in_topk"][k] for a in acc]))
                          for k in acc[0]["in_topk"]}
        row["rel_norm"] = float(np.mean([a["rel_norm"] for a in acc]))
        for mode in ("int8", "fp32"):
            out = {}
            nb = 0
            for l in range(NL):
                m, nn = d[l].shape
                nb += B2.bp_bytes(256, m, nn, mode)
                U2, s2, V2, _ = B2.bp_roundtrip(Xc[l][0][:, :256], Xc[l][1][:256],
                                                Xc[l][2][:256], mode)
                out[l] = B.heal_subspace(d[l], B.tri(Xd[l], 256),
                                         dict(s=s2, U=U2, Vt=V2), 256)
            for l in range(NL):
                B.set_W(lm, l, comp, out[l])
            ce = B.eval_text(lm, te)
            row["heals"][mode] = dict(ce=ce, rec=rec(ce0, ce_d, ce), bytes=nb,
                                      dCE=ce - ce_d)
            for l in range(NL):
                B.set_W(lm, l, comp, d[l])
            del out
        del lm, d, Xd, acc
        gc.collect()
        B.M.trim()
        res["rows"][state] = row
        log("E23", model, state, "ce", round(ce_d, 3), "dCE", round(ce_d - ce0, 3),
            "itop", round(row["in_topk"]["256"], 3),
            {m: round(row["heals"][m]["dCE"], 3) for m in row["heals"]})
    del cf2, Xc
    gc.collect()
    B.M.trim()
    return res


# ------------------------------------------------------------------ staged rows
V3DIR = os.path.join(RES, "v3")
os.makedirs(V3DIR, exist_ok=True)


def _dump(name, obj):
    B.jdump(obj, os.path.join(V3DIR, name + ".json"))
    log("wrote", name)


def row_strata_stage(model, si, name, stage):
    """One stage of one (seed, damage) row of Table 1: lnbp | patch | bppatch."""
    s = SEEDS[si]
    D = setup_seed(model, s)
    lm = B3.load3(model)
    ce0 = B.eval_text(lm, D["te"])
    snap = B3.snap_norm_all(lm)
    keep = {l: B.get_W(lm, l, "mlp.f2").copy() for l in range(lm.NL)}
    Xc = {l: B3.svd32_fast(keep[l], 256) for l in range(lm.NL)}
    P3.apply_dmg(lm, name)
    ce_d = B.eval_text(lm, D["te"])
    row = dict(dmg=name, seed=si, stage=stage, clean=ce0, ce_dmg=ce_d, dCE=ce_d - ce0,
               heals={})
    if stage == "lnbp":
        d = {l: B.get_W(lm, l, "mlp.f2").copy() for l in range(lm.NL)}
        Xd = {l: B3.svd32_fast(d[l], 256) for l in range(lm.NL)}
        acc = [P2.account(keep[l], d[l], Xc[l], Ks=(256,)) for l in range(lm.NL)]
        row["in_topk"] = {str(k): float(np.mean([a["in_topk"][k] for a in acc]))
                          for k in acc[0]["in_topk"]}
        row["rel_norm"] = float(np.mean([a["rel_norm"] for a in acc]))
        B3.put_norm_all(lm, snap)
        row["heals"]["ln"] = dict(ce=B.eval_text(lm, D["te"]))
        row["heals"]["ln"]["rec"] = rec(ce0, ce_d, row["heals"]["ln"]["ce"])
        out = {}
        nb = 0
        for l in range(lm.NL):
            m, n = d[l].shape
            nb += B2.bp_bytes(256, m, n, "int8")
            U2, s2, V2, _ = B2.bp_roundtrip(Xc[l][0][:, :256], Xc[l][1][:256],
                                            Xc[l][2][:256], "int8")
            out[l] = B.heal_subspace(d[l], B.tri(Xd[l], 256), dict(s=s2, U=U2, Vt=V2), 256)
        for l in range(lm.NL):
            B.set_W(lm, l, "mlp.f2", out[l])
        row["heals"]["bp256"] = dict(ce=B.eval_text(lm, D["te"]), bytes=nb)
        row["heals"]["bp256"]["rec"] = rec(ce0, ce_d, row["heals"]["bp256"]["ce"])
        del d, Xd, out, acc
    elif stage == "patch":
        p, o = P2.train_patch(lm, D, r=8, steps=1200, seed=s["seed"])
        row["heals"]["patch"] = dict(ce=o["ce_te"], rec=rec(ce0, ce_d, o["ce_te"]),
                                     t_best=o["t_best"], ce_alice=o["ce_te_B"])
        del p, o
    elif stage == "all":
        d = {l: B.get_W(lm, l, "mlp.f2").copy() for l in range(lm.NL)}
        Xd = {l: B3.svd32_fast(d[l], 256) for l in range(lm.NL)}
        acc = [P2.account(keep[l], d[l], Xc[l], Ks=(256,)) for l in range(lm.NL)]
        row["in_topk"] = {str(k): float(np.mean([a["in_topk"][k] for a in acc]))
                          for k in acc[0]["in_topk"]}
        row["rel_norm"] = float(np.mean([a["rel_norm"] for a in acc]))
        B3.put_norm_all(lm, snap)
        row["heals"]["ln"] = dict(ce=B.eval_text(lm, D["te"]))
        row["heals"]["ln"]["rec"] = rec(ce0, ce_d, row["heals"]["ln"]["ce"])
        out = {}
        nb = 0
        for l in range(lm.NL):
            m, n = d[l].shape
            nb += B2.bp_bytes(256, m, n, "int8")
            U2, s2, V2, _ = B2.bp_roundtrip(Xc[l][0][:, :256], Xc[l][1][:256],
                                            Xc[l][2][:256], "int8")
            out[l] = B.heal_subspace(d[l], B.tri(Xd[l], 256), dict(s=s2, U=U2, Vt=V2), 256)
        for l in range(lm.NL):
            B.set_W(lm, l, "mlp.f2", out[l])
        row["heals"]["bp256"] = dict(ce=B.eval_text(lm, D["te"]), bytes=nb)
        row["heals"]["bp256"]["rec"] = rec(ce0, ce_d, row["heals"]["bp256"]["ce"])
        for l in range(lm.NL):
            B.set_W(lm, l, "mlp.f2", d[l])
        del d, Xd, out, acc
        gc.collect()
        B.M.trim()
        p, o = P2.train_patch(lm, D, r=8, steps=1200, seed=s["seed"])
        row["heals"]["patch"] = dict(ce=o["ce_te"], rec=rec(ce0, ce_d, o["ce_te"]),
                                     t_best=o["t_best"], ce_alice=o["ce_te_B"])
        del p, o
    elif stage == "bppatch":
        d = {l: B.get_W(lm, l, "mlp.f2").copy() for l in range(lm.NL)}
        Xd = {l: B3.svd32_fast(d[l], 256) for l in range(lm.NL)}
        out = {}
        for l in range(lm.NL):
            U2, s2, V2, _ = B2.bp_roundtrip(Xc[l][0][:, :256], Xc[l][1][:256],
                                            Xc[l][2][:256], "int8")
            out[l] = B.heal_subspace(d[l], B.tri(Xd[l], 256), dict(s=s2, U=U2, Vt=V2), 256)
        for l in range(lm.NL):
            B.set_W(lm, l, "mlp.f2", out[l])
        del d, Xd, out
        gc.collect()
        B.M.trim()
        p, o = P2.train_patch(lm, D, r=8, steps=1200, seed=s["seed"])
        row["heals"]["bp256+patch"] = dict(ce=o["ce_te"], rec=rec(ce0, ce_d, o["ce_te"]))
        del p, o
    del lm, snap, keep, Xc
    gc.collect()
    B.M.trim()
    log("row_strata", model, f"seed{si}", name, stage, "dCE", round(ce_d - ce0, 3),
        {k: (None if row["heals"][k]["rec"] is None else round(row["heals"][k]["rec"], 3))
         for k in row["heals"]})
    return row


def row_models_stage(model, si, tag, stage):
    """One stage of one (model, damage, seed) row of Table 3: lnbp | patch."""
    s = SEEDS[si]
    wb, wg, ab = E22M_TAGS[tag]
    D = setup_seed(model, s)
    lm = B3.load3(model)
    ce0 = B.eval_text(lm, D["te"])
    comp = B3.comp_of(lm, "mlp.f2")
    keep = {l: B.get_W(lm, l, comp).copy() for l in range(lm.NL)}
    snap = B3.snap_norm_all(lm)
    Xc = {l: B3.svd32_fast(keep[l], 256) for l in range(lm.NL)}
    B3.damage_weights_all(lm, wb, wg, wte=True)
    if ab:
        B3.set_act(ab[0], ab[1])
    ce_d = B.eval_text(lm, D["te"])
    row = dict(tag=tag, seed=si, stage=stage, clean=ce0, ce_dmg=ce_d, dCE=ce_d - ce0,
               heals={})
    if stage == "lnbp":
        d = {l: B.get_W(lm, l, comp).copy() for l in range(lm.NL)}
        Xd = {l: B3.svd32_fast(d[l], 256) for l in range(lm.NL)}
        acc = [P2.account(keep[l], d[l], Xc[l], Ks=(256,)) for l in range(lm.NL)]
        row["in_topk"] = {str(k): float(np.mean([a["in_topk"][k] for a in acc]))
                          for k in acc[0]["in_topk"]}
        row["rel_norm"] = float(np.mean([a["rel_norm"] for a in acc]))
        B3.put_norm_all(lm, snap)
        row["heals"]["ln"] = dict(ce=B.eval_text(lm, D["te"]))
        row["heals"]["ln"]["rec"] = rec(ce0, ce_d, row["heals"]["ln"]["ce"])
        out = {}
        nb = 0
        for l in range(lm.NL):
            m, n = d[l].shape
            nb += B2.bp_bytes(256, m, n, "int8")
            U2, s2, V2, _ = B2.bp_roundtrip(Xc[l][0][:, :256], Xc[l][1][:256],
                                            Xc[l][2][:256], "int8")
            out[l] = B.heal_subspace(d[l], B.tri(Xd[l], 256), dict(s=s2, U=U2, Vt=V2), 256)
        for l in range(lm.NL):
            B.set_W(lm, l, comp, out[l])
        row["heals"]["bp256"] = dict(ce=B.eval_text(lm, D["te"]), bytes=nb)
        row["heals"]["bp256"]["rec"] = rec(ce0, ce_d, row["heals"]["bp256"]["ce"])
        del d, Xd, out, acc
    elif stage == "patch":
        p, o = P2.train_patch(lm, D, r=8, steps=1200, seed=s["seed"])
        row["heals"]["patch"] = dict(ce=o["ce_te"], rec=rec(ce0, ce_d, o["ce_te"]),
                                     t_best=o["t_best"])
        del p, o
    del lm, snap, keep, Xc
    gc.collect()
    B.M.trim()
    log("row_models", model, tag, f"seed{si}", stage, "dCE", round(ce_d - ce0, 3),
        {k: (None if row["heals"][k]["rec"] is None else round(row["heals"][k]["rec"], 3))
         for k in row["heals"]})
    return row


def row_gate(model, si, state):
    """One (state, seed) cell of Table 2: patch once, five gates on the same windows."""
    s = SEEDS[si]
    D = setup_seed(model, s)
    lm = B3.load3(model)
    mu, sd, ces = B3.healthy_reference(lm, D["va"])
    if state == "damaged":
        P3.apply_dmg(lm, "w4a4")
    thr = mu + 3.0 * sd
    ce0 = B.eval_text(lm, D["te"])
    p, o = P2.train_patch(lm, D, r=8, steps=1200, seed=s["seed"])
    seqs = {}
    for tag, wins in (("smith", D["te"]), ("alice", D["evB"])):
        seqs[tag] = [B3.window_ces(lm, p, w) for w in wins]
    del p, lm
    gc.collect()
    B.M.trim()
    row = dict(state=state, seed=si, clean_te=ce0, ref=dict(mu=mu, sigma=sd, thr=thr),
               n_ref=len(ces), gates={})
    base = {tag: float(np.mean([x[0] for x in v])) for tag, v in seqs.items()}
    patched = {tag: float(np.mean([x[1] for x in v])) for tag, v in seqs.items()}
    row["base"], row["patched"] = base, patched
    for g in ("none", "pain", "benefit", "pain+benefit", "cusum+benefit"):
        gl = {tag: B3.stream_run(v, gate=g, thr=thr, margin=0.0, mu=mu, sigma=sd,
                                 cusum_k=0.5, cusum_h=3.0, need=1)
              for tag, v in seqs.items()}
        row["gates"][g] = {tag: dict(ce=r["ce"], on=r["on_frac"],
                                     d_vs_model=r["ce"] - base[tag],
                                     d_vs_patched=r["ce"] - patched[tag])
                           for tag, r in gl.items()}
    log("row_gate", model, state, f"seed{si}",
        {g: round(row["gates"][g]["smith"]["d_vs_model"], 3) for g in row["gates"]})
    return row


# ------------------------------------------------------------------ audited facts
def E24(model="distilgpt2"):
    """Bytes and steps actually used, computed from the model layout."""
    lm = B3.load3(model)
    snap = B3.snap_norm_all(lm)
    d = int(lm.D)
    n1 = sum(int(g.size) for _, g, _ in snap["n1"])
    n2 = sum(int(g.size) for _, g, _ in snap["n2"])
    nf = int(snap["lnf"][0].size)
    org = sum(int(np.prod(B.get_W(lm, l, B3.comp_of(lm, c)).shape)) for c in B3.ALL_COMPS
              for l in range(lm.NL)) + int(np.prod(lm.wte.shape))
    # int8-encoded setpoints: restore after round trip, measure CE on a fixed window set
    ids = B.text_ids(lm)
    te = B.windows(ids, 8, 128, start=int(len(ids) * 0.55), stride=997)
    ce0 = B.eval_text(lm, te)
    B3.scale_norm_all(lm, 1.0)
    ce_d = B.eval_text(lm, te)
    B3.put_norm_all(lm, snap)
    ce_f32 = B.eval_text(lm, te)
    snap8 = {"n1": [], "n2": []}
    for k in ("n1", "n2"):
        for l, g, b in snap[k]:
            q = B2.quant_group(g.reshape(-1, 1), 8, g.size).ravel()
            snap8[k].append((l, q.astype(np.float32), b))
    snap8["lnf"] = (B2.quant_group(snap["lnf"][0].reshape(-1, 1), 8,
                                   snap["lnf"][0].size).ravel().astype(np.float32),
                    snap["lnf"][1])
    B3.scale_norm_all(lm, 1.0)
    B3.put_norm_all(lm, snap8)
    ce_i8 = B.eval_text(lm, te)
    B3.put_norm_all(lm, snap)
    res = dict(model=model, D=d, NL=lm.NL,
               n1_floats=n1, n2_floats=n2, lnf_floats=nf,
               restored_floats=n1 + n2 + nf,
               restored_bytes_f32=4 * (n1 + n2 + nf),
               restored_bytes_i8=(n1 + n2 + nf),
               per_family_bytes_f32=4 * n1,
               org_bytes=4 * org,
               frac_of_tissue=4 * (n1 + n2 + nf) / (4 * org),
               ce_clean=ce0, ce_dmg=ce_d, ce_restored_f32=ce_f32, ce_restored_i8=ce_i8,
               rec_f32=rec(ce0, ce_d, ce_f32), rec_i8=rec(ce0, ce_d, ce_i8))
    del lm
    gc.collect()
    B.M.trim()
    log("E24", model, res)
    return res


def E24_law_test():
    """The exact composition of lawTestN: which (row, K) cells survive the mask."""
    P3d = json.load(open(os.path.join(RES, "pilot03_bio.json")))
    clean = P3d["E18"]["clean"]
    cells = []
    for r in P3d["E18"]["rows"]:
        dc = r["ce_dmg"] - clean
        for it in r["items"]:
            K = int(it["K"])
            itv = r["in_topk"][str(K)]
            ok = (itv > 1e-4 and it["rec"] is not None and 1e-3 < it["rec"] < 0.999)
            cells.append(dict(comp=r["comp"], dmg=r["dmg"], K=K, dCE=dc,
                              in_topk=itv, rec=it["rec"], kept=bool(ok)))
    kept = [c for c in cells if c["kept"]]
    rows_big = sorted({(c["comp"], c["dmg"]) for c in cells if c["dCE"] >= 0.10})
    return dict(clean=clean, n_cells=len(cells), n_kept=len(kept),
                n_rows=len(P3d["E18"]["rows"]), rows_over_0p1=len(rows_big),
                rows_big=[f"{a}/{b}" for a, b in rows_big], cells=kept)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--which", default="cat")
    ap.add_argument("--streams", default="0,1,2,3,4")
    ap.add_argument("--key", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dmg", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--stage", default="")
    ap.add_argument("--state", default="damaged")
    ap.add_argument("--arms", default="")
    a = ap.parse_args()
    if a.exp == "E21":
        key = f"E21_{a.model}_{a.which}" + (f"_{a.key}" if a.key else "")
        new = E21(a.model, a.which, tuple(int(x) for x in a.streams.split(",") if x),
                  only_arms=set(x for x in a.arms.split(",") if x) or None)
        old = json.load(open(OUT)).get(key) if os.path.exists(OUT) else None
        if old and old.get("cfg", {}).get("chunk") == new["cfg"]["chunk"]:
            idx = {st["idx"] for st in old["streams"]}
            old["streams"].extend([st for st in new["streams"] if st["idx"] not in idx])
            for k, v in new["arms"].items():
                old["arms"].setdefault(k, []).extend(v)
            new = old
        merge(key, new)
        _dump("E21_" + a.model + "_" + a.which + "_s" + a.streams.replace(",", "_")
              + (("_" + a.arms) if a.arms else ""), new)
    elif a.exp == "E22s":
        row = row_strata_stage(a.model, a.seed, a.dmg, a.stage)
        _dump(f"E22s_{a.model}_s{a.seed}_{a.dmg}_{a.stage}", row)
    elif a.exp == "E22m":
        row = row_models_stage(a.model, a.seed, a.tag, a.stage)
        _dump(f"E22m_{a.model}_s{a.seed}_{a.tag}_{a.stage}", row)
    elif a.exp == "E22g":
        row = row_gate(a.model, a.seed, a.state)
        _dump(f"E22g_{a.model}_s{a.seed}_{a.state}", row)
    elif a.exp == "E23":
        _dump(f"E23_{a.model}", E23(a.model))
    elif a.exp == "E24":
        merge(f"E24_{a.model}", dict(bytes=E24(a.model), law=E24_law_test()))
    else:
        raise SystemExit(a.exp)


if __name__ == "__main__":
    main()
