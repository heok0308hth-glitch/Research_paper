"""v7_ea_ops.py -- E-A: the blueprint operator replaced (review v6, sections 1-5; E-A 1-4).

Three operators, the same stored certificate, all reference-free:
  topk  : W~ - top_k(W~) + top_k(W_c)                    (paper eq. 3, naive subspace swap)
  proj  : W~ - U_k (U_k^T W~ V_k - diag(s_k)) V_k        (certified block replacement)
  white : the same replacement in healthy-activation-whitened coordinates

Harness convention: matrices are (in, out) with y = x W, so the whitened weight is
W_h = C^{1/2} W and the output-space error of a wound on healthy activations is
||C^{1/2} E||_F^2 = tr(E^T C E).  The white operator stores C^{1/2}U_k (read side),
C^{-1/2}U_k (write side) and V_k: k(2m+n) int8 bytes.

Sigma is stored fp16 in every operator (the certificate format of Table 1).

Certificates are cached per layer on disk (they contain C^{1/2}, which is large).

Tasks: pairs9 | heldout12 | ledger84 | table1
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
import model23 as M

P3.DMG3.setdefault("w4", dict(w=(4, 128), act=None, wte=True, ln=None, kv=None))
P3.DMG3.setdefault("w4_ln2", dict(w=(4, 128), act=None, wte=True, ln="x2", kv=None))

HERE = os.path.dirname(os.path.abspath(__file__))
V7 = os.path.join(HERE, "results", "v7")
CACHE = os.path.join(V7, "cache")
os.makedirs(V7, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)
T0 = time.time()
K = 256
OPS = ("topk", "proj", "white")


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def jload(path):
    if os.path.exists(path):
        try:
            return json.load(open(path))
        except Exception:
            return {}
    return {}


def jsave(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- activation covariance
class Gram:
    def __init__(self, lm, key, layer):
        self.target = lm.layers[layer][key][0]
        self.G = None
        self.n = 0

    def __enter__(self):
        self.prev = M._lin
        tgt = id(self.target)

        def f(x, wb):
            if id(wb[0]) == tgt:
                xf = np.asarray(x, np.float64)
                g = xf.T @ xf
                self.G = g if self.G is None else self.G + g
                self.n += xf.shape[0]
            return self.prev(x, wb)

        M._lin = f
        return self

    def __exit__(self, *a):
        M._lin = self.prev

    def cov(self):
        return (self.G / max(1, self.n)).astype(np.float32)


def cov_of(lm, comp, layer, calib):
    key = B.COMPONENTS[comp]
    with Gram(lm, key, layer) as g:
        for w in calib:
            lm.forward_h(w)
    return g.cov()


def whitener(cov):
    ev, Q = np.linalg.eigh(cov.astype(np.float64))
    ev = np.maximum(ev, ev.max() * 1e-8)
    Sh = ((Q * np.sqrt(ev)) @ Q.T).astype(np.float32)
    Shi = ((Q / np.sqrt(ev)) @ Q.T).astype(np.float32)
    return Sh, Shi



class GramAll:
    """All target layers' input Gram matrices in one pass over the calibration set."""

    def __init__(self, lm, comp):
        key = B.COMPONENTS[comp]
        self.tgt = {id(lm.layers[l][key][0]): l for l in range(lm.NL)}
        self.G = {l: None for l in self.tgt.values()}
        self.n = 0

    def __enter__(self):
        self.prev = M._lin

        def f(x, wb):
            l = self.tgt.get(id(wb[0]))
            if l is not None:
                xf = np.asarray(x, np.float64)
                g = xf.T @ xf
                self.G[l] = g if self.G[l] is None else self.G[l] + g
                self.n += xf.shape[0]
            return self.prev(x, wb)

        M._lin = f
        return self

    def __exit__(self, *a):
        M._lin = self.prev

    def covs(self):
        return {l: (g / max(1, self.n)).astype(np.float32) for l, g in self.G.items()}


def covs_all(lm, comp, calib):
    with GramAll(lm, comp) as g:
        for w in calib:
            lm.forward_h(w)
    return g.covs()


def ensure_certs(tag, model, comp, lm, calib, k):
    """Build every missing certificate for (tag, model, comp) in one calibration pass."""
    NL = lm.NL
    missing = [l for l in range(NL) if not os.path.exists(cert_path(tag, model, comp, l))]
    if not missing:
        return
    log("certs to build", len(missing), "of", NL)
    dim = B.get_W(lm, 0, comp).shape[0]
    if NL * dim * dim * 8 > 3.0e8:                 # one Gram of every layer is too much
        for l in missing:
            get_cert(tag, model, comp, l, B.get_W(lm, l, comp).copy(),
                     cov_of(lm, comp, l, calib), k)
        return
    cvs = covs_all(lm, comp, calib)
    for l in missing:
        get_cert(tag, model, comp, l, B.get_W(lm, l, comp).copy(), cvs[l], k)
        del cvs[l]
        gc.collect()

# ---------------------------------------------------------------- certificates (cached)
def cert_path(tag, model, comp, l):
    d = os.path.join(CACHE, f"{tag}_{model}_{comp.replace('.', '_')}")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"l{l}.npz")


def build_cert(W, Sh, Shi, k):
    U, s, Vt = B3.svd32_fast(W, k)
    Uw, Sw, Vwh = B3.svd32_fast(Sh @ W, k)
    return dict(U=U, s=s, Vt=Vt, Uw=Uw, Sw=Sw, Vwh=Vwh, Sh=Sh,
                A=(Shi @ Uw).astype(np.float32), P=(Sh @ Uw).astype(np.float32))


def get_cert(tag, model, comp, l, W, cov, k):
    path = cert_path(tag, model, comp, l)
    if os.path.exists(path):
        z = np.load(path)
        return {kk: z[kk] for kk in z.files}
    Sh, Shi = whitener(cov)
    c = build_cert(W, Sh, Shi, k)
    c["W0"] = W
    np.savez(path, **c)
    log("cert cached", comp, l)
    return c


# ---------------------------------------------------------------- operators
def enc_vec(X, axis=0, mode="int8"):
    if mode == "fp32":
        return np.ascontiguousarray(X, np.float32)
    if axis == 1:
        return np.ascontiguousarray(enc_vec(X.T, 0, mode).T, np.float32)
    q, st = B2._q_vec(X, 8 if mode == "int8" else 4)
    return (q * st).astype(np.float32)


def enc_s(s):
    """Sigma is stored fp16 in every certificate format (bp_roundtrip's convention)."""
    return s.astype(np.float16).astype(np.float32)


def op_apply(op, Wt, c, k=K, mode="int8"):
    if op == "topk":
        U = enc_vec(c["U"][:, :k], 0, mode)
        Vt = enc_vec(c["Vt"][:k], 1, mode)
        s = enc_s(c["s"][:k])
        U2, s2, V2t = B3.svd32_fast(Wt, k)
        return (Wt - (U2 * s2) @ V2t + (U * s) @ Vt).astype(np.float32)
    if op == "proj":
        U = enc_vec(c["U"][:, :k], 0, mode)
        Vt = enc_vec(c["Vt"][:k], 1, mode)
        s = enc_s(c["s"][:k])
        blk = U.T @ Wt @ Vt.T
        return (Wt - U @ (blk - np.diag(s).astype(np.float32)) @ Vt).astype(np.float32)
    if op == "white":
        A = enc_vec(c["A"][:, :k], 0, mode)
        P = enc_vec(c["P"][:, :k], 0, mode)
        Vt = enc_vec(c["Vwh"][:k], 1, mode)
        s = enc_s(c["Sw"][:k])
        blk = P.T @ Wt @ Vt.T
        return (Wt - A @ (blk - np.diag(s).astype(np.float32)) @ Vt).astype(np.float32)
    raise ValueError(op)


def op_bytes(op, m, n, k=K):
    """m = input dim, n = output dim, int8 codes + fp16 per-vector scales."""
    if op in ("topk", "proj"):
        return B2.bp_bytes(k, m, n, "int8")
    return (2 * m + n) * k + 2 * 3 * k + 2 * k


def coords(E, c, k=K):
    """in_topk on the plain basis and the whitened share of the output-space error."""
    E64 = E.astype(np.float64)
    tot = float((E64 ** 2).sum())
    M_ = (c["U"][:, :k].T.astype(np.float64) @ E64) @ c["Vt"][:k].T.astype(np.float64)
    out = dict(in_topk=float((M_ ** 2).sum() / max(tot, 1e-30)),
               gain=float((np.diag(M_) ** 2).sum() / max(tot, 1e-30)))
    if "Sh" in c:
        ES = c["Sh"].astype(np.float64) @ E64
        den = float((ES ** 2).sum())
        blk = (c["Uw"][:, :k].T.astype(np.float64) @ ES) @ c["Vwh"][:k].T.astype(np.float64)
        out["in_topk_C"] = float((blk ** 2).sum() / max(den, 1e-30))
        out["out_err"] = den
        del ES, blk, M_
    return out


def out_err(Wh, W0, c):
    E = (Wh - W0).astype(np.float64)
    ES = c["Sh"].astype(np.float64) @ E
    return float((ES ** 2).sum())


# ---------------------------------------------------------------- evaluation sets
def eval_sets(lm, te_frac=0.55, cal_frac=0.26, n_te=8, n_cal=32):
    ids = B.text_ids(lm)
    n = len(ids)
    te = B.windows(ids, n_te, 128, start=int(n * te_frac), stride=997)
    cal = B.windows(ids, n_cal, 128, start=int(n * cal_frac), stride=353)
    return te, cal


# ---------------------------------------------------------------- 1. pairs9
def task_pairs9(model, damages=("w4", "w3g32", "w4a4"), k=K, encs=("int8", "fp32")):
    path = os.path.join(V7, f"ea_pairs9_{model}.json")
    out = jload(path)
    out.setdefault("model", model)
    out.setdefault("rows", {})
    lm = B3.load3(model)
    te, cal = eval_sets(lm)
    if not out.get("clean"):
        out.update(clean=B.eval_text(lm, te),
                   comp=B3.comp_of(lm, "mlp.f2"),
                   comp_shape=list(B.get_W(lm, 0, B3.comp_of(lm, "mlp.f2")).shape))
        jsave(out, path)
    comp, NL = out["comp"], lm.NL
    ensure_certs("pairs9", model, comp, lm, cal, k)
    ce0 = out["clean"]
    for dmg in damages:
        if dmg in out["rows"]:
            continue
        lm2 = B3.load3(model)
        P3.apply_dmg(lm2, dmg)
        ce_d = B.eval_text(lm2, te)
        W0, Wt = {}, {}
        for l in range(NL):
            c = get_cert("pairs9", model, comp, l, None, None, k)
            W0[l] = c["W0"]
            Wt[l] = B.get_W(lm2, l, comp).copy()
            del c
        cw = []
        for l in range(NL):
            c = get_cert("pairs9", model, comp, l, None, None, k)
            cw.append(coords(Wt[l] - W0[l], c, k))
            del c
        eN = [float(np.linalg.norm(Wt[l] - W0[l])) for l in range(NL)]
        row = dict(dmg=dmg, ce_dmg=ce_d, dCE=ce_d - ce0,
                   in_topk=float(np.mean([c["in_topk"] for c in cw])),
                   in_topk_C=float(np.mean([c["in_topk_C"] for c in cw])),
                   gain=float(np.mean([c["gain"] for c in cw])),
                   out_err=float(np.sum([c["out_err"] for c in cw])), arms={})
        for op in OPS:
            dws, oes = [], []
            Wh = {}
            for l in range(NL):
                c = get_cert("pairs9", model, comp, l, None, None, k)
                Wh[l] = op_apply(op, Wt[l], c, k, "int8")
                dws.append(float(np.linalg.norm(Wh[l] - W0[l])))
                oes.append(out_err(Wh[l], W0[l], c))
                del c
                gc.collect()
            a = dict(dw_mean=float(np.mean(dws)), e_mean=float(np.mean(eN)),
                     worse=int(sum(1 for x, y in zip(dws, eN) if x > y + 1e-6)),
                     out_err_ratio=float(np.sum(oes) / max(row["out_err"], 1e-30)),
                     bytes=int(op_bytes(op, *out["comp_shape"])))
            if op == "proj":
                pred = [e * np.sqrt(max(0.0, 1 - c["in_topk"])) for e, c in zip(eN, cw)]
                a["identity_maxrel"] = float(max(abs(x - y) / y for x, y in zip(dws, pred)))
            for l in range(NL):
                B.set_W(lm2, l, comp, Wh[l])
            ce = B.eval_text(lm2, te)
            a.update(ce=ce, dCE=ce - ce_d,
                     rec=(ce_d - ce) / (ce_d - ce0) if abs(ce_d - ce0) > 1e-9 else None)
            for l in range(NL):
                B.set_W(lm2, l, comp, Wt[l])
            del Wh
            gc.collect()
            row["arms"][op] = a
            log("pairs9", model, dmg, op,
                {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in a.items()})
        # fp32 certificates: weight-space numbers only (no extra forward passes)
        for op in OPS:
            dws, oes = [], []
            for l in range(NL):
                c = get_cert("pairs9", model, comp, l, None, None, k)
                Wh = op_apply(op, Wt[l], c, k, "fp32")
                dws.append(float(np.linalg.norm(Wh - W0[l])))
                oes.append(out_err(Wh, W0[l], c))
                del c, Wh
                gc.collect()
            row["arms"][op + "_fp32"] = dict(
                dw_mean=float(np.mean(dws)), worse=int(sum(1 for x, y in zip(dws, eN)
                                                           if x > y + 1e-6)),
                out_err_ratio=float(np.sum(oes) / max(row["out_err"], 1e-30)))
            if op == "proj":
                pred = [e * np.sqrt(max(0.0, 1 - c["in_topk"])) for e, c in zip(eN, cw)]
                row["arms"]["proj_fp32"]["identity_maxrel"] = float(
                    max(abs(x - y) / y for x, y in zip(dws, pred)))
        B3.set_act(None)
        B3.clean_kv(lm2)
        del lm2, W0, Wt
        gc.collect()
        B.M.trim()
        out["rows"][dmg] = row
        jsave(out, path)
        log("saved", dmg)
    del lm
    gc.collect()
    B.M.trim()


# ---------------------------------------------------------------- 2. heldout12
HELD_COMPS = ("attn.o", "attn.q", "mlp.f2")
HELD_DMG = ("q4", "q4sat", "int3_g32", "gaink4")
KGRID = (16, 64, 256)


def held_fns():
    F = P2.dmg_fns()
    F["int3_g32"] = lambda W: B2.quant_group(W, 3, 32)
    F["gaink4"] = lambda W: B.dmg_spec(W, "gaink", 1.0, k=4)
    return F


def task_heldout12(model="distilgpt2", Kgrid=KGRID):
    path = os.path.join(V7, f"ea_heldout12_{model}.json")
    out = jload(path)
    out.setdefault("model", model)
    out.setdefault("rows", {})
    lm = B3.load3(model)
    te, cal = eval_sets(lm)
    if not out.get("clean"):
        out["clean"] = B.eval_text(lm, te)
        jsave(out, path)
    NL = lm.NL
    F = held_fns()
    for comp in HELD_COMPS:
        ensure_certs("held12", model, comp, lm, cal, max(Kgrid))
        for dmg in HELD_DMG:
            tag = f"{comp}|{dmg}"
            if tag in out["rows"]:
                continue
            d = {}
            for l in range(NL):
                c = get_cert("held12", model, comp, l, None, None, max(Kgrid))
                d[l] = F[dmg](c["W0"])
                del c
            for l in range(NL):
                B.set_W(lm, l, comp, d[l])
            ce_d = B.eval_text(lm, te)
            row = dict(comp=comp, dmg=dmg, ce_dmg=ce_d, items=[])
            for kk in Kgrid:
                cw = []
                for l in range(NL):
                    c = get_cert("held12", model, comp, l, None, None, max(Kgrid))
                    cw.append(coords(d[l] - c["W0"], c, kk))
                    del c
                it = dict(K=kk,
                          in_topk=float(np.mean([c["in_topk"] for c in cw])),
                          in_topk_C=float(np.mean([c["in_topk_C"] for c in cw])),
                          gain=float(np.mean([c["gain"] for c in cw])))
                for op in OPS:
                    for l in range(NL):
                        c = get_cert("held12", model, comp, l, None, None, max(Kgrid))
                        B.set_W(lm, l, comp, op_apply(op, d[l], c, kk, "int8"))
                        del c
                    ce = B.eval_text(lm, te)
                    it[op] = dict(ce=ce,
                                  rec=(ce_d - ce) / (ce_d - out["clean"])
                                  if abs(ce_d - out["clean"]) > 1e-9 else None)
                for l in range(NL):
                    B.set_W(lm, l, comp, d[l])
                row["items"].append(it)
            out["rows"][tag] = row
            jsave(out, path)
            log("heldout", tag, round(ce_d, 3),
                [(it["K"], {op: (None if it[op]["rec"] is None else round(it[op]["rec"], 3))
                            for op in OPS}) for it in row["items"]])
    del lm
    gc.collect()
    B.M.trim()


# ---------------------------------------------------------------- 3. ledger84
LED_COMPS = ("mlp.f1", "mlp.f2")
LED_DMG = ("ablate", "q4", "q4sat", "prune50", "bitflip128", "gain50",
           "spec_dir", "spec_gain")
LED_KS = (1, 2, 4, 8, 16, 32, 64)
P1DAM = {
    "ablate": lambda W: np.zeros_like(W),
    "q4": lambda W: B.dmg_q4(W),
    "q4sat": lambda W: B.dmg_q4(W, 0.5),
    "prune50": lambda W: B.dmg_prune(W, 0.5),
    "bitflip128": lambda W: B.dmg_bitflip(W, 128, 4.0),
    "gain50": lambda W: B.dmg_gain(W, 0, 50.0),
    "spec_dir": lambda W: B.dmg_spec(W, "dir", 3.0),
    "spec_gain": lambda W: B.dmg_spec(W, "gain", 3.0),
}


def task_ledger84(model="distilgpt2", Kmax=384):
    path = os.path.join(V7, f"ea_ledger84_{model}.json")
    out = jload(path)
    out.setdefault("model", model)
    out.setdefault("rows", {})
    lm = B3.load3(model)
    te, cal = eval_sets(lm)
    if not out.get("clean"):
        out["clean"] = B.eval_text(lm, te)
        jsave(out, path)
    NL = lm.NL
    for comp in LED_COMPS:
        ensure_certs("ledger84", model, comp, lm, cal, Kmax)
        for dmg in LED_DMG:
            tag = f"{comp}|{dmg}"
            if tag in out["rows"]:
                continue
            d = {}
            for l in range(NL):
                c = np.load(cert_path("ledger84", model, comp, l))
                d[l] = P1DAM[dmg](c["W0"])
                del c
            for l in range(NL):
                B.set_W(lm, l, comp, d[l])
            ce_d = B.eval_text(lm, te)
            row = dict(comp=comp, dmg=dmg, ce_dmg=ce_d, items=[])
            for kk in LED_KS:
                cw = []
                for l in range(NL):
                    c = np.load(cert_path("ledger84", model, comp, l))
                    cw.append(coords(d[l] - c["W0"], c, kk))
                    del c
                it = dict(K=kk,
                          in_topk=float(np.mean([c["in_topk"] for c in cw])),
                          in_topk_C=float(np.mean([c["in_topk_C"] for c in cw])),
                          gain=float(np.mean([c["gain"] for c in cw])))
                for op in OPS:
                    for l in range(NL):
                        c = np.load(cert_path("ledger84", model, comp, l))
                        B.set_W(lm, l, comp, op_apply(op, d[l], c, kk, "int8"))
                        del c
                    ce = B.eval_text(lm, te)
                    it[op] = dict(ce=ce,
                                  rec=(ce_d - ce) / (ce_d - out["clean"])
                                  if abs(ce_d - out["clean"]) > 1e-9 else None)
                for l in range(NL):
                    B.set_W(lm, l, comp, d[l])
                row["items"].append(it)
            out["rows"][tag] = row
            jsave(out, path)
            log("ledger", tag, round(ce_d, 3),
                [(it["K"], {op: (None if it[op]["rec"] is None else round(it[op]["rec"], 3))
                            for op in OPS}) for it in row["items"]])
        gc.collect()
        B.M.trim()
    del lm


# ---------------------------------------------------------------- 4. table1 (seeded)
T1_DMG = ("w4a4", "w3a4", "w3g32", "w4a4_pt", "w4a4_ln4")


def task_table1(model="distilgpt2", seeds=(0, 1, 2), k=K):
    import pilot04_v3 as P4
    path = os.path.join(V7, f"ea_table1_{model}.json")
    out = jload(path)
    out.setdefault("rows", {})
    for si in seeds:
        s = P4.SEEDS[si]
        D = P4.setup_seed(model, s)
        for dmg in T1_DMG:
            tag = f"{si}|{dmg}"
            if tag in out["rows"]:
                continue
            lm = B3.load3(model)
            comp = B3.comp_of(lm, "mlp.f2")
            NL = lm.NL
            ce0 = B.eval_text(lm, D["te"])
            ensure_certs(f"t1_s{si}", model, comp, lm, D["tr"], k)
            P3.apply_dmg(lm, dmg)
            ce_d = B.eval_text(lm, D["te"])
            d = {l: B.get_W(lm, l, comp).copy() for l in range(NL)}
            row = dict(seed=si, dmg=dmg, clean=ce0, ce_dmg=ce_d, dCE=ce_d - ce0, arms={})
            for op in ("white", "proj"):
                for l in range(NL):
                    c = get_cert(f"t1_s{si}", model, comp, l, None, None, k)
                    B.set_W(lm, l, comp, op_apply(op, d[l], c, k, "int8"))
                    del c
                ce = B.eval_text(lm, D["te"])
                for l in range(NL):
                    B.set_W(lm, l, comp, d[l])
                row["arms"][op] = dict(ce=ce,
                                       rec=(ce_d - ce) / (ce_d - ce0) if abs(ce_d - ce0) > 1e-9 else None,
                                       bytes=int(op_bytes(op, *d[0].shape)))
            B3.set_act(None)
            B3.clean_kv(lm)
            del lm, d
            gc.collect()
            B.M.trim()
            out["rows"][tag] = row
            jsave(out, path)
            log("t1", tag, round(ce_d, 3),
                {op: (None if row["arms"][op]["rec"] is None else round(row["arms"][op]["rec"], 3))
                 for op in row["arms"]})


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--model", default="distilgpt2")
    a = ap.parse_args()
    if a.task == "pairs9":
        task_pairs9(a.model)
    elif a.task == "heldout12":
        task_heldout12(a.model)
    elif a.task == "ledger84":
        task_ledger84(a.model)
    elif a.task == "table1":
        task_table1(a.model)
    else:
        raise SystemExit(a.task)


if __name__ == "__main__":
    main()
