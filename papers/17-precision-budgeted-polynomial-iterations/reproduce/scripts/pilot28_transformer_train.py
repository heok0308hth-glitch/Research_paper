#!/usr/bin/env python3
"""
Pilot 28 - a real causal Transformer language model, trained on a CPU, under the
low-precision polar kernel of pilots 1-27.

Pilots 8 and 21 put the kernel inside an MLP (digits, diabetes).  The remaining objection
(A1) is that a loss that does not move on a 64-wide MLP says little about a sequence model,
and nothing about the layer-to-layer structure the certificate predicts: attention matrices
and feed-forward matrices have different momentum spectra, so the same bit budget should not
cost them the same.  This script is the smallest honest test of that on this machine: a
pre-norm decoder-only Transformer (4 layers, d_model = 128, 4 heads, SwiGLU, tied head,
0.80M parameters) trained character-level on Tiny Shakespeare, with Muon on every 2-D body
weight and AdamW on the rest.

Measured, per condition and seed: the validation loss/perplexity curve, the final reach and
the divergence rate; per sampled Muon call the precision-only inexactness
delta = ||X_mode - X_fp32,same K||_F / ||X_fp32,same K||_F (the same step count in fp32, so
delta isolates rounding from truncation, unlike the LMO error of Shulgin et al. 2025 which
also carries E_K); and, from momenta taken off one baseline run, per-matrix spectral
condition number ell = sigma_min/sigma_max, the fraction of directions below the design
window, the prefix ratchet S_pert(K), and the measured window error against the exact SVD
polar factor.

Conditions (K = Newton-Schulz rounds; `clamp` = certified-window clamp of pilot 23 with a
4-iteration warm-started power estimate):

    svd        exact SVD polar factor                     reference, one seed
    ns32       fp32 kernel, K = 6                         the usual Muon kernel
    bf16_101 / bf16_1035 / bf16_clamp                     bf16 cast + steps
    fp16       fp16 (p = 11)                              DMuon's choice
    e4m3_k4 / e4m3_k4_clamp / e4m3_k5                     E4M3, 25/25/30-bit budgets
    e5m2_k4 / e5m2_k4_clamp / e5m2_k5                     E5M2, 20/20/25-bit budgets
    fp4_k4_clamp                                          E2M1, 12-bit budget
    hybrid_k4  bf16 cast + bf16 first step, E5M2 after    the paper's hybrid
    adapt      K = 5 at the higher-ell matrix class, K = 4 at the lower one, so the
               average budget equals e4m3_k4's 25 bits (class from stage `profile`)

Kernel model as in pilots 12-27: the state and every intermediate are stored in the format
(p significant bits, round-to-nearest; fp8/fp4 with a per-tensor power-of-two scale,
subnormals and saturation as in pilot 15).  Accumulation is float32 here rather than
float64 - what a real kernel does - which is five orders of magnitude below the
quantisation being measured.  The model itself is float32, so the comparison isolates the
kernel.

Usage
    python3 pilot28_transformer_train.py --stage check      # finite-difference gradcheck
    python3 pilot28_transformer_train.py --stage bench
    python3 pilot28_transformer_train.py --stage profile
    python3 pilot28_transformer_train.py --stage train --workers 1
    python3 pilot28_transformer_train.py --stage analyse
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pilot15_fp8_kernel import qfmt, FMT  # noqa: E402
from pilot7_pert_aware_design import q, pe_coeffs, stats  # noqa: E402

RES = os.path.join(HERE, "pilot28_results.json")
PROF = os.path.join(HERE, "pilot28_profile.json")
CORPUS = os.path.join(HERE, "pilot28_corpus.txt")

# ------------------------------------------------------------------ config
CFG = dict(d=128, nh=4, L=4, d_ff=344, T=32, B=16, eps=1e-5, n_val_batches=6)
STEPS = 600
EVAL_EVERY = 50
SEEDS = (0, 1, 2)
LR_MUON = 0.02
LR_ADAM = 6e-3
MOM = 0.95
ELL0, CUSH = 1e-2, 0.02
WIN_TAU = 0.05                      # the paper's design window: sigma >= 0.05 ||M||_F
C_CERT = 0.142
FMT_P = {"fp32": 24, "bf16": 8, "fp16": 11, "e4m3": 5, "e5m2": 4, "fp4": 2}

MODES = {
    "svd":           dict(kind="svd"),
    "ns32":          dict(kind="pe", K=6, cast="fp32", steps=["fp32"] * 6, safety=1.01),
    "bf16_101":      dict(kind="pe", K=6, cast="bf16", steps=["bf16"] * 6, safety=1.01),
    "bf16_1035":     dict(kind="pe", K=6, cast="bf16", steps=["bf16"] * 6, safety=1.035),
    "bf16_clamp":    dict(kind="pe", K=6, cast="bf16", steps=["bf16"] * 6, safety=1.01,
                          clamp="pi4"),
    "fp16":          dict(kind="pe", K=6, cast="fp16", steps=["fp16"] * 6, safety=1.01),
    "e4m3_k4":       dict(kind="pe", K=4, cast="e4m3", steps=["e4m3"] * 4, safety=1.01),
    "e4m3_k4_clamp": dict(kind="pe", K=4, cast="e4m3", steps=["e4m3"] * 4, safety=1.01,
                          clamp="pi4"),
    "e4m3_k5":       dict(kind="pe", K=5, cast="e4m3", steps=["e4m3"] * 5, safety=1.01),
    "e5m2_k4":       dict(kind="pe", K=4, cast="e5m2", steps=["e5m2"] * 4, safety=1.01),
    "e5m2_k4_clamp": dict(kind="pe", K=4, cast="e5m2", steps=["e5m2"] * 4, safety=1.01,
                          clamp="pi4"),
    "e5m2_k5":       dict(kind="pe", K=5, cast="e5m2", steps=["e5m2"] * 5, safety=1.01),
    "fp4_k4":        dict(kind="pe", K=4, cast="fp4", steps=["fp4"] * 4, safety=1.01),
    "fp4_k4_clamp":  dict(kind="pe", K=4, cast="fp4", steps=["fp4"] * 4, safety=1.01,
                          clamp="pi4"),
    "hybrid_k4":     dict(kind="pe", K=4, cast="bf16", steps=["bf16", "e5m2", "e5m2", "e5m2"],
                          safety=1.035),
    "adapt":         dict(kind="pe", K=4, cast="e4m3", steps=["e4m3"] * 4, safety=1.01,
                          alloc=True),
}
MAT_NAMES = ["Wq", "Wk", "Wv", "Wo", "W1", "W3", "W2"]
ATTN = ("Wq", "Wk", "Wv", "Wo")
FFN = ("W1", "W3", "W2")


# ------------------------------------------------------------------ formats
def quant(x, fmt):
    """Store x in `fmt`; fp8 and fp4 get a per-tensor power-of-two scale."""
    if fmt == "fp32":
        return np.asarray(x, np.float32)
    if fmt == "bf16":
        return q(x, 8).astype(np.float32)
    if fmt == "fp16":
        return q(x, 11).astype(np.float32)
    a = np.asarray(x, float)
    ax = float(np.max(np.abs(a))) if a.size else 0.0
    if not np.isfinite(ax) or ax <= 0.0:
        return a.astype(np.float32)
    if fmt == "fp4":
        s = 2.0 ** np.floor(np.log2(4.8 / ax))
        return (q(a * s, 2) / s).astype(np.float32)
    f = FMT[fmt]
    s = 2.0 ** np.floor(np.log2(0.8 * f["maxv"] / ax))
    return (qfmt(a * s, fmt) / s).astype(np.float32)


def bits_of(spec):
    return sum(FMT_P[f] for f in [spec["cast"]] + list(spec["steps"]))


def fp32_twin(spec):
    """The same design in fp32 - the reference that isolates rounding from truncation."""
    K = spec.get("K", 6)
    return dict(kind="pe", K=K, cast="fp32", steps=["fp32"] * K, safety=spec.get("safety", 1.01))


# ------------------------------------------------------------------ data
def load_corpus():
    txt = open(CORPUS, encoding="utf-8").read()
    chars = sorted(set(txt))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in txt], dtype=np.int64)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


def batch(data, B, T, rs):
    ix = rs.randint(0, len(data) - T - 1, size=B)
    x = np.stack([data[i:i + T] for i in ix])
    y = np.stack([data[i + 1:i + T + 1] for i in ix])
    return x, y


# ------------------------------------------------------------------ model
def init_params(cfg, seed):
    rs = np.random.RandomState(seed)
    d, L, dff, V = cfg["d"], cfg["L"], cfg["d_ff"], cfg["vocab"]
    P = {"emb": (rs.randn(V, d) * 0.02).astype(np.float32),
         "pos": (rs.randn(cfg["T"], d) * 0.02).astype(np.float32)}
    for l in range(L):
        for nm, shape in (("Wq", (d, d)), ("Wk", (d, d)), ("Wv", (d, d)), ("Wo", (d, d)),
                          ("W1", (d, dff)), ("W3", (d, dff)), ("W2", (dff, d))):
            P[f"L{l}.{nm}"] = (rs.randn(*shape) * (0.02 / np.sqrt(2 * L))).astype(np.float32)
        for nm in ("ln1.g", "ln1.b", "ln2.g", "ln2.b"):
            P[f"L{l}.{nm}"] = (np.ones(d, np.float32) if nm.endswith("g")
                               else np.zeros(d, np.float32))
    P["lnf.g"] = np.ones(d, np.float32)
    P["lnf.b"] = np.zeros(d, np.float32)
    return P


def layernorm(x, g, b, eps):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    var = (xc ** 2).mean(-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xh = xc * rstd
    return xh * g + b, (xh, rstd, g)


def layernorm_bwd(dout, cache):
    xh, rstd, g = cache
    dg = (dout * xh).sum(axis=tuple(range(dout.ndim - 1)))
    db = dout.sum(axis=tuple(range(dout.ndim - 1)))
    dxh = dout * g
    dx = rstd * (dxh - dxh.mean(-1, keepdims=True)
                 - xh * (dxh * xh).mean(-1, keepdims=True))
    return dx, dg, db


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def forward(P, idx, cfg):
    B, T = idx.shape
    d, nh, L = cfg["d"], cfg["nh"], cfg["L"]
    hd = d // nh
    x = P["emb"][idx] + P["pos"][:T]
    C = []
    for l in range(L):
        ln1, c1 = layernorm(x, P[f"L{l}.ln1.g"], P[f"L{l}.ln1.b"], cfg["eps"])
        qq = (ln1 @ P[f"L{l}.Wq"]).reshape(B, T, nh, hd).transpose(0, 2, 1, 3).reshape(B * nh, T, hd)
        kk = (ln1 @ P[f"L{l}.Wk"]).reshape(B, T, nh, hd).transpose(0, 2, 1, 3).reshape(B * nh, T, hd)
        vv = (ln1 @ P[f"L{l}.Wv"]).reshape(B, T, nh, hd).transpose(0, 2, 1, 3).reshape(B * nh, T, hd)
        s = (qq @ kk.transpose(0, 2, 1)) / np.sqrt(hd)
        mask = np.triu(np.ones((T, T), bool), 1)
        s = np.where(mask, -1e30, s)
        a = softmax(s)
        o = (a @ vv).reshape(B, nh, T, hd).transpose(0, 2, 1, 3).reshape(B, T, d)
        y = o @ P[f"L{l}.Wo"]
        x = x + y
        ln2, c2 = layernorm(x, P[f"L{l}.ln2.g"], P[f"L{l}.ln2.b"], cfg["eps"])
        a1 = ln2 @ P[f"L{l}.W1"]
        a3 = ln2 @ P[f"L{l}.W3"]
        sig = 1.0 / (1.0 + np.exp(-a1))
        sil = a1 * sig
        h = sil * a3
        y2 = h @ P[f"L{l}.W2"]
        x = x + y2
        C.append(dict(ln1=c1, ln1o=ln1, q=qq, k=kk, v=vv, a=a, o=o, ln2=c2, ln2o=ln2,
                      a1=a1, a3=a3, sil=sil, sig=sig, h=h))
    lnf, cf = layernorm(x, P["lnf.g"], P["lnf.b"], cfg["eps"])
    logits = lnf @ P["emb"].T
    return logits, (C, cf, lnf, idx)


def cross_entropy(logits, y):
    z = logits - logits.max(-1, keepdims=True)
    lse = np.log(np.exp(z).sum(-1, keepdims=True))
    logp = z - lse
    n = y.size
    loss = -logp.reshape(-1, logp.shape[-1])[np.arange(n), y.reshape(-1)].sum() / n
    return float(loss), np.exp(logp)


def backward(P, dlogits, cache, cfg):
    C, cf, lnf, idx = cache
    B, T, d = lnf.shape
    nh, hd, L = cfg["nh"], cfg["d"] // cfg["nh"], cfg["L"]
    G = {}
    G["emb"] = dlogits.reshape(-1, dlogits.shape[-1]).T @ lnf.reshape(-1, d)
    dlf = dlogits @ P["emb"]
    dx, G["lnf.g"], G["lnf.b"] = layernorm_bwd(dlf, cf)
    for l in reversed(range(L)):
        c = C[l]
        G[f"L{l}.W2"] = c["h"].reshape(-1, c["h"].shape[-1]).T @ dx.reshape(-1, d)
        dh = dx @ P[f"L{l}.W2"].T
        da1 = dh * c["a3"] * (c["sig"] * (1 + c["a1"] * (1 - c["sig"])))
        da3 = dh * c["sil"]
        G[f"L{l}.W1"] = c["ln2o"].reshape(-1, d).T @ da1.reshape(-1, da1.shape[-1])
        G[f"L{l}.W3"] = c["ln2o"].reshape(-1, d).T @ da3.reshape(-1, da3.shape[-1])
        dln2 = da1 @ P[f"L{l}.W1"].T + da3 @ P[f"L{l}.W3"].T
        dx2, G[f"L{l}.ln2.g"], G[f"L{l}.ln2.b"] = layernorm_bwd(dln2, c["ln2"])
        dx = dx + dx2
        G[f"L{l}.Wo"] = c["o"].reshape(-1, d).T @ dx.reshape(-1, d)
        do = (dx @ P[f"L{l}.Wo"].T).reshape(B, T, nh, hd).transpose(0, 2, 1, 3).reshape(B * nh, T, hd)
        a, v, qq, kk = c["a"], c["v"], c["q"], c["k"]
        dv = a.transpose(0, 2, 1) @ do
        da = do @ v.transpose(0, 2, 1)
        ds = a * (da - (da * a).sum(-1, keepdims=True))
        sc = 1.0 / np.sqrt(hd)
        dq = (ds @ kk) * sc
        dk = (ds.transpose(0, 2, 1) @ qq) * sc

        def back_btd(z):
            return z.reshape(B, nh, T, hd).transpose(0, 2, 1, 3).reshape(B, T, d)
        dq, dk, dv = back_btd(dq), back_btd(dk), back_btd(dv)
        dln1 = dq @ P[f"L{l}.Wq"].T + dk @ P[f"L{l}.Wk"].T + dv @ P[f"L{l}.Wv"].T
        G[f"L{l}.Wq"] = c["ln1o"].reshape(-1, d).T @ dq.reshape(-1, d)
        G[f"L{l}.Wk"] = c["ln1o"].reshape(-1, d).T @ dk.reshape(-1, d)
        G[f"L{l}.Wv"] = c["ln1o"].reshape(-1, d).T @ dv.reshape(-1, d)
        dx1, G[f"L{l}.ln1.g"], G[f"L{l}.ln1.b"] = layernorm_bwd(dln1, c["ln1"])
        dx = dx + dx1
    np.add.at(G["emb"], idx.reshape(-1), dx.reshape(-1, d))
    G["pos"] = dx.sum(0)
    return G


# ------------------------------------------------------------------ the kernel
def estimate_sigma(X, iters, v):
    """Warm-started power iteration; returns (estimate, vector)."""
    X = np.asarray(X, float)
    if v is None or v.size != X.shape[1]:
        v = np.ones(X.shape[1]) / np.sqrt(X.shape[1])
    for _ in range(iters):
        w = X @ v
        w = w / (np.linalg.norm(w) + 1e-300)
        v = X.T @ w
        v = v / (np.linalg.norm(v) + 1e-300)
    return float(np.linalg.norm(X @ v)), v


def polar_kernel(M, spec, state=None, sink=None):
    """Run the kernel on M; returns (X with the shape of M, info dict)."""
    if spec["kind"] == "svd":
        U, _, Vt = np.linalg.svd(np.asarray(M, float), full_matrices=False)
        return (U @ Vt).astype(np.float32), dict(bits=64, clamps=0, binds=0, shrink=1.0)
    Ms = np.asarray(M, np.float32)
    transposed = Ms.shape[0] > Ms.shape[1]          # keep the Gram <= 128 x 128
    A_ = Ms.T if transposed else Ms
    K = spec["K"]
    co, win = pe_coeffs(ELL0, K, CUSH, spec.get("safety", 1.01))
    nev = float(np.linalg.norm(A_))
    X = quant(A_ / nev, spec["cast"])
    clamps = binds = 0
    shrink = 1.0
    for tt, ((a, b, c), fmt) in enumerate(zip(co, spec["steps"][:K])):
        Ax = X @ X.T
        Bm = quant(b * Ax + c * (Ax @ Ax), fmt)
        X = quant(a * X + Bm @ X, fmt)
        if spec.get("clamp"):
            ub = win[min(tt + 1, len(win) - 1)][1]
            tp, v = estimate_sigma(X, 4, state[0] if state else None)
            if state is not None:
                state[0] = v
            clamps += 1
            if sink is not None:
                sink.append((tt, float(tp / ub)))
            if tp > ub:
                binds += 1
                shrink *= ub / tp
                X = (X * (ub / tp)).astype(np.float32)
    Y = X.T if transposed else X
    return Y.astype(np.float32), dict(bits=bits_of(spec), clamps=clamps, binds=binds,
                                      shrink=shrink)


def alloc_spec(name, classes):
    """The adaptive rule: K = 5 at the higher-ell class, K = 4 at the lower one."""
    if name in classes["high"]:
        return dict(kind="pe", K=5, cast="e4m3", steps=["e4m3"] * 5, safety=1.01)
    return dict(kind="pe", K=4, cast="e5m2", steps=["e5m2"] * 4, safety=1.01)


def alloc_classes():
    """Read the profile, order the two matrix classes by their median ell."""
    if not os.path.exists(PROF):
        raise SystemExit("run --stage profile first: the adaptive rule reads its classes")
    with open(PROF) as f:
        prof = json.load(f)
    att, ffn = [], []
    for cp in prof["matrices"].values():
        for key, row in cp.items():
            (att if key.split(".")[1] in ATTN else ffn).append(row["ell"])
    hi = "attn" if np.median(att) > np.median(ffn) else "ffn"
    return {"high": ATTN if hi == "attn" else FFN, "low": FFN if hi == "attn" else ATTN,
            "median_ell": {"attn": float(np.median(att)), "ffn": float(np.median(ffn))},
            "high_class": hi}


# ------------------------------------------------------------------ one training run
def evaluate(P, cfg, val, rs):
    tot = 0.0
    for _ in range(cfg["n_val_batches"]):
        x, y = batch(val, cfg["B"], cfg["T"], rs)
        logits, _ = forward(P, x, cfg)
        l, _ = cross_entropy(logits, y)
        tot += l
    return tot / cfg["n_val_batches"]


def adamw(p, g, m, v, t, lr, wd=0.0, b1=0.9, b2=0.99, eps=1e-8):
    m[...] = b1 * m + (1 - b1) * g
    v[...] = b2 * v + (1 - b2) * g * g
    mh = m / (1 - b1 ** t)
    vh = v / (1 - b2 ** t)
    p -= lr * (mh / (np.sqrt(vh) + eps) + wd * p)


def train_run(mode, seed, cfg=None, steps=STEPS, lr_muon=LR_MUON, record_delta=True,
              eval_every=EVAL_EVERY, div_thr=50.0, window_log=None):
    cfg = dict(cfg or CFG)
    tr, va, V = load_corpus()
    cfg["vocab"] = V
    P = init_params(cfg, 1000 + seed)
    rs = np.random.RandomState(seed)
    spec = MODES[mode]
    classes = alloc_classes() if spec.get("alloc") else None
    mom = {f"L{l}.{nm}": np.zeros_like(P[f"L{l}.{nm}"]) for l in range(cfg["L"]) for nm in MAT_NAMES}
    adam = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in P.items()
            if k not in mom and k != "pos"}
    pos_m = (np.zeros_like(P["pos"]), np.zeros_like(P["pos"]))
    est_state = {f"L{l}.{nm}": [None] for l in range(cfg["L"]) for nm in MAT_NAMES}
    curve, deltas, binds, clamps = [], [], 0, 0
    diverged, div_step = False, None
    muon_calls = 0
    t = -1
    for t in range(steps):
        x, y = batch(tr, cfg["B"], cfg["T"], rs)
        logits, cache = forward(P, x, cfg)
        loss, prob = cross_entropy(logits, y)
        if not np.isfinite(loss) or loss > div_thr:
            diverged, div_step = True, t
            break
        d = prob.reshape(-1, prob.shape[-1]).copy()
        d[np.arange(y.size), y.reshape(-1)] -= 1.0
        d = (d / y.size).reshape(y.shape[0], y.shape[1], -1)
        G = backward(P, d, cache, cfg)
        for l in range(cfg["L"]):
            for nm in MAT_NAMES:
                key = f"L{l}.{nm}"
                g = G[key].astype(np.float32)
                mom[key] = MOM * mom[key] + g
                upd = (g + MOM * mom[key]).astype(np.float32)
                nev = float(np.linalg.norm(upd))
                if not np.isfinite(nev) or nev <= 0:
                    diverged, div_step = True, t
                    break
                sp = spec if not spec.get("alloc") else alloc_spec(nm, classes)
                X, info = polar_kernel(upd / nev, sp, est_state.get(key), window_log)
                muon_calls += 1
                binds += info["binds"]
                clamps += info["clamps"]
                if record_delta and (t % 10 == 0) and l in (0, cfg["L"] - 1) and nm in ("Wq", "W1"):
                    Xe, _ = polar_kernel(upd / nev, fp32_twin(sp))
                    deltas.append(float(np.linalg.norm(X.astype(float) - Xe.astype(float))
                                        / max(np.linalg.norm(Xe.astype(float)), 1e-30)))
                step_lr = lr_muon * 0.2 * np.sqrt(max(P[key].shape))
                P[key] = (P[key] - step_lr * X).astype(np.float32)
            if diverged:
                break
        if diverged:
            break
        for k in adam:
            adamw(P[k], G[k], adam[k][0], adam[k][1], t + 1, LR_ADAM)
        adamw(P["pos"], G["pos"], pos_m[0], pos_m[1], t + 1, LR_ADAM)
        if any(not np.all(np.isfinite(P[k])) for k in P):
            diverged, div_step = True, t
            break
        if eval_every and ((t + 1) % eval_every == 0 or t == steps - 1):
            vl = evaluate(P, cfg, va, np.random.RandomState(10000 + t))
            curve.append([t + 1, vl])
    vl = float(curve[-1][1]) if curve else float("nan")
    out = dict(mode=mode, seed=seed,
               cfg={k: cfg[k] for k in ("d", "nh", "L", "d_ff", "T", "B")},
               steps_run=(div_step if diverged else t + 1), finished=not diverged,
               div_step=div_step, val_curve=curve, final_val_loss=vl,
               final_val_ppl=float(np.exp(vl)) if np.isfinite(vl) else None,
               bits=(bits_of(spec) if spec["kind"] == "pe" and not spec.get("alloc")
                     else ("mixed" if spec.get("alloc") else 64)),
               muon_calls=muon_calls, clamp_binds=binds, clamps=clamps,
               delta_mean=float(np.mean(deltas)) if deltas else None,
               delta_max=float(np.max(deltas)) if deltas else None, delta_n=len(deltas))
    if window_log is not None and window_log:
        per = {}
        for tt, ratio in window_log:
            d = per.setdefault(tt, [])
            d.append(ratio)
        out["window"] = {str(tt): dict(n=len(v), median=float(np.median(v)),
                                       max=float(np.max(v)),
                                       frac_gt_101=float(np.mean(np.array(v) > 1.01)),
                                       frac_gt_11=float(np.mean(np.array(v) > 1.1)))
                         for tt, v in sorted(per.items())}
    if spec.get("alloc"):
        out["alloc"] = {"high": classes["high"], "median_ell": classes["median_ell"],
                        "high_bits": 30, "low_bits": 20, "mean_bits": 25.0}
    return out


# ------------------------------------------------------------------ stages
def stage_check():
    """Finite-difference gradient check on a tiny configuration (float64)."""
    cfg = dict(d=16, nh=2, L=1, d_ff=24, T=6, B=2, eps=1e-5, vocab=11, n_val_batches=1)
    P = {k: v.astype(np.float64) for k, v in init_params(cfg, 3).items()}
    rs = np.random.RandomState(0)
    x = rs.randint(0, 11, size=(cfg["B"], cfg["T"]))
    y = rs.randint(0, 11, size=(cfg["B"], cfg["T"]))
    logits, cache = forward(P, x, cfg)
    loss, prob = cross_entropy(logits, y)
    d = prob.reshape(-1, prob.shape[-1]).copy()
    d[np.arange(y.size), y.reshape(-1)] -= 1.0
    d = (d / y.size).reshape(y.shape[0], y.shape[1], -1)
    G = backward(P, d, cache, cfg)
    print(f"loss {loss:.6f}   finite-difference gradient check (relative error)")
    worst = 0.0
    for k in sorted(G):
        num = np.zeros_like(P[k])
        flat = P[k].reshape(-1)
        for i in range(min(flat.size, 12)):
            idx = np.unravel_index(i, P[k].shape)
            o = P[k][idx]
            h = 1e-5
            P[k][idx] = o + h
            lp, _ = cross_entropy(forward(P, x, cfg)[0], y)
            P[k][idx] = o - h
            lm, _ = cross_entropy(forward(P, x, cfg)[0], y)
            P[k][idx] = o
            num[idx] = (lp - lm) / (2 * h)
        an = G[k].reshape(-1)[:12]
        nu = num.reshape(-1)[:12]
        den = max(1e-8, np.abs(an).max() + np.abs(nu).max())
        rel = float(np.abs(an - nu).max() / den)
        worst = max(worst, rel)
        print(f"  {k:>12}: rel err {rel:.2e}")
    print(f"worst relative error {worst:.2e}  ({'OK' if worst < 1e-5 else 'FAIL'})")
    return worst


def stage_bench():
    tr, va, V = load_corpus()
    cfg = dict(CFG)
    cfg["vocab"] = V
    P = init_params(cfg, 0)
    rs = np.random.RandomState(0)
    x, y = batch(tr, cfg["B"], cfg["T"], rs)
    for _ in range(2):
        logits, cache = forward(P, x, cfg)
    t0 = time.perf_counter()
    for _ in range(3):
        logits, cache = forward(P, x, cfg)
    tf = (time.perf_counter() - t0) / 3
    loss, prob = cross_entropy(logits, y)
    d = prob.reshape(-1, prob.shape[-1]).copy()
    d[np.arange(y.size), y.reshape(-1)] -= 1.0
    d = (d / y.size).reshape(y.shape[0], y.shape[1], -1)
    t0 = time.perf_counter()
    for _ in range(3):
        G = backward(P, d, cache, cfg)
    tb = (time.perf_counter() - t0) / 3
    n_par = sum(P[k].size for k in P)
    body = sum(P[f"L{l}.{nm}"].size for l in range(cfg["L"]) for nm in MAT_NAMES)
    print(f"config {cfg}")
    print(f"parameters {n_par / 1e6:.3f}M  (Muon body {body / 1e6:.3f}M)  "
          f"tokens/step {cfg['B'] * cfg['T']}")
    print(f"forward {tf * 1e3:.1f} ms   backward {tb * 1e3:.1f} ms")
    for mode in ("ns32", "bf16_101", "e5m2_k4", "e4m3_k4", "svd"):
        t0 = time.perf_counter()
        r = train_run(mode, 0, cfg=cfg, steps=6, eval_every=0)
        dt = (time.perf_counter() - t0) / max(1, r["steps_run"])
        print(f"  {mode:>10}: {dt * 1e3:7.1f} ms/step  -> {STEPS} steps = "
              f"{dt * STEPS / 60:.1f} min")
    for K in (4, 5, 6):
        co, _ = pe_coeffs(ELL0, K, CUSH, 1.01)
        EK, sp, st = stats(co, np.linspace(ELL0, 1, 800))
        print(f"  K={K}: E_K {EK:.2e}  S_pert {sp:.2f}  S(K) {st:.2e}")


def stage_profile(cfg=None, steps=300, seed=0, modes=None):
    """Per-matrix ell, S_pert and measured error on real Transformer momenta."""
    cfg = dict(cfg or CFG)
    tr, va, V = load_corpus()
    cfg["vocab"] = V
    P = init_params(cfg, 1000 + seed)
    rs = np.random.RandomState(seed)
    spec = MODES["ns32"]
    snaps = {150, 300}
    out = {"cfg": {k: cfg[k] for k in ("d", "nh", "L", "d_ff", "T", "B")}, "seed": seed,
           "steps": steps, "checkpoints": sorted(snaps), "window": [ELL0, WIN_TAU],
           "matrices": {}, "modes": list(modes or MODES)}
    mom = {f"L{l}.{nm}": np.zeros_like(P[f"L{l}.{nm}"]) for l in range(cfg["L"]) for nm in MAT_NAMES}
    adam = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in P.items()
            if k not in mom and k != "pos"}
    pos_m = (np.zeros_like(P["pos"]), np.zeros_like(P["pos"]))
    for t in range(steps):
        x, y = batch(tr, cfg["B"], cfg["T"], rs)
        logits, cache = forward(P, x, cfg)
        loss, prob = cross_entropy(logits, y)
        d = prob.reshape(-1, prob.shape[-1]).copy()
        d[np.arange(y.size), y.reshape(-1)] -= 1.0
        d = (d / y.size).reshape(y.shape[0], y.shape[1], -1)
        G = backward(P, d, cache, cfg)
        for l in range(cfg["L"]):
            for nm in MAT_NAMES:
                key = f"L{l}.{nm}"
                g = G[key].astype(np.float32)
                mom[key] = MOM * mom[key] + g
                upd = (g + MOM * mom[key]).astype(np.float32)
                if (t + 1) in snaps:
                    M = np.asarray(upd, float) / float(np.linalg.norm(upd))
                    U, S, Vt = np.linalg.svd(M, full_matrices=False)
                    ref = U @ Vt
                    w = S >= WIN_TAU * S[0]
                    row = dict(shape=list(M.shape), ell=float(S[-1] / S[0]),
                               sigma_max=float(S[0] * np.linalg.norm(upd)),
                               frac_below_ell0=float(np.mean(S < ELL0 * S[0])),
                               frac_in_window=float(np.mean(w)),
                               S_pert=None, E_K=None, err_window={}, err_total={},
                               delta={})
                    for md, sspec in MODES.items():
                        if sspec["kind"] != "pe":
                            continue
                        if modes and md not in modes:
                            continue
                        X, info = polar_kernel(M, sspec, [None])
                        Xf, _ = polar_kernel(M, fp32_twin(sspec))
                        Xw = X.astype(float)
                        sub = U[:, w].T @ Xw @ Vt.T[:, w]
                        row["err_window"][md] = float(np.linalg.norm(sub - np.eye(w.sum()), 2))
                        row["err_total"][md] = float(np.linalg.norm(Xw - ref, 2))
                        row["delta"][md] = float(np.linalg.norm(Xw - Xf.astype(float))
                                                 / max(np.linalg.norm(Xf.astype(float)), 1e-30))
                    co, _ = pe_coeffs(ELL0, 6, CUSH, 1.01)
                    _, sp, _ = stats(co, np.maximum(np.linspace(ELL0, 1, 600), row["ell"]))
                    row["S_pert"] = sp
                    row["E_K"] = stats(co, np.linspace(ELL0, 1, 800))[0]
                    out["matrices"].setdefault(f"step{t + 1}", {})[key] = row
                nev = float(np.linalg.norm(upd))
                X, _ = polar_kernel(upd / nev, spec)
                step_lr = LR_MUON * 0.2 * np.sqrt(max(P[key].shape))
                P[key] = (P[key] - step_lr * X).astype(np.float32)
        for k in adam:
            adamw(P[k], G[k], adam[k][0], adam[k][1], t + 1, LR_ADAM)
        adamw(P["pos"], G["pos"], pos_m[0], pos_m[1], t + 1, LR_ADAM)
        if (t + 1) % 100 == 0:
            print(f"  step {t + 1} loss {loss:.4f} "
                  f"val {evaluate(P, cfg, va, np.random.RandomState(3)):.4f}", flush=True)
    with open(PROF, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", PROF)


def load_res():
    if os.path.exists(RES):
        with open(RES) as f:
            return json.load(f)
    return {"runs": {}, "timing": {}}


def summarise(runs):
    out = {}
    for md in MODES:
        rows = [runs[k] for k in runs if runs[k]["mode"] == md]
        if not rows:
            continue
        rows.sort(key=lambda r: r["seed"])
        vl = np.array([r["final_val_loss"] for r in rows], float)
        out[md] = dict(runs=len(rows), diverged=sum(not r["finished"] for r in rows),
                       bits=rows[0]["bits"],
                       val_mean=float(np.mean(vl)), val_sd=float(np.std(vl, ddof=0)),
                       val_min=float(np.min(vl)), val_max=float(np.max(vl)),
                       ppl_mean=float(np.exp(np.mean(vl))),
                       steps_mean=float(np.mean([r["steps_run"] for r in rows])),
                       delta_med=(float(np.median([r["delta_mean"] for r in rows
                                                   if r["delta_mean"]]))
                                  if any(r["delta_mean"] for r in rows) else None),
                       binds=sum(r["clamp_binds"] for r in rows),
                       seeds_div=[r["seed"] for r in rows if not r["finished"]],
                       per_seed=[{"seed": r["seed"], "val": r["final_val_loss"],
                                  "steps": r["steps_run"]} for r in rows])
    return out


def save_res(R):
    R["summary"] = summarise(R["runs"])
    tmp = RES + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=1, sort_keys=True)
    os.replace(tmp, RES)


def _work(a):
    return train_run(*a)


def stage_train(modes, seeds, workers, steps):
    R = load_res()
    todo = [(md, sd) for md in modes for sd in seeds if f"{md}_s{sd}" not in R["runs"]]
    print(f"runs to do: {len(todo)}  (workers {workers}, steps {steps})", flush=True)
    if not todo:
        return R
    if workers <= 1:
        for md, sd in todo:
            r = train_run(md, sd, steps=steps)
            R["runs"][f"{md}_s{sd}"] = r
            print(f"  {md:>14} s{sd}  {'OK ' if r['finished'] else 'DIV'} "
                  f"steps {r['steps_run']:4d}  val {r['final_val_loss']:.4f}  "
                  f"delta {(r['delta_mean'] or 0):.2e}", flush=True)
            save_res(R)
    else:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            for r in pool.imap_unordered(_work, [(md, sd, None, steps) for md, sd in todo]):
                R["runs"][f"{r['mode']}_s{r['seed']}"] = r
                print(f"  {r['mode']:>14} s{r['seed']}  {'OK ' if r['finished'] else 'DIV'} "
                      f"steps {r['steps_run']:4d}  val {r['final_val_loss']:.4f}  "
                      f"delta {(r['delta_mean'] or 0):.2e}", flush=True)
                save_res(R)
    R["design"] = {"steps": steps, "seeds": list(seeds), "modes": MODES,
                   "cfg": {k: CFG[k] for k in ("d", "nh", "L", "d_ff", "T", "B")},
                   "lr_muon": LR_MUON, "lr_adam": LR_ADAM, "momentum": MOM,
                   "window": [ELL0, CUSH], "win_tau": WIN_TAU, "cert_constant": C_CERT,
                   "corpus": os.path.basename(CORPUS),
                   "divergence": "training loss above 50, or a non-finite weight at any point",
                   "delta": "||X_mode - X_fp32,same K||_F / ||X_fp32,same K||_F on the "
                            "momentum of (layer 0, layer L-1) x (Wq, W1), every 10th step",
                   "python": sys.version.split()[0], "numpy": np.__version__}
    save_res(R)
    return R


def stage_analyse():
    R = load_res()
    save_res(R)
    S = R["summary"]
    base = S.get("ns32")
    print(f"{'mode':>15} {'bits':>5} {'div':>4} {'val mean':>9} {'sd':>7} {'ppl':>7} "
          f"{'delta':>9} {'binds':>7}")
    for md, s in sorted(S.items(), key=lambda kv: kv[1]["val_mean"]):
        print(f"{md:>15} {str(s['bits']):>5} {s['diverged']:4d} {s['val_mean']:9.4f} "
              f"{s['val_sd']:7.4f} {s['ppl_mean']:7.3f} {(s['delta_med'] or 0):9.2e} "
              f"{s['binds']:7d}"
              + (f"   {100 * (s['val_mean'] / base['val_mean'] - 1):+.2f}% vs ns32"
                 if base and md != "ns32" else ""))
    return S


def stage_stats():
    """Paired per-seed comparison against ns32, and the certificate check on delta."""
    R = load_res()
    runs = R["runs"]
    S = summarise(runs)
    base = {r["seed"]: r["final_val_loss"] for r in runs.values() if r["mode"] == "ns32"}
    out = {"per_mode": {}}
    for md, s in S.items():
        rows = {r["seed"]: r for r in runs.values() if r["mode"] == md}
        diffs = [rows[sd]["final_val_loss"] - base[sd] for sd in sorted(rows) if sd in base]
        u = None
        rec = dict(bits=s["bits"], val_mean=s["val_mean"], val_sd=s["val_sd"],
                   val_min=s["val_min"], val_max=s["val_max"],
                   collapse=int(sum(r["final_val_loss"] >= 3.0 for r in rows.values())),
                   paired_diff_mean=float(np.mean(diffs)) if diffs else None,
                   paired_diff_sd=float(np.std(diffs, ddof=1)) if len(diffs) > 1 else None,
                   delta=s["delta_med"])
        spec = MODES[md]
        if spec["kind"] == "pe" and not spec.get("alloc"):
            u = 2.0 ** -FMT_P[spec["cast"]]
            pred = C_CERT * u * 76.93
            rec["u_cast"] = u
            rec["predicted_floor"] = pred
            rec["delta_over_pred"] = (s["delta_med"] / pred) if s["delta_med"] else None
        out["per_mode"][md] = rec
    # rank correlation between bits spent and validation loss, over the non-reference modes
    lo = [(v["bits"], v["val_mean"]) for k, v in out["per_mode"].items()
          if k not in ("ns32", "svd", "adapt")]
    b = np.array([x[0] for x in lo], float)
    v = np.array([x[1] for x in lo], float)
    rb = np.argsort(np.argsort(b)).astype(float)
    rv = np.argsort(np.argsort(v)).astype(float)
    out["spearman_bits_val"] = float(np.corrcoef(rb, rv)[0, 1])
    out["val_span"] = [float(v.min()), float(v.max())]
    out["val_span_pct"] = float(100 * (v.max() / v.min() - 1))
    R["analysis"] = out
    save_res(R)
    print(json.dumps(out, indent=1))
    return out


def stage_window(steps=120, seed=0):
    """How close the state sits to the certified edge, per round, in a real LM run."""
    R = load_res()
    out = {}
    for md in ("bf16_clamp", "e4m3_k4_clamp", "e5m2_k4_clamp", "fp4_k4_clamp"):
        sink = []
        r = train_run(md, seed, steps=steps, eval_every=0, record_delta=False, window_log=sink)
        out[md] = dict(steps=steps, seed=seed, binds=r["clamp_binds"],
                       clamps=r["clamps"], rounds=r["window"])
        print(f"  {md:>14} binds {r['clamp_binds']}"
              + "".join(f" | r{int(tt) + 1} med {v['median']:.4f} "
                        f">1.01 {100 * v['frac_gt_101']:5.1f}%"
                        for tt, v in sorted(out[md]["rounds"].items())), flush=True)
    R["window_census"] = out
    save_res(R)
    print("wrote", RES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="train")
    ap.add_argument("--modes", default="")
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    if a.stage == "check":
        stage_check(); return
    if a.stage == "bench":
        stage_bench(); return
    if a.stage == "profile":
        stage_profile(steps=a.steps); return
    if a.stage == "analyse":
        stage_analyse(); return
    if a.stage == "stats":
        stage_stats(); return
    if a.stage == "window":
        stage_window(steps=a.steps); return
    modes = a.modes.split(",") if a.modes else list(MODES)
    lo, hi = (int(v) for v in a.seeds.split("-"))
    stage_train(modes, tuple(range(lo, hi + 1)), a.workers, a.steps)


if __name__ == "__main__":
    main()
