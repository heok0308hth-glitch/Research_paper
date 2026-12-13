"""bio_lib2.py -- pilot02 primitives added on top of bio_lib.py.

What is new here (all numpy CPU, no autograd, no labels, no reference weights in any heal):

  * realistic PTQ damage: groupwise symmetric INT4/INT3 (group sizes 128/32) and an
    AWQ-style activation-scaled INT4 (per-input-channel scale from the clean forward),
    on weight matrices, on `wte`, and on LayerNorm gains,
  * blueprint codecs: fp32 / int8 / int4 (per-vector scales) with exact byte counts,
    plus a shared-across-layers basis,
  * `capture`: per-component input statistics of the clean forward (for AWQ),
  * `Cache` / `FastPatch`: the paper-19 free-gradient readout patch with the last-block
    output z0 = hn . wte^T cached, so a step never touches the transformer, plus an
    output-size (|dz|) tolerance gate.

Memory note: the sandbox has RLIMIT_DATA ~ 2GB.  A cached z0 is T x 50257 x 4B = 25.7MB
per 128-token window, so caches are kept per context and dropped explicitly.
"""
import os
import sys
import time

import numpy as np

import bio_lib as B

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "paper-20-phase-multiplex"))
import model23 as M  # noqa: E402


# ------------------------------------------------------------------ realistic PTQ damage
def quant_group(W, bits=4, g=128):
    """Groupwise symmetric weight quantization along the INPUT axis (axis 0).

    W: (in, out).  For every output column and every group of `g` input channels,
    step = absmax(group) / (2^(bits-1)-1).  This is the layout GPTQ/AWQ use
    (one scale per (group, output channel)); unlike `bio_lib.dmg_q4` it never mixes
    output channels into a single scale.
    """
    W = np.ascontiguousarray(W, np.float32)
    n, m = W.shape
    qmax = float(2 ** (bits - 1) - 1)
    g = min(int(g), n)
    pad = (-n) % g
    if pad:
        X = np.zeros((n + pad, m), np.float32)
        X[:n] = W
    else:
        X = W
    Xg = X.reshape(-1, g, m)
    a = np.abs(Xg).max(axis=1, keepdims=True)          # (ng, 1, m)
    step = a / qmax
    step[step == 0.0] = 1.0
    Q = np.round(Xg / step) * step
    out = Q.reshape(n + pad, m)[:n]
    return np.ascontiguousarray(out, np.float32)


def capture(lm, ids, comps=("mlp.f1", "mlp.f2", "attn.o")):
    """Per-component, per-layer input-channel statistics of the clean forward.

    Returns {comp: {layer: (sum|x|, count)}} over the given token stream.  Used only by
    the AWQ-style *damage* operator (a quantizer may see activations; the healer may not).
    """
    ids = np.asarray(ids, np.int64)
    T = len(ids)
    h = lm.embed(ids, 0)
    pos = np.arange(T)
    stat = {c: {} for c in comps}
    for l in range(lm.NL):
        b = lm.layers[l]
        a = lm._norm(h, b["n1"])
        q = M._lin(a, b["q"]).reshape(T, lm.NH, lm.DH).transpose(1, 0, 2)
        k = M._lin(a, b["k"]).reshape(T, lm.NKV, lm.DH).transpose(1, 0, 2)
        v = M._lin(a, b["v"]).reshape(T, lm.NKV, lm.DH).transpose(1, 0, 2)
        if lm.theta is not None:
            q = lm._rot(np.ascontiguousarray(q), pos)
            k = lm._rot(np.ascontiguousarray(k), pos)
        kk = np.repeat(k, lm.NREP, axis=0) if lm.NREP != 1 else k
        vv = np.repeat(v, lm.NREP, axis=0) if lm.NREP != 1 else v
        s = (q @ kk.transpose(0, 2, 1)) / np.sqrt(np.float32(lm.DH))
        ok = pos[None, None, :] <= pos[None, :, None]
        s = np.where(ok, s, np.float32(-1e30))
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        att = e / e.sum(-1, keepdims=True)
        del s, e
        o = (att @ vv).transpose(1, 0, 2).reshape(T, lm.NH * lm.DH)
        del att
        if "attn.o" in comps:
            stat["attn.o"][l] = (np.abs(o).sum(0), T)
        h = h + M._lin(o, b["o"])
        m = lm._norm(h, b["n2"])
        if b["act"] == "gelu":
            g = M.gelu_new(M._lin(m, b["f1"]))
            if "mlp.f1" in comps:
                stat["mlp.f1"][l] = (np.abs(m).sum(0), T)
            if "mlp.f2" in comps:
                stat["mlp.f2"][l] = (np.abs(g).sum(0), T)
            h = h + M._lin(g, b["f2"])
        else:
            u = M.silu(M._lin(m, b["gate"])) * M._lin(m, b["up"])
            if "mlp.f1" in comps:
                stat["mlp.f1"][l] = (np.abs(m).sum(0), T)
            if "mlp.f2" in comps:
                stat["mlp.f2"][l] = (np.abs(u).sum(0), T)
            h = h + M._lin(u, b["down"])
    return stat


def awq_scale(stat, alpha=0.5, lo=0.05, hi=20.0):
    """AWQ-style per-input-channel protection scale s_j = (act_j / mean act)^alpha."""
    s = stat[0] / stat[1]
    s = s / max(float(s.mean()), 1e-12)
    s = np.clip(s, 1e-6, None) ** alpha
    return np.clip(s, lo, hi).astype(np.float32)


def quant_awq(W, s, bits=4, g=128):
    """Quantize W*s (input channels scaled by s) then divide the scale back out."""
    Wq = quant_group(W * s[None, :], bits=bits, g=g)
    return (Wq / s[None, :]).astype(np.float32)


def dmg_ln(lm, key, gamma=1.0):
    """Norm gain wound on every block: g <- g*(1+gamma)."""
    out = []
    for l in range(lm.NL):
        g, b = lm.layers[l][key]
        out.append((l, (g * np.float32(1.0 + gamma)).astype(np.float32), b))
    return out


def put_ln(lm, key, entries):
    for l, g, b in entries:
        lm.layers[l][key] = (np.ascontiguousarray(g, np.float32), b)


def snap_ln(lm, key):
    return [(l, lm.layers[l][key][0].copy(), lm.layers[l][key][1]) for l in range(lm.NL)]


# ------------------------------------------------------------------ blueprint codecs
def bp_bytes(K, m, n, mode):
    """Exact storage of a rank-K certified block (U (m,K), sigma (K), Vt (K,n)).

    fp32 : 4*(m+n+1)K
    int8 : (m+n)K code bytes + 2 fp16 per-vector scales (K each side) + fp16 sigma
    int4 : (m+n)K/2 code bytes + the same small metadata
    """
    K, m, n = int(K), int(m), int(n)
    if mode == "fp32":
        return 4 * K * (m + n + 1)
    if mode == "int8":
        return (m + n) * K + 2 * 2 * K + 2 * K
    if mode == "int4":
        return ((m + n) * K + 1) // 2 + 2 * 2 * K + 2 * K
    raise ValueError(mode)


def _q_vec(V, bits):
    """Per-vector symmetric quantization of the columns of V (each column = one axis)."""
    qmax = float(2 ** (bits - 1) - 1)
    a = np.abs(V).max(0, keepdims=True)
    a[a == 0] = 1.0
    step = a / qmax
    q = np.round(V / step).astype(np.float32)
    return q, step.astype(np.float32)


def bp_roundtrip(U, s, Vt, mode="fp32"):
    """Encode + decode a blueprint through a storage format (lossy for int8/int4).

    Returns (U2, s2, Vt2, nbytes).
    """
    m, K = U.shape
    n = Vt.shape[1]
    nb = bp_bytes(K, m, n, mode)
    if mode == "fp32":
        return U.copy(), s.copy(), Vt.copy(), nb
    bits = 8 if mode == "int8" else 4
    qu, su = _q_vec(U, bits)
    qv, sv = _q_vec(Vt.T, bits)
    U2 = qu * su
    Vt2 = (qv * sv).T
    s2 = s.astype(np.float16).astype(np.float32)        # sigma stored fp16
    return (np.ascontiguousarray(U2, np.float32), np.ascontiguousarray(s2, np.float32),
            np.ascontiguousarray(Vt2, np.float32), nb)


# ------------------------------------------------------------------ shared bases
def overlap(Ua, Ub):
    """Normalised subspace overlap ||Ua^T Ub||_F^2 / K  in [0,1]."""
    K = Ua.shape[1]
    G = Ua.T.astype(np.float64) @ Ub.astype(np.float64)
    return float((G * G).sum() / K)


def shared_basis(vecs, K):
    """One K-dim orthonormal basis spanning as much of the union of `vecs` as possible."""
    A = np.concatenate(vecs, axis=1).astype(np.float64)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    return np.ascontiguousarray(U[:, :K], np.float32), S


def shared_component(Uc, s, Vc, Us, Vs):
    """The certified rank-K block re-expressed in shared bases:  Us (Us^T Uc diag(s) Vc^T Vs) Vs^T.

    Everything of the block that falls outside span(Us) x span(Vs) is lost -- that is the
    price of storing one basis instead of six.
    """
    blk = (Uc * s) @ Vc                     # (m,n) certified top-K component (Vc = Vt, (K,n))
    A = (Us.T @ blk) @ Vs                   # (Ks,Ks) coefficients
    return ((Us @ A) @ Vs.T).astype(np.float32)


# ------------------------------------------------------------------ fast readout patch
class Cache:
    """Per-window cache: pre-ln stream, frozen logits z0 = hn . wte^T, targets."""
    __slots__ = ("hn", "z0", "y")

    def __init__(self, hn, z0, y):
        self.hn, self.z0, self.y = hn, z0, y

    def drop(self):
        self.hn = self.z0 = self.y = None


def make_cache(lm, ids_list, store="f32"):
    out = []
    for ids in ids_list:
        ids = np.asarray(ids, np.int64)
        h, _ = lm.forward_h(ids)
        hn = lm._norm(h, lm.lnf).astype(np.float32)
        z0 = (hn @ lm.wte.T).astype(np.float32)
        if store == "f16":
            z0 = z0.astype(np.float16)
        out.append(Cache(hn[:-1].copy(), z0[:-1].copy(), ids[1:].copy()))
        del h, hn, z0
    return out


class FastPatch:
    """z <- z0 + (hn A) C with z0 cached; a step touches only the readout.

    Step cost = 3 GEMMs on the V=50257 axis + one softmax, independent of model depth.
    gate: cap on the per-token output norm ||dz_t||_2 <= cap (None = free).
    """

    def __init__(self, lm, r=8, seed=7, cap=None):
        self.lm = lm
        self.r = r
        self.D = lm.D
        self.V = lm.V
        rng = np.random.default_rng(seed)
        self.A = (rng.standard_normal((self.D, r)) / np.sqrt(self.D)).astype(np.float32)
        self.C = (0.01 * rng.standard_normal((r, self.V))).astype(np.float32)
        self.cap = cap
        self.t = 0

    # ---- inference
    def dz(self, hn):
        return (hn @ self.A) @ self.C

    def gate(self, dz):
        """Per-token factor s_t = min(1, cap/||dz_t||) as a (T,1) column (1.0 = free)."""
        if self.cap is None:
            return 1.0
        n = np.linalg.norm(dz, axis=1)
        return (np.minimum(1.0, self.cap / np.maximum(n, 1e-12))).astype(np.float32)[:, None]

    def logits(self, cache):
        z0 = cache.z0.astype(np.float32) if cache.z0.dtype != np.float32 else cache.z0
        dz = self.dz(cache.hn)
        if self.cap is not None:
            dz = dz * self.gate(dz)
        return z0 + dz

    def ce(self, caches):
        tot, cnt = 0.0, 0
        for c in caches:
            s, n = B.ce_of_logits(self.logits(c), c.y)
            tot += s
            cnt += n
        return tot / cnt

    def dz_stats(self, caches):
        out = []
        for c in caches:
            dz = self.dz(c.hn)
            n = np.linalg.norm(dz, axis=1)
            out.append((float(np.abs(dz).mean()), float(n.mean()), float(np.median(n)),
                        float(n.max()), float(np.abs(c.z0).mean())))
        a = np.array(out)
        return dict(mean_abs=float(a[:, 0].mean()), mean_norm=float(a[:, 1].mean()),
                    med_norm=float(np.median(a[:, 2])), max_norm=float(a[:, 3].max()),
                    mean_abs_z0=float(a[:, 4].mean()))

    # ---- training (delta = p - y only, no backprop through the model)
    def step(self, cache, lr=0.02):
        hn, y = cache.hn, cache.y
        g = (hn @ self.A).astype(np.float32)
        z = g @ self.C                      # (T,V) 새 버퍼
        z += cache.z0                       # z0 는 캐시(고정) — 여기가 유일한 25MB 읽기
        if self.cap is not None:
            dz = z - cache.z0
            z = np.asarray(cache.z0, np.float32) + dz * self.gate(dz)
        T = len(y)
        iy = np.arange(T)
        mx = z.max(-1, keepdims=True)
        zy = z[iy, y]
        z -= mx
        np.exp(z, out=z)
        sm = z.sum(-1, keepdims=True)
        lse = mx[:, 0] + np.log(sm[:, 0])
        nll = float(-np.mean(zy - lse))
        z /= sm
        z[iy, y] -= 1.0                     # delta = p - y  (exact dCE/dz)
        dC = (g.T @ z) / T
        dA = (hn.T @ (z @ self.C.T)) / T
        for P, dP in ((self.C, dC), (self.A, dA)):
            nn = float(np.linalg.norm(dP))
            if nn > 0:
                P -= (lr * dP / nn).astype(np.float32)
        self.t += 1
        return nll


def timeit(fn, n=5):
    t = time.time()
    for _ in range(n):
        fn()
    return (time.time() - t) / n
