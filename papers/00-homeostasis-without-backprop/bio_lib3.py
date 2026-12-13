"""bio_lib3.py -- pilot03 primitives, on top of bio_lib.py / bio_lib2.py.

What is new (still numpy CPU float32, no autograd, no labels, no reference weights):

  * **W4A4** -- weights groupwise INT4/INT3 *and* activations INT4 on every linear
    call (per-token, per-group symmetric, the layout SmoothQuant/AWQ use).  The LM head
    stays in fp32, so an activation wound is injected upstream of the readout only.
  * **KV4/KV3** -- the KV cache entries quantised per (head, token) or per (token) group
    right where a cache would store them, before the attention read.
  * **whole-model damage applicator** (weights + `wte` + optional norm gains) and the
    matching certified snapshots of the norm gains.
  * **stream gate simulator**: a causal window-by-window protocol that decides, using
    only windows already read, whether the free-gradient patch is allowed on the next
    window.  Gates: `none`, `pain` (own CE above a healthy reference), `benefit` (the
    patch would have lowered the CE of the window just read), `pain+benefit`,
    `cusum+benefit` (sequential change detection instead of a fixed threshold).

Everything here is written so that a *gate* is evaluated with the tokens that already
arrived: the model is never told the next token before it predicts it.
"""
import gc
import os
import sys

import numpy as np

import bio_lib as B
import bio_lib2 as B2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "paper-20-phase-multiplex"))
import model23 as M  # noqa: E402


# ------------------------------------------------------------------ activation quant (W4A4)
def quant_act(x, bits=4, g=128):
    """Per-row (token), per-group symmetric quantization of an activation matrix.

    x: (T, in).  One scale per (token, group of `g` input channels) -- the granularity a
    W4A4 kernel uses because activations have one outlier channel per token.
    """
    x = np.asarray(x, np.float32)
    sh = x.shape
    m = sh[-1]
    x2 = x.reshape(-1, m)
    n = x2.shape[0]
    qmax = float(2 ** (bits - 1) - 1)
    g = max(1, min(int(g), m))
    pad = (-m) % g
    if pad:
        x2 = np.concatenate([x2, np.zeros((n, pad), np.float32)], axis=1)
    Xg = x2.reshape(n, -1, g)
    a = np.abs(Xg).max(axis=2, keepdims=True)
    step = a / qmax
    step[step == 0.0] = 1.0
    Q = np.round(Xg / step) * step
    out = Q.reshape(n, -1)[:, :m]
    return np.ascontiguousarray(out.reshape(sh), np.float32)


_ACT = {"bits": None, "g": 128}
_ORIG_LIN = M._lin


def _lin_q(x, wb):
    b = _ACT["bits"]
    if b:
        x = quant_act(x, b, _ACT["g"])
    return _ORIG_LIN(x, wb)


M._lin = _lin_q


def set_act(bits=None, g=128):
    """Arm/disarm activation quantization for every linear call in the model."""
    _ACT["bits"] = bits
    _ACT["g"] = int(g)


def act_on():
    return _ACT["bits"] is not None


# ------------------------------------------------------------------ KV-cache quant
def quant_kv(x, bits=4, g=None):
    """Quantise a KV tensor layout (H, T, DH): one scale per (head, token, group of DH)."""
    x = np.asarray(x, np.float32)
    H, T, DH = x.shape
    g = DH if g is None else max(1, min(int(g), DH))
    pad = (-DH) % g
    y = x.reshape(H, T, -1, g) if pad == 0 else np.concatenate(
        [x, np.zeros((H, T, pad), np.float32)], axis=2).reshape(H, T, -1, g)
    qmax = float(2 ** (bits - 1) - 1)
    a = np.abs(y).max(axis=3, keepdims=True)
    step = a / qmax
    step[step == 0.0] = 1.0
    Q = np.round(y / step) * step
    out = Q.reshape(H, T, -1)[:, :, :DH]
    return np.ascontiguousarray(out, np.float32)


class LM3(B.LM):
    """`bio_lib.LM` + optional KV-cache quantization inside the attention block."""

    kv_bits = None
    kv_g = None

    def _attn(self, h, l, kc, vc, pos_k, qpos, head_scale=None, want_att=False):
        b = self.layers[l]
        a = self._norm(h, b["n1"])
        Tn = a.shape[0]
        q = M._lin(a, b["q"]).reshape(Tn, self.NH, self.DH).transpose(1, 0, 2)
        k = M._lin(a, b["k"]).reshape(Tn, self.NKV, self.DH).transpose(1, 0, 2)
        v = M._lin(a, b["v"]).reshape(Tn, self.NKV, self.DH).transpose(1, 0, 2)
        k = np.ascontiguousarray(k)
        v = np.ascontiguousarray(v)
        q = np.ascontiguousarray(q)
        if self.theta is not None:
            q = self._rot(q, qpos)
            k = self._rot(k, qpos)
        if self.kv_bits:
            # the cache stores what we quantise here; the read is on dequantised values
            k = quant_kv(k, self.kv_bits, self.kv_g)
            v = quant_kv(v, self.kv_bits, self.kv_g)
        if kc is None:
            kk, vv, pk = k, v, qpos
        else:
            kk = np.concatenate([kc, k], axis=1)
            vv = np.concatenate([vc, v], axis=1)
            pk = np.concatenate([pos_k, qpos])
        if self.NREP != 1:
            kk = np.repeat(kk, self.NREP, axis=0)
            vv = np.repeat(vv, self.NREP, axis=0)
        s = (q @ kk.transpose(0, 2, 1)) / np.sqrt(np.float32(self.DH))
        ok = pk[None, None, :] <= qpos[None, :, None]
        s = np.where(ok, s, np.float32(-1e30))
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        att = e / e.sum(-1, keepdims=True)
        del s, e
        o = (att @ vv).transpose(1, 0, 2)
        if head_scale is not None:
            o = o * np.asarray(head_scale, np.float32)[None, :, None]
        o = o.reshape(Tn, self.NH * self.DH)
        h = h + M._lin(o, b["o"])
        m = self._norm(h, b["n2"])
        if b["act"] == "gelu":
            mlp = M._lin(M.gelu_new(M._lin(m, b["f1"])), b["f2"])
        else:
            mlp = M._lin(M.silu(M._lin(m, b["gate"])) * M._lin(m, b["up"]), b["down"])
        h = h + mlp
        return h, (att if want_att else None), k, v


def load3(name="distilgpt2"):
    set_act(None)                      # every fresh model starts unarmed
    lm = B.load(name)
    lm.__class__ = LM3
    lm.kv_bits = None
    lm.kv_g = None
    return lm


# ------------------------------------------------------------------ live streaming
class LiveStream:
    """One continuous stream, read chunk by chunk with a real per-layer KV cache.

    This is what makes the *online* experiment honest: the model keeps a cache, so a
    weight mutation taken between two chunks affects the tokens that follow with the
    context of everything already read -- not an independent 128-token window.
    """

    def __init__(self, lm, ids, chunk=32):
        self.lm = lm
        self.ids = np.asarray(ids, np.int64)
        self.chunk = int(chunk)
        self.pos = 0
        self.caches = [None] * lm.NL

    def next(self):
        a = self.pos
        ids = self.ids[a:a + self.chunk]
        if len(ids) == 0:
            return None
        lm = self.lm
        h = lm.embed(ids, a)
        qpos = a + np.arange(len(ids))
        new = []
        for l in range(lm.NL):
            kc = vc = pk = None
            if self.caches[l] is not None:
                (kc, vc) = self.caches[l]
                pk = np.arange(a)
            h, _, k, v = lm._attn(h, l, kc, vc, pk, qpos)
            new.append((k, v))
        for l in range(lm.NL):
            if self.caches[l] is None:
                self.caches[l] = new[l]
            else:
                self.caches[l] = (np.concatenate([self.caches[l][0], new[l][0]], axis=1),
                                  np.concatenate([self.caches[l][1], new[l][1]], axis=1))
        self.pos += len(ids)
        return a, ids, h

    def cache_bytes(self):
        return sum(c[0].nbytes + c[1].nbytes for c in self.caches if c is not None)


# ------------------------------------------------------------------ component names
ALL_COMPS = ("attn.q", "attn.k", "attn.v", "attn.o", "mlp.f1", "mlp.f2")


def comp_of(lm, comp):
    """Map a GPT-2 component name onto the Llama block (SwiGLU has gate/up/down)."""
    if getattr(lm, "family", "gpt2") == "llama":
        return {"mlp.f2": "mlp.down", "mlp.f1": "mlp.up"}.get(comp, comp)
    return comp


# ------------------------------------------------------------------ whole-model damage
def snap_norm_all(lm):
    """Certified norm setpoints: every n1/n2 gain of every layer + ln_f/norm."""
    out = {"n1": [], "n2": []}
    for l in range(lm.NL):
        for k in ("n1", "n2"):
            g, b = lm.layers[l][k]
            out[k].append((l, g.copy(), b))
    g, b = lm.lnf
    out["lnf"] = (g.copy(), b)
    return out


def put_norm_all(lm, snap):
    for k in ("n1", "n2"):
        for l, g, b in snap[k]:
            lm.layers[l][k] = (np.ascontiguousarray(g, np.float32), b)
    lm.lnf = (np.ascontiguousarray(snap["lnf"][0], np.float32), snap["lnf"][1])


def quant_norm_all(lm, bits=4):
    """Quantise the norm gains (a pipeline that does not exempt the norms)."""
    for l in range(lm.NL):
        for k in ("n1", "n2"):
            g, b = lm.layers[l][k]
            lm.layers[l][k] = (B2.quant_group(g.reshape(-1, 1), bits, g.size).ravel(), b)
    g, b = lm.lnf
    lm.lnf = (B2.quant_group(g.reshape(-1, 1), bits, g.size).ravel(), b)


def scale_norm_all(lm, gamma=1.0):
    """Norm gain wound on every block and on the final norm: g <- g*(1+gamma)."""
    for l in range(lm.NL):
        for k in ("n1", "n2"):
            g, b = lm.layers[l][k]
            lm.layers[l][k] = ((g * np.float32(1.0 + gamma)).astype(np.float32), b)
    g, b = lm.lnf
    lm.lnf = ((g * np.float32(1.0 + gamma)).astype(np.float32), b)


def quant_group_chunked(W, bits=4, g=128, rows=8192):
    """quant_group over row blocks (block edge on a group boundary, so identical).

    The whole-matrix version needs three 154MB temporaries for `wte` and this sandbox
    kills the process near 1.1GB of data.
    """
    W = np.asarray(W, np.float32)
    out = np.empty_like(W)
    rows = int(max(g, (rows // g) * g))
    for a in range(0, W.shape[0], rows):
        out[a:a + rows] = B2.quant_group(W[a:a + rows], bits, g)
    return out


def damage_weights_all(lm, bits=4, g=128, wte=True):
    """Groupwise INT{bits} on every attention/MLP matrix, optionally on the embedding."""
    for c in ALL_COMPS:
        cc = comp_of(lm, c)
        for l in range(lm.NL):
            B.set_W(lm, l, cc, B2.quant_group(B.get_W(lm, l, cc), bits, g))
    if wte:
        lm.wte = quant_group_chunked(lm.wte, bits, g)
    gc.collect()


def damage_kv(lm, bits=4, g=None):
    lm.kv_bits = bits
    lm.kv_g = g


def clean_kv(lm):
    lm.kv_bits = None
    lm.kv_g = None


# ------------------------------------------------------------------ gate: stream protocol
def window_ces(lm, patch, ids, want_patch=True):
    """CE (nats/token) of the model and of the patched model on one window, one forward."""
    ids = np.asarray(ids, np.int64)
    h, _ = lm.forward_h(ids)
    hn = lm._norm(h, lm.lnf).astype(np.float32)
    z0 = (hn @ lm.wte.T).astype(np.float32)
    c = B2.Cache(hn[:-1], z0[:-1], ids[1:])
    s, n = B.ce_of_logits(c.z0, c.y)
    ce_m = s / n
    ce_p = None
    if want_patch and patch is not None:
        s2, n2 = B.ce_of_logits(patch.logits(c), c.y)
        ce_p = s2 / n2
    del h, hn, z0, c
    return ce_m, ce_p


def stream_run(seqs, gate="none", thr=None, margin=0.0, mu=0.0, sigma=1.0, cusum_k=0.5,
               cusum_h=3.0, start_on=False, need=1):
    """Causal gate over a list of (ce_model, ce_patch) window pairs.

    Decision for window t uses only windows < t:
      pain    : mean CE_model of the window before is above `thr`   (or CUSUM fires)
      benefit : CE_patch < CE_model - margin on the window before,
                for `need` consecutive windows.
    Returns per-window chosen CE, the on/off decisions and summary counts.
    """
    rows = []
    on = bool(start_on)
    good = 0
    S = 0.0
    for t, (ce_m, ce_p) in enumerate(seqs):
        rows.append(dict(t=t, ce_m=ce_m, ce_p=ce_p, on=on,
                         ce=(ce_p if (on and ce_p is not None) else ce_m)))
        # ---- update the state from the window just read
        pain = False
        if gate == "pain":
            pain = thr is not None and ce_m > thr
        elif gate == "cusum":
            S = max(0.0, S + (ce_m - mu - cusum_k * sigma))
            pain = S > cusum_h * sigma
        elif gate in ("pain+benefit", "cusum+benefit"):
            if gate == "pain+benefit":
                pain = thr is not None and ce_m > thr
            else:
                S = max(0.0, S + (ce_m - mu - cusum_k * sigma))
                pain = S > cusum_h * sigma
        ben = ce_p is not None and ce_p < ce_m - margin
        good = good + 1 if ben else 0
        has_ben = good >= need
        if gate == "none":
            on = True
        elif gate == "benefit":
            on = has_ben
        elif gate in ("pain", "cusum"):
            on = bool(pain)
        else:
            on = bool(pain and has_ben)
    tot = sum(r["ce"] for r in rows)
    return dict(rows=rows, ce=tot / max(len(rows), 1),
                on_frac=float(np.mean([r["on"] for r in rows])))


def healthy_reference(lm, wins):
    """Mean and sigma of the clean model's per-window CE (128-token windows)."""
    ces = [B.eval_text(lm, [w]) for w in wins]
    return float(np.mean(ces)), float(np.std(ces)), ces


def fit_law2(xs, ys, gs):
    """Two-coordinate ledger law:  log rec = a + b log it + c g + d g log it."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    gs = np.asarray(gs, float)
    m = (xs > 1e-4) & (ys > 1e-3) & (ys < 0.999)
    A = np.stack([np.ones(m.sum()), np.log(xs[m]), gs[m], gs[m] * np.log(xs[m])], 1)
    coef, *_ = np.linalg.lstsq(A, np.log(ys[m]), rcond=None)
    pred = np.exp(A @ coef)
    r = float(np.corrcoef(pred, ys[m])[0, 1])
    rmse = float(np.sqrt(((pred - ys[m]) ** 2).mean()))
    return dict(coef=[float(c) for c in coef], r=r, rmse=rmse, n=int(m.sum()))


def apply_law2(coef, it, g):
    a, b, c, d = coef
    it = max(float(it), 1e-12)
    return float(np.clip(np.exp(a + b * np.log(it) + c * g + d * g * np.log(it)), 0.0, 1.0))


# ------------------------------------------------------------------ low-memory SVD
def svd32_fast(W, K=None):
    """Top-K singular triplets through the smaller Gram matrix (float64, no full SVD).

    numpy's SVD upcasts a (3072,768) float32 matrix to float64 and materialises a full
    (3072,768) U; this sandbox dies above ~1.1GB.  W^T W is 768x768 and the same
    triplets come out of its eigendecomposition to float32 precision.
    """
    W = np.asarray(W, np.float32)
    m, n = W.shape
    if m >= n:
        G = W.T.astype(np.float64) @ W.astype(np.float64)
        w, V = np.linalg.eigh(G)
        o = np.argsort(-w)
        w, V = w[o], V[:, o]
        s = np.sqrt(np.maximum(w, 0.0))
        if K is not None:
            s, V = s[:K], V[:, :K]
        U = (W.astype(np.float64) @ V) / np.maximum(s, 1e-30)[None, :]
        return (np.ascontiguousarray(U, np.float32), np.ascontiguousarray(s, np.float32),
                np.ascontiguousarray(V.T, np.float32))
    U, s, Vt = svd32_fast(W.T, K)
    return (np.ascontiguousarray(Vt.T, np.float32), s, np.ascontiguousarray(U.T, np.float32))
