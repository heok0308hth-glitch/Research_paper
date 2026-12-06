"""Backbone layer for inference-piggybacked learning.

The four benchmark domains live in ../thermal-zero-learning/core_models.py.  Here
they are re-exposed with a *tap point*: the frozen network is split into
prefix(x) -> h and tail(h) -> logits, and a rank-r socket

    h  ->  h + (h A) B        A in R^{d x r},  B in R^{r x d}

sits between them.  Two tap positions per domain:

    'late'  h is the final hidden state  => tail is the output head only
    'mid'   h is an intermediate state   => tail is one whole block + head

'late' is the zero-extra-read configuration (the tail is a few KB and stays in
L2/SLC), 'mid' is the expressive one (the tail must be re-read once).

Forward evaluation is plain numpy (no tape); the tape from nn.py is only used
for pretraining and for the exact socket gradient that diagnostics compare to.
"""
import os
import sys

import numpy as np
from scipy.special import erf

_HERE = os.path.dirname(os.path.abspath(__file__))
_OLD = os.path.join(os.path.dirname(_HERE), "thermal-zero-learning")
if _OLD not in sys.path:
    sys.path.insert(0, _OLD)

import nn                                        # noqa: E402
from nn import T                                 # noqa: E402
import core_models as CM                         # noqa: E402
import methods as ME                             # noqa: E402


# ----------------------------------------------------------------- plain ops
def gelu(X):
    return 0.5 * X * (1.0 + erf(X / np.sqrt(2.0)))


def ln(X, g, b, eps=1e-5):
    mu = X.mean(-1, keepdims=True)
    var = X.var(-1, keepdims=True)
    return (X - mu) / np.sqrt(var + eps) * g + b


def softmax(A):
    z = A - A.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def block_fwd(b, X):
    B, S, d = X.shape
    h = ln(X, b.l1g.d, b.l1b.d)
    Q = h @ b.q.d
    K = h @ b.k.d
    V = h @ b.v.d
    hd, dh = b.h, b.dh
    Q = Q.reshape(B, S, hd, dh).transpose(0, 2, 1, 3)
    K = K.reshape(B, S, hd, dh).transpose(0, 2, 1, 3)
    V = V.reshape(B, S, hd, dh).transpose(0, 2, 1, 3)
    S_ = (Q @ K.transpose(0, 1, 3, 2)) * b.scale
    if b.causal:
        S_ = S_ + np.triu(np.full((S, S), -1e9), k=1)
    att = softmax(S_)
    O = (att @ V).transpose(0, 2, 1, 3).reshape(B, S, d)
    X = X + O @ b.o.d
    h2 = ln(X, b.l2g.d, b.l2b.d)
    f = gelu(h2 @ b.w1.d) @ b.w2.d
    return X + f


# ------------------------------------------------------------------ adapters
def adapt(h, A, B):
    """socket:  h + (h A) B.   A may be stacked (k,d,r) -> (k,...)."""
    if A.ndim == 2:
        return h + (h @ A) @ B
    k = A.shape[0]
    out = np.empty((k,) + h.shape)
    for i in range(k):
        out[i] = h + (h @ A[i]) @ B[i]
    return out


def init_socket(rng, d, r, scale=0.02):
    A = rng.normal(0, scale, (d, r))
    B = np.zeros((r, d))
    return A, B


def block_params(b):
    return int(b.q.d.size + b.k.d.size + b.v.d.size + b.o.d.size
               + b.w1.d.size + b.w2.d.size + b.l1g.d.size + b.l1b.d.size
               + b.l2g.d.size + b.l2b.d.size)


# ------------------------------------------------------------------- domains
class PB:
    """frozen backbone + tap point, numpy forward only."""

    def __init__(self, domain, core, tap="late"):
        self.domain = domain
        self.core = core
        self.tap = tap
        cfg = CM.DOMAINS[domain]
        self.d = cfg["d"]
        if tap == "input":                      # the socket acts on the input
            self.d = {"vision": CM.PATCH * CM.PATCH, "speech": CM.DIM_F,
                      "diffusion": CM.DIM_X + CM.NEMB}.get(domain, self.d)
        self.loss = cfg["loss"]
        self.n_out = cfg["n_out"]

    # -- pieces ---------------------------------------------------------
    def prefix(self, x):
        x = np.asarray(x)
        c = self.core
        dm = self.domain
        if self.tap == "input":
            return x
        if dm == "vision":
            h = block_fwd(c.b0, x @ c.emb.d)
            if self.tap == "late":
                h = block_fwd(c.b1, h)
            return h
        if dm == "llm":
            h = block_fwd(c.b0, c.emb.d[x] + c.pos.d)
            if self.tap == "late":
                h = block_fwd(c.b1, h)
            return h
        if dm == "diffusion":
            h = gelu(x @ c.w1.d)
            if self.tap == "late":
                h = gelu(h @ c.w2.d)
            return h
        if dm == "speech":
            h = gelu(x @ c.w1.d)
            if self.tap == "late":
                h = gelu(h @ c.w2.d)
            return h
        raise KeyError(dm)

    def tail(self, h):
        c = self.core
        dm = self.domain
        if self.tap == "input":
            # the socket sits on the input, so the tail is the whole network
            if dm == "vision":
                z = block_fwd(c.b0, h @ c.emb.d)
                z = block_fwd(c.b1, z)
                B = z.shape[0]
                return z.reshape(B, z.shape[1] * z.shape[2]) @ c.head.d
            if dm == "diffusion":
                return gelu(gelu(h @ c.w1.d) @ c.w2.d) @ c.w3.d
            if dm == "speech":
                return gelu(gelu(h @ c.w1.d) @ c.w2.d) @ c.head.d
            raise KeyError(dm)
        if dm == "vision":
            if self.tap == "mid":
                h = block_fwd(c.b1, h)
            B = h.shape[0]
            return h.reshape(B, h.shape[1] * h.shape[2]) @ c.head.d
        if dm == "llm":
            if self.tap == "mid":
                h = block_fwd(c.b1, h)
            return h @ c.head.d
        if dm == "diffusion":
            if self.tap == "mid":
                h = gelu(h @ c.w2.d)
            return h @ c.w3.d
        if dm == "speech":
            if self.tap == "mid":
                h = gelu(h @ c.w2.d)
            return h @ c.head.d
        raise KeyError(dm)

    # -- sizes ----------------------------------------------------------
    def tail_params(self):
        c = self.core
        dm = self.domain
        n = 0
        if self.tap == "input":
            return int(self.backbone_params() + c.head.d.size
                       if dm != "diffusion" else self.backbone_params())
        if dm == "vision":
            if self.tap == "mid":
                n += block_params(c.b1)
            n += c.head.d.size
        elif dm == "llm":
            if self.tap == "mid":
                n += block_params(c.b1)
            n += c.head.d.size
        elif dm == "diffusion":
            if self.tap == "mid":
                n += c.w2.d.size
            n += c.w3.d.size
        elif dm == "speech":
            if self.tap == "mid":
                n += c.w2.d.size
            n += c.head.d.size
        return int(n)

    def backbone_params(self):
        return int(sum(p.d.size for p in ME.params_of(self.core)))

    def head_matrix(self):
        """(d, V) output matrix when the tail applies one shared linear head per
        sample/token; None when the tail is not of that form (vision flattens
        the token axis into the head)."""
        c, dm = self.core, self.domain
        if dm == "llm":
            return c.head.d
        if dm == "speech":
            return c.head.d
        if dm == "diffusion":
            return c.w3.d
        return None

    # -- forward --------------------------------------------------------
    def infer(self, x, A, B):
        h = self.prefix(x)
        return self.tail(adapt(h, A, B)), h

    def infer_stacked(self, x, As, Bs):
        """one batched pass over the tail weights for several candidate latents"""
        return self.tail_stacked(self.prefix(x), As, Bs)

    def tail_stacked(self, h, As, Bs):
        """one batched pass over the tail weights for several candidate latents"""
        Hs = adapt(h, As, Bs)                       # (k, n, ...)
        k = Hs.shape[0]
        n = h.shape[0]
        if self.tap == "input":
            # the tail is the whole network and is nonlinear, so each candidate
            # is a full forward pass (this is the honest cost of an input tap)
            return np.stack([self.tail(Hs[i]) for i in range(k)])
        if self.domain in ("vision", "llm"):
            Hs = Hs.transpose(1, 0, 2, 3).reshape(k * n, h.shape[1], self.d)
            logits = self.tail(Hs)
            if logits.ndim == 2:
                return logits.reshape(k, n, logits.shape[-1])
            return logits.reshape(k, n, logits.shape[1], logits.shape[2])
        return self.tail(Hs)                        # (k, n, V)


# --------------------------------------------------------------- losses
def loss_of(pb, logits, y):
    if pb.loss == "xent":
        L = logits.reshape(-1, logits.shape[-1])
        yy = np.asarray(y).reshape(-1)
        m = L.max(1, keepdims=True)
        lse = np.log(np.exp(L - m).sum(1, keepdims=True))
        lp = L - m - lse
        return float(-lp[np.arange(yy.size), yy].mean())
    diff = logits - np.asarray(y)
    return float(np.mean(diff ** 2))


def acc_of(pb, logits, y):
    if pb.loss == "xent":
        L = logits.reshape(-1, logits.shape[-1])
        return float((L.argmax(1) == np.asarray(y).reshape(-1)).mean())
    return float(np.mean((logits - np.asarray(y)) ** 2))


# ------------------------------------------------------- streaming dataset
def stream(domain, task, seed, p_noise=0.0, p_signal=1.0):
    """endless single-request stream: (x, y, signal_present)"""
    rng = np.random.default_rng(seed)
    cfg = CM.DOMAINS[domain]
    while True:
        x, y = cfg["batch"](rng, task, 1)
        present = rng.random() < p_signal
        if p_noise > 0 and rng.random() < p_noise:
            if cfg["loss"] == "xent":
                y = rng.integers(0, cfg["n_out"], np.shape(y))
            else:
                y = rng.normal(0, 1.0, np.shape(y))
        yield x, y, present


def eval_set(domain, task, n=768, seed=12345):
    cfg = CM.DOMAINS[domain]
    return cfg["batch"](np.random.default_rng(seed), task, n)


# ------------------------------------------------------------- diffusion mmd
_REF = {}


def ddpm_samples(pb, A, B, n=256, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, CM.DIM_X))
    for t in range(CM.TSTEPS - 1, -1, -1):
        inp = np.concatenate([x, CM._temb(np.full(n, t))], 1)
        h = pb.prefix(inp)
        eps = pb.tail(adapt(h, A, B))
        b, a, ab = CM.BETAS[t], CM.ALPHAS[t], CM.ABAR[t]
        abp = CM.ABAR[t - 1] if t > 0 else 1.0
        x = (x - (b / np.sqrt(1 - ab)) * eps) / np.sqrt(a)
        if t > 0:
            x = x + np.sqrt(b * (1 - abp) / (1 - ab)) * rng.normal(size=(n, CM.DIM_X))
    return x


def _mmd(a, b, bw=0.25):
    def k(x, y):
        return np.exp(-np.sum((x[:, None, :] - y[None, :, :]) ** 2, 2) / (2 * bw ** 2))
    return float(k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean())


def _ref_samples(kind, n=512, seed=77):
    key = (kind, n, seed)
    if key not in _REF:
        _REF[key] = CM._mix(np.random.default_rng(seed), kind, n)
    return _REF[key]


def score(pb, A, B, task, n=768, seed=12345):
    cfg = CM.DOMAINS[pb.domain]
    if cfg.get("metric") == "mmd":
        s = ddpm_samples(pb, A, B, n=256, seed=seed)
        return _mmd(s, _ref_samples(task))
    x, y = eval_set(pb.domain, task, n, seed)
    return acc_of(pb, pb.tail(adapt(pb.prefix(x), A, B)), y)


def build(domain, tap="late", seed=0, pretrain=True, pre_scale=1.0):
    cfg = CM.DOMAINS[domain]
    core = cfg["model"](np.random.default_rng(seed))
    if pretrain:
        ME.train_bp(domain, core, ME.params_of(core), cfg["base"],
                    int(cfg["pre"] * pre_scale), lr=4e-3, batch=64, seed=seed)
    return PB(domain, core, tap)


# --------------------------------------------- tape path (pretrain + oracle)
def _prefix_tape(pb, x):
    c, dm = pb.core, pb.domain
    x = np.asarray(x)
    if pb.tap == "input":
        return T(np.array(x, dtype=float), req=True)
    if dm == "vision":
        h = nn.lin(T(x), c.emb)
        h = c.b0.forward(h)
        return c.b1.forward(h) if pb.tap == "late" else h
    if dm == "llm":
        h = nn.add(nn.embedding(c.emb, x), c.pos)
        h = c.b0.forward(h)
        return c.b1.forward(h) if pb.tap == "late" else h
    if dm == "diffusion":
        h = nn.gelu(nn.lin(T(x), c.w1))
        return nn.gelu(nn.lin(h, c.w2)) if pb.tap == "late" else h
    if dm == "speech":
        h = nn.gelu(nn.lin(T(x), c.w1))
        return nn.gelu(nn.lin(h, c.w2)) if pb.tap == "late" else h
    raise KeyError(dm)


def _tail_tape(pb, h):
    c, dm = pb.core, pb.domain
    if pb.tap == "input":
        if dm == "speech":
            return nn.lin(nn.gelu(nn.lin(nn.gelu(nn.lin(h, c.w1)), c.w2)), c.head)
        if dm == "diffusion":
            return nn.lin(nn.gelu(nn.lin(nn.gelu(nn.lin(h, c.w1)), c.w2)), c.w3)
        raise KeyError(dm)
    if dm == "vision":
        if pb.tap == "mid":
            h = c.b1.forward(h)
        B = h.d.shape[0]
        return nn.lin(nn.reshape(h, (B, h.d.shape[1] * h.d.shape[2])), c.head)
    if dm == "llm":
        if pb.tap == "mid":
            h = c.b1.forward(h)
        return nn.lin(h, c.head)
    if dm == "diffusion":
        if pb.tap == "mid":
            h = nn.gelu(nn.lin(h, c.w2))
        return nn.lin(h, c.w3)
    if dm == "speech":
        if pb.tap == "mid":
            h = nn.gelu(nn.lin(h, c.w2))
        return nn.lin(h, c.head)
    raise KeyError(dm)


def exact_grad(pb, x, y, A, B):
    """backprop through the socket only (diagnostic oracle, not a method)."""
    tap = nn.Tape()
    with tap:
        h = _prefix_tape(pb, x)
        At = T(np.array(A, dtype=float), req=True)
        Bt = T(np.array(B, dtype=float), req=True)
        had = nn.add(h, nn.lin(nn.lin(h, At), Bt))
        out = _tail_tape(pb, had)
        if pb.loss == "xent":
            L = nn.xent(out, np.asarray(y))
        else:
            L = nn.mse(out, T(np.asarray(y)))
    tap.backward(L)
    return At.g.copy(), Bt.g.copy(), float(L.d)
