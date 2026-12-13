"""Minimal reverse-mode autodiff + transformer/MLP pieces (pure numpy).

Every op records (output_node, backward_fn) on the active tape. backward()
walks the tape in reverse and feeds each node's accumulated gradient to its
closure, which distributes it to the inputs. Explicit local gradients only.
"""
import numpy as np

_TAPE = []


class T:
    __slots__ = ("d", "g", "req", "name")

    def __init__(self, data, req=False, name=""):
        self.d = np.asarray(data, dtype=np.float64)
        self.g = None
        self.req = req
        self.name = name

    @property
    def shape(self):
        return self.d.shape


def _acc(x, grad):
    if x is None:
        return
    g = np.asarray(grad, dtype=np.float64)
    if x.d.shape != g.shape:
        if g.ndim > x.d.ndim:
            g = g.sum(axis=tuple(range(g.ndim - x.d.ndim)))
        for ax, s in enumerate(x.d.shape):
            if s == 1 and g.shape[ax] != 1:
                g = g.sum(axis=ax, keepdims=True)
    x.g = g if x.g is None else x.g + g


def to_t(x):
    if isinstance(x, T):
        return x
    if isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.integer):
        return x                      # token ids stay integers for embedding
    return T(x)


def _rec(out, fn):
    _TAPE.append((out, fn))
    return out


class Tape:
    def __init__(self):
        self.ops = []

    def __enter__(self):
        global _TAPE
        self._old = _TAPE
        _TAPE = self.ops
        return self

    def __exit__(self, *a):
        global _TAPE
        _TAPE = self._old

    def backward(self, root):
        if root.g is None:
            root.g = np.ones_like(root.d)
        # reverse order of recording == reverse topological order for a
        # straight-line program, so every node's grad is complete before
        # its closure runs.
        for out, fn in reversed(self.ops):
            if out.g is None:
                continue
            fn(out.g)


def add(a, b):
    if not isinstance(b, T):
        out = T(a.d + b)
        return _rec(out, lambda g: _acc(a, g))
    out = T(a.d + b.d)
    return _rec(out, lambda g: (_acc(a, g), _acc(b, g)))


def sub(a, b):
    if not isinstance(b, T):
        out = T(a.d - b)
        return _rec(out, lambda g: _acc(a, g))
    out = T(a.d - b.d)
    return _rec(out, lambda g: (_acc(a, g), _acc(b, -g)))


def mul(a, b):
    if not isinstance(b, T):
        s = float(b)
        out = T(a.d * s)
        return _rec(out, lambda g: _acc(a, g * s))
    out = T(a.d * b.d)
    return _rec(out, lambda g: (_acc(a, g * b.d), _acc(b, g * a.d)))


def _flat(a):
    return a.reshape(-1, a.shape[-1])


def lin(X, W):
    """(...,i) @ (i,o) -> (...,o)"""
    out = T(X.d @ W.d)

    def bw(g):
        _acc(X, g @ W.d.T)
        _acc(W, _flat(X.d).T @ _flat(g))
    return _rec(out, bw)


def bmm(A, B):
    out = T(np.matmul(A.d, B.d))

    def bw(g):
        _acc(A, np.matmul(g, np.swapaxes(B.d, -1, -2)))
        _acc(B, np.matmul(np.swapaxes(A.d, -1, -2), g))
    return _rec(out, bw)


def bmm_t(A, B):
    """(...,m,k) @ (...,n,k)^T -> (...,m,n)"""
    out = T(np.matmul(A.d, np.swapaxes(B.d, -1, -2)))

    def bw(g):
        _acc(A, np.matmul(g, B.d))
        _acc(B, np.matmul(np.swapaxes(g, -1, -2), A.d))
    return _rec(out, bw)


def swapaxes(A, i, j):
    out = T(np.swapaxes(A.d, i, j))
    return _rec(out, lambda g: _acc(A, np.swapaxes(g, i, j)))


def reshape(A, shape):
    out = T(A.d.reshape(shape))
    return _rec(out, lambda g: _acc(A, g.reshape(A.d.shape)))


def mean(A, axis=None):
    if axis is None:
        out = T(A.d.mean())
        return _rec(out, lambda g: _acc(A, np.full(A.d.shape, g / A.d.size)))
    n = A.d.shape[axis]
    out = T(A.d.mean(axis=axis, keepdims=True))

    def bw(g):
        _acc(A, np.broadcast_to(g, A.d.shape) / n)
    return _rec(out, bw)


def sum_last(A):
    out = T(A.d.sum(-1, keepdims=True))
    return _rec(out, lambda g: _acc(A, np.broadcast_to(g, A.d.shape)))


def gelu(A):
    from scipy.special import erf
    s = 1.0 / np.sqrt(2.0)
    out = T(0.5 * A.d * (1.0 + erf(A.d * s)))
    coef = 0.5 * (1.0 + erf(A.d * s)) + A.d * np.exp(-0.5 * A.d ** 2) / np.sqrt(2 * np.pi)
    return _rec(out, lambda g: _acc(A, g * coef))


def ln(A, gamma, beta, eps=1e-5):
    mu = A.d.mean(-1, keepdims=True)
    var = A.d.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xh = (A.d - mu) * inv
    out = T(xh * gamma.d + beta.d)

    def bw(g):
        _acc(gamma, (g * xh).reshape(-1, xh.shape[-1]).sum(0))
        _acc(beta, g.reshape(-1, g.shape[-1]).sum(0))
        gx = (gamma.d * inv) * (g - g.mean(-1, keepdims=True)
                                - xh * (g * xh).mean(-1, keepdims=True))
        _acc(A, gx)
    return _rec(out, bw)


def causal_mask(S):
    """add a -inf mask above the diagonal (last two dims), gradient passes as-is"""
    n = S.shape[-1]
    m = np.triu(np.full((n, n), -1e9), k=1)
    out = T(S.d + m)

    def bw(g):
        _acc(S, g)
    return _rec(out, bw)


def softmax_last(A):
    z = A.d - A.d.max(-1, keepdims=True)
    e = np.exp(z)
    s = e / e.sum(-1, keepdims=True)
    out = T(s)

    def bw(g):
        _acc(A, s * (g - (g * s).sum(-1, keepdims=True)))
    return _rec(out, bw)


def embedding(W, idx):
    out = T(W.d[idx])

    def bw(g):
        gw = np.zeros_like(W.d)
        np.add.at(gw, idx.reshape(-1), g.reshape(-1, W.d.shape[1]))
        _acc(W, gw)
    return _rec(out, bw)


def slice_last(A, sl):
    out = T(A.d[..., sl])

    def bw(g):
        gx = np.zeros_like(A.d)
        gx[..., sl] = g
        _acc(A, gx)
    return _rec(out, bw)


def xent(logits, y):
    ld = logits.d
    L = ld.reshape(-1, ld.shape[-1])
    yy = y.reshape(-1)
    m = L.max(1, keepdims=True)
    z = L - m
    lse = np.log(np.exp(z).sum(1, keepdims=True))
    lp = z - lse
    n = yy.size
    loss = -lp[np.arange(n), yy].mean()
    out = T(loss)

    def bw(g):
        p = np.exp(lp)
        p[np.arange(n), yy] -= 1.0
        _acc(logits, (p / n * g).reshape(ld.shape))
    return _rec(out, bw)


def mse(pred, target):
    diff = pred.d - target.d
    out = T(np.mean(diff ** 2))

    def bw(g):
        _acc(pred, g * 2.0 * diff / diff.size)
    return _rec(out, bw)


# ---------------------------------------------------------------- modules
def init_lin(rng, i, o, scale=None):
    s = scale if scale is not None else np.sqrt(2.0 / i)
    return T(rng.normal(0, s, (i, o)), req=True)


class Block:
    """Pre-LN transformer block. Optional LoRA on q and v (rank r)."""

    def __init__(self, rng, d, heads=4, r=0, dropout=0.0, causal=False):
        self.d, self.h, self.causal = d, heads, causal
        self.dh = d // heads
        self.q, self.k, self.v, self.o = (init_lin(rng, d, d) for _ in range(4))
        self.w1 = init_lin(rng, d, 4 * d)
        self.w2 = init_lin(rng, 4 * d, d, scale=np.sqrt(2.0 / (4 * d)))
        self.l1g = T(np.ones(d), req=True)
        self.l1b = T(np.zeros(d), req=True)
        self.l2g = T(np.ones(d), req=True)
        self.l2b = T(np.zeros(d), req=True)
        self.r = r
        if r:
            sc = 1e-3
            self.Aq = T(rng.normal(0, sc, (d, r)), req=True)
            self.Bq = T(np.zeros((r, d)), req=True)
            self.Av = T(rng.normal(0, sc, (d, r)), req=True)
            self.Bv = T(np.zeros((r, d)), req=True)
        self.scale = 1.0 / np.sqrt(self.dh)

    def forward(self, X):
        B, S, d = X.d.shape
        h = ln(X, self.l1g, self.l1b)
        Q = lin(h, self.q)
        K = lin(h, self.k)
        V = lin(h, self.v)
        if self.r:
            Q = add(Q, mul(lin(lin(h, self.Aq), self.Bq), 1.0))
            V = add(V, mul(lin(lin(h, self.Av), self.Bv), 1.0))
        Q = reshape(Q, (B, S, self.h, self.dh))
        K = reshape(K, (B, S, self.h, self.dh))
        V = reshape(V, (B, S, self.h, self.dh))
        Q = swapaxes(Q, 1, 2)
        K = swapaxes(K, 1, 2)
        V = swapaxes(V, 1, 2)
        S_ = bmm_t(Q, K)
        if self.causal:
            S_ = causal_mask(S_)
        att = softmax_last(mul(S_, self.scale))
        O = bmm(att, V)
        O = reshape(swapaxes(O, 1, 2), (B, S, d))
        X = add(X, lin(O, self.o))
        h2 = ln(X, self.l2g, self.l2b)
        f = lin(gelu(lin(h2, self.w1)), self.w2)
        return add(X, f)


class TinyLM:
    def __init__(self, rng, vocab=32, d=64, S=24, nlayers=2, heads=4, r=0, adapt_from=1):
        self.d = d
        self.emb = T(rng.normal(0, 0.3, (vocab, d)), req=True)
        self.pos = T(rng.normal(0, 0.1, (S, d)), req=True)
        self.blocks = [Block(rng, d, heads, r=(r if i >= adapt_from else 0)) for i in range(nlayers)]
        self.head = init_lin(rng, d, vocab, scale=0.05)
        self.adapt_from = adapt_from if r else 10 ** 6

    def forward(self, idx):
        S = idx.shape[1]
        X = add(embedding(self.emb, idx), self.pos)
        for b in self.blocks:
            X = b.forward(X)
        return lin(X, self.head)


class MLP:
    """Depth-k MLP over flat inputs (vision/audio/diffusion proxies)."""

    def __init__(self, rng, din, hidden, dout, depth=2, r=0, adapt_last=0):
        self.Ws = []
        i = din
        for j in range(depth):
            o = hidden if j < depth - 1 else dout
            self.Ws.append(init_lin(rng, i, o))
            i = o
        self.din, self.depth = din, depth

    def forward(self, X):
        h = X
        for j, W in enumerate(self.Ws):
            h = lin(h, W)
            if j < self.depth - 1:
                h = gelu(h)
        return h
