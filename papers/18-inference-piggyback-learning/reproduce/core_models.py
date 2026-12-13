"""Four on-device learning domains sharing one adaptation interface.

    logits = tail( prefix(x) + (prefix(x) @ A) @ B )      A: d x r, B: r x d

prefix and tail are frozen (the pretrained backbone split into two halves);
only the rank-r adapter socket between them is ever adapted.  Corpora are
procedurally generated so the benchmark is reproducible offline.
"""
import numpy as np
import nn
from nn import T


# ------------------------------------------------------------------ vision
IMG, PATCH = 16, 4
NTOK = (IMG // PATCH) ** 2
NCLS = 8


def _stroke(rng, orient, width, noise, invert):
    yy, xx = np.mgrid[0:IMG, 0:IMG].astype(float)
    th = orient * np.pi / NCLS
    c = rng.uniform(-3.0, 3.0)
    d = np.abs((xx - 7.5) * np.cos(th) + (yy - 7.5) * np.sin(th) - c)
    img = np.clip(1.0 - (d - width * 0.5), 0, 1)
    img = img + rng.normal(0, noise, img.shape)
    img = np.clip(img, 0, 1)
    return 1.0 - img if invert else img


STYLES = {
    "clean":       dict(width=2.0, noise=0.04, invert=False),   # source
    "w16n20":      dict(width=1.6, noise=0.20, invert=False),
    "w20n55":      dict(width=2.0, noise=0.55, invert=False),
    "w26n10":      dict(width=2.6, noise=0.10, invert=False),
    "w34n30":      dict(width=3.4, noise=0.30, invert=False),
    "w42n10":      dict(width=4.2, noise=0.10, invert=False),
    "w10n35":      dict(width=1.0, noise=0.35, invert=False),
    "w12i06":      dict(width=1.2, noise=0.06, invert=True),
    "w24i35":      dict(width=2.4, noise=0.35, invert=True),
    "thinInvert":  dict(width=1.0, noise=0.06, invert=True),    # target
    "blurWide":    dict(width=6.4, noise=0.30, invert=False),   # OOD
}


def vision_batch(rng, style, n):
    st = STYLES[style]
    y = rng.integers(0, NCLS, n)
    x = np.stack([_stroke(rng, yi, st["width"], st["noise"], st["invert"]) for yi in y])
    return x.reshape(n, NTOK, PATCH * PATCH), y


class VisionNet:
    def __init__(self, rng, d=64):
        self.d = d
        self.emb = nn.init_lin(rng, PATCH * PATCH, d)
        self.b0 = nn.Block(rng, d, heads=4)
        self.b1 = nn.Block(rng, d, heads=4)
        self.head = nn.init_lin(rng, NTOK * d, NCLS, scale=0.05)

    def prefix(self, x):
        return self.b0.forward(nn.lin(x, self.emb))

    def tail(self, h):
        h = self.b1.forward(h)
        B = h.d.shape[0]
        return nn.lin(nn.reshape(h, (B, NTOK * self.d)), self.head)

    def forward(self, x, M=None):
        x = nn.to_t(x)
        h = self.prefix(x)
        if M is not None:
            h = nn.add(h, nn.lin(h, M))
        return self.tail(h)


# --------------------------------------------------------------------- LLM
VOCAB, SEQ = 32, 16


_BASE_P = np.random.default_rng(11).permutation(VOCAB)


def _family_perm(nchange, seed):
    """a related LLM task family: the shared base map with a few entries changed"""
    P = _BASE_P.copy()
    if nchange:
        r = np.random.default_rng(seed)
        idx = r.choice(VOCAB, nchange, replace=False)
        P[idx] = r.permutation(VOCAB)[:nchange]
    return P


TASKS_LLM = {
    "L1":  dict(seed=11, nch=0, pdet=0.85),            # source
    "L2":  dict(seed=12, nch=3, pdet=0.85),
    "L3":  dict(seed=13, nch=5, pdet=0.85),
    "L4":  dict(seed=14, nch=2, pdet=0.82),
    "L2b": dict(seed=22, nch=4, pdet=0.88),
    "L3b": dict(seed=23, nch=6, pdet=0.85),
    "L2c": dict(seed=24, nch=3, pdet=0.80),
    "L4b": dict(seed=25, nch=5, pdet=0.87),
    "L5":  dict(seed=15, nch=9, pdet=0.85),            # target
    "L6":  dict(seed=16, nch=18, pdet=0.70),           # OOD: far from the family
}


def llm_batch(rng, task, n):
    cfg = TASKS_LLM[task]
    P = _family_perm(cfg["nch"], cfg["seed"])
    r = rng
    x = np.zeros((n, SEQ), dtype=int)
    x[:, 0] = r.integers(0, VOCAB, n)
    for t in range(1, SEQ):
        nxt = P[x[:, t - 1]]
        keep = r.random(n) < cfg["pdet"]
        x[:, t] = np.where(keep, nxt, r.integers(0, VOCAB, n))
    y = np.zeros_like(x)
    y[:, :-1] = x[:, 1:]
    y[:, -1] = x[:, -1]
    return x, y


class LMNet:
    def __init__(self, rng, d=64):
        self.d = d
        self.emb = T(rng.normal(0, 0.3, (VOCAB, d)), req=True)
        self.pos = T(rng.normal(0, 0.1, (SEQ, d)), req=True)
        self.b0 = nn.Block(rng, d, heads=4, causal=True)
        self.b1 = nn.Block(rng, d, heads=4, causal=True)
        self.head = nn.init_lin(rng, d, VOCAB, scale=0.05)

    def prefix(self, x):
        return self.b0.forward(nn.add(nn.embedding(self.emb, x), self.pos))

    def tail(self, h):
        return nn.lin(self.b1.forward(h), self.head)

    def forward(self, x, M=None):
        h = self.prefix(x)
        if M is not None:
            h = nn.add(h, nn.lin(h, M))
        return self.tail(h)


# --------------------------------------------------------------- diffusion
DIM_X, TSTEPS, NEMB = 2, 60, 8
BETAS = np.linspace(1e-4, 0.06, TSTEPS)
ALPHAS = 1.0 - BETAS
ABAR = np.cumprod(ALPHAS)


def _mix(rng, kind, n):
    if kind in ("ring8", "tight"):
        ang = rng.integers(0, 8, n) * np.pi / 4
        r, sd = (1.0, 0.06) if kind == "ring8" else (0.55, 0.03)
    elif kind == "ring8rot":
        ang = rng.integers(0, 8, n) * np.pi / 4 + np.pi / 8
        r, sd = 0.72, 0.06
    elif kind == "elong":
        ang = rng.integers(0, 4, n) * np.pi / 4
        r, sd = 1.25, 0.06
    elif kind == "elongDiag":
        ang = rng.integers(0, 4, n) * np.pi / 4 + np.pi / 4
        r, sd = 1.1, 0.05
    elif kind == "ring4":
        ang = rng.integers(0, 4, n) * np.pi / 2
        r, sd = 0.9, 0.05
    elif kind == "tightRot":
        ang = rng.integers(0, 8, n) * np.pi / 4 + np.pi / 8
        r, sd = 0.5, 0.03
    elif kind == "ring6":
        ang = rng.integers(0, 6, n) * np.pi / 3
        r, sd = 1.05, 0.05
    elif kind == "elong86":
        ang = rng.integers(0, 8, n) * np.pi / 4
        r, sd = 1.35, 0.05
    elif kind == "ring8small":
        ang = rng.integers(0, 8, n) * np.pi / 4
        r, sd = 0.85, 0.05
    else:                                        # tworing : OOD
        ang = rng.integers(0, 12, n) * np.pi / 6
        r = 0.45 + rng.integers(0, 2, n) * 1.1
        sd = 0.06
    return np.stack([r * np.cos(ang), r * np.sin(ang)], 1) + rng.normal(0, sd, (n, 2))


def _temb(t):
    f = np.array([1, 2, 3, 4]) * np.pi
    return np.concatenate([np.sin(t[:, None] * f), np.cos(t[:, None] * f)], 1) / 2


def diff_batch(rng, kind, n):
    x0 = _mix(rng, kind, n)
    t = rng.integers(0, TSTEPS, n)
    eps = rng.normal(size=(n, DIM_X))
    xt = np.sqrt(ABAR[t])[:, None] * x0 + np.sqrt(1 - ABAR[t])[:, None] * eps
    return np.concatenate([xt, _temb(t)], 1), eps


class DiffNet:
    def __init__(self, rng, d=128):
        self.d = d
        self.w1 = nn.init_lin(rng, DIM_X + NEMB, d)
        self.w2 = nn.init_lin(rng, d, d)
        self.w3 = nn.init_lin(rng, d, DIM_X, scale=0.1)

    def prefix(self, x):
        return nn.gelu(nn.lin(nn.gelu(nn.lin(x, self.w1)), self.w2))

    def tail(self, h):
        return nn.lin(h, self.w3)

    def forward(self, x, M=None):
        x = nn.to_t(x)
        h = self.prefix(x)
        if M is not None:
            h = nn.add(h, nn.lin(h, M))
        return self.tail(h)


# ------------------------------------------------------------------ speech
DIM_F, NPH = 13, 6
PHON = np.random.default_rng(7).normal(0, 1, (NPH, DIM_F))
PHON = PHON / np.linalg.norm(PHON, axis=1, keepdims=True) * 0.55
_MIX = np.random.default_rng(31).normal(0, 1, (DIM_F, DIM_F)) / np.sqrt(DIM_F)
_MIX = 0.75 * np.eye(DIM_F) + 0.25 * _MIX
_MIX = _MIX / np.abs(_MIX).sum(0, keepdims=True) * 1.0        # column-normalised
SPEAKERS = {"S1": 0.0, "S2": 0.30, "S3": 0.45, "S4": 1.35,
            "S5": 0.55, "S6": 0.68, "S7": 2.30, "S8": 0.90, "S9": 1.00}


def _spk_mat(lam):
    return (1 - lam) * np.eye(DIM_F) + lam * _MIX


def speech_batch(rng, spk, n):
    y = rng.integers(0, NPH, n)
    x = PHON[y] @ _spk_mat(SPEAKERS[spk])
    x = x + rng.normal(0, 0.22, (n, DIM_F))
    return x, y


class SpeechNet:
    def __init__(self, rng, d=64):
        self.d = d
        self.w1 = nn.init_lin(rng, DIM_F, d)
        self.w2 = nn.init_lin(rng, d, d)
        self.head = nn.init_lin(rng, d, NPH, scale=0.1)

    def prefix(self, x):
        return nn.gelu(nn.lin(x, self.w1))

    def tail(self, h):
        return nn.lin(nn.gelu(nn.lin(h, self.w2)), self.head)

    def forward(self, x, M=None):
        x = nn.to_t(x)
        h = self.prefix(x)
        if M is not None:
            h = nn.add(h, nn.lin(h, M))
        return self.tail(h)


# ---------------------------------------------------------------- registry
DOMAINS = {
    "vision": dict(model=VisionNet, d=64, loss="xent", seq=NTOK, n_out=NCLS,
                   base="clean",
                   aux=["w16n20", "w20n55", "w26n10", "w34n30", "w42n10", "w10n35",
                        "w12i06", "w24i35"],
                   target="thinInvert", ood="blurWide", batch=vision_batch,
                   pre=600, atom=150, daf=300, full=300, spsa=400, mezo=400),
    "llm": dict(model=LMNet, d=64, loss="xent", seq=SEQ, n_out=VOCAB,
                base="L1", aux=["L2", "L3", "L4", "L2b", "L3b", "L2c", "L4b"],
                target="L5", ood="L6", batch=llm_batch,
                pre=400, atom=100, daf=200, full=200, spsa=150, mezo=200),
    "diffusion": dict(model=DiffNet, d=128, loss="mse", seq=1, n_out=DIM_X,
                      base="ring8",
                      aux=["ring8rot", "elong", "ring4", "elongDiag", "tightRot", "ring6",
                           "elong86", "ring8small"],
                      target="tight", ood="tworing", batch=diff_batch, metric="mmd",
                      pre=6000, atom=800, daf=1200, full=1200, spsa=300, mezo=300),
    "speech": dict(model=SpeechNet, d=64, loss="xent", seq=1, n_out=NPH,
                   base="S1", aux=["S2", "S3", "S5", "S6", "S8", "S9"],
                   target="S4", ood="S7", batch=speech_batch,
                   pre=300, atom=150, daf=300, full=300, spsa=300, mezo=300),
}


def make_batch(domain, task, n, seed):
    return DOMAINS[domain]["batch"](np.random.default_rng(seed), task, n)
