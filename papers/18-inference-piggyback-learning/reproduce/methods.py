"""Adaptation methods over a single rank-r adapter family.

Family:      h -> h + (h A) B,      A in R^{d x r}, B in R^{r x d}
Baselines:   full backprop, adapter backprop (DAF), full-model MeZO,
             sparse block-coordinate SPSA (forward only)
Proposed:    SOB  (orthonormal task-adapter basis + l1 projection, closed form)
             LCRS (whitened closed-form rank-r latent residual, closed form)
"""
import numpy as np
import nn
from nn import T


# ---------------------------------------------------------------- helpers
def eval_batch(domain, task, n, seed):
    from core_models import DOMAINS
    return DOMAINS[domain]["batch"](np.random.default_rng(seed), task, n)


def to_t(x):
    return nn.to_t(x)


def predict(model, x, M=None):
    tap = nn.Tape()
    with tap:
        out = model.forward(x, M)
    return out.d


_REF = {}


def sample_ddpm(model, M=None, n=256, seed=1):
    import core_models as CM
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, CM.DIM_X))
    Mt = None if M is None else (M if isinstance(M, T) else T(np.asarray(M)))
    for t in range(CM.TSTEPS - 1, -1, -1):
        inp = np.concatenate([x, CM._temb(np.full(n, t))], 1)
        tap = nn.Tape()
        with tap:
            eps = model.forward(inp, Mt)
        eps = eps.d
        b, a, ab = CM.BETAS[t], CM.ALPHAS[t], CM.ABAR[t]
        abp = CM.ABAR[t - 1] if t > 0 else 1.0
        x = (x - (b / np.sqrt(1 - ab)) * eps) / np.sqrt(a)
        if t > 0:
            x = x + np.sqrt(b * (1 - abp) / (1 - ab)) * rng.normal(size=(n, CM.DIM_X))
    return x


def _ref_samples(kind, n=512, seed=77):
    key = (kind, n, seed)
    if key not in _REF:
        import core_models as CM
        _REF[key] = CM._mix(np.random.default_rng(seed), kind, n)
    return _REF[key]


def _mmd(a, b, bw=0.25):
    def k(x, y):
        return np.exp(-np.sum((x[:, None, :] - y[None, :, :]) ** 2, 2) / (2 * bw ** 2))
    return float(k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean())


def score(domain, task, model, M=None, n=768, seed=12345):
    from core_models import DOMAINS
    cfg = DOMAINS[domain]
    if cfg.get("metric") == "mmd":
        s = sample_ddpm(model, M, n=256, seed=seed)
        return _mmd(s, _ref_samples(task))
    x, y = eval_batch(domain, task, n, seed)
    o = predict(model, x, M)
    if cfg["loss"] == "xent":
        o2 = o.reshape(-1, o.shape[-1])
        y2 = y.reshape(-1)
        return float((o2.argmax(1) == y2).mean())
    return float(np.mean((o - y) ** 2))


def loss_scalar(domain, task, model, M=None, n=256, seed=777):
    from core_models import DOMAINS
    cfg = DOMAINS[domain]
    x, y = eval_batch(domain, task, n, seed)
    tap = nn.Tape()
    with tap:
        o = model.forward(x, M)
        L = nn.xent(o, y) if cfg["loss"] == "xent" else nn.mse(o, T(y))
    return float(L.d)


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.p, self.lr, self.b1, self.b2, self.eps, self.wd = params, lr, b1, b2, eps, wd
        self.m = [np.zeros_like(p.d) for p in params]
        self.v = [np.zeros_like(p.d) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.p):
            if p.g is None:
                continue
            g = p.g + self.wd * p.d
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p.d = p.d - self.lr * mh / (np.sqrt(vh) + self.eps)
            p.g = None


def params_of(obj):
    out = []

    def walk(o):
        if isinstance(o, T) and o.req:
            out.append(o)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif hasattr(o, "__dict__"):
            for v in vars(o).values():
                walk(o if False else v)
    walk(obj)
    seen, uniq = set(), []
    for p in out:
        if id(p) not in seen:
            seen.add(id(p))
            uniq.append(p)
    return uniq


def named_params(model):
    out = {}

    def walk(o, pre):
        if isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, f"{pre}.{i}")
        elif isinstance(o, T):
            if o.req:
                out[pre] = o
        elif hasattr(o, "__dict__") and not isinstance(o, np.ndarray):
            for k, v in vars(o).items():
                if isinstance(v, T):
                    if v.req:
                        out[pre + "." + k] = v
                elif isinstance(v, (list, tuple)) or hasattr(v, "__dict__"):
                    walk(v, pre + "." + k)
    walk(model, "m")
    return out


def ab_to_M(A, B):
    return A @ B


def flatten_ab(A, B):
    return np.concatenate([A.ravel(), B.ravel()])


def unflatten_ab(theta, d, r):
    return theta[: d * r].reshape(d, r), theta[d * r:].reshape(r, d)


def init_ab(rng, d, r, scale=0.02, zeroB=True):
    A = np.asarray(rng.normal(0, scale, (d, r)), dtype=float)
    B = np.zeros((r, d)) if zeroB else np.asarray(rng.normal(0, scale, (r, d)), dtype=float)
    return A, B


# ------------------------------------------------------------- optimisers
def train_bp(domain, model, params, task, steps, lr=3e-3, batch=64, M=None, seed=0):
    from core_models import DOMAINS
    cfg = DOMAINS[domain]
    opt = Adam(params, lr)
    hist = []
    for s in range(steps):
        x, y = eval_batch(domain, task, batch, seed + 1000 + s)
        tap = nn.Tape()
        with tap:
            o = model.forward(x, M)
            L = nn.xent(o, y) if cfg["loss"] == "xent" else nn.mse(o, T(y))
        for p in params:
            p.g = None
        tap.backward(L)
        opt.step()
        hist.append(float(L.d))
    return hist


def train_adapter(domain, model, task, steps, r, lr=6e-3, batch=64, seed=0, d=None):
    """DAF: backprop through the frozen prefix/tail into the rank-r adapter."""
    d = d if d is not None else model.d
    rng = np.random.default_rng(seed)
    A0, B0 = init_ab(rng, d, r)
    A = T(A0, req=True)
    B = T(B0, req=True)
    Mt = _ABNode(A, B)
    hist = train_bp(domain, model, [A, B], task, steps, lr=lr, batch=batch, M=Mt, seed=seed)
    return A.d.copy(), B.d.copy(), hist


class _ABNode:
    """adapter M = A B exposed as a node that rebuilds inside the graph"""

    def __init__(self, A, B):
        self.A, self.B = A, B

    def mat(self):
        return nn.bmm(self.A, self.B)   # (d,r)@(r,d) -> (d,d)


def _forward_ab(model, x, A, B):
    h = model.prefix(nn.to_t(x))
    h = nn.add(h, nn.lin(nn.lin(h, A), B))
    return model.tail(h)


def train_adapter_ab(domain, model, task, steps, r, lr=6e-3, batch=64, seed=0):
    """same as train_adapter but with one clean graph (h + (hA)B)."""
    from core_models import DOMAINS
    cfg = DOMAINS[domain]
    rng = np.random.default_rng(seed)
    A0, B0 = init_ab(rng, model.d, r)
    A = T(A0, req=True)
    B = T(B0, req=True)
    opt = Adam([A, B], lr)
    hist = []
    for s in range(steps):
        x, y = eval_batch(domain, task, batch, seed + 1000 + s)
        tap = nn.Tape()
        with tap:
            o = _forward_ab(model, x, A, B)
            L = nn.xent(o, y) if cfg["loss"] == "xent" else nn.mse(o, T(y))
        A.g = None
        B.g = None
        tap.backward(L)
        opt.step()
        hist.append(float(L.d))
    return A.d.copy(), B.d.copy(), hist


def eval_ab(domain, task, model, A, B, n=768, seed=12345):
    from core_models import DOMAINS
    cfg = DOMAINS[domain]
    if cfg.get("metric") == "mmd":
        return score(domain, task, model, T(A @ B), seed=seed)
    x, y = eval_batch(domain, task, n, seed)
    tap = nn.Tape()
    with tap:
        o = _forward_ab(model, x, T(A), T(B))
    o = o.d
    if cfg["loss"] == "xent":
        return float((o.reshape(-1, o.shape[-1]).argmax(1) == y.reshape(-1)).mean())
    return float(np.mean((o - y) ** 2))


def train_mezo(domain, model, params, task, steps, lr=2e-3, c=1e-2, batch=64, M=None, seed=0):
    from core_models import DOMAINS
    cfg = DOMAINS[domain]
    rng = np.random.default_rng(seed)
    hist = []
    for s in range(steps):
        x, y = eval_batch(domain, task, batch, seed + 3000 + s)

        def f():
            tap = nn.Tape()
            with tap:
                o = model.forward(x, M)
                L = nn.xent(o, y) if cfg["loss"] == "xent" else nn.mse(o, T(y))
            return float(L.d)

        zs = [rng.normal(size=p.d.shape) for p in params]
        for p, z in zip(params, zs):
            p.d = p.d + c * z
        lp = f()
        for p, z in zip(params, zs):
            p.d = p.d - 2 * c * z
        lm = f()
        for p, z in zip(params, zs):
            p.d = p.d + c * z
        g = (lp - lm) / (2 * c)
        for p, z in zip(params, zs):
            p.d = p.d - lr * g * z
        hist.append(lm)
    return hist


def train_spsa_ab(domain, model, task, steps, r, lr=0.01, c=0.02, batch=64, seed=0,
                  sparse=None, A0=None, B0=None, beta1=0.9, beta2=0.999):
    """Forward-only adaptation of (A,B) by sparse block-coordinate SPSA.

    The two-point estimate is fed to a per-coordinate (Adam-style) scaling so a
    single global step size works across parameters of very different scale --
    the standard remedy for SPSA's dimension-dependent variance.
    """
    from core_models import DOMAINS
    cfg = DOMAINS[domain]
    rng = np.random.default_rng(seed)
    if A0 is None:
        A0, B0 = init_ab(rng, model.d, r, scale=0.02, zeroB=False)
    A, B = A0.copy(), B0.copy()
    m = [np.zeros_like(A), np.zeros_like(B)]
    v = [np.zeros_like(A), np.zeros_like(B)]
    hist = []
    t = 0

    def f():
        tap = nn.Tape()
        with tap:
            o = _forward_ab(model, x, T(A), T(B))
            L = nn.xent(o, y) if cfg["loss"] == "xent" else nn.mse(o, T(y))
        return float(L.d)

    for s in range(steps):
        x, y = eval_batch(domain, task, batch, seed + 5000 + s)
        D = []
        for P in (A, B):
            n = P.size
            if sparse is None:
                dd = rng.choice([-1.0, 1.0], size=n)
                mm = np.ones(n)
                rs = 1.0
            else:
                idx = rng.choice(n, size=min(sparse, n), replace=False)
                dd = np.zeros(n)
                dd[idx] = rng.choice([-1.0, 1.0], size=len(idx))
                mm = np.zeros(n)
                mm[idx] = 1.0
                rs = n / len(idx)
            D.append((dd.reshape(P.shape), mm.reshape(P.shape), rs))
        for P, (dd, mm, rs) in zip((A, B), D):
            P += c * dd
        lp = f()
        for P, (dd, mm, rs) in zip((A, B), D):
            P -= 2 * c * dd
        lm = f()
        for P, (dd, mm, rs) in zip((A, B), D):
            P += c * dd
        coef = (lp - lm) / (2 * c)
        t += 1
        for i, (P, (dd, mm, rs)) in enumerate(zip((A, B), D)):
            g = coef * dd * mm * rs
            m[i] = beta1 * m[i] + (1 - beta1) * g
            v[i] = beta2 * v[i] + (1 - beta2) * g * g
            mh = m[i] / (1 - beta1 ** t)
            vh = v[i] / (1 - beta2 ** t)
            P -= lr * mh / (np.sqrt(vh) + 1e-12)
        hist.append(lm)
    return A, B, hist


# ---------------------------------------------------------------- SOB / LCRS
class SOB:
    """Orthonormal basis over task-adapter parameter vectors + l1 sparse code."""

    def __init__(self, thetas):
        M = np.stack([t.ravel() for t in thetas], 0)      # K x D
        Q, _ = np.linalg.qr(M.T)                           # D x K orthonormal
        self.Q, self.K, self.D = Q, M.shape[0], M.shape[1]

    def coefficients(self, theta):
        return self.Q.T @ theta.ravel()

    def project(self, theta, lam=None, sigma=None):
        c = self.coefficients(theta)
        if lam is None:
            s = sigma if sigma is not None else np.median(np.abs(c)) / 0.6745
            lam = s * np.sqrt(2 * np.log(self.K))
        w = np.sign(c) * np.maximum(np.abs(c) - lam, 0)
        return w, (self.Q @ w).reshape(theta.shape), c, lam

    def calibrate(self, thetas, grid=None):
        """leave-one-atom-out choice of the l1 threshold"""
        K = len(thetas)
        if grid is None:
            grid = np.array([0.0, 1e-3, 3e-3, 1e-2, 3e-2, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5])
        best, blam = None, 0.0
        for lam in grid:
            e = 0.0
            for k in range(K):
                if K == 1:
                    break
                sub = SOB([t for i, t in enumerate(thetas) if i != k])
                _, rec, _, _ = sub.project(thetas[k], lam=lam)
                e += float(np.sum((rec - thetas[k]) ** 2)) / (np.sum(thetas[k] ** 2) + 1e-12)
            if best is None or e < best:
                best, blam = e, float(lam)
        self.lam = blam
        return blam

    def capture(self, theta):
        c = self.coefficients(theta)
        return float(np.linalg.norm(self.Q @ c) / (np.linalg.norm(theta) + 1e-12))


class FnSOB:
    """Task-adapter basis in *function space*: atoms are represented by their
    effect on a fixed probe latent set, which removes the gauge freedom of the
    parameterisation (many M implement the same behaviour)."""

    def __init__(self, Ms, Hprobe):
        self.Hp = Hprobe
        F = np.stack([(Hprobe @ M).ravel() for M in Ms], 0)
        Q, _ = np.linalg.qr(F.T)
        self.Q, self.K, self.Ms = Q, len(Ms), list(Ms)

    def sig(self, M):
        return (self.Hp @ M).ravel()

    def project(self, M, lam=None):
        c = self.Q.T @ self.sig(M)
        if lam is None:
            s = np.median(np.abs(c)) / 0.6745
            lam = s * np.sqrt(2 * np.log(self.K))
        w = np.sign(c) * np.maximum(np.abs(c) - lam, 0)
        Msob = sum(wi * Mi for wi, Mi in zip(w, self.Ms))
        return w, Msob, c, lam

    def capture(self, M):
        c = self.Q.T @ self.sig(M)
        return float(np.linalg.norm(self.Q @ c) / (np.linalg.norm(self.sig(M)) + 1e-12))

    def calibrate(self, grid=None):
        if grid is None:
            grid = np.array([0.0, 1e-3, 3e-3, 1e-2, 3e-2, 0.05, 0.08, 0.12, 0.2, 0.3])
        best, blam = None, 0.0
        for lam in grid:
            e = 0.0
            for k in range(self.K):
                sub = _SubFn(self.Ms, self.Hp, k)
                _, Mh, _, _ = sub.project(self.Ms[k], lam=lam)
                e += float(np.linalg.norm(self.Hp @ (Mh - self.Ms[k])) ** 2) / (
                    np.linalg.norm(self.Hp @ self.Ms[k]) ** 2 + 1e-12)
            if best is None or e < best:
                best, blam = e, float(lam)
        self.lam = blam
        return blam


class _SubFn(FnSOB):
    def __init__(self, Ms, Hprobe, drop):
        keep = [m for i, m in enumerate(Ms) if i != drop]
        super().__init__(keep, Hprobe)


def lcrs_exact(H0, Hstar, r, M0=None):
    """Closed-form rank-r residual for a latent-matching objective.

    Whitening H0 = U S V^T turns  min_M ||H0 M - R||_F  into
    min ||Mt - U^T R||_F  with rank(Mt) = rank(M), whose optimum is the
    truncated SVD of U^T R.  Exact whenever rank(U^T R) <= r.
    """
    U, S, Vt = np.linalg.svd(H0, full_matrices=False)
    R = np.asarray(Hstar) - np.asarray(H0)
    if M0 is not None:
        R = R - np.asarray(H0) @ np.asarray(M0)
    P = U.T @ R
    Up, Sp, Vtp = np.linalg.svd(P, full_matrices=False)
    Pt = (Up[:, :r] * Sp[:r]) @ Vtp[:r]
    M = Vt.T @ (Pt / S[:, None])
    U2, S2, V2t = np.linalg.svd(M, full_matrices=False)
    A = U2[:, :r] * S2[:r]
    B = V2t[:r]
    return A, B, M, S, Sp


# ------------------------------------------------------------------ misc
def lcrs_auto(H0, Hstar, r, M0=None):
    """Fit rank-r residual, choosing between a basis-initialised and a plain
    solution by the latent residual (no labels needed)."""
    cands = []
    for init in [M0, None] if M0 is not None else [None]:
        A, B, M, S, Sp = lcrs_exact(H0, Hstar, r, M0=init)
        Mfull = (np.asarray(init) if init is not None else 0) + M
        res = float(np.linalg.norm(H0 @ Mfull - (np.asarray(Hstar) - np.asarray(H0))) /
                    (np.linalg.norm(np.asarray(Hstar) - np.asarray(H0)) + 1e-12))
        cands.append((res, A, B, Mfull, M))
    cands.sort(key=lambda t: t[0])
    res, A, B, Mfull, M = cands[0]
    return A, B, Mfull, res


def rank_r(M, r):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return (U[:, :r] * S[:r]) @ Vt[:r]


def latent_H(model, x):
    tap = nn.Tape()
    with tap:
        h = model.prefix(nn.to_t(x))
    return h.d.reshape(-1, h.d.shape[-1])


def random_init(model_seed):
    return np.random.default_rng(model_seed)
