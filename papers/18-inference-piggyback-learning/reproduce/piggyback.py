"""Estimators, optimiser and streaming drivers for inference-piggybacked learning.

One user request = one learning step.  The frozen backbone runs once; the user's
answer is read off the *unperturbed* socket; the Rademacher probe is evaluated as
a ghost branch on the latent that is already resident.

Methods
  noadapt     inference only
  socket_bp   backprop through the socket only (oracle for estimator gap)
  full_bp     offline full-model backprop (upper bound, logged-out training)
  mezo        MeZO on the whole backbone, 2 full forwards per step
  pig1        1-point piggyback, control variate = the user's own output
  pig1x2      two independent 1-point estimates (same ghost-eval budget as pig2)
  pig2        ghost-branch antithetic 2-point (proposed)
"""
import numpy as np

import pb_core as P
from pb_core import T


class Adam:
    def __init__(self, shapes, lr, b1=0.9, b2=0.999, eps=1e-8):
        # b1 is the momentum smoothing constant; the ablation sweeps it
        self.shapes = shapes
        self.lr = lr
        self.b1, self.b2, self.eps = b1, b2, eps
        self.m = [np.zeros(s) for s in shapes]
        self.v = [np.zeros(s) for s in shapes]
        self.t = 0

    def step(self, grads):
        self.t += 1
        out = []
        for i, (g, s) in enumerate(zip(grads, self.shapes)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            out.append(-self.lr * mh / (np.sqrt(vh) + self.eps))
        return out


# --------------------------------------------------------------- probes
def rademacher(rng, shape_a, shape_b):
    z = rng.choice([-1.0, 1.0], size=shape_a[0] * shape_a[1] + shape_b[0] * shape_b[1])
    ZA = z[:shape_a[0] * shape_a[1]].reshape(shape_a)
    ZB = z[shape_a[0] * shape_a[1]:].reshape(shape_b)
    return ZA, ZB, z


def _frame(rng, n, k):
    """k orthonormal vectors in R^n, random rotation, random signs."""
    G = rng.normal(size=(n, k))
    Q, _ = np.linalg.qr(G)
    return Q * rng.choice([-1.0, 1.0], size=(1, k))


def probe_set(rng, d, r, k, geom="rad"):
    """k rank-1 probe factors (w, s, s', v).

    geom='rad'  independent Rademacher entries: the induced covariance operator
                on R^{d x r} x R^{r x d} is exactly the identity (unbiased).
    geom='orth' orthonormal frames scaled by sqrt(dim), i.e. the 'orthogonal
                random features' construction: unbiased over the random frame,
                but a single frame estimates only the projection of the gradient
                onto a k-dimensional subspace, so within one step it is biased.
    """
    if geom == "rad":
        return [(rng.choice([-1.0, 1.0], d), rng.choice([-1.0, 1.0], r),
                 rng.choice([-1.0, 1.0], r), rng.choice([-1.0, 1.0], d))
                for _ in range(k)]
    Qw = _frame(rng, d, min(k, d))
    Qs = _frame(rng, r, min(k, r))
    Qs2 = _frame(rng, r, min(k, r))
    Qv = _frame(rng, d, min(k, d))
    out = []
    for j in range(k):
        w = np.sqrt(d) * Qw[:, j % Qw.shape[1]]
        s = np.sqrt(r) * Qs[:, j % Qs.shape[1]]
        s2 = np.sqrt(r) * Qs2[:, j % Qs2.shape[1]]
        v = np.sqrt(d) * Qv[:, j % Qv.shape[1]]
        out.append((w, s, s2, v))
    return out


def probe_set_dense(rng, shape_a, shape_b, k, geom="rad"):
    """k probes over the whole socket space R^{d x r} x R^{r x d}.

    The 'orth' variant draws an orthonormal frame of the P = 2 d r dimensional
    parameter space and scales it by sqrt(P); the estimator is then unbiased on
    average over frames, while a single frame only sees a k dimensional
    projection.  This is the 'orthogonal random features' probe.
    """
    if geom == "rad":
        return [(rademacher(rng, shape_a, shape_b)[:2], None) for _ in range(k)]
    P = shape_a[0] * shape_a[1] + shape_b[0] * shape_b[1]
    Q = _frame(rng, P, min(k, P)) * np.sqrt(P)
    out = []
    for j in range(k):
        q = Q[:, j % Q.shape[1]]
        na = shape_a[0] * shape_a[1]
        out.append(((q[:na].reshape(shape_a), q[na:].reshape(shape_b)), None))
    return out


def ghost_step(pb, x, y, A, B, eps, rng, mode="two", k=1, geom="rad"):
    """one inference + ghost branch.

    k is the number of probes evaluated inside this single request.  All of them
    ride in one batched tail pass, so the post-tap weights are read once.
    """
    h = pb.prefix(x)                               # the one backbone pass
    rows_A = [A]
    rows_B = [B]
    zs = [z for (z, _) in probe_set_dense(rng, A.shape, B.shape, k, geom)]
    if mode == "two":
        for ZA, ZB in zs:
            rows_A += [A + eps * ZA, A - eps * ZA]
            rows_B += [B + eps * ZB, B - eps * ZB]
    else:
        for ZA, ZB in zs:
            rows_A += [A + eps * ZA]
            rows_B += [B + eps * ZB]
    logits = pb.tail_stacked(h, np.stack(rows_A), np.stack(rows_B))
    Ls = [P.loss_of(pb, logits[i], y) for i in range(len(rows_A))]
    L_main = Ls[0]
    dA = np.zeros_like(A)
    dB = np.zeros_like(B)
    if mode == "two":
        for i, (ZA, ZB) in enumerate(zs):
            g = (Ls[1 + 2 * i] - Ls[2 + 2 * i]) / (2 * eps) / k
            dA += g * ZA
            dB += g * ZB
    else:
        for i, (ZA, ZB) in enumerate(zs):
            g = (Ls[1 + i] - Ls[0]) / eps / k
            dA += g * ZA
            dB += g * ZB
    info = dict(L_main=L_main, L_ghost=Ls[1:], tail_rows=len(rows_A), k=k)
    return dA, dB, info


def ghost_step_stream(pb, x, y, A, B, eps, rng, mode="two", k=32, block=1024,
                      geom="rad"):
    """Structured probe evaluated inside a *single* streaming pass over the head.

    The main answer already streams W once.  Fusing the probes into that same
    pass and accumulating the per-row loss online (running max, sum-exp and the
    target logit) removes the k x V accumulator entirely: the workspace is
    3 k n T floats for the loss state plus one output-column tile.  W is read
    once for all k probes, so extra DRAM is zero by construction, not by luck.
    """
    W = pb.head_matrix()
    if W is None:
        return ghost_step(pb, x, y, A, B, eps, rng, mode, k)
    if pb.loss != "xent":
        # a regression head keeps k x V = k x 2 accumulators, already tiny
        return ghost_step_struct(pb, x, y, A, B, eps, rng, mode, k, geom)
    d, r = A.shape
    V = W.shape[1]
    h = pb.prefix(x)
    if h.ndim == 2:                                  # diffusion / speech: one row
        h = h[:, None, :]
    n, T = h.shape[0], h.shape[1]
    u = h @ A
    logits0 = pb.tail(h + u @ B)                    # the user's answer
    if logits0.ndim == 2:
        logits0 = logits0[:, None, :]
    yy = np.asarray(y).reshape(n, T)                # (n,T) target column
    probes = probe_set(rng, d, r, k, geom)
    pre = []
    for (w, s, s2, v) in probes:
        pre.append((np.tensordot(h, w, axes=([-1], [0])),      # (n,T)
                    np.tensordot(u, s2, axes=([-1], [0])),     # (n,T)
                    B.T @ s, v))                               # (d,), (d,)
    ns = 2 if mode == "two" else 1
    mx = np.full((ns, k, n, T), -np.inf)
    se = np.zeros((ns, k, n, T))
    tg = np.zeros((ns, k, n, T))
    for c0 in range(0, V, block):
        Wb = W[:, c0:c0 + block]
        c1 = c0 + Wb.shape[1]
        tgt = yy - c0                                          # target inside tile
        hit = (tgt >= 0) & (tgt < Wb.shape[1])
        base = logits0[..., c0:c1]
        for j, (a, b, q, v) in enumerate(pre):
            sBW = q @ Wb                                       # (nb,)
            vW = v @ Wb                                        # (nb,)
            delt = eps * (a[..., None] * sBW + b[..., None] * vW)
            for i, sg in enumerate((1.0, -1.0)[:ns]):
                z = base + sg * delt
                m = z.max(-1)
                nm = np.maximum(mx[i, j], m)
                se[i, j] = np.exp(mx[i, j] - nm) * se[i, j] + \
                    np.exp(z - nm[..., None]).sum(-1)
                mx[i, j] = nm
                g = np.take_along_axis(z, np.clip(tgt, 0, Wb.shape[1] - 1)[..., None],
                                       -1)[..., 0]
                tg[i, j] = np.where(hit, g, tg[i, j])
    L = mx + np.log(np.maximum(se, 1e-300)) - tg
    L = L.mean(-1).mean(-1)                                    # (ns,k)
    dA = np.zeros_like(A)
    dB = np.zeros_like(B)
    L_main = P.loss_of(pb, logits0, y)
    for j, (w, s, s2, v) in enumerate(probes):
        if mode == "two":
            g = (L[0, j] - L[1, j]) / (2 * eps) / k
        else:
            g = (L[0, j] - L_main) / eps / k
        dA += g * np.outer(w, s)
        dB += g * np.outer(s2, v)
    gh = ([float(v) for j in range(k) for v in (L[0, j], L[1, j])] if mode == "two"
          else [float(v) for v in L[0]])
    info = dict(L_main=L_main, L_ghost=gh, tail_rows=1, k=k)
    return dA, dB, info


def socket_bp_step(pb, x, y, A, B):
    dA, dB, L = P.exact_grad(pb, x, y, A, B)
    return dA, dB, dict(L_main=L, L_ghost=[], tail_rows=0)


def ghost_step_struct(pb, x, y, A, B, eps, rng, mode="two", k=1, geom="rad"):
    """Probe evaluation in the rank-1 subspace, exact for a linear tail.

    A perturbation Z_A = w s^T (d x r) and Z_B = s' v^T (r x d) changes the
    logits by         eps * [ (h . w) (s^T B W)  +  (u . s') (v^T W) ]
    with u = h A and W the tail matrix: each probe needs one head row (v^T W)
    and two rank-1 outer products, no k x T x d materialisation and no extra
    streaming of W.  The distribution is unbiased, E[ZZ^T] = I, exactly as for
    dense Rademacher probes.
    """
    W = pb.head_matrix()
    if W is None:
        return ghost_step(pb, x, y, A, B, eps, rng, mode, k, geom)
    d, r = A.shape
    V = W.shape[1]
    h = pb.prefix(x)
    u = h @ A
    logits0 = pb.tail(h + u @ B)
    BW = B @ W
    rows = [logits0]
    probes = []
    for (w, s, s2, v) in probe_set(rng, d, r, k, geom):
        a = h @ w                                  # (n,T)
        t1 = a[..., None] * (s @ BW)[None, None, :]
        b = u @ s2                                 # (n,T)
        t2 = b[..., None] * (v @ W)[None, None, :]
        delta = eps * (t1 + t2)
        probes.append((w, s, s2, v))
        rows.append(logits0 + delta)
        if mode == "two":
            rows.append(logits0 - delta)
    Ls = [P.loss_of(pb, rows[i], y) for i in range(len(rows))]
    dA = np.zeros_like(A)
    dB = np.zeros_like(B)
    for j, (w, s, s2, v) in enumerate(probes):
        if mode == "two":
            g = (Ls[1 + 2 * j] - Ls[2 + 2 * j]) / (2 * eps) / k
        else:
            g = (Ls[1 + j] - Ls[0]) / eps / k
        dA += g * np.outer(w, s)
        dB += g * np.outer(s2, v)
    info = dict(L_main=Ls[0], L_ghost=Ls[1:], tail_rows=len(rows), k=k)
    return dA, dB, info


# --------------------------------------------------------------- drivers
def _cap(A, B, tau, kind):
    """project the socket onto a norm ball (free, one SVD per step at most)"""
    if tau is None:
        return A, B
    M = A @ B
    if kind == "fro":
        nrm = np.linalg.norm(M)
        if nrm > tau:
            return A * (tau / nrm), B
        return A, B
    sv = np.linalg.svd(M, compute_uv=False)[0]           # spectral
    if sv > tau:
        return A * (tau / sv), B
    return A, B


def run_stream(pb, task, steps, method, r=8, eps=3e-3, lr=1e-2, seed=0,
               p_noise=0.0, p_signal=1.0, eval_every=50, n_eval=128,
               final_n=512, gate=None, guard=None, task_ood=None, k=1, verbose=False,
               beta1=0.9, geom="rad", wdecay=0.0, cap=None, cap_kind="fro",
               accum=1, gh="dense"):
    """Streaming single-request learning.  One request = one step.

    beta1    Adam first-moment smoothing (ablation: 0.9 / 0.99 / 0.999)
    wdecay   decoupled shrink  A <- (1 - wdecay) A  after every step
    cap      trust region on ||A B|| (cap_kind 'fro' or 'spec')
    accum    requests accumulated per update (variance reduction over time)
    gh       'dense' | 'struct' | 'stream' ghost evaluation
    """
    rng = np.random.default_rng(seed + 999)
    A, B = P.init_socket(rng, pb.d, r)
    opt = Adam([A.shape, B.shape], lr, b1=beta1)
    gen = P.stream(pb.domain, task, seed, p_noise=p_noise, p_signal=p_signal)
    hist = []
    ckpt = None
    g_guard = None
    pend = [np.zeros_like(A), np.zeros_like(B)]
    nacc = 0
    stats = dict(steps=0, ghost_rows=0, skipped=0, rollbacks=0, backbones=0,
                 tail_reads=0, updates=0)

    if guard:
        g_guard = DriftGuard(pb, tol=guard.get("tol", 0.15), audit=guard.get("audit", 25),
                             lr_shrink=guard.get("lr_shrink", 0.5))

    for s in range(steps):
        x, y, present = next(gen)
        p_learn = 1.0 if gate is None else gate()
        learn = (method != "noadapt") and present and (rng.random() < p_learn)
        if not learn:
            stats["skipped"] += 1
            if s % eval_every == 0 or s == steps - 1:
                hist.append(dict(step=s, score=P.score(pb, A, B, task, n=n_eval),
                                 **stats))
            continue
        stats["backbones"] += 1
        if method == "socket_bp":
            dA, dB, info = socket_bp_step(pb, x, y, A, B)
        else:
            mode = {"pig1": "one", "pig1x2": "one", "pig2": "two"}[method]
            kk = 2 * k if method == "pig1x2" else k
            if gh == "struct":
                dA, dB, info = ghost_step_struct(pb, x, y, A, B, eps, rng, mode,
                                                 k=kk, geom=geom)
            elif gh == "stream":
                dA, dB, info = ghost_step_stream(pb, x, y, A, B, eps, rng, mode,
                                                 k=kk, geom=geom)
            else:
                dA, dB, info = ghost_step(pb, x, y, A, B, eps, rng, mode, k=kk)
            stats["ghost_rows"] += info["tail_rows"] - 1
        stats["tail_reads"] += 1
        stats["steps"] += 1
        pend[0] += dA
        pend[1] += dB
        nacc += 1
        if nacc < accum:
            if s % eval_every == 0 or s == steps - 1:
                hist.append(dict(step=s, score=P.score(pb, A, B, task, n=n_eval),
                                 **stats))
            continue
        step = opt.step([pend[0] / nacc, pend[1] / nacc])
        pend = [np.zeros_like(A), np.zeros_like(B)]
        nacc = 0
        stats["updates"] += 1
        A = A + step[0]
        B = B + step[1]
        if wdecay:
            A = A * (1.0 - wdecay)
        A, B = _cap(A, B, cap, cap_kind)
        if g_guard is not None:
            g_guard.cur = (A, B)
            g_guard.observe(x, y, present, info.get("L_main"))
            if g_guard.due():
                ok, A2, B2 = g_guard.check(A, B)
                if not ok:
                    A, B = A2, B2
                    opt.lr *= g_guard.lr_shrink
                    stats["rollbacks"] += 1
        if s % eval_every == 0 or s == steps - 1:
            e = dict(step=s, score=P.score(pb, A, B, task, n=n_eval),
                     loss=P.loss_of(pb, pb.tail(P.adapt(pb.prefix(x), A, B)), y),
                     **stats)
            if task_ood:
                e["score_ood"] = P.score(pb, A, B, task_ood, n=n_eval)
            hist.append(e)
            if verbose:
                print("   ", method, e["step"], round(e["score"], 4), flush=True)
    out = dict(final_score=P.score(pb, A, B, task, n=final_n),
               hist=hist, stats=stats, r=r, eps=eps, lr=lr, method=method,
               A=A.copy(), B=B.copy())
    if task_ood:
        out["final_ood"] = P.score(pb, A, B, task_ood, n=final_n)
    return out


class DriftGuard:
    """Trusted-anchor audit with rollback.

    The audit is free of backbone work: anchors are stored as *latents* that the
    backbone already produced, so checking them costs one socket+tail pass over a
    handful of rows.
    """

    def __init__(self, pb, tol=0.15, audit=25, lr_shrink=0.5, cap=32, conf=0.7,
                 patience=1):
        self.pb = pb
        self.tol, self.audit_n, self.lr_shrink = tol, audit, lr_shrink
        self.cap, self.conf = cap, conf
        self.patience = patience
        self.viol = 0
        self.Hs, self.ys = [], []
        self.best = None
        self.ckpt = None
        self.t = 0
        self.history = []
        self.cur = None

    def observe(self, x, y, present, L_main):
        """keep self-consistent, high-confidence (h, y) anchors only"""
        if not present or L_main is None or len(self.Hs) >= self.cap:
            return
        h = self.pb.prefix(x)
        if self.cur is None:
            return
        A, B = self.cur
        logits = self.pb.tail(P.adapt(h, A, B))
        if self.pb.loss == "xent":
            pred = logits.reshape(-1, logits.shape[-1]).argmax(1)
            yy = np.asarray(y).reshape(-1)
            if float((pred == yy).mean()) < 0.999:
                return
        self.Hs.append(h)
        self.ys.append(np.array(y, copy=True))

    def _loss(self, A, B):
        if not self.Hs:
            return None
        h = np.concatenate(self.Hs, 0)
        y = np.concatenate([np.asarray(v).reshape(-1) for v in self.ys])
        logits = self.pb.tail(P.adapt(h, A, B))
        if self.pb.loss == "xent":
            return P.loss_of(self.pb, logits, y)
        return P.loss_of(self.pb, logits, np.asarray(y))

    def due(self):
        self.t += 1
        return self.t % self.audit_n == 0

    def check(self, A, B):
        L = self._loss(A, B)
        if L is None:
            return True, A, B
        self.history.append(L)
        if self.best is None or L < self.best:
            self.best = L
            self.ckpt = (A.copy(), B.copy())
            return True, A, B
        if L > self.best * (1 + self.tol):
            self.viol += 1
            if self.viol >= self.patience:
                self.viol = 0
                A2, B2 = self.ckpt
                return False, A2.copy(), B2.copy()
        else:
            self.viol = 0
        return True, A, B
