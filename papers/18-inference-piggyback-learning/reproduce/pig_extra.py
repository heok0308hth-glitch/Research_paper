"""Extra estimators used by exp10 (weak feedback) and exp11 (echo probe).

Two things the main loop cannot do:

  * evaluate an arbitrary scalar loss on the ghost rows (exp10 needs an
    entropy objective when the one-bit feedback says "wrong" and no label
    exists), and
  * drive the probe set with a known direction (exp11), which needs the
    deltas of explicitly given probes instead of freshly drawn ones.

Everything here is plain numpy and evaluates at most 2k rows per request.
"""
import numpy as np

import pb_core as P


# ------------------------------------------------------------------ losses
def ce(logits, y):
    L = logits.reshape(-1, logits.shape[-1])
    yy = np.asarray(y).reshape(-1)
    m = L.max(1, keepdims=True)
    lse = np.log(np.exp(L - m).sum(1, keepdims=True))
    lp = L - m - lse
    return float(-lp[np.arange(yy.size), yy].mean())


def entropy(logits):
    L = logits.reshape(-1, logits.shape[-1])
    z = L - L.max(1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(1, keepdims=True)
    return float(-(p * np.log(p + 1e-12)).sum(1).mean())


# ------------------------------------------------------- dense ghost rows
def dense_deltas(pb, x, y, A, B, eps, probes, loss_fn=None):
    """probes: list of (ZA, ZB) full perturbations -> (L+ - L-)/(2 eps) each."""
    h = pb.prefix(x)
    rows_A, rows_B = [A], [B]
    for (ZA, ZB) in probes:
        rows_A += [A + eps * ZA, A - eps * ZA]
        rows_B += [B + eps * ZB, B - eps * ZB]
    logits = pb.tail_stacked(h, np.stack(rows_A), np.stack(rows_B))
    if loss_fn is None:
        Ls = [P.loss_of(pb, logits[i], y) for i in range(len(rows_A))]
    else:
        Ls = [float(loss_fn(logits[i])) for i in range(len(rows_A))]
    return [(Ls[1 + 2 * j] - Ls[2 + 2 * j]) / (2 * eps) for j in range(len(probes))]


# ---------------------------------------------------- structured (rank-1)
def struct_deltas(pb, x, y, A, B, eps, probes, loss_fn=None, logits0=None):
    """probes: list of (w, s, s2, v) rank-1 factors; same arithmetic as
    piggyback.ghost_step_struct with the probes supplied by the caller."""
    W = pb.head_matrix()
    if W is None:
        return None
    h = pb.prefix(x)
    u = h @ A
    if logits0 is None:
        logits0 = pb.tail(h + u @ B)
    BW = B @ W
    out = []
    for (w, s, s2, v) in probes:
        a = h @ w
        b = u @ s2
        delta = eps * (a[..., None] * (s @ BW)[None, None, :] +
                       b[..., None] * (v @ W)[None, None, :])
        if loss_fn is None:
            lp = P.loss_of(pb, logits0 + delta, y)
            lm = P.loss_of(pb, logits0 - delta, y)
        else:
            lp = float(loss_fn(logits0 + delta))
            lm = float(loss_fn(logits0 - delta))
        out.append((lp - lm) / (2 * eps))
    return out


def _rand_factors(rng, d, r):
    return (rng.choice([-1.0, 1.0], d), rng.choice([-1.0, 1.0], r),
            rng.choice([-1.0, 1.0], r), rng.choice([-1.0, 1.0], d))


# --------------------------------------------------------------- echo probe
def lead_rank1(MA, MB):
    """leading rank-one factors (w,s) and (s2,v) of an EMA pair, unit-normalised
    over the joint parameter vector.  Returns ((w,s,s2,v), norm)."""
    U, S, Vt = np.linalg.svd(MA, full_matrices=False)
    w, s = U[:, 0], Vt[0]
    U2, S2, V2t = np.linalg.svd(MB, full_matrices=False)
    s2, v = U2[:, 0], V2t[0]
    eA = np.outer(w, s)
    eB = np.outer(s2, v)
    nrm = float(np.sqrt((eA ** 2).sum() + (eB ** 2).sum()))
    if not np.isfinite(nrm) or nrm < 1e-12:
        return None
    return (w, s, s2, v), nrm


def echo_step(pb, x, y, A, B, eps, rng, k, ema, beta=0.9, loss_fn=None):
    """one request, k ghost evaluations: an antithetic pair along the normalised
    EMA direction e plus k-2 random rank-1 pairs, combined as

        g = D_e e + P_perp g_rand,      P_perp = I - e e^T

    which is unbiased: E[D_e e] = <g,e> e and E[P_perp g_rand] = P_perp g.
    The e direction carries no estimation variance at all, so the cosine to the
    true gradient grows with the alignment <g,e>/|g|.
    """
    d, r = A.shape
    W = pb.head_matrix()
    e = lead_rank1(ema[0], ema[1]) if ema is not None else None
    use = (e is not None) and k >= 4
    n_rand = k - 2 if use else k
    dA = np.zeros_like(A)
    dB = np.zeros_like(B)
    De = None

    if W is not None:
        h = pb.prefix(x)
        u = h @ A
        logits0 = pb.tail(h + u @ B)
        factors = [_rand_factors(rng, d, r) for _ in range(n_rand)]
        probes = ([e[0]] + factors) if use else factors
        Ds = struct_deltas(pb, x, y, A, B, eps, probes, loss_fn, logits0)
        if use:
            De, Ds = Ds[0] / e[1], Ds[1:]   # the raw factors have norm e[1]
        for D, (w, s, s2, v) in zip(Ds, factors):
            dA += D * np.outer(w, s) / max(1, n_rand)
            dB += D * np.outer(s2, v) / max(1, n_rand)
        if use:
            w, s, s2, v = e[0]
            eA = np.outer(w, s) / e[1]
            eB = np.outer(s2, v) / e[1]
            c = float((dA * eA).sum() + (dB * eB).sum())
            dA = dA - c * eA + De * eA
            dB = dB - c * eB + De * eB
    else:
        Zs = [(rng.choice([-1.0, 1.0], A.shape), rng.choice([-1.0, 1.0], B.shape))
              for _ in range(n_rand)]
        probes = Zs
        if use:
            w, s, s2, v = e[0]
            probes = [(np.outer(w, s) / e[1], np.outer(s2, v) / e[1])] + Zs
        Ds = dense_deltas(pb, x, y, A, B, eps, probes, loss_fn)
        if use:
            De, Ds = Ds[0], Ds[1:]
            eZA, eZB = probes[0]
        for D, (ZA, ZB) in zip(Ds, Zs):
            dA += D * ZA / max(1, n_rand)
            dB += D * ZB / max(1, n_rand)
        if use:
            c = float((dA * eZA).sum() + (dB * eZB).sum())
            dA = dA - c * eZA + De * eZA
            dB = dB - c * eZB + De * eZB

    if ema is not None:
        ema[0] = beta * ema[0] + (1 - beta) * dA
        ema[1] = beta * ema[1] + (1 - beta) * dB
    return dA, dB, dict(echo=bool(use), n_rand=n_rand)


def random_step(pb, x, y, A, B, eps, rng, k, ema=None, loss_fn=None, beta=0.9):
    """baseline: k random rank-1 antithetic pairs"""
    d, r = A.shape
    W = pb.head_matrix()
    dA = np.zeros_like(A)
    dB = np.zeros_like(B)
    if W is not None:
        h = pb.prefix(x)
        u = h @ A
        logits0 = pb.tail(h + u @ B)
        factors = [_rand_factors(rng, d, r) for _ in range(k)]
        Ds = struct_deltas(pb, x, y, A, B, eps, factors, loss_fn, logits0)
        for D, (w, s, s2, v) in zip(Ds, factors):
            dA += D * np.outer(w, s) / k
            dB += D * np.outer(s2, v) / k
    else:
        Zs = [(rng.choice([-1.0, 1.0], A.shape), rng.choice([-1.0, 1.0], B.shape))
              for _ in range(k)]
        Ds = dense_deltas(pb, x, y, A, B, eps, Zs, loss_fn)
        for D, (ZA, ZB) in zip(Ds, Zs):
            dA += D * ZA / k
            dB += D * ZB / k
    if ema is not None:
        ema[0] = beta * ema[0] + (1 - beta) * dA
        ema[1] = beta * ema[1] + (1 - beta) * dB
    return dA, dB, dict(echo=False, n_rand=k)


# ------------------------------------------------------------------ driver
def run_custom(pb, tasks, steps, step_fn, lr, seed=0, eval_every=100, n_eval=192,
               final_n=512, ood_task=None, switch_at=None, warm_ratio=0.15):
    """Streaming loop with a pluggable step.  tasks is a list of task names and
    switch_at switches from tasks[0] to tasks[1] once, for concept drift."""
    import piggyback as PG
    rng = np.random.default_rng(seed + 999)
    A, B = P.init_socket(rng, pb.d, 8)
    opt = PG.Adam([A.shape, B.shape], lr)
    gens = [P.stream(pb.domain, t, seed) for t in tasks]
    hist = []
    for s in range(steps):
        ti = 0 if (switch_at is None or s < switch_at) else 1
        x, y, present = next(gens[ti])
        if not present:
            continue
        dA, dB, info = step_fn(pb, x, y, A, B, rng)
        step = opt.step([dA, dB])
        A = A + step[0]
        B = B + step[1]
        if s % eval_every == 0 or s == steps - 1:
            e = dict(step=s, task=ti, score=P.score(pb, A, B, tasks[ti], n=n_eval))
            if ood_task and ti == 1:
                e["score_ood"] = P.score(pb, A, B, ood_task, n=n_eval)
            hist.append(e)
    out = dict(final_score=P.score(pb, A, B, tasks[-1], n=final_n), hist=hist,
               r=8, lr=lr)
    if ood_task:
        out["final_ood"] = P.score(pb, A, B, ood_task, n=final_n)
    return out
