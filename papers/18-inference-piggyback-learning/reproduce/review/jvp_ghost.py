"""Forward-mode (JVP) ghost branch for IP-ZOA, written against the paper's own
framework (reproduce/pb_core.py, piggyback.py) so every comparison shares the
backbones, streams, socket initialisation and Adam of the original runs.

For a token-shared linear head W (d x V) and rank-1 probes
    Z_A = w s^T,  Z_B = s' v^T,
the first-order logit change per unit eps is
    Delta_j = (h . w) (s^T B W) + (u . s') (v^T W),          u = h A,
exactly the term the finite-difference ghost branch evaluates at +-eps.
The directional derivative of the loss along probe j is therefore
    D_j = < dL/dlogits , Delta_j >,
which needs the softmax of the served logits (already computed) and the same two
serving-direction products s^T B W and v^T W per probe.  No eps, no extra
log-sum-exp, no V -> d product.  The estimate is the eps -> 0 limit of the
two-point estimator:  g_hat = (1/k) sum_j D_j (w s^T, s' v^T).
"""
import numpy as np

import pb_core as P
import piggyback as PG


def dloss_dlogits(pb, logits, y):
    """Gradient of pb_core.loss_of with respect to the logits (same normalisation)."""
    if pb.loss == "xent":
        L = logits.reshape(-1, logits.shape[-1])
        yy = np.asarray(y).reshape(-1)
        m = L.max(1, keepdims=True)
        p = np.exp(L - m)
        p /= p.sum(1, keepdims=True)
        p[np.arange(yy.size), yy] -= 1.0
        return (p / yy.size).reshape(logits.shape)
    diff = logits - np.asarray(y)
    return 2.0 * diff / diff.size


def ghost_step_jvp(pb, x, y, A, B, eps, rng, mode="jvp", k=32, geom="rad"):
    W = pb.head_matrix()
    if W is None:
        raise ValueError("JVP ghost needs a token-shared linear head")
    d, r = A.shape
    h = pb.prefix(x)
    u = h @ A
    logits0 = pb.tail(h + u @ B)
    G = dloss_dlogits(pb, logits0, y)                 # served softmax minus target
    L0 = P.loss_of(pb, logits0, y)
    BW = B @ W
    dA = np.zeros_like(A)
    dB = np.zeros_like(B)
    for (w, s, s2, v) in PG.probe_set(rng, d, r, k, geom):
        a = h @ w                                      # token axis
        b = u @ s2
        sig = s @ BW                                   # vocabulary axis, d -> V
        nu = v @ W                                     # vocabulary axis, d -> V
        # <G, a sig^T + b nu^T> = sum_t a_t <G_t, sig> + b_t <G_t, nu>
        Gs = G @ sig
        Gn = G @ nu
        D = float(np.sum(a * Gs) + np.sum(b * Gn))
        dA += D * np.outer(w, s)
        dB += D * np.outer(s2, v)
    dA /= k
    dB /= k
    return dA, dB, dict(L_main=L0, L_ghost=[], tail_rows=1 + k, k=k)


def install():
    """Route method 'jvp' through PG.run_stream without touching the original file."""
    orig = PG.ghost_step_struct

    def patched(pb, x, y, A, B, eps, rng, mode="two", k=1, geom="rad"):
        if mode == "jvp":
            return ghost_step_jvp(pb, x, y, A, B, eps, rng, mode, k, geom)
        return orig(pb, x, y, A, B, eps, rng, mode, k, geom)

    PG.ghost_step_struct = patched
