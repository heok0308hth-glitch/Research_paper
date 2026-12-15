"""Rao-Blackwellised forward-mode ghost ("read-out" estimator) for IP-ZOA.

Same head pass as jvp_ghost.ghost_step_jvp with k probes: 2k extra serving-direction rows
R W and, per token, the 2k accumulators C[t,:] = <p_t - e_{y_t}, (R W)_i>.
Rows:  R = [B ; sqrt(d/m) Q^T]  with r + m = 2k  (Q: d x m orthonormal, fresh every request)
       or  R = [B ; m^{-1/2} V^T], V Rademacher.
Read-out (no further use of W):
       dL/dA = h^T C_B          exact, because G B^T = (p-Y)(B W)^T
       dL/dB ~ u^T C_R R_v      unbiased; exact when m >= d
"""
import numpy as np
import jvp_ghost as JG


def rows(rng, d, m, kind):
    if kind == "rad":
        return rng.choice([-1.0, 1.0], (m, d)) / np.sqrt(m)
    m = min(m, d)
    Q, _ = np.linalg.qr(rng.normal(size=(d, m)))
    return Q.T * np.sqrt(d / m)


def ghost_step_readout(pb, x, y, A, B, rng, k=32, kind="orth"):
    W = pb.head_matrix()
    d, r = A.shape
    h = pb.prefix(x); u = h @ A
    logits0 = pb.tail(h + u @ B)
    G = JG.dloss_dlogits(pb, logits0, y)
    R = rows(rng, d, 2 * k - r, kind)
    C = G @ (np.concatenate([B, R]) @ W).T            # the 2k accumulators
    H = h.reshape(-1, d); U = u.reshape(-1, r); C = C.reshape(len(H), -1)
    dA = H.T @ C[:, :r]
    dB = (U.T @ C[:, r:]) @ R
    return dA, dB, dict(L_main=None, L_ghost=[], tail_rows=1 + k, k=k)
