"""bio_lib.py -- self-healing pilot infrastructure (numpy, CPU, no autograd).

Forward pass and weight layout come from `paper-20-phase-multiplex/model23.py`
(ONNX-gated distilgpt2 / safetensors gpt2 / SmolLM2-135M); this module adds what
the healing experiment needs:

  * fixed eval windows (text CE, induction CE) computed with float32 logits
    (model23.logits upcasts to float64 -- 2x slower on this CPU),
  * per-component SVD cache,
  * damage operators (spectral gain, rank-1, 4-bit with a window, pruning, bit flip),
  * heal operators (certified-spectrum restore, certified-subspace restore,
    energy servoing, ablation, interpolation, random control),
  * the free-gradient (delta = p - y) readout patch of paper 19, with a
    self-tolerant (self-subspace-orthogonal) input projection.

Nothing here trains on labels: the patch target is the next token of the text
stream the model is already reading.
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "paper-20-phase-multiplex"))
import model23 as M  # noqa: E402

SMITH = os.path.join(HERE, "..", "paper-19-new-concept", "data19", "smith.txt")
ALICE = os.path.join(HERE, "data", "alice.txt")

# ---------------------------------------------------------------- model
class LM(M.LM):
    def forward_h(self, ids):
        """Residual stream after the last block (pre ln_f) and per-block stream."""
        T = len(ids)
        h = self.embed(ids, 0)
        pos = np.arange(T)
        hs = [h]
        for l in range(self.NL):
            h, _, _, _ = self._attn(h, l, None, None, None, pos)
            hs.append(h)
        return h, hs

    def logits_f32(self, h, rows=None):
        if rows is None:
            rows = slice(None)
        hn = self._norm(h[rows], self.lnf)
        return (hn @ self.wte.T).astype(np.float32)


def load(name="distilgpt2"):
    base, tokpath = M.load(name)
    lm = object.__new__(LM)
    lm.__dict__.update(base.__dict__)
    lm.tok(tokpath)
    return lm


# ---------------------------------------------------------------- data
def text_ids(lm, path=None, limit=None):
    path = path or SMITH
    txt = open(path, encoding="utf-8", errors="ignore").read()
    if limit:
        txt = txt[:limit]
    return np.array(lm.encode(txt), dtype=np.int64)


def windows(ids, n_win, win, start=0, stride=None):
    stride = stride or win
    out = []
    for i in range(n_win):
        a = start + i * stride
        if a + win > len(ids):
            a = len(ids) - win
        out.append(ids[a:a + win])
    return out


def ce_of_logits(z, y):
    """z: (T,V) float32 logits, y: (T,) targets -> summed nats, count."""
    mx = z.max(-1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(z - mx).sum(-1))
    ll = z[np.arange(len(y)), y] - lse
    return float(-ll.sum()), len(y)


def eval_text(lm, wins):
    tot, cnt = 0.0, 0
    for ids in wins:
        h, _ = lm.forward_h(ids)
        z = lm.logits_f32(h)
        s, c = ce_of_logits(z[:-1], np.asarray(ids[1:]))
        tot += s
        cnt += c
    return tot / cnt


def _induction_seqs(lm, n_seq=12, seg=20, seed=0):
    rng = np.random.default_rng(seed)
    # content tokens: mid-frequency english word pieces, no specials
    ids = text_ids(lm, limit=200000)
    pool = np.unique(ids)
    pool = pool[pool >= 1000]
    seqs = []
    for _ in range(n_seq):
        a = rng.choice(pool, size=seg, replace=False).astype(np.int64)
        seqs.append(np.concatenate([a, a]))
    return seqs


def eval_induction(lm, seqs, seg=20):
    """CE on the second copy only (positions seg..2seg-1); induction heads carry it."""
    tot, cnt = 0.0, 0
    for ids in seqs:
        h, _ = lm.forward_h(ids)
        z = lm.logits_f32(h)
        sl = slice(seg, 2 * seg)
        s, c = ce_of_logits(z[sl], ids[sl])
        tot += s
        cnt += c
    return tot / cnt


# ---------------------------------------------------------------- components
COMPONENTS = {
    # name -> block dict key (GPT-2 and Llama share the o/mlp names where they overlap)
    "attn.o": "o",
    "mlp.f1": "f1",
    "mlp.f2": "f2",
    "attn.q": "q",
    "attn.k": "k",
    "attn.v": "v",
    "mlp.down": "down",
    "mlp.up": "up",
}


def get_W(lm, l, comp):
    key = COMPONENTS[comp]
    return lm.layers[l][key][0]


def set_W(lm, l, comp, W):
    key = COMPONENTS[comp]
    old = lm.layers[l][key]
    lm.layers[l][key] = (np.ascontiguousarray(W, dtype=np.float32), old[1])


# ---------------------------------------------------------------- damage
def dmg_spectral(W, ch, delta):
    """Additive wound of size |delta| along singular channel `ch` (0-based).

    E = delta * u_ch v_ch^T  ->  sigma_ch moves by exactly |delta|, basis untouched.
    """
    U, s, Vt = np.linalg.svd(W.astype(np.float64), full_matrices=False)
    u, v = U[:, ch], Vt[ch]
    return (W + np.float32(delta) * np.outer(u, v).astype(np.float32)).astype(np.float32)


def dmg_gain(W, ch, gamma, k=8):
    """Scale the top-`ch+1`... no: scale singular channel `ch` by (1+gamma). Pure gain wound."""
    U, s, Vt = np.linalg.svd(W.astype(np.float64), full_matrices=False)
    s2 = s.copy()
    s2[ch] *= (1.0 + gamma)
    return ((U * s2) @ Vt).astype(np.float32)


def dmg_rank1(W, delta, seed=0, unit=False):
    """Dense rank-1 wound with random directions, Frobenius norm |delta| if not unit."""
    rng = np.random.default_rng(seed)
    m, n = W.shape
    a = rng.standard_normal(m).astype(np.float64)
    b = rng.standard_normal(n).astype(np.float64)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    return (W + np.float32(delta) * np.outer(a, b).astype(np.float32)).astype(np.float32)


def dmg_q4(W, window_q=None):
    """4-bit per-tensor quantization. window_q=None -> absmax window (mild, no saturation);
    window_q=0.5 -> the window covers only the 50th percentile of |w|, the rest saturates."""
    a = float(np.abs(W).max())
    if window_q is not None:
        a = float(np.quantile(np.abs(W).ravel(), window_q))
    if a <= 0:
        return W.copy()
    step = 2.0 * a / 15.0
    q = np.round(np.clip(W, -a, a) / step) * step
    return q.astype(np.float32)


def dmg_prune(W, frac=0.5):
    th = np.quantile(np.abs(W).ravel(), frac)
    return np.where(np.abs(W) < th, 0.0, W).astype(np.float32)


def dmg_bitflip(W, n=8, mult=4.0, seed=0):
    """Hardware-style sparse fault: n entries multiplied by `mult` (exponent-bit flip)."""
    rng = np.random.default_rng(seed)
    W2 = W.copy()
    idx = rng.choice(W.size, size=n, replace=False)
    flat = W2.ravel()
    flat[idx] *= mult
    return W2


def dmg_scale(W, g):
    return (W * np.float32(g)).astype(np.float32)


def dmg_spec(W, mode="gain", c_rel=3.0, k=1):
    """Wounds written in W's OWN singular basis, Frobenius-normalised to c = c_rel*sigma_0.

    'gain' : E = c u0 v0^T               -- pure gain, one channel
    'gaink': E = (c/sqrt k) sum_i<k ui vi^T -- pure gain, k channels
    'dir'  : E = (c/sqrt2)(u0 v1^T + u1 v0^T) -- pure direction (zero diagonal), same size
    """
    U, s, Vt = svd32(W, k + 1)
    c = c_rel * float(s[0])
    if mode == "gain":
        E = c * np.outer(U[:, 0], Vt[0])
    elif mode == "gaink":
        E = (c / np.sqrt(k)) * (U[:, :k] @ Vt[:k])
    elif mode == "dir":
        E = (c / np.sqrt(2)) * (np.outer(U[:, 0], Vt[1]) + np.outer(U[:, 1], Vt[0]))
    else:
        raise ValueError(mode)
    assert k + 1 <= U.shape[1]
    return (W + E.astype(np.float32) * (W.dtype == np.float32)).astype(np.float32)


# ---------------------------------------------------------------- heal
def svd32(W, K=None):
    """Top-K singular triplets in float32 (K=None -> all)."""
    U, s, Vt = np.linalg.svd(np.asarray(W, np.float32), full_matrices=False)
    if K is not None:
        U, s, Vt = U[:, :K], s[:K], Vt[:K]
    return (np.ascontiguousarray(U, np.float32), np.ascontiguousarray(s, np.float32),
            np.ascontiguousarray(Vt, np.float32))


def tri(X, K):
    """Slice a (U, s, Vt) tuple to rank K."""
    return (X[0][:, :K], X[1][:K], X[2][:K])


def certd(X, K):
    U, s, Vt = tri(X, K)
    return dict(s=s, U=U, Vt=Vt)


def accounting_full(W, Wt, Ks, Kmax, taus=(0.1, 0.5, 1.0)):
    """One full SVD of W: spectral account of E=Wt-W in W's basis (scalars only),
    plus the top-Kmax triplets of W and of Wt for the heals."""
    U, s, Vt = np.linalg.svd(np.asarray(W, np.float32), full_matrices=False)
    E = (np.asarray(Wt, np.float32) - np.asarray(W, np.float32)).astype(np.float64)
    M = U.T.astype(np.float64) @ E @ Vt.T.astype(np.float64)
    tot = float((M * M).sum())
    d = np.diag(M)
    s1 = np.linalg.svd(np.asarray(Wt, np.float32), compute_uv=False)
    rel = np.abs(s1 - s) / np.maximum(s, 1e-12)
    acc = dict(rel_norm=float(np.linalg.norm(E) / np.linalg.norm(W)),
               gain=float((d * d).sum() / max(tot, 1e-30)),
               in_topk={int(k): float((M[:k, :k] ** 2).sum() / max(tot, 1e-30)) for k in Ks},
               diag_topk={int(k): float((d[:k] ** 2).sum() / max(tot, 1e-30)) for k in Ks},
               need={str(t): int((rel > t).sum()) for t in taus})
    del M, E, d, rel, s1
    U0 = np.ascontiguousarray(U[:, :Kmax], np.float32)
    V0 = np.ascontiguousarray(Vt[:Kmax], np.float32)
    s0 = np.ascontiguousarray(s[:Kmax], np.float32)
    del U, Vt, s
    U1, s1b, V1 = svd32(Wt, Kmax)
    return acc, (U0, s0, V0), (U1, s1b, V1)


def cert_of(W, K):
    """The 'genome': top-K singular triplets of the clean weight (setpoints + axes)."""
    U, s, Vt = svd32(W, K)
    return dict(s=s, U=U, Vt=Vt)


def heal_sigma(Wt, obs, cert, K, tau=0.2):
    """Restore the top-K singular VALUES to the certified ones; keep the observed basis.
    Needs K stored floats (setpoints) + the observed spectrum of the wounded weight.
    Channels whose divergence is below tau (relative) are left alone."""
    U, s, Vt = obs
    K = min(K, len(s), len(cert["s"]))
    ds = (cert["s"][:K] - s[:K]).astype(np.float32)
    ds[np.abs(ds) < tau * np.abs(cert["s"][:K])] = 0.0
    return (Wt + (U[:, :K] * ds) @ Vt[:K]).astype(np.float32)


def heal_subspace(Wt, obs, cert, K):
    """Restore the top-K certified rank-K component (values AND axes), keep the
    observed complement."""
    U, s, Vt = obs
    K = min(K, len(s), len(cert["s"]))
    top_obs = (U[:, :K] * s[:K]) @ Vt[:K]
    top_cert = (cert["U"][:, :K] * cert["s"][:K]) @ cert["Vt"][:K]
    return (Wt - top_obs + top_cert).astype(np.float32)


def heal_ablate(Wt, obs, cert, K):
    """Cut the certified top-K input/output channel pair out of the wounded component."""
    K = min(K, len(cert["s"]))
    Pi = cert["Vt"][:K].T          # input-side directions (n, K)
    Po = cert["U"][:, :K]         # output-side directions (m, K)
    return (Wt - (Wt @ Pi) @ Pi.T - Po @ (Po.T @ Wt)
            + Po @ (Po.T @ Wt @ Pi) @ Pi.T).astype(np.float32)


def heal_graft(Wt, obs, cert, K, lam=0.5):
    """Certified top-K component + a *shrunk* residual:  W_cert^K + lam*(Wt - W_obs^K).

    lam=1 keeps the observed tail (function, but also noise); lam=0 emits scar only.
    Reference-free: needs the certified top-K triplets and the wounded matrix.
    """
    U, s, Vt = obs
    K = min(K, len(s), len(cert["s"]))
    top_obs = (U[:, :K] * s[:K]) @ Vt[:K]
    top_cert = (cert["U"][:, :K] * cert["s"][:K]) @ cert["Vt"][:K]
    return (top_cert + np.float32(lam) * (Wt - top_obs)).astype(np.float32)


def heal_random(Wt, obs, cert, K, seed=0):
    """Control: the same corrections ds as heal_sigma, on random orthonormal axes."""
    U, s, Vt = obs
    K = min(K, len(s), len(cert["s"]))
    ds = (cert["s"][:K] - s[:K]).astype(np.float32)
    rng = np.random.default_rng(seed)
    m, n = Wt.shape
    a, _ = np.linalg.qr(rng.standard_normal((m, K)))
    q, _ = np.linalg.qr(rng.standard_normal((n, K)))
    b = q.T
    return (Wt + (a * ds) @ b).astype(np.float32)


def spectral_accounting(W, Wt, Ks=(1, 2, 4, 8, 16, 32, 64)):
    """Read the wound E = Wt - W in W's own singular basis.

    M = U^T E V.  diag(M) is the gain part (what a setpoint can express),
    offdiag(M) is the direction part.  M[:k,:k] is the part of the wound that a
    rank-k certified subspace can remove at all.
    """
    U, s, Vt = svd32(W)
    E = (Wt.astype(np.float32) - W).astype(np.float64)
    M = U.T.astype(np.float64) @ E @ Vt.T.astype(np.float64)
    tot = float((M * M).sum())
    if tot <= 0:
        return dict(rel_norm=0.0, gain=0.0, in_topk={k: 0.0 for k in Ks}, diag_topk={k: 0.0 for k in Ks})
    d = np.diag(M)
    return dict(
        rel_norm=float(np.linalg.norm(E) / np.linalg.norm(W)),
        gain=float((d * d).sum() / tot),
        in_topk={int(k): float((M[:k, :k] ** 2).sum() / tot) for k in Ks},
        diag_topk={int(k): float((d[:k] ** 2).sum() / tot) for k in Ks},
        tail_diag=float((d[max(Ks):] ** 2).sum() / tot),
    )


def heal_interp(Wt, Wc, lam):
    return ((1 - lam) * Wt.astype(np.float64) + lam * Wc.astype(np.float64)).astype(np.float32)


# ---------------------------------------------------------------- free-gradient readout patch
class ReadoutPatch:
    """z <- z + (h A) C, fitted with delta = p - y only (no backprop through the model).

    gate='free'  : A random init, both A and C trained.
    gate='ortho' : A's columns span the *complement* of the top-K activation subspace,
                   so the patch is exactly silent on h that live in the self-subspace.
    """

    def __init__(self, lm, r=8, seed=0, gate="free", self_basis=None):
        self.lm = lm
        self.r = r
        self.D = lm.D
        self.V = lm.V
        self.t = 0
        rng = np.random.default_rng(seed)
        if gate == "ortho":
            assert self_basis is not None
            B = self_basis  # (D, K) orthonormal, the self-subspace
            P = np.eye(self.D, dtype=np.float32) - B @ B.T
            R = P @ rng.standard_normal((self.D, r)).astype(np.float32)
            Q, _ = np.linalg.qr(R)
            self.A = Q.astype(np.float32)
        else:
            self.A = (rng.standard_normal((self.D, r)) / np.sqrt(self.D)).astype(np.float32)
        self.C = (0.01 * rng.standard_normal((r, self.V))).astype(np.float32)
        self.mA = np.zeros_like(self.A)
        self.vA = np.zeros_like(self.A)
        self.mC = np.zeros_like(self.C)
        self.vC = np.zeros_like(self.C)
        self.gate = gate

    def logits(self, h):
        hn = self.lm._norm(h, self.lm.lnf)
        z = (hn @ self.lm.wte.T).astype(np.float32)
        z = z + ((hn @ self.A) @ self.C).astype(np.float32)
        return z

    def step(self, h, y, lr=0.02, b1=0.9, b2=0.999, eps=1e-12):
        """One delta-only update (normalised gradient descent).
        h: (T,D) pre-ln_f stream, y: (T,) targets.  No backprop through the model."""
        hn = self.lm._norm(h, self.lm.lnf)
        g = (hn @ self.A).astype(np.float32)           # (T,r) gate values
        z = hn @ self.lm.wte.T + g @ self.C
        # position t predicts token t+1
        z, g, hn = z[:-1], g[:-1], hn[:-1]
        yy = np.asarray(y)[1:]
        mx = z.max(-1, keepdims=True)
        p = np.exp(z - mx)
        p /= p.sum(-1, keepdims=True)
        delta = p
        delta[np.arange(len(yy)), yy] -= 1.0          # delta = p - y  (exact dCE/dz)
        T = len(yy)
        for P, dP in ((self.C, (g.T @ delta) / T),
                      (self.A, (hn.T @ (delta @ self.C.T)) / T)):
            n = float(np.linalg.norm(dP))
            if n > 0:
                P -= (lr * dP / n).astype(np.float32)
        self.t += 1
        return float(-(z[np.arange(T), yy] - (mx[:, 0] + np.log(np.exp(z - mx).sum(-1)))).mean())


def self_basis(lm, wins, K=64):
    """Top-K principal directions of the pre-ln_f residual stream on clean text."""
    Hs = []
    for ids in wins:
        h, _ = lm.forward_h(ids)
        Hs.append(h)
    H = np.concatenate(Hs, 0).astype(np.float64)
    H = H - H.mean(0, keepdims=True)
    C = H.T @ H / len(H)
    w, V = np.linalg.eigh(C)
    return V[:, ::-1][:, :K].astype(np.float32)


# ---------------------------------------------------------------- repro helpers
def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        return o
    with open(path, "w") as f:
        json.dump(conv(obj), f, ensure_ascii=False, indent=1)
