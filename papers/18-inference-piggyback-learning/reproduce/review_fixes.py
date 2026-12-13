"""Review pass (2026-12-13): every derived number the external review re-checked.

Three groups:

  A. M1 - the fused exact socket gradient.  At a late tap the exact gradient of a
     linear head is dL/dh = (softmax - onehot) W, which the same head pass can
     accumulate with online softmax; the paper therefore has to price it and to
     say where zeroth-order probing is the only option.  Here we (i) reproduce
     the fused gradient numerically against autodiff, (ii) count its arithmetic.
  B. M2 - the cost of a learning step against a *serving* pass, which computes
     the head at the last position only.  The v1 cost table booked the T-token
     head as part of inference.
  C. M5 - the derived numbers the text quotes (sample complexity, echo law,
     probe FLOPs, working set, measured/model scaling).

usage: python review_fixes.py  -> results_review.json
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_review.json")
res = {}

# ---------------------------------------------------------------- A. M1
def fused_exact_gradient(d=128, V=512, T=8, r=4, tile=128, seed=0):
    """Autodiff against a streaming implementation of dL/dtheta.

    The streaming version never materialises the logits of a tile: it keeps
    (m, l) for the online softmax, the target row, and accumulates
    G = (softmax - onehot) W^T column block by column block.
    """
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(T, d))
    W = rng.normal(size=(d, V)) / math.sqrt(d)
    y = rng.integers(0, V, size=T)
    A = rng.normal(size=(d, r)) / math.sqrt(d)
    B = rng.normal(size=(r, d)) * 0.1

    import torch
    ht = torch.tensor(h, dtype=torch.float64)
    Wt = torch.tensor(W, dtype=torch.float64)
    At = torch.tensor(A, dtype=torch.float64, requires_grad=True)
    Bt = torch.tensor(B, dtype=torch.float64, requires_grad=True)
    z = (ht + (ht @ At) @ Bt) @ Wt
    loss = (torch.logsumexp(z, dim=1) - z[torch.arange(T), torch.tensor(y)]).mean()
    loss.backward()
    gA, gB = At.grad.numpy().copy(), Bt.grad.numpy().copy()

    # streaming (fused) version, one column tile at a time
    u = h @ A
    hp = h + u @ B
    # one streaming pass with the FlashAttention rescaling: the softmax weights
    # of the tiles already seen are rescaled whenever a later tile raises the row
    # maximum, so the accumulated matrix is the exact exp(z - m) W^T at the end.
    G = np.zeros((T, d))
    m = np.full((T, 1), -np.inf)
    l = np.zeros((T, 1))
    for c0 in range(0, V, tile):
        Wc = W[:, c0:c0 + tile]
        zc = hp @ Wc                          # 2 d n_b per token
        m_new = np.maximum(m, zc.max(axis=1, keepdims=True))
        alpha = np.exp(m - m_new)
        e = np.exp(zc - m_new)
        G *= alpha
        G += e @ Wc.T                         # 2 d n_b per token
        l = alpha * l + e.sum(axis=1, keepdims=True)
        m = m_new
    G /= l
    for t in range(T):
        G[t] -= W[:, y[t]]                    # the onehot term, no rescaling
    G /= T
    fB = u.T @ G                              # r x d
    fA = h.T @ (G @ B.T)                      # d x r
    err = max(np.abs(fA - gA).max() / max(np.abs(gA).max(), 1e-12),
              np.abs(fB - gB).max() / max(np.abs(gB).max(), 1e-12))
    return err


res["m1"] = dict(
    fused_vs_autodiff_rel_error=fused_exact_gradient(),
    fused_vs_autodiff_rel_error_seed1=fused_exact_gradient(seed=1, tile=64),
)


def flops(base_d=896, base_V=32000, base_T=256, k=32, r=8):
    """Arithmetic of one LLM-shaped request, in FLOPs."""
    d, V, T = base_d, base_V, base_T
    head_once = 2 * d * V                     # one position through the head
    head_all = 2 * T * d * V                  # T positions (what the loss needs)
    ghost = 4 * k * d * V + 2 * k * T * (d + r) + 8 * k * T * V
    body = 2 * (494e6 - d * V) * T
    serving = body + head_once
    return dict(body_GF=body / 1e9, head_once_GF=head_once / 1e9,
                head_all_GF=head_all / 1e9, ghost_GF=ghost / 1e9,
                serving_GF=serving / 1e9,
                extra_GF=(head_all - head_once + ghost) / 1e9,
                extra_pct=100 * (head_all - head_once + ghost) / serving,
                # with the measured head-stage ratio of 1.98 (Section 5.9)
                extra_pct_measured=100 * (1.98 * head_all - head_once) / serving,
                # against the FLOP model's own all-token denominator
                extra_pct_all_token_basis=100 * (1.98 * head_all) / (serving + head_all - head_once))


res["m2_llm"] = flops()


def flops_gpt2(seq=32, scored=23, V=50257, d=768, params=82e6):
    body_tok = 2 * (params - d * V)
    head_tok = 2 * d * V
    serving = seq * body_tok + head_tok
    loss_head = scored * head_tok
    ghost = 0.366 * loss_head            # ghost/head = 36.6% at k=32 (Section 5.13)
    extra = loss_head - head_tok + ghost
    return dict(serving_GF=serving / 1e9, loss_head_GF=loss_head / 1e9,
                ghost_GF=ghost / 1e9, extra_GF=extra / 1e9,
                extra_pct=100 * extra / serving,
                head_share_pct=100 * head_tok / (body_tok + head_tok),
                extra_pct_scoring_one=100 * ((head_tok - head_tok) + 0.0307 * head_tok) / serving)


res["m2_gpt2"] = flops_gpt2()


def per_domain_extras():
    """Extra work against the serving basis, per domain of Table 4."""
    arch = {
        "llm":       dict(P=494e6, d=896, T=256, V=32000, r=8, head=896 * 32000),
        "diffusion": dict(P=300e6, d=320, T=1024, V=320, r=8, head=320 * 320),
        "speech":    dict(P=8e6, d=256, T=64, V=64, r=8, head=256 * 64),
        "vision":    dict(P=22e6, d=384, T=197, V=1000, r=8, head=384 * 1000),
    }
    k = 32
    out = {}
    for dm, a in arch.items():
        body = 2 * (a["P"] - a["head"]) * a["T"]
        if dm == "vision":       # head spans the token axis: k full head passes
            ghost = k * (2 * a["head"] * a["T"] / a["T"] + 3 * a["T"] * a["V"] + 2 * a["T"] * a["V"])
        else:
            ghost = 4 * k * a["d"] * a["V"] + 2 * k * a["T"] * (a["d"] + a["r"]) + 8 * k * a["T"] * a["V"]
        head_once = 2 * a["d"] * a["V"]
        head_all = 2 * a["T"] * a["d"] * a["V"] if dm != "vision" else 0.0
        serving = body + head_once
        out[dm] = dict(serving_GF=serving / 1e9,
                       extra_GF=(head_all - head_once + ghost) / 1e9,
                       extra_pct=100 * (head_all - head_once + ghost) / serving,
                       all_token_pct=100 * ghost / (serving + head_all - head_once),
                       all_token_pct_ineff=200 * ghost / (serving + head_all - head_once))
    return out


res["m2_domains"] = per_domain_extras()

# ---------------------------------------------------------------- C. M5
P_ = 1024
res["cor2"] = dict(k_rho03=(P_ - 1) * 0.3 ** 2 / (1 - 0.3 ** 2),
                   k_rho05=(P_ - 1) * 0.5 ** 2 / (1 - 0.5 ** 2),
                   k_rho03_1e5=(1e5 - 1) * 0.09 / 0.91)


def echo_law(a, P=P_, k=32):
    return (1 + (1 - a * a) * (P - 2) / (k - 2)) ** -0.5


res["echo"] = dict(a0_echo=echo_law(0.0), a0_random=(1 + (P_ - 1) / 32) ** -0.5,
                   a06=echo_law(0.6), a09=echo_law(0.9), a031=echo_law(0.306))

# structured probe arithmetic at the synthetic benchmark shape of Section 5.8
d, V, T, k = 256, 4096, 64, 32
res["probe_flops"] = dict(
    dense_GF=8.72,
    two_kdV_GF=2 * k * d * V / 1e9,
    four_kdV_GF=4 * k * d * V / 1e9,
    loss_GF=8 * k * T * V / 1e9,
    structured_GF=(4 * k * d * V + 2 * k * T * (d + 8) + 8 * k * T * V) / 1e9,
)
res["probe_flops"]["ratio_2kdV"] = 8.72 / (2 * k * d * V / 1e9 + 8 * k * T * V / 1e9)
res["probe_flops"]["ratio_4kdV"] = 8.72 / res["probe_flops"]["structured_GF"]

# working set of the fused pass on the LLM shape
d, V, T, k, nb = 896, 32000, 256, 32, 1024
res["working_set"] = dict(
    state_3kT_kB=3 * k * T * 4 / 1024, state_6kT_kB=6 * k * T * 4 / 1024,
    tile_fp32_kB=T * nb * 4 / 1024, tile_W_fp16_kB=d * nb * 2 / 1024,
    total_kB=(6 * k * T * 4 + T * nb * 4 + d * nb * 2) / 1024)

res["thermal_scale"] = dict(mK_model=3.14,
                            mK_low=3.14 * 1.24, mK_median=3.14 * 1.58, mK_high=3.14 * 1.97)

res["ghost_share"] = dict(ghost_over_head=0.366, head_share_gpt2=47.0,
                          ghost_share=36.6 * 47.0 / 100.0)

# Table 18 (MoE): the p = 0.9241 and p = 0.75 rows against p = 1
moe = json.load(open(os.path.join(HERE, "results_moe.json")))


def lookup(d, *keys):
    cur = d
    for kk in keys:
        if isinstance(cur, dict) and kk in cur:
            cur = cur[kk]
        elif isinstance(cur, list):
            cur = cur[kk]
        else:
            return None
    return cur


res["moe_checks"] = {"keys": list(moe.keys())[:12]}

json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
