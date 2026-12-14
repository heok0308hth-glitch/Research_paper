"""Experiment 2b - corrected cost model of one piggybacked step.

The first version of this model (exp2_cost.py) charged the structured probe for
one head row per probe but never charged the pass that produces that row, and it
charged a dense probe 2.49% of the inference FLOPs on a 494M model.  Both were
wrong, and in opposite directions:

 * a structured probe needs q_j = B^T s_j applied to *every* column of the head,
   so a separate pass over W reads the whole head again (+5.7% of inference
   traffic on the LLM).  The extra read disappears only when the probes are
   fused into the head pass that the user's answer already performs.  With the
   per-row loss accumulated online (running max, sum-exp, target logit) the
   accumulator is O(k T), not O(k V).
 * a dense probe pushes k T rows through the head: 2 k T d V FLOPs, which on the
   LLM is 186% of the inference, not 2.49%.

Head shape decides whether the rank-1 trick survives at all.  With a head shared
across tokens (LLM, speech, CLS-pooled ViT) each probe costs O((d+T)V).  With a
flattened head (the 16x16 vision toy) the perturbation is no longer separable, so
each probe costs a full head pass over T tokens - the structured and dense probes
cost the same, k head passes.

usage: python exp2b_cost.py
"""
import json
import os

import numpy as np

import pb_core as P
import core_models as CM
from prep_models import build_cached
from exp2_cost import ARCH, E_BIT, E_FLOP, BW, TFLOPS, SLC, INEFF, THERM

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_cost2.json")

# head type: 'shared' = one d -> V linear applied per token, 'flat' = one linear
# over all T*d inputs
HEAD = {"vision": "flat", "llm": "shared", "diffusion": "shared",
        "speech": "shared"}
TILE = 1024          # output-column tile of the fused pass


def infer_bytes(a):
    return 2 * a["P"] + 2 * a["B"] * a["T"] * a["d"] * a["L"]


def infer_flops(a):
    return 2 * a["P"] * a["B"] * a["T"] + 3 * a["B"] * a["T"] * a["V"]


def loss_flops(a):
    return 3 * a["B"] * a["T"] * a["V"]


def ghost(a, k, cfg):
    """(bytes, flops, workspace bytes) of the ghost branch for one request."""
    r, d, V, T, B = a["r"], a["d"], a["V"], a["T"], a["B"]
    head = a["head"]
    if cfg == "struct_fused":
        # one pass over W, fused into the head pass of the main answer
        fl = (2 * B * T * d * r + 2 * k * r * d + 2 * k * B * T * d
              + 2 * k * B * T * r + 4 * k * d * V + 8 * k * B * T * V)
        ws = 4 * (3 * k * B * T + B * T * TILE + k * (d + r))
        return 0.0, fl * INEFF, ws
    if cfg == "struct_unfused":
        fl = (2 * B * T * d * r + 2 * k * r * d + 2 * k * B * T * d
              + 2 * k * B * T * r + 4 * k * d * V + 8 * k * B * T * V)
        # one extra read of the whole head per *step* (streamed once for all
        # probes) plus k V accumulators
        byt = 2 * head + max(0.0, 4 * k * V - 0) * 0
        ws = 4 * (k * V + r * V)
        return max(0.0, 2 * head - 0.0), fl * INEFF, ws
    if cfg == "dense_fused":
        # k T perturbed rows through the shared head, loss accumulated per row
        fl = 2 * k * B * T * d * V + 2 * k * B * T + 8 * k * B * T * V
        ws = 4 * (2 * k * B * T * d + 3 * k * B * T + B * T * TILE)
        return max(0.0, ws - SLC), fl * INEFF, ws
    if cfg == "flat_head":
        # flattened head: every probe is a full head pass over T tokens
        fl = 2 * k * head * T * B + 8 * k * B * T * V
        ws = 4 * (2 * k * B * T * d + 3 * k * B * T)
        return max(0.0, ws - SLC), fl * INEFF, ws
    if cfg == "struct_cls":
        # counterfactual: the same probe on a pooled (single token) latent, i.e.
        # a CLS-pooled ViT whose head is shared per token
        fl = (2 * B * T * d * r + 2 * k * r * d + 2 * k * B * d
              + 2 * k * B * r + 4 * k * d * V + 8 * k * B * V)
        ws = 4 * (3 * k * B + B * TILE + k * (d + r))
        return 0.0, fl * INEFF, ws
    if cfg == "mid":
        fl = k * (2 * (head + a["block"]) * B + 2 * 2 * B * T * d + loss_flops(a))
        ws = k * B * T * d * 2 * 4 + k * V * 4 + (head + a["block"]) * 2
        return max(0.0, ws - SLC), fl * INEFF, ws
    raise KeyError(cfg)


def analyse(domain, k=32, cfg="struct_fused"):
    a = ARCH[domain]
    B_inf, f_inf = infer_bytes(a), infer_flops(a)
    gb, gf, ws = ghost(a, k, cfg)
    tail = a["head"] + (a["block"] if cfg == "mid" else 0)
    t_inf = max(B_inf / BW, f_inf / TFLOPS)
    t_gh = max(gb / BW, gf / TFLOPS)
    P_inf = (THERM["P_idle"] + THERM["c"] * 2.9 ** 3 * min(1.0, (f_inf / TFLOPS) / t_inf)
             + (B_inf / t_inf) * 8 * E_BIT)
    P_gh = (THERM["P_idle"] + THERM["c"] * 2.9 ** 3 * min(1.0, (gf / TFLOPS) / max(t_gh, 1e-12))
            + (gb / max(t_gh, 1e-12)) * 8 * E_BIT)
    E_inf, E_gh = P_inf * t_inf, P_gh * t_gh
    return dict(domain=domain, cfg=cfg, k=k, head=HEAD[domain], params=a["P"],
                tail_params=tail, tail_kb=tail * 2 / 1024,
                infer_bytes_MB=B_inf / 1e6, piggy_bytes_KB=gb / 1e3,
                piggy_bytes_pct=100 * gb / B_inf, sram_ws_kb=ws / 1e3,
                fits_slc=bool(ws <= SLC),
                infer_flops_GF=f_inf / 1e9, piggy_flops_GF=gf / 1e9,
                piggy_flops_pct=100 * gf / f_inf,
                t_inf_ms=t_inf * 1e3, t_piggy_ms=t_gh * 1e3, t_pct=100 * t_gh / t_inf,
                E_inf_mJ=E_inf * 1e3, E_piggy_mJ=E_gh * 1e3, E_pct=100 * E_gh / E_inf,
                P_inf_W=P_inf, P_piggy_W=P_gh)


def tss(P_tot):
    from scipy.special import lambertw
    A = THERM["R_th"] * (P_tot + THERM["P_idle"])
    Bc = THERM["R_th"] * THERM["P_L0"]
    z = -Bc * THERM["beta"] * np.exp(THERM["beta"] * A)
    if z < -1 / np.e:
        return float("inf")
    return THERM["T_ref"] + A - (1 / THERM["beta"]) * lambertw(z, 0).real


def thermal_intermittent(domain, k=32, cfg="struct_fused"):
    r = analyse(domain, k, cfg)
    E_inf, E_gh = r["E_inf_mJ"] * 1e-3, r["E_piggy_mJ"] * 1e-3
    out = []
    for dt in [3600.0, 600.0, 120.0, 30.0, 5.0, 2.0]:
        Pb, Pe = E_inf / dt, E_gh / dt
        T0, T1 = tss(Pb), tss(Pb + Pe)
        out.append(dict(dt_user_s=dt, req_per_hour=3600 / dt, P_base_mW=1e3 * Pb,
                        P_extra_mW=1e3 * Pe, T_base_C=T0, T_piggy_C=T1,
                        dT_mK=1e3 * (T1 - T0)))
    return out


def thermal_continuous(domain, k=32, cfg="struct_fused"):
    r = analyse(domain, k, cfg)
    frac = r["E_piggy_mJ"] / r["E_inf_mJ"]
    out = []
    for P_base in [1.0, 2.0, 3.0, 4.0, 5.0]:
        P_pig = P_base * frac
        T0, T1 = tss(P_base), tss(P_base + P_pig)
        out.append(dict(P_base_W=P_base, overhead_pct=100 * frac, P_pig_mW=1e3 * P_pig,
                        T_base_C=T0, T_always_C=T1, dT_mK=1e3 * (T1 - T0)))
    return out


def main():
    rows = {}
    for dm in ARCH:
        rows[dm] = {}
        cfgs = ["struct_fused", "struct_unfused", "dense_fused"]
        if HEAD[dm] == "flat":
            cfgs = ["flat_head", "dense_fused", "struct_cls"]
        for cfg in cfgs:
            for k in [1, 8, 32, 64, 128]:
                rows[dm][f"{cfg}_k{k}"] = analyse(dm, k, cfg)
        rows[dm]["mid_k32"] = analyse(dm, 32, "mid")
    th = {dm: thermal_intermittent(dm) for dm in ARCH}
    tc = {dm: thermal_continuous(dm) for dm in ARCH}
    out = dict(arch=ARCH, head=HEAD, rows=rows, thermal=th, thermal_cont=tc, tile=TILE,
               constants=dict(E_BIT=E_BIT, E_FLOP=E_FLOP, BW=BW, TFLOPS=TFLOPS,
                              SLC=SLC, INEFF=INEFF))
    json.dump(out, open(OUT, "w"), indent=1)
    for dm in rows:
        for key in [k for k in rows[dm] if k.endswith("_k32")]:
            r = rows[dm][key]
            print("%-10s %-18s bytes %8.1f KB (%7.3f%%)  FLOP %7.2f%%  t %6.2f%%  "
                  "E %6.3f%% (%6.2f mJ)  ws %7.1f KB fits=%s" % (
                      dm, key, r["piggy_bytes_KB"], r["piggy_bytes_pct"],
                      r["piggy_flops_pct"], r["t_pct"], r["E_pct"], r["E_piggy_mJ"],
                      r["sram_ws_kb"], r["fits_slc"]))
    print()
    for dm in th:
        print(dm, "dT(mK):", [(int(s["dt_user_s"]), round(s["dT_mK"], 3)) for s in th[dm]])
        print(dm, "cont: overhead %.2f%%" % tc[dm][0]["overhead_pct"],
              [(s["P_base_W"], round(s["dT_mK"], 1)) for s in tc[dm]])


if __name__ == "__main__":
    main()
