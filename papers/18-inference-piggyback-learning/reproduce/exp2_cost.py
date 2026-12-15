"""Experiment 2 - cost of a piggybacked step against the inference it rides on.

Per user request, fp16 weights, phone-class SoC.

  baseline      : all weights + activations to DRAM, one loss evaluation.
  dense probe   : k perturbed latents (k x T x d) are built and pushed through
                  the tail (reference implementation used in the accuracy runs).
  structured    : rank-1 probes Z_A = w s^T, Z_B = s' v^T evaluated as
                      y_j = y_0 + eps [ (h.w)(s^T B W) + (u.s')(v^T W) ]
                  so only k x V accumulators exist; no k x T x d object and no
                  second streaming of W beyond one row per probe.
  mid tap       : nonlinear tail - the latents must be materialised and the tail
                  is re-read (the tap position buys expressivity with bytes).

Wall time of the reference implementation is measured as a sanity check.
"""
import json
import os
import time

import numpy as np
from scipy.special import lambertw

import pb_core as P
import core_models as CM
from prep_models import build_cached

HERE = os.path.dirname(os.path.abspath(__file__))

ARCH = {
    "vision":    dict(P=22e6, d=384, L=12, T=197, V=1000, r=8, B=1,
                      head=384 * 1000, block=12 * 384 ** 2),
    "llm":       dict(P=494e6, d=896, L=24, T=256, V=32000, r=8, B=1,
                      head=896 * 32000, block=12 * 896 ** 2),
    "diffusion": dict(P=300e6, d=320, L=16, T=1024, V=320, r=8, B=1,
                      head=320 * 320, block=12 * 320 ** 2),
    "speech":    dict(P=8e6, d=256, L=8, T=64, V=64, r=8, B=1,
                      head=256 * 64, block=12 * 256 ** 2),
}

E_BIT = 5e-12
E_FLOP = 0.2e-12
BW = 30e9
TFLOPS = 8e12
SLC = 8 * 1024 * 1024
INEFF = 2.0                 # ghost kernels run at ~half of peak

THERM = dict(T_amb=25.0, T_ref=25.0, C_th=8.0, R_th=6.0, c=0.42,
             P_idle=0.35, P_L0=0.18, beta=np.log(3.0) / 55.0,
             T_env=45.0, T_throttle=80.0)


def infer_bytes(a):
    return 2 * a["P"] + 2 * a["B"] * a["T"] * a["d"] * a["L"]


def infer_flops(a):
    return 2 * a["P"] * a["B"] * a["T"] + 3 * a["B"] * a["T"] * a["V"]


def loss_flops(a):
    return 3 * a["B"] * a["T"] * a["V"]


def ghost(a, k, cfg):
    r, d, V, T, B = a["r"], a["d"], a["V"], a["T"], a["B"]
    head = a["head"]
    if cfg == "dense_late":
        fl = k * (2 * head * B * T / max(T, 1) + loss_flops(a) + 2 * B * T * V)
        ws = k * B * T * d * 2 + k * V * 4
    elif cfg == "struct_late":
        fl = r * d * V + k * (d * V + 2 * B * T * V + loss_flops(a))
        ws = k * V * 4 + r * V * 4
    elif cfg == "mid":
        fl = k * (2 * (head + a["block"]) * B + 2 * 2 * B * T * d + loss_flops(a))
        ws = k * B * T * d * 2 + k * V * 4 + (head + a["block"]) * 2
    else:
        raise KeyError(cfg)
    dram = max(0.0, ws - SLC)
    return dram, fl * INEFF, ws


def analyse(domain, k=32, cfg="struct_late"):
    a = ARCH[domain]
    B_inf, f_inf = infer_bytes(a), infer_flops(a)
    gb, gf, ws = ghost(a, k, cfg)
    tail = a["head"] + (a["block"] if cfg == "mid" else 0)
    t_inf = max(B_inf / BW, f_inf / TFLOPS)
    t_gh = max(gb / BW, gf / TFLOPS)
    P_inf = (THERM["P_idle"] + THERM["c"] * 2.9 ** 3 * min(1.0, (f_inf / TFLOPS) / t_inf)
             + (B_inf / t_inf) * 8 * E_BIT)
    P_gh = THERM["P_idle"] + THERM["c"] * 2.9 ** 3 * min(1.0, (gf / TFLOPS) / max(t_gh, 1e-12)) \
        + (gb / max(t_gh, 1e-12)) * 8 * E_BIT
    E_inf, E_gh = P_inf * t_inf, P_gh * t_gh
    return dict(domain=domain, cfg=cfg, k=k, params=a["P"], tail_params=tail,
                tail_kb=tail * 2 / 1024,
                infer_bytes_MB=B_inf / 1e6, piggy_bytes_KB=gb / 1e3,
                piggy_bytes_pct=100 * gb / B_inf, sram_ws_kb=ws / 1e3,
                fits_slc=bool(ws <= SLC),
                infer_flops_GF=f_inf / 1e9, piggy_flops_GF=gf / 1e9,
                piggy_flops_pct=100 * gf / f_inf,
                t_inf_ms=t_inf * 1e3, t_piggy_ms=t_gh * 1e3, t_pct=100 * t_gh / t_inf,
                E_inf_mJ=E_inf * 1e3, E_piggy_mJ=E_gh * 1e3, E_pct=100 * E_gh / E_inf,
                P_inf_W=P_inf, P_piggy_W=P_gh)


def tss(P_tot):
    A = THERM["R_th"] * (P_tot + THERM["P_idle"])
    Bc = THERM["R_th"] * THERM["P_L0"]
    z = -Bc * THERM["beta"] * np.exp(THERM["beta"] * A)
    if z < -1 / np.e:
        return float("inf")
    return THERM["T_ref"] + A - (1 / THERM["beta"]) * lambertw(z, 0).real


def thermal_intermittent(domain, k=32, cfg="struct_late"):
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


def thermal_continuous(domain, k=32, cfg="struct_late"):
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
        for cfg in ["struct_late", "dense_late", "mid"]:
            for k in [1, 8, 32, 128]:
                rows[dm][f"{cfg}_k{k}"] = analyse(dm, k, cfg)
    th = {dm: thermal_intermittent(dm) for dm in ARCH}
    tc = {dm: thermal_continuous(dm) for dm in ARCH}
    tcd = {dm: thermal_continuous(dm, cfg="dense_late") for dm in ARCH}

    meas = {}
    for dm in ["vision", "llm", "diffusion", "speech"]:
        pb = build_cached(dm, tap="late")
        cfg = CM.DOMAINS[dm]
        x, y = cfg["batch"](np.random.default_rng(1), cfg["target"], 1)
        A, B = P.init_socket(np.random.default_rng(0), pb.d, 8)
        t0 = time.perf_counter()
        for _ in range(300):
            pb.infer(x, A, B)
        t_base = (time.perf_counter() - t0) / 300
        h = pb.prefix(x)
        As = np.stack([A] * 65)
        Bs = np.stack([B] * 65)
        t0 = time.perf_counter()
        for _ in range(300):
            pb.tail_stacked(h, As, Bs)
        t_st = (time.perf_counter() - t0) / 300
        meas[dm] = dict(t_infer_ms=t_base * 1e3, t_tail_65rows_ms=t_st * 1e3,
                        ratio_65rows=(t_base + t_st) / t_base)

    out = dict(arch=ARCH, rows=rows, thermal=th, thermal_cont=tc, thermal_cont_dense=tcd,
               measured=meas,
               constants=dict(E_BIT=E_BIT, E_FLOP=E_FLOP, BW=BW, TFLOPS=TFLOPS,
                              SLC=SLC, INEFF=INEFF))
    json.dump(out, open(os.path.join(HERE, "results_cost.json"), "w"), indent=1)
    for dm in rows:
        for key in ["struct_late_k32", "dense_late_k32", "mid_k32", "struct_late_k1"]:
            r = rows[dm][key]
            print("%-10s %-16s ghost %8.2f KB (%7.4f%%)  FLOP %6.2f%%  t %6.2f%%  "
                  "E %6.3f%% (%6.2f mJ)  ws %7.1f KB fits=%s" % (
                      dm, key, r["piggy_bytes_KB"], r["piggy_bytes_pct"],
                      r["piggy_flops_pct"], r["t_pct"], r["E_pct"], r["E_piggy_mJ"],
                      r["sram_ws_kb"], r["fits_slc"]))
    print()
    for dm in th:
        print(dm, "intermittent dT(mK):",
              [(int(s["dt_user_s"]), round(s["dT_mK"], 3)) for s in th[dm]])
        print(dm, "continuous struct overhead %.2f%% dT(mK):" % tc[dm][0]["overhead_pct"],
              [(s["P_base_W"], round(s["dT_mK"], 2)) for s in tc[dm]])
        print(dm, "continuous dense  overhead %.2f%% dT(mK):" % tcd[dm][0]["overhead_pct"],
              [(s["P_base_W"], round(s["dT_mK"], 2)) for s in tcd[dm]])
        print(dm, "ref impl t_infer %.2f ms, 65-row tail %.2f ms" % (
            meas[dm]["t_infer_ms"], meas[dm]["t_tail_65rows_ms"]))


if __name__ == "__main__":
    main()
