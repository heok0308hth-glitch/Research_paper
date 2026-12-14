"""Experiment 2c - the sampling gate on the corrected energy overheads.

Table 7 (gate vs base load) and table 8 (a 10 minute ramp of the user's own
workload) computed from results_cost2.json, so the overhead of each domain is
the one the corrected cost model gives (4.08% for the LLM, 99.5% for the vision
toy with its flattened head, ...).

usage: python exp2c_gate.py     -> results_gate2.json
"""
import json
import os

import numpy as np
from scipy.special import lambertw

from exp2_cost import THERM

HERE = os.path.dirname(os.path.abspath(__file__))
DELTA = 0.5          # K of headroom kept in reserve
CFG = {"llm": "struct_fused", "vision": "flat_head",
       "diffusion": "struct_fused", "speech": "struct_fused"}


def tss(P_tot):
    A = THERM["R_th"] * (P_tot + THERM["P_idle"])
    Bc = THERM["R_th"] * THERM["P_L0"]
    z = -Bc * THERM["beta"] * np.exp(THERM["beta"] * A)
    if z < -1 / np.e:
        return float("inf")
    return THERM["T_ref"] + A - (1 / THERM["beta"]) * lambertw(z, 0).real


def main():
    cost = json.load(open(os.path.join(HERE, "results_cost2.json")))
    out = {}
    for dm, cfg in CFG.items():
        r = cost["rows"][dm][cfg + "_k32"]
        frac = r["E_piggy_mJ"] / r["E_inf_mJ"]
        rows = []
        for Pb in [1.0, 2.0, 3.0, 4.0, 4.6]:
            Pg = Pb * frac
            T0, T1 = tss(Pb), tss(Pb + Pg)
            p = float(np.clip(((THERM["T_env"] - DELTA) - T0)
                              / max(THERM["R_th"] * Pg, 1e-12), 0, 1))
            rows.append([Pb, 1e3 * Pg, T0, T1, 1e3 * (T1 - T0), p,
                         tss(Pb + p * Pg)])
        traces = {}
        for on in [False, True]:
            T, dt, learned, Ts, pl = 25.0, 0.05, 0.0, [], []
            for i in range(int(900 / dt)):
                t = i * dt
                Pb = 1.0 + 3.5 * min(1.0, t / 600.0)
                Pg = Pb * frac
                p = 1.0
                if on:
                    p = float(np.clip(((THERM["T_env"] - DELTA) - T)
                                      / max(THERM["R_th"] * Pg, 1e-12), 0, 1))
                # one device model: the idle term appears in the steady state
                # (tss above) and therefore in the transient as well
                Pw = (Pb + THERM["P_idle"] + p * Pg
                      + THERM["P_L0"] * np.exp(THERM["beta"] * (T - THERM["T_ref"])))
                T += dt * (Pw - (T - THERM["T_amb"]) / THERM["R_th"]) / THERM["C_th"]
                learned += p * dt
                Ts.append(T)
                pl.append(p)
            traces[str(on).lower()] = dict(
                peak=float(np.max(Ts)),
                T_end=float(Ts[-1]), learn_frac=learned / 900.0,
                p_mean=float(np.mean(pl)),
                t_first_bind=float(next((i * dt for i, v in enumerate(pl) if v < 0.999), -1)))
        out[dm] = dict(overhead_pct=100 * frac, rows=rows, traces=traces,
                       E_piggy_mJ=r["E_piggy_mJ"], E_inf_mJ=r["E_inf_mJ"])
        print(dm, "overhead %.2f%%" % (100 * frac),
              "peak off %.2f on %.2f" % (traces["false"]["peak"], traces["true"]["peak"]),
              "p_mean %.2f" % traces["true"]["p_mean"], flush=True)
    json.dump(out, open(os.path.join(HERE, "results_gate2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
