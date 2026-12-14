"""Experiment 3 - adversarial self-checks.

  stats  : bias / variance of the 1-point and 2-point ghost estimates against the
           exact socket gradient, as a function of eps, k, socket dimension.
  clean  : the user-visible answer is bit-identical with and without the probe.
  dim    : estimator quality vs socket dimension 2*d*r.
  taps   : late vs mid tap (expressivity vs post-tap bytes).
  guard  : drift under corrupted signals, with and without the anchor guard.
  gate   : closed-loop sampling gate near the 45 C envelope.

usage: python exp3_redteam.py <part> [domain]
"""
import json
import os
import sys

import numpy as np
from scipy.special import erf, lambertw

import pb_core as P
import piggyback as PG
import core_models as CM
import methods as ME
from prep_models import build_cached
import exp1_learn as E1

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_redteam.json")


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(d):
    json.dump(d, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)


def warm_socket(pb, task, steps=400, seed=7):
    o = PG.run_stream(pb, task, steps, "socket_bp", r=8, eps=1e-2, lr=1e-2,
                      seed=seed, eval_every=10 ** 9, n_eval=8, final_n=8)
    return o["A"], o["B"]


# ------------------------------------------------------------------- stats
def part_stats():
    """Directional-derivative error (deterministic, no sampling noise) and
    probe-count scaling of the estimate."""
    res = load()
    out = res.setdefault("stats", {})
    eps_list = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    for dm in ["vision", "llm", "diffusion", "speech"]:
        pb = build_cached(dm, tap="late")
        cfg = E1.DOM[dm]
        A, B = warm_socket(pb, cfg["target"])
        rng = np.random.default_rng(23)
        d, r = A.shape
        rows = []
        samples = []
        for i in range(60):
            gen = P.stream(dm, cfg["target"], 8000 + i)
            x, y, _ = next(gen)
            dA, dB, _ = P.exact_grad(pb, x, y, A, B)
            samples.append((x, y, dA, dB))
        for eps in eps_list:
            e1, e2, e0 = [], [], []
            for (x, y, dA, dB) in samples:
                ZA = rng.choice([-1.0, 1.0], A.shape)
                ZB = rng.choice([-1.0, 1.0], B.shape)
                h = pb.prefix(x)
                L0 = P.loss_of(pb, pb.tail(P.adapt(h, A, B)), y)
                Lp = P.loss_of(pb, pb.tail(P.adapt(h, A + eps * ZA, B + eps * ZB)), y)
                Lm = P.loss_of(pb, pb.tail(P.adapt(h, A - eps * ZA, B - eps * ZB)), y)
                Dtrue = float(np.sum(dA * ZA) + np.sum(dB * ZB))
                e1.append(abs((Lp - L0) / eps - Dtrue) / (abs(Dtrue) + 1e-9))
                e2.append(abs((Lp - Lm) / (2 * eps) - Dtrue) / (abs(Dtrue) + 1e-9))
                e0.append(abs(Dtrue))
            rows.append(dict(eps=eps, err_1pt=float(np.mean(e1)),
                             err_2pt=float(np.mean(e2)),
                             med_1pt=float(np.median(e1)), med_2pt=float(np.median(e2)),
                             mean_abs_D=float(np.mean(e0))))
            print(dm, eps, "1pt err %.4f  2pt err %.6f" % (np.mean(e1), np.mean(e2)), flush=True)
        # probe-count scaling at eps = 1e-2
        krows = []
        for k in [1, 4, 16, 64]:
            for mode in ["one", "two"]:
                rng = np.random.default_rng(13)
                cos, sd = [], []
                for i in range(8):
                    gen = P.stream(dm, cfg["target"], 5000 + i)
                    x, y, _ = next(gen)
                    dA, dB, L = P.exact_grad(pb, x, y, A, B)
                    g = np.concatenate([dA.ravel(), dB.ravel()])
                    est = []
                    for _ in range(6):
                        eA, eB, _ = PG.ghost_step(pb, x, y, A, B, 1e-2, rng, mode, k=k)
                        est.append(np.concatenate([eA.ravel(), eB.ravel()]))
                    E = np.mean(est, 0)
                    gn = np.linalg.norm(g)
                    cos.append(float(E @ g / (np.linalg.norm(E) * gn + 1e-30)))
                    sd.append(float(np.mean([np.linalg.norm(e - E) for e in est]) / gn))
                krows.append(dict(k=k, mode=mode, cos=float(np.mean(cos)),
                                  rel_sd=float(np.mean(sd))))
                print(dm, "k", k, mode, round(float(np.mean(cos)), 4), flush=True)
        out[dm] = dict(eps_rows=rows, k_rows=krows, dim=2 * pb.d * 8)
        save(res)


# ------------------------------------------------------------------- clean
def part_clean():
    res = load()
    out = res.setdefault("clean", {})
    for dm in ["vision", "llm", "diffusion", "speech"]:
        pb = build_cached(dm, tap="late")
        rng = np.random.default_rng(3)
        A, B = P.init_socket(rng, pb.d, 8)
        A2, B2 = warm_socket(pb, E1.DOM[dm]["target"], 100)
        cfg = CM.DOMAINS[dm]
        x, y = cfg["batch"](np.random.default_rng(9), cfg["target"], 1)
        # 1. main row of the batched probe equals the solo inference
        solo = pb.tail(P.adapt(pb.prefix(x), A2, B2))
        ZA = rng.choice([-1.0, 1.0], A2.shape)
        ZB = rng.choice([-1.0, 1.0], B2.shape)
        rows_A = np.stack([A2, A2 + 1e-2 * ZA, A2 - 1e-2 * ZA])
        rows_B = np.stack([B2, B2 + 1e-2 * ZB, B2 - 1e-2 * ZB])
        h = pb.prefix(x)
        batched = pb.tail_stacked(h, rows_A, rows_B)
        d_max = float(np.abs(batched[0] - solo).max())
        eq = bool(np.array_equal(batched[0], solo))
        # 2. with a zero socket the user answer equals the untouched backbone
        z = (np.zeros((pb.d, 1)), np.zeros((1, pb.d)))
        L0 = z[0]
        raw = pb.tail(pb.prefix(x))
        withsock = pb.tail(P.adapt(pb.prefix(x), L0, z[1]))
        d_zero = float(np.abs(raw - withsock).max())
        # 3. an applied socket changes the answer, as it must
        d_used = float(np.abs(solo - raw).max())
        out[dm] = dict(max_abs_dev_batched_vs_solo=d_max, bit_identical=eq,
                       max_abs_dev_zero_socket_vs_raw=d_zero,
                       max_abs_dev_trained_socket_vs_raw=d_used)
        print(dm, out[dm], flush=True)
    save(res)


# --------------------------------------------------------------------- dim
def part_dim():
    res = load()
    out = res.setdefault("dim", {})
    for dm in ["vision", "llm", "diffusion"]:
        pb = build_cached(dm, tap="late")
        A8, B8 = warm_socket(pb, E1.DOM[dm]["target"])
        rows = []
        for r in [1, 2, 4, 8, 16, 32]:
            rng = np.random.default_rng(5)
            U, S, Vt = np.linalg.svd(A8 @ B8)
            r = min(r, U.shape[1])
            M = (U[:, :r] * S[:r]) @ Vt[:r]
            # factor M into a rank-r A,B
            u, s, vt = np.linalg.svd(M, full_matrices=False)
            A = u[:, :r] * s[:r]
            B = vt[:r]
            cos, sd = [], []
            for i in range(8):
                gen = P.stream(dm, E1.DOM[dm]["target"], 7000 + i)
                x, y, _ = next(gen)
                dA, dB, L = P.exact_grad(pb, x, y, A, B)
                g = np.concatenate([dA.ravel(), dB.ravel()])
                est = []
                for _ in range(6):
                    eA, eB, _ = PG.ghost_step(pb, x, y, A, B, 1e-2, rng, "two", k=4)
                    est.append(np.concatenate([eA.ravel(), eB.ravel()]))
                E = np.mean(est, 0)
                gn = np.linalg.norm(g)
                cos.append(float(E @ g / (np.linalg.norm(E) * gn + 1e-30)))
                sd.append(float(np.mean([np.linalg.norm(e - E) for e in est]) / gn))
            rows.append(dict(r=r, P=2 * pb.d * r, cos=float(np.mean(cos)),
                             rel_sd=float(np.mean(sd))))
            print(dm, "r", r, "P", 2 * pb.d * r, round(np.mean(cos), 4), flush=True)
        out[dm] = rows
        save(res)


# -------------------------------------------------------------------- taps
def part_taps():
    res = load()
    out = res.setdefault("taps", {})
    for dm in ["vision", "llm", "diffusion", "speech"]:
        cfg = E1.DOM[dm]
        out.setdefault(dm, {})
        for tap in ["late", "mid"]:
            if tap in out[dm]:
                continue
            pb = build_cached(dm, tap=tap)
            A, B = warm_socket(pb, cfg["target"])
            base = P.score(pb, np.zeros((pb.d, 1)), np.zeros((1, pb.d)), cfg["target"], n=512)
            sb = PG.run_stream(pb, cfg["target"], 1500, "socket_bp", r=8, eps=1e-2,
                               lr=1e-2, seed=0, eval_every=10 ** 9, n_eval=8, final_n=512)
            # piggyback at a shared lr
            pg = PG.run_stream(pb, cfg["target"], 2000, "pig2", r=8, eps=1e-2, lr=3e-3,
                               seed=0, eval_every=10 ** 9, n_eval=8, final_n=512, k=32)
            out[dm][tap] = dict(base=base, socket_bp=sb["final_score"], pig2=pg["final_score"],
                                tail_params=pb.tail_params(),
                                tail_kb=pb.tail_params() * 2 / 1024)
            save(res)
            print(dm, tap, out[dm][tap], flush=True)


# ------------------------------------------------------------------- guard
def part_guard():
    res = load()
    out = res.setdefault("guard", {})
    for dm in ["llm", "speech"]:
        cfg = E1.DOM[dm]
        pb = build_cached(dm, tap="late")
        for noise in [0.2, 0.4]:
            for use in [False, True]:
                key = f"noise{noise}_guard{int(use)}"
                if key in out.get(dm, {}):
                    continue
                sc = []
                rolls = []
                for s in [0, 1]:
                    g = dict(tol=0.15, audit=25) if use else None
                    o = PG.run_stream(pb, cfg["target"], 2000, "pig2", r=8, eps=1e-2,
                                      lr=3e-3, seed=s, p_noise=noise, eval_every=10 ** 9,
                                      n_eval=8, final_n=512, k=32, guard=g)
                    sc.append(o["final_score"])
                    rolls.append(o["stats"]["rollbacks"])
                out.setdefault(dm, {})[key] = dict(scores=sc, rollbacks=rolls)
                save(res)
                print(dm, key, [round(v, 4) for v in sc], rolls, flush=True)


# -------------------------------------------------------------------- gate
THERM = dict(T_amb=25.0, T_ref=25.0, C_th=8.0, R_th=6.0, c=0.42,
             P_idle=0.35, P_L0=0.18, beta=np.log(3.0) / 55.0, T_env=45.0)


def tss(P_tot, amb=None):
    A = THERM["R_th"] * (P_tot + THERM["P_idle"])
    Bc = THERM["R_th"] * THERM["P_L0"]
    z = -Bc * THERM["beta"] * np.exp(THERM["beta"] * A)
    if z < -1 / np.e:
        return float("inf")
    return THERM["T_ref"] + A - (1 / THERM["beta"]) * lambertw(z, 0).real


def part_gate():
    res = load()
    out = res.setdefault("gate", {})
    cost = json.load(open(os.path.join(HERE, "results_cost.json")))
    delta = 0.5          # K of headroom kept in reserve
    for dm in ["llm", "vision", "diffusion", "speech"]:
        r = cost["rows"][dm]["struct_late_k32"]
        frac = r["E_piggy_mJ"] / r["E_inf_mJ"]
        P_gh_full = None
        rows = []
        for P_base in [1.0, 2.0, 3.0, 4.0, 4.6]:
            P_gh = P_base * frac
            T0, T1 = tss(P_base), tss(P_base + P_gh)
            head = (THERM["T_env"] - delta) - T0
            p = float(np.clip(head / max(THERM["R_th"] * P_gh, 1e-12), 0, 1))
            rows.append(dict(P_base_W=P_base, P_piggy_mW=1e3 * P_gh, T_base_C=T0,
                             T_always_C=T1, dT_mK=1e3 * (T1 - T0), p_learn=p,
                             T_gated_C=tss(P_base + p * P_gh)))
            print(dm, dm, rows[-1], flush=True)
        # transient: 10 min ramp of the user's own workload through the envelope
        traces = {}
        for gate_on in [False, True]:
            T = 25.0
            dt = 0.05
            pl = []
            Ts = []
            learned = 0.0
            n = int(900 / dt)
            for i in range(n):
                t = i * dt
                P_base = 1.0 + 3.5 * min(1.0, t / 600.0)
                P_gh = P_base * frac
                p = 1.0
                if gate_on:
                    head = (THERM["T_env"] - delta) - T
                    p = float(np.clip(head / max(THERM["R_th"] * P_gh, 1e-12), 0, 1))
                Pw = P_base + p * P_gh + THERM["P_L0"] * np.exp(
                    THERM["beta"] * (T - THERM["T_ref"]))
                T += dt * (Pw - (T - THERM["T_amb"]) / THERM["R_th"]) / THERM["C_th"]
                learned += p * dt
                Ts.append(T)
                pl.append(p)
            traces[gate_on] = dict(T_peak=float(np.max(Ts)), T_end=float(Ts[-1]),
                                   learn_frac=learned / 900.0,
                                   p_mean=float(np.mean(pl)),
                                   t_first_bind=float(next((i * dt for i, v in enumerate(pl)
                                                            if v < 0.999), None) or -1))
            print(dm, "trace gate", gate_on, traces[gate_on], flush=True)
        out[dm] = dict(rows=rows, traces=traces, overhead_pct=100 * frac,
                       E_piggy_mJ=r["E_piggy_mJ"], E_inf_mJ=r["E_inf_mJ"])
        save(res)


PARTS = dict(stats=part_stats, clean=part_clean, dim=part_dim, taps=part_taps,
             guard=part_guard, gate=part_gate)

if __name__ == "__main__":
    PARTS[sys.argv[1]]()
