"""Experiment 14 - why input-side correction loses the speech domain, and
whether any tap / step / probe change recovers it.

The paper reports the failure two ways: the late socket gains nothing
(0.486 -> 0.474) and a *full-rank* input corrector fitted with the exact
gradient ends at 0.429, below no-adaptation.  This script separates the
possible causes with direct measurements.

parts
  geom     singular values of the speaker warp, the accuracy of the algebraic
           inverse x S^-1, and of the closed-form MMSE (Wiener) corrector, at
           three noise levels; also the rank needed to undo the warp
  overfit  exact-gradient input corrector at r = 8 and 13: train vs held-out
           accuracy over the stream, i.e. does the corrector fit noise?
  sweep    zero-order input corrector: eps, k, accumulation, and an
           EMA-aligned (echo) probe direction, three seeds each
  midrank  exact-gradient sockets at the mid and late tap with r = 8, 16, 32

usage: python exp14_audio_diag.py geom|overfit|sweep|midrank
"""
import json
import os
import sys

import numpy as np

import pb_core as P
import piggyback as PG
import exp1_learn as E1
import core_models as CM
from prep_models import build_cached
import pig_extra as PE

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_audio_diag.json")
DIM_F = CM.DIM_F


def load():
    return json.load(open(PATH)) if os.path.exists(PATH) else {}


def save(d):
    tmp = PATH + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, PATH)


def batch(spk, n, sigma=0.22, seed=0, shuffle=False):
    """speech batch with a settable additive-noise scale"""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, CM.NPH, n)
    x = CM.PHON[y] @ CM._spk_mat(CM.SPEAKERS[spk])
    x = x + rng.normal(0, sigma, (n, DIM_F))
    return x, y


def acc_plain(pb, x, y):
    return float((pb.tail(pb.prefix(x)).argmax(1) == y).mean())


# ------------------------------------------------------------------- geom
def part_geom():
    res = load()
    out = res.setdefault("geom", {})
    pb = build_cached("speech", tap="late")
    S = CM._spk_mat(CM.SPEAKERS["S4"])
    sv = np.linalg.svd(S, compute_uv=False)
    Si = np.linalg.inv(S)
    wi = np.linalg.inv(S.T @ S) @ S.T          # left inverse, = S^-1 when square
    out["warp"] = dict(singular=[float(v) for v in sv],
                       cond=float(sv[0] / sv[-1]),
                       norm2=float(sv[0]), norm2_inv=float(1.0 / sv[-1]),
                       fro_inv=float(np.linalg.norm(Si)),
                       det=float(np.linalg.det(S)))
    rows = []
    for sigma in [0.0, 0.11, 0.22, 0.31]:
        x, y = batch("S4", 4000, sigma, seed=5)
        acc = dict(sigma=sigma, none=acc_plain(pb, x, y))
        # algebraic inverse
        acc["inv"] = acc_plain(pb, x @ wi, y)
        # MMSE linear map from S4 features to the clean S1 prototype set
        xb, yb = batch("S4", 20000, sigma, seed=6)
        t = CM.PHON[yb]
        Cxx = xb.T @ xb / len(xb) + 1e-6 * np.eye(DIM_F)
        Cxt = xb.T @ t / len(xb)
        Wmmse = np.linalg.solve(Cxx, Cxt)
        acc["mmse"] = acc_plain(pb, x @ Wmmse, y)
        # and the same map with a rank-r truncation of the applied correction
        xb0, yb0 = batch("S4", 20000, sigma, seed=6)
        rows.append(acc)
        # what the base domain looks like at the same noise
        xb1, yb1 = batch("S1", 4000, sigma, seed=7)
        acc["base_S1"] = acc_plain(pb, xb1, yb1)
        print("geom", acc, flush=True)
    out["by_sigma"] = rows
    # rank needed to undo the warp: best rank-r approximation of S^-1
    rk = []
    U, s_, Vt = np.linalg.svd(wi)
    for r in [1, 2, 4, 6, 8, 10, 13]:
        Wr = (U[:, :r] * s_[:r]) @ Vt[:r]
        x, y = batch("S4", 4000, 0.22, seed=8)
        rk.append(dict(r=r, acc=acc_plain(pb, x @ Wr, y),
                       rel_err=float(np.linalg.norm(Wr - wi) / np.linalg.norm(wi))))
        print("rank", rk[-1], flush=True)
    out["rank"] = rk
    save(res)
    print("saved geom")


# ------------------------------------------------------------------ align
def part_align():
    """label-free covariance alignment: map the target feature distribution onto
    the base one (whitening + recolouring), with no labels and no learning."""
    res = load()
    out = res.setdefault("align", {})
    pb = build_cached("speech", tap="late")
    rows = []
    for sigma in [0.11, 0.22, 0.31]:
        xb, yb = batch("S1", 20000, sigma, seed=21)
        xt, yt = batch("S4", 20000, sigma, seed=22)
        mb, mt = xb.mean(0), xt.mean(0)
        Cb = np.cov((xb - mb).T)
        Ct = np.cov((xt - mt).T)

        def sqrtm(M, p):
            w, V = np.linalg.eigh(M)
            return (V * (w ** p)) @ V.T

        W = sqrtm(Ct, -0.5) @ sqrtm(Cb, 0.5)
        x, y = batch("S4", 4000, sigma, seed=8)
        acc = dict(sigma=sigma, none=acc_plain(pb, x, y),
                   align=acc_plain(pb, (x - mt) @ W + mb, y))
        # diagonal-only version (13 numbers, still label-free)
        sd_t = xt.std(0); sd_b = xb.std(0)
        acc["diag"] = acc_plain(pb, (x - mt) / sd_t * sd_b + mb, y)
        base_x, base_y = batch("S1", 4000, sigma, seed=7)
        acc["base_S1"] = acc_plain(pb, base_x, base_y)
        rows.append(acc)
        print("align", acc, flush=True)
    out["rows"] = rows
    save(res)
    print("saved align")


# ---------------------------------------------------------------- overfit
def corr(kind, r, rng):
    if kind == "mat":
        A = rng.normal(0, 0.05, (DIM_F, r))
        B = np.zeros((r, DIM_F))
        return [A, B]
    return [np.zeros(DIM_F)]


def apply_corr(x, kind, th):
    if kind == "mat":
        A, B = th
        return x + (x @ A) @ B
    return x * (1.0 + th[0])


def exact_grad_input(pb, x, y, kind, th):
    """gradient of the input-corrector parameters through the frozen net"""
    h = 1e-5
    g = []
    for t in th:
        gt = np.zeros_like(t, dtype=float)
        it = np.nditer(t, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            t[i] += h
            Lp = P.loss_of(pb, pb.tail(apply_corr(x, kind, th)), y)
            t[i] -= 2 * h
            Lm = P.loss_of(pb, pb.tail(apply_corr(x, kind, th)), y)
            t[i] += h
            gt[i] = (Lp - Lm) / (2 * h)
        g.append(gt.astype(np.float32))
    return g


def part_overfit():
    res = load()
    out = res.setdefault("overfit", {})
    for kind, r in [("mat", 8), ("mat", 13)]:
        for seed in [0, 1]:
            key = f"{kind}_r{r}_s{seed}"
            if key in out:
                continue
            pb = build_cached("speech", tap="input")
            rng = np.random.default_rng(seed + 1234)
            th = corr(kind, r, rng)
            opt = PG.Adam([t.shape for t in th], 1e-2)
            gen = P.stream("speech", "S4", seed)
            tr_x, tr_y = [], []
            hist = []
            for s in range(1500 if r <= 8 else 900):
                x, y, _ = next(gen)
                g = exact_grad_input(pb, x, y, kind, th)
                step = opt.step(g)
                th = [t + u for t, u in zip(th, step)]
                if len(tr_x) < 400:
                    tr_x.append(x[0]); tr_y.append(int(y[0]))
                if s % 250 == 0 or s == 1499:
                    xh, yh = batch("S4", 512, 0.22, seed=11)
                    hist.append(dict(
                        step=s,
                        test=float((pb.tail(pb.prefix(apply_corr(xh, kind, th))).argmax(1)
                                    == yh).mean()),
                        train=float((pb.tail(pb.prefix(
                            apply_corr(np.array(tr_x), kind, th))).argmax(1)
                            == np.array(tr_y)).mean())))
            x0, y0 = batch("S4", 1024, 0.22, seed=12)
            out[key] = dict(kind=kind, r=r, seed=seed, hist=hist,
                            test=acc_plain(pb, apply_corr(x0, kind, th), y0),
                            train=float((pb.tail(pb.prefix(apply_corr(
                                np.array(tr_x), kind, th))).argmax(1) == np.array(tr_y)).mean()),
                            dev_from_identity=float(np.linalg.norm(th[0] @ th[1])
                                                    if kind == "mat" else abs(th[0][0])))
            print("overfit", key, out[key]["train"], out[key]["test"], flush=True)
            save(res)
    save(res)
    print("saved overfit")


# ------------------------------------------------------------------- sweep
def dense_probes(rng, A, B, k):
    return [(rng.choice([-1.0, 1.0], A.shape), rng.choice([-1.0, 1.0], B.shape))
            for _ in range(k)]


def echo_probes(rng, A, B, k, ema):
    out = [PE._rand_factors(rng, A.shape[0], A.shape[1]) for _ in range(k - 2)]
    pairs = [(np.outer(w, s), np.outer(s2, v)) for (w, s, s2, v) in out]
    if ema is not None and np.isfinite(ema[0]).all():
        e = PE.lead_rank1(ema[0], ema[1])
        if e is not None:
            (w, s, s2, v), nrm = e
            pairs.insert(0, (np.outer(w, s) / nrm, np.outer(s2, v) / nrm))
    return pairs, out


def input_step(pb, x, y, th, eps, rng, kind, probe):
    """two-point estimate of the input-corrector gradient (dense probes)"""
    if probe == "echo":
        return None
    Zs = [(rng.choice([-1.0, 1.0], t.shape),) for t in th]
    return Zs


def run_input(seed, lr, eps, k, accum=1, probe="rand", steps=1500, echo_beta=0.9,
              mask=0.0):
    """ZO input-tap corrector on the speech stream (S4), return test acc."""
    pb = build_cached("speech", tap="input")
    rng = np.random.default_rng(seed + 77)
    A = rng.normal(0, 0.05, (DIM_F, 8))
    B = np.zeros((8, DIM_F))
    opt = PG.Adam([A.shape, B.shape], lr)
    ema = [np.zeros_like(A), np.zeros_like(B)]
    gen = P.stream("speech", "S4", seed)
    pend = [np.zeros_like(A), np.zeros_like(B)]
    nacc = 0
    for s in range(steps):
        x, y, _ = next(gen)
        if mask > 0 and rng.random() < mask:      # simulated prefetch miss / drop
            continue
        if probe == "echo" and k >= 4:
            eZA = eZB = None
            e = PE.lead_rank1(ema[0], ema[1]) if np.isfinite(ema[0]).all() else None
            nrand = k - 2
            pairs = [PE._rand_factors(rng, DIM_F, 8) for _ in range(nrand)]
            Zs = [(np.outer(w, s), np.outer(s2, v)) for (w, s, s2, v) in pairs]
            if e is not None:
                (w, s, s2, v), nrm = e
                Zs = [(np.outer(w, s) / nrm, np.outer(s2, v) / nrm)] + Zs
            Ds = PE.dense_deltas(pb, x, y, A, B, eps, Zs)
            if e is not None:
                De, Ds = Ds[0], Ds[1:]
                eZA, eZB = Zs[0]
            dA = np.zeros_like(A); dB = np.zeros_like(B)
            for D, (ZA, ZB) in zip(Ds, Zs if e is None else Zs[1:]):
                dA += D * ZA / max(1, nrand); dB += D * ZB / max(1, nrand)
            if e is not None:
                c = float((dA * eZA).sum() + (dB * eZB).sum())
                dA = dA - c * eZA + De * eZA
                dB = dB - c * eZB + De * eZB
        else:
            Zs = [(rng.choice([-1.0, 1.0], A.shape), rng.choice([-1.0, 1.0], B.shape))
                  for _ in range(k)]
            Ds = PE.dense_deltas(pb, x, y, A, B, eps, Zs)
            dA = np.zeros_like(A); dB = np.zeros_like(B)
            for D, (ZA, ZB) in zip(Ds, Zs):
                dA += D * ZA / k; dB += D * ZB / k
        ema[0] = echo_beta * ema[0] + (1 - echo_beta) * dA
        ema[1] = echo_beta * ema[1] + (1 - echo_beta) * dB
        pend[0] += dA; pend[1] += dB; nacc += 1
        if nacc < accum:
            continue
        step = opt.step([pend[0] / nacc, pend[1] / nacc])
        A = A + step[0]; B = B + step[1]
        pend = [np.zeros_like(A), np.zeros_like(B)]; nacc = 0
    x0, y0 = batch("S4", 1024, 0.22, seed=12)
    return dict(seed=seed, lr=lr, eps=eps, k=k, accum=accum, probe=probe,
                score=float((pb.tail(pb.prefix(x0 + (x0 @ A) @ B)).argmax(1) == y0).mean()),
                m_fro=float(np.linalg.norm(A @ B)),
                dev=float(np.linalg.norm(A @ B - np.linalg.inv(CM._spk_mat(1.35)) + np.eye(DIM_F))))


def part_sweep():
    res = load()
    out = res.setdefault("sweep", {})
    configs = []
    for eps in [3e-4, 1e-3, 3e-3, 1e-2]:
        configs.append(dict(lr=1e-3, eps=eps, k=4, probe="rand"))
    for k in [1, 16]:
        configs.append(dict(lr=1e-3, eps=1e-3, k=k, probe="rand"))
    for lr in [3e-4, 3e-3]:
        configs.append(dict(lr=lr, eps=1e-3, k=4, probe="rand"))
    configs.append(dict(lr=1e-3, eps=1e-3, k=4, probe="echo"))
    configs.append(dict(lr=1e-3, eps=1e-3, k=8, probe="echo"))
    configs.append(dict(lr=1e-3, eps=1e-3, k=4, accum=8, probe="rand"))
    for c in configs:
        key = "lr%s_eps%s_k%d_%s_acc%d" % (c["lr"], c["eps"], c["k"], c["probe"],
                                           c.get("accum", 1))
        ent = out.setdefault(key, dict(cfg=c, runs=[]))
        for seed in [0, 1, 2]:
            if any(r["seed"] == seed for r in ent["runs"]):
                continue
            r = run_input(seed=seed, **c)
            ent["runs"].append(r)
            save(res)
            print("sweep", key, seed, round(r["score"], 4), flush=True)
    save(res)
    print("saved sweep")


# ---------------------------------------------------------------- midrank
def part_midrank():
    res = load()
    out = res.setdefault("midrank", {})
    for tap in ["mid", "late", "input"]:
        for r in ([8, 16, 32] if tap != "input" else [8, 13]):
            key = f"{tap}_r{r}"
            if key in out:
                continue
            pb = build_cached("speech", tap=tap)
            runs = []
            for seed in [0, 1]:
                o = PG.run_stream(pb, "S4", 1500, "socket_bp", r=r, eps=1e-2,
                                  lr=1e-2, seed=seed, eval_every=10 ** 9, n_eval=8,
                                  final_n=512, task_ood="S7")
                runs.append(dict(seed=seed, score=o["final_score"],
                                 ood=o["final_ood"],
                                 tail_kb=pb.tail_params() * 2 / 1024))
            out[key] = dict(tap=tap, r=r, runs=runs,
                            score=float(np.mean([x["score"] for x in runs])))
            save(res)
            print("midrank", key, round(out[key]["score"], 4), flush=True)
    save(res)
    print("saved midrank")


if __name__ == "__main__":
    {"geom": part_geom, "align": part_align, "overfit": part_overfit,
     "sweep": part_sweep, "midrank": part_midrank}[sys.argv[1]]()
