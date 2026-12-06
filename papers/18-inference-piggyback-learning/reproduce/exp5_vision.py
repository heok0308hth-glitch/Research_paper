"""Experiment 5 - the vision estimator gap: is it the probe geometry, the
optimiser, the step size, or simply the number of probes?

parts
  cos    expected cosine of the rank-1 probe estimate vs the exact socket
         gradient, as a function of k, eps and probe geometry
  train  final accuracy of the stream for each configuration
  bias   numerical check of the leading bias terms on a P = 16 socket,
         where the expectation is taken by complete enumeration:
             E[g1] = E[g2] = g + (eps^2/2) grad Tr(H) - (eps^2/3) diag_3(T)
                            + O(eps^4)
         Both estimators carry the same bias; the one-point estimate keeps an
         O(eps) per-probe term (eps/2)(z'Hz)z whose mean over z is zero, so the
         difference between the two shows up as per-step noise, not as bias.

usage: python exp5_vision.py cos
       python exp5_vision.py train <config>
       python exp5_vision.py bias
"""
import json
import os
import sys

import numpy as np

import pb_core as P
import piggyback as PG
import exp1_learn as E1
from prep_models import build_cached

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_vision.json")

CFG = {
    # name            k    eps    lr    b1     geom  accum  r   seeds
    "k32":          dict(k=32,  eps=1e-2, lr=0.1, seeds=7),
    "k64":          dict(k=64,  eps=1e-2, lr=0.1, seeds=7),
    "k128":         dict(k=128, eps=1e-2, lr=0.1, seeds=7),
    "k256":         dict(k=256, eps=1e-2, lr=0.1, seeds=3),
    "k128e3":       dict(k=128, eps=1e-3, lr=0.1, seeds=7),
    "k32e3":        dict(k=32,  eps=1e-3, lr=0.1, seeds=5),
    "k64e3":        dict(k=64,  eps=1e-3, lr=0.1, seeds=7),
    "k128e3lr03":   dict(k=128, eps=1e-3, lr=0.03, seeds=5),
    "k128e1":       dict(k=128, eps=1e-1, lr=0.1, seeds=3),
    "k128lr03":     dict(k=128, eps=1e-2, lr=0.03, seeds=5),
    "k128lr30":     dict(k=128, eps=1e-2, lr=0.3, seeds=3),
    "k128b99":      dict(k=128, eps=1e-2, lr=0.1, b1=0.99, seeds=5),
    "k128b999":     dict(k=128, eps=1e-2, lr=0.1, b1=0.999, seeds=3),
    "k32acc16":     dict(k=32,  eps=1e-2, lr=0.1, accum=16, seeds=5),
    "k128orth":     dict(k=128, eps=1e-2, lr=0.1, geom="orth", seeds=3),
    "k128r16":      dict(k=128, eps=1e-2, lr=0.1, r=16, seeds=5),
    "k128stream":   dict(k=128, eps=1e-2, lr=0.1, gh="stream", seeds=3),
    # one-point reference at the same ghost row budget
    "k64one":       dict(k=64,  eps=1e-2, lr=0.1, method="pig1", seeds=5),
    "k128one":      dict(k=128, eps=1e-2, lr=0.1, method="pig1", seeds=5),
    "k128e3one":    dict(k=128, eps=1e-3, lr=0.1, method="pig1", seeds=3),
}


def load():
    return json.load(open(PATH)) if os.path.exists(PATH) else {}


def save(d):
    json.dump(d, open(PATH + ".tmp", "w"), indent=1)
    os.replace(PATH + ".tmp", PATH)


def cos_est(pb, A, B, task, k, eps, geom="rad", n_samp=8, n_rep=6, mode="two"):
    rng = np.random.default_rng(13)
    cos = []
    for i in range(n_samp):
        x, y, _ = next(P.stream(pb.domain, task, 5000 + i))
        dA, dB, _ = P.exact_grad(pb, x, y, A, B)
        g = np.concatenate([dA.ravel(), dB.ravel()])
        est = []
        for _ in range(n_rep):
            eA, eB, _ = PG.ghost_step_struct(pb, x, y, A, B, eps, rng, mode, k=k,
                                             geom=geom)
            est.append(np.concatenate([eA.ravel(), eB.ravel()]))
        E = np.mean(est, 0)
        cos.append(float(E @ g / (np.linalg.norm(E) * np.linalg.norm(g) + 1e-30)))
    return float(np.mean(cos))


def part_cos():
    res = load()
    out = res.setdefault("cos", {})
    pb = build_cached("vision")
    A, B = PG_warm(pb)
    for k in [32, 64, 128, 256]:
        for geom in ["rad", "orth"]:
            key = f"k{k}_{geom}"
            if key in out:
                continue
            c = cos_est(pb, A, B, "thinInvert", k, 1e-2, geom)
            out[key] = c
            print("vision cos", key, round(c, 4), flush=True)
            save(res)
    for eps in [1e-3, 1e-2, 1e-1]:
        key = f"eps{eps}"
        if key in out:
            continue
        c = cos_est(pb, A, B, "thinInvert", 128, eps, "rad")
        out[key] = c
        print("vision cos k128", key, round(c, 4), flush=True)
        save(res)
    for k in [16, 32]:
        key = f"one_k{k}"
        if key in out:
            continue
        c = cos_est(pb, A, B, "thinInvert", k, 1e-2, "rad", mode="one")
        out[key] = c
        print("vision cos 1pt", key, round(c, 4), flush=True)
        save(res)


def warm(pb, task, steps=400, seed=7):
    o = PG.run_stream(pb, task, steps, "socket_bp", r=8, eps=1e-2, lr=1e-2,
                      seed=seed, eval_every=10 ** 9, n_eval=8, final_n=8)
    return o["A"], o["B"]


def PG_warm(pb):
    return warm(pb, "thinInvert")


def part_train(name):
    res = load()
    c = CFG[name]
    tr = res.setdefault("train", {})
    entry = tr.setdefault(name, dict(cfg={k: v for k, v in c.items() if k != "seeds"},
                                     runs=[]))
    ref = json.load(open(os.path.join(HERE, "results_summary.json")))
    for s in range(c["seeds"]):
        if any(r["seed"] == s for r in entry["runs"]):
            continue
        pb = build_cached("vision")
        o = PG.run_stream(pb, "thinInvert", 2000, c.get("method", "pig2"),
                          r=c.get("r", 8), eps=c["eps"], lr=c["lr"], seed=s,
                          eval_every=200, n_eval=192, final_n=512, k=c["k"],
                          beta1=c.get("b1", 0.9), geom=c.get("geom", "rad"),
                          accum=c.get("accum", 1), gh=c.get("gh", "struct"),
                          task_ood="blurWide")
        entry["runs"].append(dict(seed=s, score=o["final_score"], ood=o["final_ood"],
                                  hist=[{kk: v for kk, v in h.items()}
                                        for h in o["hist"]],
                                  stats=o["stats"]))
        save(res)
        print("train", name, "seed", s, round(o["final_score"], 4),
              "ood", round(o["final_ood"], 4), flush=True)


# ------------------------------------------------------------------- bias
def _loss(pb, x, y, A, B):
    return float(P.loss_of(pb, pb.tail(P.adapt(pb.prefix(x), A, B)), y))


def _grad(pb, x, y, A, B):
    dA, dB, _ = P.exact_grad(pb, x, y, A, B)
    return np.concatenate([dA.ravel(), dB.ravel()])


def _mk(theta, d, r):
    return theta[:d * r].reshape(d, r), theta[d * r:].reshape(r, d)


def part_bias():
    """Exact check of Proposition 1 and Corollary 1 on a P = 16 socket.

    With P = 16 the expectation over z in {-1,+1}^P can be taken by complete
    enumeration (2^16 sign patterns), so the bias is measured without any Monte
    Carlo noise and the finite-eps remainder is visible directly.

    Three things are checked:
      (i)   both estimators are predicted by the same expression,
            (eps^2/2) grad Tr(H) - (eps^2/3) diag_3(T), with diag_3(T)_p the
            pure third derivative d^3 L / d theta_p^3;
      (ii)  E[g1] - E[g2] is machine zero at every eps (Corollary 1);
      (iii) the Rademacher identities used in the proof hold on the cube:
            E[(z'Hz) z] = 0 (no eps/2 diag(H) term) and the fourth moment
            E[zi zj zk zl] = dij dkl + dik djl + dil djk - 2 dijkl.
    """
    import core_models as CM
    import methods as ME
    res = load()
    core = CM.SpeechNet(np.random.default_rng(0), d=8)
    ME.train_bp("speech", core, ME.params_of(core), "S1", 250, lr=4e-3, batch=64, seed=0)
    pb = P.PB("speech", core, "late")
    pb.d = 8                                    # the small verification net
    rng = np.random.default_rng(4)
    A, B = P.init_socket(rng, pb.d, 1)
    A = A * 3.0
    d, r = A.shape
    theta = np.concatenate([A.ravel(), B.ravel()])
    Pdim = theta.size
    x, y, _ = next(P.stream("speech", "S4", 11))
    L0 = _loss(pb, x, y, A, B)
    g = _grad(pb, x, y, A, B)
    h = 1e-4

    def trH_of(t):
        A_, B_ = _mk(t, d, r)
        Lc = _loss(pb, x, y, A_, B_)
        tot = 0.0
        for q in range(Pdim):
            tq = t.copy()
            tq[q] += h
            lp = _loss(pb, x, y, *_mk(tq, d, r))
            tq[q] -= 2 * h
            lm = _loss(pb, x, y, *_mk(tq, d, r))
            tot += (lp - 2 * Lc + lm) / (h * h)
        return tot

    Hdiag = np.zeros(Pdim)
    for q in range(Pdim):
        tp = theta.copy()
        tp[q] += h
        lp = _loss(pb, x, y, *_mk(tp, d, r))
        tp[q] -= 2 * h
        lm = _loss(pb, x, y, *_mk(tp, d, r))
        Hdiag[q] = (lp - 2 * L0 + lm) / (h * h)
    gTrH = np.zeros(Pdim)
    for q in range(Pdim):
        tp = theta.copy()
        tp[q] += h
        a1 = trH_of(tp)
        tp[q] -= 2 * h
        a0 = trH_of(tp)
        gTrH[q] = (a1 - a0) / (2 * h)

    # full Hessian (only for the Rademacher identity checks below)
    Hfull = np.zeros((Pdim, Pdim))
    for q in range(Pdim):
        for q2 in range(q, Pdim):
            tp = theta.copy()
            tp[q] += h
            tp[q2] += h
            lpp = _loss(pb, x, y, *_mk(tp, d, r))
            tp = theta.copy()
            tp[q] += h
            tp[q2] -= h
            lpm = _loss(pb, x, y, *_mk(tp, d, r))
            tp = theta.copy()
            tp[q] -= h
            tp[q2] += h
            lmp = _loss(pb, x, y, *_mk(tp, d, r))
            tp = theta.copy()
            tp[q] -= h
            tp[q2] -= h
            lmm = _loss(pb, x, y, *_mk(tp, d, r))
            Hfull[q, q2] = Hfull[q2, q] = (lpp - lpm - lmp + lmm) / (4 * h * h)

    # pure third derivative along each coordinate: five-point stencil, step h3
    h3 = 1e-3
    T3 = np.zeros(Pdim)
    for q in range(Pdim):
        def along(t_):
            return _loss(pb, x, y, *_mk(t_, d, r))
        ep = np.zeros(Pdim)
        ep[q] = 1.0
        T3[q] = (along(theta + 2 * h3 * ep) - 2 * along(theta + h3 * ep)
                 + 2 * along(theta - h3 * ep) - along(theta - 2 * h3 * ep)) / (2 * h3 ** 3)

    # complete enumeration of the Rademacher cube
    signs = ((np.arange(2 ** Pdim)[:, None] >> np.arange(Pdim)[None, :]) & 1) * 2.0 - 1.0
    ns = len(signs)

    # (iii) the two identities the proof rests on, evaluated on the same cube
    zHz = np.einsum("ij,ij->i", signs, signs @ Hfull)
    e_hz = float(np.max(np.abs((zHz[:, None] * signs).mean(0))))
    dups = [(0, 0, 0, 0), (0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0), (0, 0, 0, 1),
            (0, 1, 2, 3), (0, 0, 1, 2), (3, 3, 3, 3), (0, 1, 2, 0)]
    err4 = 0.0
    for (i, j, k, l) in dups:
        emp = float((signs[:, i] * signs[:, j] * signs[:, k] * signs[:, l]).mean())
        pred = (int(i == j) * int(k == l) + int(i == k) * int(j == l)
                + int(i == l) * int(j == k) - 2 * int(i == j == k == l))
        err4 = max(err4, abs(emp - pred))

    out = dict(P=int(Pdim), L0=float(L0), trH=float(Hfull.trace()),
               grad_norm=float(np.linalg.norm(g)),
               rademacher=dict(e_zHz_z_maxabs=e_hz, fourth_moment_max_err=err4,
                               n_signs=int(ns)),
               diag3_norm=float(np.linalg.norm(T3)), rows=[])
    for eps in [0.03, 0.1, 0.3]:
        acc1 = np.zeros(Pdim)
        acc2 = np.zeros(Pdim)
        for z in signs:
            ZA_, ZB_ = _mk(z, d, r)
            Lp = _loss(pb, x, y, A + eps * ZA_, B + eps * ZB_)
            Lm = _loss(pb, x, y, A - eps * ZA_, B - eps * ZB_)
            acc1 += (Lp - L0) / eps * z
            acc2 += (Lp - Lm) / (2 * eps) * z
        b1 = acc1 / ns - g
        b2 = acc2 / ns - g
        # one prediction, shared by both estimators
        pred = 0.5 * eps ** 2 * gTrH - eps ** 2 / 3 * T3
        diff = b1 - b2

        def cmp(a, b):
            return (float(np.linalg.norm(a)), float(np.linalg.norm(b)),
                    float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)),
                    float(np.linalg.norm(a) / (np.linalg.norm(b) + 1e-30)))

        o1, pn, c1, r1 = cmp(b1, pred)
        o2, _, c2, r2 = cmp(b2, pred)
        row = dict(eps=eps, one_mc=o1, two_mc=o2, pred=pn,
                   one_cos=c1, one_ratio=r1, two_cos=c2, two_ratio=r2,
                   diff_mc=float(np.linalg.norm(diff)),
                   diff_rel=float(np.linalg.norm(diff) / (np.linalg.norm(b1) + 1e-30)),
                   term_hpp=float(0.5 * eps * np.linalg.norm(Hdiag)),
                   term_trh=float(0.5 * eps ** 2 * np.linalg.norm(gTrH)),
                   term_t3=float(eps ** 2 / 3 * np.linalg.norm(T3)))
        out["rows"].append(row)
        print("bias eps", eps,
              {k: round(v, 6) for k, v in row.items() if k != "eps"}, flush=True)
    print("rademacher", out["rademacher"], flush=True)
    res["bias"] = out
    save(res)


if __name__ == "__main__":
    if sys.argv[1] == "cos":
        part_cos()
    elif sys.argv[1] == "train":
        part_train(sys.argv[2])
    else:
        part_bias()
