"""Experiment 15 - IP-ZOA on a mixture-of-experts backbone with expert
prefetching (the on-device MoE case).

Why this experiment. On a phone an MoE model does not keep all experts resident:
each token is routed to a few experts, their blocks are prefetched into SRAM/L2,
and the serving pass reads exactly those blocks.  IP-ZOA's ghost branch needs
its weights to be *already resident* to keep the extra DRAM at zero.  So the
natural extension is

    Sparse / Expert-Piggybacked ZOA: put a tiny rank-r socket on the *output* of
    each expert of the last MoE layer, and update only the sockets of the
    experts this request actually routed to (they are the ones being read).

Three things are measured on a small MoE LM (2 layers, 8 experts, top-2,
d = 64, V = 32, L = 16, the same Markov task family as the paper's LLM domain):

  1. accuracy: no adapt / one global socket on the final hidden (plain IP-ZOA) /
     per-expert sockets at an equal parameter budget, full residency
  2. prefetch precision: with per-expert sockets, a request can only update an
     expert whose block is resident; the fraction of update opportunities that
     survive is swept (p = 1.0, 0.9241, 0.75) - 0.9241 being the precision in
     the on-device MoE screenshot the user shared
  3. routing: an output-side socket never feeds back into the router, so the
     load distribution must be bit-identical to the frozen model; full
     fine-tuning of the same backbone is measured as the contrast.

usage: python exp15_moe_prefetch.py pretrain
       python exp15_moe_prefetch.py tune <variant> <lr> <seed>
       python exp15_moe_prefetch.py run <variant> <lr> <seed>
       python exp15_moe_prefetch.py finetune <seed>
       python exp15_moe_prefetch.py summarize
"""
import json
import os
import sys

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "thermal-zero-learning"))
import core_models as CM            # noqa: E402  (task families only)

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_moe.json")
V, L, D = CM.VOCAB, CM.SEQ, 64
E, TOPK, HID = 8, 2, 96


# --------------------------------------------------------------------- model
class MoE:
    def __init__(self, rng):
        def lin(i, o, s=None):
            s = s or np.sqrt(2.0 / i)
            return (rng.normal(0, s, (i, o))).astype(np.float32)
        self.p = dict(emb=lin(V, D, 0.3), pos=lin(L, D, 0.1) * 0,
                      head=lin(D, V, 0.05))
        self.W1 = [lin(D, HID) for _ in range(E)]
        self.W2 = [lin(HID, D, 0.05) for _ in range(E)]
        self.Wr = [lin(D, E, 0.1) for _ in range(2)]
        self.pos = (rng.normal(0, 0.1, (L, D))).astype(np.float32)

    # -- forward ---------------------------------------------------------
    def forward(self, x, sockets=None, layer_sockets=None):
        """sockets: global rank-r (A, B) on the final hidden.
        layer_sockets: list of per-expert (A_e, B_e) applied to the outputs of
        the *last* MoE layer (or None)."""
        H = self.p["emb"][x] + self.pos[None, :, :]
        cache = []
        for l in range(2):
            R = H @ self.Wr[l]
            top = np.argpartition(-R, TOPK - 1, axis=-1)[..., :TOPK]
            Rk = np.take_along_axis(R, top, -1)
            Rk = Rk - Rk.max(-1, keepdims=True)
            Pk = np.exp(Rk)
            Pk /= Pk.sum(-1, keepdims=True)
            G = np.zeros(R.shape, np.float32)
            np.put_along_axis(G, top, Pk, axis=-1)
            Vs = np.stack([_gelu(H @ self.W1[e]) @ self.W2[e] for e in range(E)], 0)
            Y = np.einsum("nLe,enLd->nLd", G, Vs)
            if l == 1 and layer_sockets is not None:
                for e in range(E):
                    A_e, B_e = layer_sockets[e]
                    if A_e is None:
                        continue
                    u = Vs[e] @ A_e
                    Y = Y + G[..., e][..., None] * (u @ B_e)
            Hn = H + Y
            cache.append(dict(H=H, G=G, Vs=Vs, top=top, Pk=Pk))
            H = Hn
        if sockets is not None:
            A, B = sockets
            logits = (H + (H @ A) @ B) @ self.p["head"]
        else:
            logits = H @ self.p["head"]
        return logits, H, cache

    def route(self, x):
        """top-1 expert per token at each layer (routing distribution)"""
        H = self.p["emb"][x] + self.pos[None, :, :]
        out = []
        for l in range(2):
            R = H @ self.Wr[l]
            top = np.argpartition(-R, TOPK - 1, axis=-1)[..., :TOPK]
            Rk = np.take_along_axis(R, top, -1)
            out.append(top[..., 0])
            Rk = Rk - Rk.max(-1, keepdims=True)
            Pk = np.exp(Rk); Pk /= Pk.sum(-1, keepdims=True)
            G = np.zeros(R.shape, np.float32)
            np.put_along_axis(G, top, Pk, axis=-1)
            Vs = np.stack([_gelu(H @ self.W1[e]) @ self.W2[e] for e in range(E)], 0)
            H = H + np.einsum("nLe,enLd->nLd", G, Vs)
        return out


def _gelu(A):
    from scipy.special import erf
    return 0.5 * A * (1.0 + erf(A / np.sqrt(2.0)))


def _dgelu(A):
    from scipy.special import erf
    from scipy.stats import norm
    return 0.5 * (1 + erf(A / np.sqrt(2.0))) + A * np.exp(-0.5 * A * A) / np.sqrt(2 * np.pi)


def loss_acc(logits, y, npos=L - 1):
    Lo = logits[:, :npos, :]
    yy = y[:, :npos]
    m = Lo.max(-1, keepdims=True)
    lse = m + np.log(np.exp(Lo - m).sum(-1, keepdims=True))
    lp = Lo - lse
    loss = float(-np.take_along_axis(lp, yy[..., None], -1).mean())
    acc = float((Lo.argmax(-1) == yy).mean())
    return loss, acc


# ---------------------------------------------------------------- training
class Adam:
    def __init__(self, params, lr=3e-3):
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.lr, self.t = lr, 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            g = grads[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            params[k] = params[k] - self.lr * mh / (np.sqrt(vh) + 1e-8)
        return params


def flat_params(mo):
    p = {"emb": mo.p["emb"], "pos": mo.pos, "head": mo.p["head"]}
    for e in range(E):
        p[f"W1{e}"] = mo.W1[e]
        p[f"W2{e}"] = mo.W2[e]
    for l in range(2):
        p[f"Wr{l}"] = mo.Wr[l]
    return p


def set_flat(mo, p):
    mo.p["emb"] = p["emb"]; mo.pos = p["pos"]; mo.p["head"] = p["head"]
    for e in range(E):
        mo.W1[e] = p[f"W1{e}"]; mo.W2[e] = p[f"W2{e}"]
    for l in range(2):
        mo.Wr[l] = p[f"Wr{l}"]


def backward(mo, x, y, logits, H, cache, npos=L - 1):
    """hand-written backward for the 2-layer MoE (verified against finite
    differences in verify_grad())"""
    g = {k: np.zeros_like(v) for k, v in flat_params(mo).items()}
    Lo = logits[:, :npos, :]
    yy = y[:, :npos]
    m = Lo.max(-1, keepdims=True)
    e_ = np.exp(Lo - m); e_ /= e_.sum(-1, keepdims=True)
    dl = e_
    np.put_along_axis(dl, yy[..., None], np.take_along_axis(dl, yy[..., None], -1) - 1.0, -1)
    dl = np.pad(dl, ((0, 0), (0, L - npos), (0, 0))) / (x.shape[0] * npos)
    g["head"] = np.einsum("nLd,nLv->dv", H, dl)
    dH = dl @ mo.p["head"].T
    for l in [1, 0]:
        c = cache[l]
        Hl, G, Vs, top, Pk = c["H"], c["G"], c["Vs"], c["top"], c["Pk"]
        dY = dH
        dG = np.einsum("nLd,enLd->nLe", dY, Vs)
        for e in range(E):
            dV = dY * G[..., e][..., None]
            Z = _gelu(Hl @ mo.W1[e])
            g[f"W2{e}"] += np.einsum("nLh,nLd->hd", Z, dV)
            dZ = dV @ mo.W2[e].T
            dA1 = dZ * _dgelu(Hl @ mo.W1[e])
            g[f"W1{e}"] += np.einsum("nLd,nLh->dh", Hl, dA1)
            dH = dH + dA1 @ mo.W1[e].T
        dRk = np.take_along_axis(dG, top, -1)
        ds = Pk * (dRk - (dRk * Pk).sum(-1, keepdims=True))
        dR = np.zeros_like(dG)
        np.put_along_axis(dR, top, ds, -1)
        g[f"Wr{l}"] = np.einsum("nLd,nLe->de", Hl, dR)
        dH = dH + dR @ mo.Wr[l].T
    # embedding / positional
    demb = np.zeros_like(mo.p["emb"])
    np.add.at(demb, x.reshape(-1), dH.reshape(-1, D))
    g["emb"] = demb
    g["pos"] = dH.sum(0)
    return g


def pretrain(steps=2500, seed=0, lr=3e-3, batch=32):
    rng = np.random.default_rng(seed)
    mo = MoE(rng)
    opt = Adam(flat_params(mo), lr)
    gen = CM.llm_batch
    for s in range(steps):
        x, y = gen(np.random.default_rng(1000 + s), "L1", batch)
        logits, H, cache = mo.forward(x)
        g = backward(mo, x, y, logits, H, cache)
        set_flat(mo, opt.step(flat_params(mo), g))
        if s % 250 == 0:
            xv, yv = gen(np.random.default_rng(77), "L1", 64)
            xt, yt = gen(np.random.default_rng(78), "L5", 64)
            print("pre", s, "L1 %.3f" % loss_acc(mo.forward(xv)[0], yv)[1],
                  "L5 %.3f" % loss_acc(mo.forward(xt)[0], yt)[1], flush=True)
    xb, yb = gen(np.random.default_rng(77), "L1", 256)
    xt, yt = gen(np.random.default_rng(78), "L5", 256)
    print("final L1", loss_acc(mo.forward(xb)[0], yb), "L5",
          loss_acc(mo.forward(xt)[0], yt), flush=True)
    np.savez(os.path.join(HERE, "moe_model.npz"), **flat_params(mo))
    print("saved moe_model.npz")


def load_model():
    p = dict(np.load(os.path.join(HERE, "moe_model.npz")))
    mo = MoE(np.random.default_rng(0))
    set_flat(mo, p)
    return mo


def verify_grad():
    mo = load_model()
    rng = np.random.default_rng(3)
    x, y = CM.llm_batch(rng, "L1", 4)
    logits, H, cache = mo.forward(x)
    g = backward(mo, x, y, logits, H, cache)
    p = flat_params(mo)
    out = []
    for k in ["head", "W10", "W20", "Wr0", "emb"]:
        for idx in ([(5, 3), (12, 7)] if k == "emb" else [(0, 0), (3, 5)]):
            base = p[k][idx].copy()
            h = 1e-4
            p[k][idx] = base + h
            set_flat(mo, p)
            Lp = loss_acc(mo.forward(x)[0], y)[0]
            p[k][idx] = base - h
            set_flat(mo, p)
            Lm = loss_acc(mo.forward(x)[0], y)[0]
            p[k][idx] = base
            set_flat(mo, p)
            num = (Lp - Lm) / (2 * h)
            out.append((k, idx, float(num), float(g[k][idx])))
    for r in out:
        print(r, "rel err %.2e" % (abs(r[2] - r[3]) / (abs(r[2]) + 1e-9)))


# ------------------------------------------------------------------ sockets
def global_step(mo, x, y, A, B, eps, rng, k=32):
    """two-point structured estimate for the socket on the final hidden"""
    h, H, _ = mo.forward(x)                       # logits only used for the base
    Hf = H
    W = mo.p["head"]
    u = Hf @ A
    logits0 = (Hf + u @ B) @ W
    npos = L - 1
    dA = np.zeros_like(A); dB = np.zeros_like(B)
    for _ in range(k):
        w = rng.choice([-1.0, 1.0], D).astype(np.float32)
        s = rng.choice([-1.0, 1.0], A.shape[1]).astype(np.float32)
        s2 = rng.choice([-1.0, 1.0], A.shape[1]).astype(np.float32)
        v = rng.choice([-1.0, 1.0], D).astype(np.float32)
        a = (Hf @ w)[..., None]
        b = (u @ s2)[..., None]
        p1 = (s @ (B @ W))[None, None, :]
        p2 = (v @ W)[None, None, :]
        delta = eps * (a * p1 + b * p2)
        Lp = loss_acc(logits0 + delta, y)[0]
        Lm = loss_acc(logits0 - delta, y)[0]
        g = (Lp - Lm) / (2 * eps) / k
        dA += g * np.outer(w, s)
        dB += g * np.outer(s2, v)
    return dA, dB, dict(loss=loss_acc(logits0, y)[0])


def expert_step(mo, x, y, socks, eps, rng, k=4, p_res=1.0, rand=None):
    """two-point estimate per expert on the last layer's expert outputs.

    socks: list of (A_e, B_e) or (None, None).  Only experts routed to by this
    request carry a gradient; an expert whose block is not resident
    (probability 1 - p_res) is skipped, which is the cost of a prefetch miss.
    """
    sock_list = [s if s[0] is not None else (np.zeros((D, 0), np.float32),
                                            np.zeros((0, D), np.float32))
                 for s in socks]
    logits0, Hf, cache = mo.forward(x, layer_sockets=socks)
    G = cache[1]["G"]
    Vs = cache[1]["Vs"]
    W = mo.p["head"]
    npos = L - 1
    grads = [None] * E
    applied, active, missed = 0, 0, 0
    for e in range(E):
        if socks[e][0] is None:
            continue
        act = bool((G[..., e] > 1e-8).any())
        if not act:
            continue
        active += 1
        if p_res < 1.0 and (rand.random() >= p_res):
            missed += 1
            continue
        applied += 1
        A_e, B_e, r = socks[e][0], socks[e][1], socks[e][0].shape[1]
        u = Vs[e] @ A_e
        dA = np.zeros_like(A_e); dB = np.zeros_like(B_e)
        for _ in range(k):
            w = rng.choice([-1.0, 1.0], D).astype(np.float32)
            s = rng.choice([-1.0, 1.0], r).astype(np.float32)
            s2 = rng.choice([-1.0, 1.0], r).astype(np.float32)
            v = rng.choice([-1.0, 1.0], D).astype(np.float32)
            a = (Vs[e] @ w)[..., None]
            b = (u @ s2)[..., None]
            p1 = (s @ (B_e @ W))[None, None, :]
            p2 = (v @ W)[None, None, :]
            delta = eps * G[..., e][..., None] * (a * p1 + b * p2)
            Lp = loss_acc(logits0 + delta, y)[0]
            Lm = loss_acc(logits0 - delta, y)[0]
            gg = (Lp - Lm) / (2 * eps) / k
            dA += gg * np.outer(w, s)
            dB += gg * np.outer(s2, v)
        grads[e] = (dA, dB)
    return grads, dict(active=active, applied=applied, missed=missed,
                       loss=loss_acc(logits0, y)[0])


# --------------------------------------------------------------------- eval
def eval_acc(mo, task, socks=None, glob=None, n=256, seed=78):
    x, y = CM.llm_batch(np.random.default_rng(seed), task, n)
    logits, H, _ = mo.forward(x, sockets=glob, layer_sockets=socks)
    return loss_acc(logits, y)


def routing_stats(mo, task, n=256, seed=78):
    x, _ = CM.llm_batch(np.random.default_rng(seed), task, n)
    tops = mo.route(x)
    out = []
    for t in tops:
        c = np.bincount(t.reshape(-1), minlength=E) / t.size
        out.append(dict(load=[float(v) for v in c],
                        ent=float(-(c * np.log(c + 1e-12)).sum()),
                        maxload=float(c.max())))
    return out


# ---------------------------------------------------------------- variants
VARIANTS = {
    "noadapt": dict(kind="none"),
    "global":  dict(kind="global", r=8, k=32),
    "expert1": dict(kind="expert", r=1, k=4),
    "expert1p": dict(kind="expert", r=1, k=4, p_res=0.9241),
    "expert1p75": dict(kind="expert", r=1, k=4, p_res=0.75),
    "expert2": dict(kind="expert", r=2, k=4),
    "expert1k8": dict(kind="expert", r=1, k=8),
    # a far shift: the same two variants asked to adapt to the far task L6
    "global_l6": dict(kind="global", r=8, k=32, target="L6"),
    "expert1_l6": dict(kind="expert", r=1, k=4, target="L6"),
    "expert1p_l6": dict(kind="expert", r=1, k=4, target="L6", p_res=0.9241),
    "expert1p75_l6": dict(kind="expert", r=1, k=4, target="L6", p_res=0.75),
}


def run(variant, lr, seed, steps=2000, tune_only=False):
    cfg = VARIANTS[variant]
    mo = load_model()
    rng = np.random.default_rng(seed + 4242)
    rand = np.random.default_rng(seed + 9090)
    stats = dict(active=0, applied=0, missed=0, steps=0)
    if cfg["kind"] == "global":
        A = (rng.normal(0, 1 / np.sqrt(D), (D, cfg["r"]))).astype(np.float32)
        B = np.zeros((cfg["r"], D), np.float32)
        opt = Adam({"A": A, "B": B}, lr)
        socks = None
        stride = 1
    elif cfg["kind"] == "expert":
        socks = []
        opts = []
        for e in range(E):
            A = (rng.normal(0, 1 / np.sqrt(D), (D, cfg["r"]))).astype(np.float32)
            B = np.zeros((cfg["r"], D), np.float32)
            socks.append((A, B))
            opts.append(Adam({"A": A, "B": B}, lr))
        glob = None
        stride = 1
    else:
        socks = None; glob = None
    gen = CM.llm_batch
    tgt_task = cfg.get("target", "L5")
    trace = []
    for s in range(steps):
        x, y = gen(np.random.default_rng(seed * 100000 + s), tgt_task, 1)
        if cfg["kind"] == "global":
            dA, dB, info = global_step(mo, x, y, A, B, 1e-2, rng, cfg["k"])
            pr = opt.step({"A": A, "B": B}, {"A": dA, "B": dB})
            A, B = pr["A"], pr["B"]
            glob = (A, B)
        elif cfg["kind"] == "expert":
            grads, info = expert_step(mo, x, y, socks, 1e-2, rng, cfg["k"],
                                      cfg.get("p_res", 1.0), rand)
            for e in range(E):
                if grads[e] is None:
                    continue
                pr = opts[e].step({"A": socks[e][0], "B": socks[e][1]},
                                  {"A": grads[e][0], "B": grads[e][1]})
                socks[e] = (pr["A"], pr["B"])
            stats["active"] += info["active"]
            stats["applied"] += info["applied"]
            stats["missed"] += info["missed"]
        stats["steps"] += 1
        if s % 250 == 0 or s == steps - 1:
            e_acc = eval_acc(mo, tgt_task, socks, glob)[1]
            trace.append([s, float(e_acc)])
    tgt = eval_acc(mo, tgt_task, socks, glob)
    ood = eval_acc(mo, "L6" if tgt_task != "L6" else "L1", socks, glob)
    rl = routing_stats(mo, "L5")
    out = dict(variant=variant, lr=lr, seed=seed, steps=steps, target=tgt_task,
               target_acc=tgt[1], target_loss=tgt[0], ood_acc=ood[1],
               stats=stats, trace=trace,
               routing=[r["maxload"] for r in rl], routing_ent=[r["ent"] for r in rl],
               routing_load=rl[0]["load"])
    if cfg["kind"] == "global":
        out["m_fro"] = float(np.linalg.norm(A @ B))
        out["routing_after"] = routing_stats(mo, "L5")[0]["load"]
    if cfg["kind"] == "expert":
        out["params"] = int(sum(s[0].size + s[1].size for s in socks))
        out["m_fro"] = float(np.sqrt(sum(np.linalg.norm(s[0] @ s[1]) ** 2 for s in socks)))
        out["routing_after"] = routing_stats(mo, "L5")[0]["load"]
    return out


def finetune(seed, steps=200, lr=1e-3, batch=32):
    """offline full backprop on the target stream: the expensive alternative,
    and the contrast for routing drift"""
    mo = load_model()
    before = routing_stats(mo, "L5")[0]["load"]
    opt = Adam(flat_params(mo), lr)
    for s in range(steps):
        x, y = CM.llm_batch(np.random.default_rng(seed * 77777 + s), "L5", batch)
        logits, H, cache = mo.forward(x)
        g = backward(mo, x, y, logits, H, cache)
        set_flat(mo, opt.step(flat_params(mo), g))
    tgt = eval_acc(mo, "L5")
    ood = eval_acc(mo, "L6")
    after = routing_stats(mo, "L5")
    la = np.asarray(after[0]["load"], float)
    lb = np.asarray(before, float)
    kl = float(np.sum(la * np.log((la + 1e-12) / (lb + 1e-12))))
    return dict(variant="fullbp", seed=seed, steps=steps, samples=steps * batch,
                target_acc=tgt[1], target_loss=tgt[0], ood_acc=ood[1],
                routing_before=before, routing_after=after[0]["load"],
                routing_kl=kl, routing_ent=after[0]["ent"],
                routing_maxload=after[0]["maxload"])


def add(entry):
    res = json.load(open(PATH)) if os.path.exists(PATH) else {}
    res.setdefault(entry["variant"], []).append(entry)
    json.dump(res, open(PATH, "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pretrain":
        pretrain(int(sys.argv[2]) if len(sys.argv) > 2 else 2500)
    elif cmd == "verify":
        verify_grad()
    elif cmd == "run":
        e = run(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))
        add(e)
        print(sys.argv[2], sys.argv[4], "acc %.4f ood %.4f" % (e["target_acc"], e["ood_acc"]),
              e["stats"], flush=True)
    elif cmd == "finetune":
        e = finetune(int(sys.argv[2]))
        add(e)
        print("fullbp", e["seed"], "acc %.4f" % e["target_acc"], "kl %.3f" % e["routing_kl"],
              "maxload %.3f" % e["routing_maxload"], flush=True)
    elif cmd == "summarize":
        res = json.load(open(PATH))
        for k, runs in res.items():
            a = np.array([r["target_acc"] for r in runs])
            o = np.array([r["ood_acc"] for r in runs])
            print("%-12s n=%d acc %.4f +- %.4f ood %.4f" % (k, len(a), a.mean(),
                  a.std(ddof=1) if len(a) > 1 else 0, o.mean()))
