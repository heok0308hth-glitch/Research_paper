"""E6. Real modern-vocabulary LM (Qwen2.5-0.5B, the smallest member of the family
the paper's 7B run uses; d = 896, V = 151,936), CPU, frozen backbone.

stage extract : hidden states at the head input for code / wiki windows (cached)
stage proto   : the 7B question.  Same socket design as Section 5.10 (rank-16
                correction on the head-input residual, exact head gradient, Adam):
                (P1) the paper's protocol - 48 windows, 240 steps drawn with
                     replacement (each window seen ~5 times);
                (P2) a stream - 240 distinct windows, one pass.
                Learning rate chosen on DEV windows (separate files), not on the
                evaluation windows.
stage probes  : the estimator at a modern vocabulary.  Bottleneck tap as in Section
                5.9 (fixed orthonormal Q, 64 leading principal directions of wiki
                hidden states; A 64x8, B 8x64, P = 1024), stream P2:
                no-adapt | exact socket gradient | JVP ghost k=32 | FD two-point
                k=32 (eps 1e-2) | plus direction diagnostics.
Data: CPython standard-library files of the local interpreter (file-level split
into train / dev / eval), WikiText-2 raw (test for eval, validation for PCA).
usage: python e6_qwen.py <stage> [args]
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("NT", "2")))
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "qwen2.5-0.5b")
CACHE = os.path.join(HERE, "cache_qwen")
OUT = os.path.join(HERE, "results")
os.makedirs(CACHE, exist_ok=True)
STD = os.environ.get("PY_STDLIB") or __import__("sysconfig").get_paths()["stdlib"]   # the runs used Python 3.13 (see meta.json)
T = 128
TRAIN_FILES = ["argparse.py", "difflib.py", "json/encoder.py", "random.py", "textwrap.py",
               "typing.py", "inspect.py", "dataclasses.py", "functools.py", "enum.py",
               "subprocess.py", "shutil.py"]
DEV_FILES = ["tarfile.py", "configparser.py"]
EVAL_FILES = ["zipfile/__init__.py", "logging/__init__.py", "pickle.py"]
N_TRAIN, N_P1, N_DEV, N_EVAL, N_WIKI, N_PCA = 240, 48, 16, 16, 16, 24


def save_json(path, obj):
    json.dump(obj, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)


def windows(ids, n, seed):
    """n non-overlapping (T+1)-token windows at random distinct offsets."""
    m = (len(ids) - 1) // (T + 1)
    if m < n:
        raise ValueError("not enough tokens: %d windows for %d" % (m, n))
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(m, n, replace=False))
    return np.stack([ids[i * (T + 1): (i + 1) * (T + 1)] for i in pick])


def stage_extract():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import pyarrow.parquet as pq
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()

    def enc(files):
        txt = "".join(open(os.path.join(STD, f), encoding="utf-8").read() + "\n" for f in files)
        return np.array(tok(txt)["input_ids"], dtype=np.int64)

    wt = "".join(pq.read_table(os.path.join(HERE, "data", "wikitext2_test.parquet")).column("text").to_pylist())
    wv = "".join(pq.read_table(os.path.join(HERE, "data", "wikitext2_validation.parquet")).column("text").to_pylist())
    sets = {
        "train": windows(enc(TRAIN_FILES), N_TRAIN, 808),
        "dev": windows(enc(DEV_FILES), N_DEV, 809),
        "eval": windows(enc(EVAL_FILES), N_EVAL, 810),
        "wiki": windows(np.array(tok(wt)["input_ids"]), N_WIKI, 811),
        "pca": windows(np.array(tok(wv)["input_ids"]), N_PCA, 812),
    }
    W = model.lm_head.weight.detach().float().contiguous()
    torch.save(W, os.path.join(CACHE, "W.pt"))
    for name, ids in sets.items():
        path = os.path.join(CACHE, "h_%s.pt" % name)
        if os.path.exists(path):
            continue
        H = []
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(ids), 4):
                x = torch.from_numpy(ids[i:i + 4, :T])
                H.append(model.model(input_ids=x).last_hidden_state.float())
        H = torch.cat(H)
        torch.save(dict(h=H, y=torch.from_numpy(ids[:, 1:T + 1].copy())), path)
        print(name, tuple(H.shape), "%.0fs" % (time.time() - t0), flush=True)
    # frozen CE check against the full model on one window
    with torch.no_grad():
        x = torch.from_numpy(sets["eval"][:1, :T])
        y = torch.from_numpy(sets["eval"][:1, 1:T + 1])
        ref = torch.nn.functional.cross_entropy(model(input_ids=x).logits[0].float(), y[0]).item()
        hh = torch.load(os.path.join(CACHE, "h_eval.pt"))["h"][:1]
        mine = torch.nn.functional.cross_entropy(hh[0] @ W.T, y[0]).item()
    meta = dict(model="Qwen/Qwen2.5-0.5B", d=W.shape[1], V=W.shape[0], T=T,
                ce_check_full_model=ref, ce_check_cached=mine,
                tokens={k: int(v.size) for k, v in sets.items()},
                files=dict(train=TRAIN_FILES, dev=DEV_FILES, eval=EVAL_FILES),
                python_stdlib=STD, torch=torch.__version__)
    save_json(os.path.join(CACHE, "meta.json"), meta)
    print(meta, flush=True)


def load(name):
    d = torch.load(os.path.join(CACHE, "h_%s.pt" % name))
    return d["h"], d["y"]


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [torch.zeros_like(x) for x in params]
        self.v = [torch.zeros_like(x) for x in params]

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.p, grads)):
            self.m[i].mul_(0.9).add_(g, alpha=0.1)
            self.v[i].mul_(0.999).addcmul_(g, g, value=0.001)
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            p.sub_(self.lr * mh / (vh.sqrt() + 1e-8))


def ce_windows(H, Y, W, fn):
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(len(H)):
            z = fn(H[i])
            tot += torch.nn.functional.cross_entropy(z, Y[i], reduction="sum").item()
            n += Y[i].numel()
    return tot / n


# ------------------------------------------------------------- stage proto
def stage_proto():
    W = torch.load(os.path.join(CACHE, "W.pt"))
    Htr, Ytr = load("train")
    Hdv, Ydv = load("dev")
    Hev, Yev = load("eval")
    Hwk, Ywk = load("wiki")
    d, r = W.shape[1], 16
    path = os.path.join(OUT, "e6_proto.json")
    res = json.load(open(path)) if os.path.exists(path) else {}

    def run(order, lr, seed, steps, eval_sets, eval_every=40):
        g = torch.Generator().manual_seed(seed)
        A = (torch.randn(d, r, generator=g) / math.sqrt(d)).requires_grad_(True)
        B = torch.zeros(r, d, requires_grad=True)
        opt = Adam([A, B], lr)
        fn = lambda h: (h + (h @ A) @ B) @ W.T
        trace, tr_loss = [], []
        for t in range(steps):
            i = order[t]
            z = fn(Htr[i])
            loss = torch.nn.functional.cross_entropy(z, Ytr[i])
            gA, gB = torch.autograd.grad(loss, [A, B])
            with torch.no_grad():
                opt.step([gA, gB])
            tr_loss.append(loss.item())
            if (t + 1) % eval_every == 0 or t + 1 == steps:
                row = dict(step=t + 1, **{k: ce_windows(Hs, Ys, W, fn) for k, (Hs, Ys) in eval_sets.items()},
                           train_last10=float(np.mean(tr_loss[-10:])))
                trace.append(row)
                print("   step", row, flush=True)
        return trace

    frozen = dict(eval=ce_windows(Hev, Yev, W, lambda h: h @ W.T), wiki=ce_windows(Hwk, Ywk, W, lambda h: h @ W.T),
                  dev=ce_windows(Hdv, Ydv, W, lambda h: h @ W.T))
    res["frozen"] = frozen
    print("frozen", frozen, flush=True)
    if "pilot" not in res:
        res["pilot"] = {}
        rng = np.random.default_rng(5)
        order = rng.permutation(N_TRAIN)
        for lr in [1e-4, 3e-4, 1e-3]:
            tr = run(order, lr, 100, 40, {"dev": (Hdv, Ydv)}, eval_every=40)
            res["pilot"][str(lr)] = tr[-1]["dev"]
            save_json(path, res)
    best = float(min(res["pilot"], key=lambda k: res["pilot"][k]))
    res["lr"] = best
    print("lr", best, res["pilot"], flush=True)
    for proto in ["P1", "P2"]:
        for seed in [0, 1]:
            key = "%s_s%d" % (proto, seed)
            if key in res:
                continue
            rng = np.random.default_rng(1000 + seed)
            if proto == "P1":
                order = rng.integers(0, N_P1, 240)            # 48 windows, with replacement
            else:
                order = rng.permutation(N_TRAIN)               # 240 distinct windows
            t0 = time.time()
            res[key] = run(order, best, seed, 240, {"eval": (Hev, Yev), "wiki": (Hwk, Ywk)})
            res[key + "_wall"] = time.time() - t0
            save_json(path, res)
            print(key, "done %.0fs" % (time.time() - t0), flush=True)


# ------------------------------------------------------------- stage probes
def stage_probes():
    W = torch.load(os.path.join(CACHE, "W.pt"))
    Htr, Ytr = load("train")
    Hdv, Ydv = load("dev")
    Hev, Yev = load("eval")
    Hwk, Ywk = load("wiki")
    Hpc, _ = load("pca")
    X = Hpc.reshape(-1, Hpc.shape[-1]).double()
    X = X - X.mean(0, keepdim=True)
    ev, evec = torch.linalg.eigh(X.T @ X / len(X))
    order_ = torch.argsort(ev, descending=True)
    Q = evec[:, order_[:64]].float().contiguous()                  # 896 x 64
    var64 = float(ev[order_[:64]].sum() / ev.sum())
    M = (Q.T @ W.T).contiguous()                                    # 64 x V  (projected head)
    D_TAP, R = 64, 8
    path = os.path.join(OUT, "e6_probes.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res["pca_var64"] = var64

    def logits(h, A, B):
        hp = h @ Q
        return h @ W.T + ((hp @ A) @ B) @ M

    def exact_grad(h, y, A, B):
        A_ = A.clone().requires_grad_(True)
        B_ = B.clone().requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(logits(h, A_, B_), y)
        gA, gB = torch.autograd.grad(loss, [A_, B_])
        return gA, gB, loss.item()

    def probes(gen, k):
        rad = lambda *s: torch.randint(0, 2, s, generator=gen).float() * 2 - 1
        return rad(k, D_TAP), rad(k, R), rad(k, R), rad(k, D_TAP)

    def jvp_grad(h, y, A, B, k, gen):
        hp = h @ Q
        u = hp @ A
        z0 = h @ W.T + (u @ B) @ M
        G = torch.softmax(z0, 1)
        G[torch.arange(len(y)), y] -= 1.0
        G /= len(y)
        w, s, s2, v = probes(gen, k)
        S = torch.cat([(s @ B) @ M, v @ M])                         # 2k x V, serving direction
        GS = G @ S.T                                                # T x 2k
        a = hp @ w.T                                                # T x k
        b = u @ s2.T
        D = (a * GS[:, :k]).sum(0) + (b * GS[:, k:]).sum(0)        # k exact directional derivatives
        gA = torch.einsum("j,ji,jr->ir", D, w, s) / k
        gB = torch.einsum("j,jr,ji->ri", D, s2, v) / k
        return gA, gB, D

    def fd_grad(h, y, A, B, k, gen, eps=1e-2):
        hp = h @ Q
        u = hp @ A
        z0 = h @ W.T + (u @ B) @ M
        w, s, s2, v = probes(gen, k)
        a = hp @ w.T
        b = u @ s2.T
        sig = (s @ B) @ M
        nu = v @ M
        D = torch.empty(k)
        for j in range(k):
            delta = eps * (a[:, j:j + 1] * sig[j] + b[:, j:j + 1] * nu[j])
            lp = torch.nn.functional.cross_entropy(z0 + delta, y)
            lm = torch.nn.functional.cross_entropy(z0 - delta, y)
            D[j] = (lp - lm) / (2 * eps)
        gA = torch.einsum("j,ji,jr->ir", D, w, s) / k
        gB = torch.einsum("j,jr,ji->ri", D, s2, v) / k
        return gA, gB, D

    def run(arm, lr, seed, steps, eval_sets, k=32, eval_every=40, order=None):
        gen = torch.Generator().manual_seed(seed)
        A = torch.randn(D_TAP, R, generator=gen) / math.sqrt(D_TAP)
        B = torch.zeros(R, D_TAP)
        opt = Adam([A, B], lr)
        trace, cos = [], []
        for t in range(steps):
            i = order[t]
            h, y = Htr[i], Ytr[i]
            if arm == "exact":
                gA, gB, _ = exact_grad(h, y, A, B)
            elif arm == "jvp":
                gA, gB, _ = jvp_grad(h, y, A, B, k, gen)
            elif arm == "fd":
                gA, gB, _ = fd_grad(h, y, A, B, k, gen)
            if arm != "exact" and t % 20 == 0:
                eA, eB, _ = exact_grad(h, y, A, B)
                g1 = torch.cat([gA.flatten(), gB.flatten()])
                g0 = torch.cat([eA.flatten(), eB.flatten()])
                cos.append(float(g1 @ g0 / (g1.norm() * g0.norm() + 1e-30)))
            opt.step([gA, gB])
            if (t + 1) % eval_every == 0 or t + 1 == steps:
                row = dict(step=t + 1, **{kk: ce_windows(Hs, Ys, W, lambda hh: logits(hh, A, B))
                                          for kk, (Hs, Ys) in eval_sets.items()})
                trace.append(row)
                print("   ", arm, "step", row, flush=True)
        return dict(trace=trace, cos=cos)

    # ---- direction diagnostics: FD vs exact directional derivative over eps (mean and median)
    if "dirdiag" not in res:
        gen = torch.Generator().manual_seed(7)
        A = torch.randn(D_TAP, R, generator=gen) / math.sqrt(D_TAP)
        B = torch.randn(R, D_TAP, generator=gen) * 0.02
        rows = []
        for eps in [1e-3, 1e-2, 1e-1]:
            e1 = []
            e2 = []
            for i in range(6):
                h, y = Hdv[i], Ydv[i]
                gA, gB, _ = exact_grad(h, y, A, B)
                g_jvp = torch.Generator().manual_seed(100 + i)
                _, _, Dj = jvp_grad(h, y, A, B, 8, g_jvp)
                g_fd = torch.Generator().manual_seed(100 + i)
                _, _, Df = fd_grad(h, y, A, B, 8, g_fd, eps)
                e1 += (Dj - Df).abs().div(Dj.abs() + 1e-12).tolist()     # FD error vs exact JVP
            rows.append(dict(eps=eps, fd2_rel_err_mean=float(np.mean(e1)), fd2_rel_err_median=float(np.median(e1))))
            print("dirdiag", rows[-1], flush=True)
        # JVP == exact: check against autograd directional derivative
        h, y = Hdv[0], Ydv[0]
        gA, gB, _ = exact_grad(h, y, A, B)
        gg = torch.Generator().manual_seed(3)
        w, s, s2, v = probes(gg, 8)
        Dtrue = torch.einsum("ir,ji,jr->j", gA, w, s) + torch.einsum("ri,jr,ji->j", gB, s2, v)
        _, _, Dj = jvp_grad(h, y, A, B, 8, torch.Generator().manual_seed(3))
        res["dirdiag"] = dict(rows=rows, jvp_vs_autograd_max_rel=float(((Dj - Dtrue).abs() / Dtrue.abs()).max()))
        save_json(path, res)
        print(res["dirdiag"], flush=True)
    frozen = dict(eval=ce_windows(Hev, Yev, W, lambda h: h @ W.T), wiki=ce_windows(Hwk, Ywk, W, lambda h: h @ W.T))
    res["frozen"] = frozen
    order = np.random.default_rng(1000).permutation(N_TRAIN)
    if "pilot" not in res:
        res["pilot"] = {}
    for arm in ["exact", "jvp"]:
        for lr in [1e-4, 3e-4, 1e-3, 3e-3]:
            key = "%s_%g" % (arm, lr)
            if key in res["pilot"]:
                continue
            o = run(arm, lr, 100, 60, {"dev": (Hdv, Ydv)}, eval_every=60, order=np.random.default_rng(5).permutation(N_TRAIN))
            res["pilot"][key] = o["trace"][-1]["dev"]
            save_json(path, res)
    lrs = {arm: float(min([k for k in res["pilot"] if k.startswith(arm + "_")], key=lambda k: res["pilot"][k]).split("_")[1])
           for arm in ["exact", "jvp"]}
    res["lr"] = lrs
    print("lrs", lrs, flush=True)
    plan = [("exact", 0), ("jvp", 0), ("exact", 1), ("jvp", 1), ("fd", 0)]
    for arm, seed in plan:
        key = "%s_s%d" % (arm, seed)
        if key in res:
            continue
        t0 = time.time()
        lr = lrs["jvp"] if arm == "fd" else lrs[arm]
        o = run(arm, lr, seed, 240, {"eval": (Hev, Yev), "wiki": (Hwk, Ywk)}, order=order)
        o["wall"] = time.time() - t0
        o["lr"] = lr
        res[key] = o
        save_json(path, res)
        print(key, "done %.0fs" % o["wall"], flush=True)


if __name__ == "__main__":
    {"extract": stage_extract, "proto": stage_proto, "probes": stage_probes}[sys.argv[1]]()
