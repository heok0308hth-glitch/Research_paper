"""03_paper18_7b_v6.py -- paper 18 (IP-ZOA) at 7B, the v6 protocol:

    a stream of 240 DISTINCT windows taken once, and every learning rate chosen on a
    DEVELOPMENT split that is neither the training stream nor the evaluation set.

WHY (the v5 -> v6 review, problem M5)
-------------------------------------
The v5 7B run drew 240 steps from 48 windows with replacement (each window ~5 times) and
selected both learning rates on the evaluation windows.  Its conclusion -- "no estimator
fixes the 7B socket, the objective's property" -- can be produced by that protocol alone:
at Qwen2.5-0.5B the same socket ends *above* the frozen model under it (+0.0044 nats) and
*below* it on a non-repeating stream (-0.0067).  This script repeats the exercise on the
7B model itself, with both protocols on the same files, the same socket size, the same
estimator and the same optimiser, so the difference is the protocol.

ARMS (one socket, rank 16 on the head-input residual, P = 114,688, 448 KB fp32)
    frozen     identity socket, no update                       (the floor)
    ip_zoa     one inference pass per window; delta = softmax - onehot is already computed
               by the model's own pass, the exact socket gradient is one blocked re-read
               of the head:  e = delta W^T,  gB = u^T e,  gA = h^T (e B^T),  u = h A
    exact_bp   autograd through the head -- the same gradient, the ceiling
    spsa       perturbed inference (MeZO/SPSA): two extra full forwards per step, one
               scalar per random direction, restore, ZO-SGD step

PROTOCOLS
    P1   the v5 protocol: 240 steps drawn with replacement from 48 windows
    P2   the v6 protocol: 240 distinct windows, each seen exactly once
Both are run for frozen / ip_zoa / exact_bp on two seeds; SPSA runs on P2 (seed 0) so the
zeroth-order wall is quoted under the same protocol as everything else.

DATA (file-level split of the CPython 3.12 standard library)
    train  argparse, typing, dataclasses, enum, pathlib, _pydecimal   (the window pool)
    dev    difflib, random, textwrap, shutil                          (learning rates only)
    eval   struct, unittest/case                                      (the file group the
           v5 evaluation windows came from -- the tail of the concatenation)
    wikitext-103 tail windows are the control, exactly as in v5.

DIAGNOSTICS
    cost        one 128-token window: frozen / ip_zoa / head autograd / 28-layer trunk
                activation backward, and peak VRAM for each
    cosine      cos(fused gradient, autograd) on 8 windows (claim: 0.99997)
    spsa_dir    |cos| of an SPSA random direction with the exact gradient, mean +- s.e.,
                against the chi^2 law sqrt(2/(pi P)) -- the honest metric for M6

USAGE
    python 03_paper18_7b_v6.py --dest results/03_paper18_ipzoa_v6.json
    python 03_paper18_7b_v6.py --dry            # tiny random model, all nodes
"""

import argparse
import json
import math
import os
import time

import torch

import q7b_common as Q

T = 128
R = 16
STEPS = 240
N_P1 = 48
N_P2 = 240
N_DEV = 16
N_EVAL = 16
N_WIKI = 16
EPS_ZO = 1e-2
FLOOR_ZO = (0.0, 1.0)
LR_ZO = 1.0
MEZO_LRS = (1.0, 10.0, 100.0)
ADAM_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
PILOT_STEPS = 30
CHUNK = 32
EVAL_EVERY = 20

CODE_BASE = "https://raw.githubusercontent.com/python/cpython/v3.12.0/Lib/"
TRAIN_FILES = ["argparse.py", "typing.py", "dataclasses.py", "enum.py", "pathlib.py",
               "_pydecimal.py"]
DEV_FILES = ["difflib.py", "random.py", "textwrap.py", "shutil.py"]
EVAL_FILES = ["struct.py", "unittest/case.py"]


# ------------------------------------------------------------------ data
def fetch_corpus(dest, files, tag):
    out = []
    for f in files:
        p = Q.fetch(CODE_BASE + f, os.path.join(dest, "v6_%s_%s" % (tag, f.replace("/", "_"))))
        out.append("\n\n# ---- %s ----\n\n" % f +
                   open(p, encoding="utf-8", errors="ignore").read())
    return "".join(out)


def distinct_windows(ids, n, T, seed):
    """n non-overlapping (T+1)-token windows at distinct offsets (numpy-free)."""
    m = (ids.numel() - 1) // (T + 1)
    if m < n:
        raise ValueError("not enough tokens for %d distinct windows (%d available)" % (n, m))
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(m, generator=g)[:n].sort().values
    return torch.stack([ids[i * (T + 1):(i + 1) * (T + 1)] for i in pick.tolist()])


# ------------------------------------------------------------------ socket
class Sock:
    def __init__(self, lm, r=R, seed=0, rms=1.0, lr=ADAM_LRS[0]):
        self.lm, self.r = lm, r
        self.dev = lm.out_dev
        g = torch.Generator().manual_seed(1000 + seed)
        sc = 1.0 / (max(rms, 1e-3) * math.sqrt(lm.d))
        self.A = torch.nn.Parameter((torch.randn(lm.d, r, generator=g) * sc).to(self.dev))
        self.B = torch.nn.Parameter(torch.zeros(r, lm.d, device=self.dev))
        self.opt = Q.AdamL([self.A, self.B], lr)
        self.lr = lr

    def kw(self):
        return dict(head_socket=(self.A, self.B, None, False))

    def bytes_(self):
        return 4 * (self.A.numel() + self.B.numel())

    def state(self):
        return (self.A.detach().clone(), self.B.detach().clone())

    def load(self, st):
        with torch.no_grad():
            self.A.copy_(st[0])
            self.B.copy_(st[1])


def forward_with_socket(lm, ids, sock, grad=False):
    inp, tgt = ids[:, :-1], ids[:, 1:]
    logits, box = lm.forward(inp, grad=grad, **sock.kw())
    z = logits.reshape(-1, lm.V)
    y = tgt.reshape(-1).to(z.device)
    return z, y, box


def fused_grads(lm, z, y, box, sock):
    """The IP-ZOA gradient: from delta alone, plus one blocked head re-read."""
    p = torch.softmax(z.float(), -1)
    p.scatter_add_(1, y[:, None], torch.full_like(p[:, :1], -1.0))
    p = p / y.numel()
    with torch.no_grad():
        e = Q.delta_wt(p, lm.head.weight)               # (rows, d) = delta W^T
        hN = box["hH"].reshape(-1, lm.d).float()
        u = hN @ sock.A.float()
        gB = u.T @ e
        gA = hN.T @ (e @ sock.B.float().T)
    return gA, gB


def ce_of(z, y):
    return float(Q.chunked_ce(z.detach(), y, chunk=CHUNK))


def eval_ce(lm, ids_set, sock, bs=2):
    tot, n = 0.0, 0
    for i in range(0, ids_set.shape[0], bs):
        ids = ids_set[i:i + bs]
        inp, tgt = ids[:, :-1], ids[:, 1:]
        logits, _ = lm.forward(inp, **sock.kw())
        y = tgt.reshape(-1).to(logits.device)
        tot += float(Q.chunked_ce(logits.reshape(-1, lm.V), y, chunk=CHUNK))
        n += y.numel()
        del logits
    return tot / max(1, n)


# ------------------------------------------------------------------ SPSA / MeZO
def _unit_dirs(sock, step, seed):
    g = torch.Generator(device=sock.dev).manual_seed(1717 + 7919 * seed + step)
    out = []
    for p in (sock.A, sock.B):
        z = torch.randn(p.shape, generator=g, device=sock.dev, dtype=p.dtype)
        out.append(z / z.norm().clamp_min(1e-30))
    return out


def _alphas(sock, eps=EPS_ZO, floors=FLOOR_ZO):
    out = []
    with torch.no_grad():
        for p, fl in zip((sock.A, sock.B), floors):
            rms = float(p.detach().float().pow(2).mean().sqrt())
            out.append(eps * max(rms, fl))
    return out


def _shift(sock, zs, alphas, sign):
    with torch.no_grad():
        for p, z, a in zip((sock.A, sock.B), zs, alphas):
            p.add_(z, alpha=sign * a)


def mezo_step(lm, ids, sock, step, seed, eps=EPS_ZO, lr=LR_ZO):
    zs = _unit_dirs(sock, step, seed)
    alphas = _alphas(sock, eps)
    _shift(sock, zs, alphas, +1.0)
    z, y, _ = forward_with_socket(lm, ids, sock)
    f_plus = ce_of(z, y)
    del z
    _shift(sock, zs, alphas, -2.0)
    z, y, _ = forward_with_socket(lm, ids, sock)
    f_minus = ce_of(z, y)
    del z
    _shift(sock, zs, alphas, +1.0)
    proj = (f_plus - f_minus) / (2.0 * eps * max(1, ids.shape[1] - 1))
    with torch.no_grad():
        for p, zz in zip((sock.A, sock.B), zs):
            p.add_(zz, alpha=-lr * proj)
    return 0.5 * (f_plus + f_minus) / max(1, ids.shape[1] - 1)


# ------------------------------------------------------------------ streams
def order_of(proto, seed, n_pool):
    """The window order every arm of one (protocol, seed) sees."""
    g = torch.Generator().manual_seed(seed * 977 + 13 + (0 if proto == "P1" else 5000))
    if proto == "P1":
        return [int(x) for x in torch.randint(0, n_pool, (STEPS,), generator=g)]
    return [int(x) for x in torch.randperm(n_pool, generator=g)]


def _median(xs):
    if not xs:
        return 0.0
    y = sorted(xs)
    return y[len(y) // 2]


def run_stream(lm, sock, pool, order, dev_sets, arm, seed, steps, eval_every=EVAL_EVERY):
    losses, trace, eval_s, step_t = [], [], 0.0, []
    Q._sync()
    t0 = time.perf_counter()
    for t in range(steps):
        Q._sync()
        ts = time.perf_counter()
        ids = pool[order[t]].unsqueeze(0)
        if arm == "ip_zoa":
            z, y, box = forward_with_socket(lm, ids, sock)
            s = ce_of(z, y)
            gA, gB = fused_grads(lm, z, y, box, sock)
            sock.opt.step([gA, gB])
            del z, box
        elif arm == "exact_bp":
            z, y, box = forward_with_socket(lm, ids, sock, grad=True)
            loss = Q.chunked_ce(z, y, chunk=CHUNK) / y.numel()
            loss.backward()
            sock.opt.step([sock.A.grad, sock.B.grad])
            sock.A.grad = None
            sock.B.grad = None
            s = float(loss.detach()) * y.numel()
            del z, box, loss
        elif arm == "frozen":
            z, y, _ = forward_with_socket(lm, ids, sock)
            s = ce_of(z, y)
            del z
        else:
            raise ValueError(arm)
        Q._sync()
        step_t.append(time.perf_counter() - ts)
        n = max(1, ids.shape[1] - 1)
        losses.append(s / n)
        if (t + 1) % eval_every == 0 or t + 1 == steps:
            te = time.perf_counter()
            row = {k: eval_ce(lm, v, sock) for k, v in dev_sets.items()}
            eval_s += time.perf_counter() - te
            trace.append([t + 1, row])
            Q.log("    %-9s s%d step %3d %s  train %.4f" %
                  (arm, seed, t + 1, "  ".join("%s %.4f" % (k, v) for k, v in row.items()),
                   losses[-1]))
    Q._sync()
    dt = time.perf_counter() - t0
    dev = {k: eval_ce(lm, v, sock) for k, v in dev_sets.items()}
    best = min(trace, key=lambda r: r[1].get("code", 1e9)) if trace else [0, {}]
    return dict(arm=arm, seed=seed, steps=int(steps), dev_ce=dev, dev_trace=trace,
                best_code=best[1].get("code"), best_step=best[0],
                train_loss_last=sum(losses[-10:]) / max(1, len(losses[-10:])),
                wall_s=dt, eval_wall_s=eval_s,
                ms_per_step=1000.0 * _median(step_t),
                ms_per_step_total=1000.0 * dt / max(1, steps),
                socket_bytes=sock.bytes_(), extra_forwards=0)


def run_spsa(lm, sock, pool, order, dev_sets, seed, steps, lr, eval_every=EVAL_EVERY):
    losses, trace, step_t = [], [], []
    Q._sync()
    t0 = time.perf_counter()
    for t in range(steps):
        Q._sync()
        ts = time.perf_counter()
        ids = pool[order[t]].unsqueeze(0)
        lv = mezo_step(lm, ids, sock, t, seed, lr=lr)
        Q._sync()
        step_t.append(time.perf_counter() - ts)
        losses.append(lv)
        if (t + 1) % eval_every == 0 or t + 1 == steps:
            row = {k: eval_ce(lm, v, sock) for k, v in dev_sets.items()}
            trace.append([t + 1, row])
            Q.log("    spsa      s%d step %3d %s  train %.4f" %
                  (seed, t + 1, "  ".join("%s %.4f" % (k, v) for k, v in row.items()),
                   losses[-1]))
    Q._sync()
    dt = time.perf_counter() - t0
    dev = {k: eval_ce(lm, v, sock) for k, v in dev_sets.items()}
    best = min(trace, key=lambda r: r[1].get("code", 1e9)) if trace else [0, {}]
    return dict(arm="spsa", seed=seed, steps=int(steps), dev_ce=dev, dev_trace=trace,
                best_code=best[1].get("code"), best_step=best[0],
                train_loss_last=sum(losses[-10:]) / max(1, len(losses[-10:])),
                wall_s=dt, ms_per_step=1000.0 * _median(step_t),
                ms_per_step_total=1000.0 * dt / max(1, steps), lr=lr,
                socket_bytes=sock.bytes_(), extra_forwards=2 * steps)


# ------------------------------------------------------------------ pilots
def pilot_adam(lm, pool, dev, rms, seed=0, steps=PILOT_STEPS):
    """Every rate is chosen on the development split, never on the evaluation windows."""
    order = order_of("P2", seed, pool.shape[0])[:steps]
    out = {}
    for lr in ADAM_LRS:
        sock = Sock(lm, seed=seed, rms=rms, lr=lr)
        o = run_stream(lm, sock, pool, order, {"dev": dev}, "ip_zoa", seed + 2000, steps,
                       eval_every=steps)
        out[str(lr)] = dict(dev_ce=o["dev_ce"]["dev"], train_last=o["train_loss_last"])
        Q.log("    adam pilot lr %g -> dev %.4f" % (lr, o["dev_ce"]["dev"]))
    best = min(out, key=lambda k: out[k]["dev_ce"])
    return dict(trials=out, best_lr=float(best))


def pilot_mezo(lm, pool, dev, rms, seed=0, steps=20):
    order = order_of("P2", seed, pool.shape[0])[:steps]
    out = {}
    for lr in MEZO_LRS:
        sock = Sock(lm, seed=seed, rms=rms)
        losses = []
        for t in range(steps):
            losses.append(mezo_step(lm, pool[order[t]].unsqueeze(0), sock, t, seed + 1000,
                                    lr=lr))
        d = eval_ce(lm, dev, sock)
        out[str(lr)] = dict(dev_ce=d, train_last=sum(losses[-5:]) / max(1, len(losses[-5:])))
        Q.log("    mezo pilot lr %g -> dev %.4f" % (lr, d))
    best = min(out, key=lambda k: out[k]["dev_ce"])
    return dict(trials=out, best_lr=float(best))


# ------------------------------------------------------------------ dictionaries
def cos_report(lm, sock, pool, seed, n=8):
    """cos(fused, autograd) and |cos| of SPSA directions, on the same windows and state."""
    g = torch.Generator().manual_seed(seed * 31 + 5)
    ip, dirs = [], []
    for i in range(n):
        idx = int(torch.randint(0, pool.shape[0], (1,), generator=g))
        ids = pool[idx].unsqueeze(0)
        st = sock.state()
        z, y, box = forward_with_socket(lm, ids, sock)
        gA, gB = fused_grads(lm, z, y, box, sock)
        del z, box
        z, y, box = forward_with_socket(lm, ids, sock, grad=True)
        loss = Q.chunked_ce(z, y, chunk=CHUNK) / y.numel()
        loss.backward()
        xA, xB = sock.A.grad.clone(), sock.B.grad.clone()
        sock.A.grad = None
        sock.B.grad = None
        del z, box, loss
        ip.append(dict(A=Q.cos(gA, xA), B=Q.cos(gB, xB),
                       joint=Q.cos(torch.cat([gA.reshape(-1), gB.reshape(-1)]),
                                   torch.cat([xA.reshape(-1), xB.reshape(-1)]))))
        zs = _unit_dirs(sock, i, seed)
        al = _alphas(sock, EPS_ZO)
        u = torch.cat([(zs[0] * al[0]).reshape(-1), (zs[1] * al[1]).reshape(-1)])
        x = torch.cat([xA.reshape(-1), xB.reshape(-1)])
        dirs.append(Q.cos(u, x))
        sock.load(st)
    def mean(xs):
        return sum(xs) / max(1, len(xs))
    def se(xs):
        if len(xs) < 2:
            return 0.0
        m = mean(xs)
        return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 / math.sqrt(len(xs))
    absd = [abs(x) for x in dirs]
    P = sock.A.numel() + sock.B.numel()
    return dict(ip_mean=dict(A=round(mean([r["A"] for r in ip]), 6),
                             B=round(mean([r["B"] for r in ip]), 6),
                             joint=round(mean([r["joint"] for r in ip]), 6),
                             joint_min=round(min(r["joint"] for r in ip), 6)),
                spsa=dict(n=len(dirs), abs_cos_mean=round(mean(absd), 6),
                          abs_cos_se=round(se(absd), 6),
                          signed_mean=round(mean(dirs), 6), signed_se=round(se(dirs), 6),
                          min=round(min(dirs), 6), max=round(max(dirs), 6)),
                theory=dict(sqrt_2_over_piP=round(math.sqrt(2.0 / (math.pi * P)), 6),
                            one_over_sqrtP=round(1.0 / math.sqrt(P), 6), P=int(P)),
                ip_vals=ip, spsa_vals=[round(x, 6) for x in dirs],
                note="cos of the fused exact gradient and |cos| of an SPSA direction with "
                     "autograd at the same state; SPSA's signed mean is zero in expectation")


def cost_block(lm, pool, sock, k=5):
    def timed(fn):
        ts = []
        for i in range(k):
            ids = pool[i].unsqueeze(0)
            Q._sync()
            t0 = time.perf_counter()
            fn(ids)
            Q._sync()
            ts.append(time.perf_counter() - t0)
        return sorted(ts)[len(ts) // 2]

    def f_frozen(ids):
        z, y, _ = forward_with_socket(lm, ids, sock)
        ce_of(z, y)

    def f_zoa(ids):
        z, y, box = forward_with_socket(lm, ids, sock)
        ce_of(z, y)
        fused_grads(lm, z, y, box, sock)

    def f_head_bp(ids):
        z, y, box = forward_with_socket(lm, ids, sock, grad=True)
        loss = Q.chunked_ce(z, y, chunk=CHUNK) / y.numel()
        loss.backward()
        sock.A.grad = None
        sock.B.grad = None

    def f_trunk_bp(ids):
        lm.trunk_leaf = True
        try:
            z, y, box = forward_with_socket(lm, ids, sock, grad=True)
            loss = Q.chunked_ce(z, y, chunk=CHUNK) / y.numel()
            loss.backward()
            sock.A.grad = None
            sock.B.grad = None
            del loss
        finally:
            lm.trunk_leaf = False

    Q.reset_peak()
    fwd_s = timed(f_frozen)
    peak_frozen = Q.peak_vram_gb()
    Q.reset_peak()
    zoa_s = timed(f_zoa)
    peak_zoa = Q.peak_vram_gb()
    Q.reset_peak()
    hbp_s = timed(f_head_bp)
    peak_hbp = Q.peak_vram_gb()
    Q.reset_peak()
    tbp_s = timed(f_trunk_bp)
    peak_tbp = Q.peak_vram_gb()

    def delta(a, b):
        if not a or not b:
            return None
        return round(b["max"] - a["max"], 3)

    return dict(window_s=dict(frozen=round(fwd_s, 4), ip_zoa=round(zoa_s, 4),
                              head_bp=round(hbp_s, 4), trunk_bp=round(tbp_s, 4)),
                overhead_pct=round(100.0 * (zoa_s - fwd_s) / max(fwd_s, 1e-9), 2),
                head_bp_over_zoa=round(hbp_s / max(zoa_s, 1e-9), 2),
                trunk_bp_over_zoa=round(tbp_s / max(zoa_s, 1e-9), 2),
                trunk_bp_over_frozen=round(tbp_s / max(fwd_s, 1e-9), 2),
                peak_vram=dict(frozen=peak_frozen, ip_zoa=peak_zoa,
                               delta_gb=delta(peak_frozen, peak_zoa),
                               head_bp=peak_hbp, trunk_bp=peak_tbp),
                socket_bytes=sock.bytes_(),
                note="median of %d windows, T=%d; trunk_bp is an activation-grad backward "
                     "through all layers (lower bound, no weight grads)" % (k, T))


# ------------------------------------------------------------------ plan
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--mode", default="auto", choices=["auto", "split", "single", "cpu"])
    ap.add_argument("--dest", default="results/03_paper18_ipzoa_v6.json")
    ap.add_argument("--data", default="data")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--arms", default="frozen,ip_zoa,exact_bp",
                    help="comma list over P1/P2; spsa is added on P2 automatically")
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    args = ap.parse_args()
    steps = 6 if args.dry else args.steps
    ee = steps if args.dry else args.eval_every
    seeds = [int(s) for s in args.seeds.split(",")]
    arms = [a for a in args.arms.split(",") if a]

    os.makedirs(args.data, exist_ok=True)
    res = Q.Res(args.dest, meta=dict(script="03_paper18_7b_ipzoa_v6", env=Q.env_report(),
                                     started=time.strftime("%Y-%m-%d %H:%M:%S")))
    lm = Q.load_lm(args.model, mode=args.mode, dry=args.dry)

    if args.dry:
        pool = torch.randint(0, lm.V, (max(N_P2, 12), T + 1))
        dev = torch.randint(0, lm.V, (4, T + 1))
        ev = torch.randint(0, lm.V, (4, T + 1))
        wiki = torch.randint(0, lm.V, (4, T + 1))
    else:
        ctr = lm.encode(fetch_corpus(args.data, TRAIN_FILES, "train"))
        cdev = lm.encode(fetch_corpus(args.data, DEV_FILES, "dev"))
        cev = lm.encode(fetch_corpus(args.data, EVAL_FILES, "eval"))
        pool = distinct_windows(ctr, N_P2, T, 808)
        dev = distinct_windows(cdev, N_DEV, T, 809)
        ev = distinct_windows(cev, N_EVAL, T, 810)
        w = Q.wiki_text(args.data, limit=2_000_000)
        wids = lm.encode(w)
        cutw = int(0.85 * wids.numel())
        wiki = Q.windows(wids[cutw:], N_WIKI, T, 811)
    rms = lm.rms_where(pool[:1], "head")
    res.put_raw(["data"], dict(T=T, r=R, n_train=int(pool.shape[0]), n_dev=int(dev.shape[0]),
                               n_eval=int(ev.shape[0]), n_wiki=int(wiki.shape[0]),
                               files=dict(train=TRAIN_FILES, dev=DEV_FILES, eval=EVAL_FILES),
                               rms_head=rms, eps_zo=EPS_ZO, protocols=["P1", "P2"],
                               p1_pool=N_P1, steps=int(steps), seeds=seeds))
    Q.log("data: pool %d windows T=%d rms_head=%.3f | dev %d eval %d wiki %d" %
          (pool.shape[0], T, rms, dev.shape[0], ev.shape[0], wiki.shape[0]))

    # ---- one window's cost, four ways
    if not res.done("cost"):
        sock = Sock(lm, seed=0, rms=rms)
        res.put(["cost"], cost_block(lm, pool, sock, k=(3 if args.dry else 5)))
        Q.log("cost: %s (overhead %s%%, trunk/frozen %sx)" %
              (res.get("cost", "window_s"), res.get("cost", "overhead_pct"),
               res.get("cost", "trunk_bp_over_frozen")))

    # ---- learning rate, on the development split
    if not res.done("adam_lr"):
        ap_ = pilot_adam(lm, pool, dev, rms, seed=seeds[0],
                         steps=(3 if args.dry else PILOT_STEPS))
        res.put(["adam_lr"], ap_)
        Q.log("adam lr -> %g" % ap_["best_lr"])
    adam_lr = res.get("adam_lr", "best_lr", default=ADAM_LRS[0])

    # ---- estimator and direction diagnostics
    if not res.done("cosine"):
        sock = Sock(lm, seed=0, rms=rms, lr=adam_lr)
        run_stream(lm, sock, pool, order_of("P2", 0, pool.shape[0]), {"dev": dev}, "ip_zoa",
                   0, steps=(2 if args.dry else 10), eval_every=10 ** 9)
        c = cos_report(lm, sock, pool, seed=0, n=(2 if args.dry else 8))
        res.put(["cosine"], c)
        Q.log("cosine: ip_zoa joint %s (min %s) | spsa |cos| %s +- %s, signed %s +- %s, "
              "law %s" % (c["ip_mean"]["joint"], c["ip_mean"]["joint_min"],
                          c["spsa"]["abs_cos_mean"], c["spsa"]["abs_cos_se"],
                          c["spsa"]["signed_mean"], c["spsa"]["signed_se"],
                          c["theory"]["sqrt_2_over_piP"]))

    # ---- SPSA step size, also on the development split
    if not res.done("mezo_lr"):
        mp = pilot_mezo(lm, pool, dev, rms, seed=seeds[0], steps=(3 if args.dry else 20))
        res.put(["mezo_lr"], mp)
        Q.log("mezo lr -> %g" % mp["best_lr"])
    mezo_lr = res.get("mezo_lr", "best_lr", default=LR_ZO)

    # ---- the two protocols
    for proto in ("P1", "P2"):
        n_pool = min(N_P1, pool.shape[0])
        if proto == "P1":
            sub = pool[:n_pool]
        else:
            sub = pool
        for seed in seeds:
            order = order_of(proto, seed, sub.shape[0])[:steps]
            for arm in arms:
                key = "%s_%s_s%d" % (proto, arm, seed)
                if res.done("runs", key):
                    continue
                Q.log("== %s %s s%d (%d distinct windows)" %
                      (proto, arm, seed, len(set(order))))
                Q.reset_peak()
                sock = Sock(lm, seed=seed, rms=rms, lr=adam_lr)
                o = run_stream(lm, sock, sub, order, {"code": ev, "wiki": wiki}, arm, seed,
                               steps, eval_every=ee)
                o["peak_vram"] = Q.peak_vram_gb()
                o["protocol"] = proto
                o["distinct_windows"] = len(set(order))
                o["lr"] = adam_lr if arm != "frozen" else None
                res.put(["runs", key], o)
                Q.log("== %s %s s%d final code %.4f wiki %.4f (best %.4f @%s) %.1f ms" %
                      (proto, arm, seed, o["dev_ce"]["code"], o["dev_ce"]["wiki"],
                       o["best_code"], o["best_step"], o["ms_per_step"]))
            if proto == "P2" and seed == seeds[0] and "spsa" not in arms:
                key = "P2_spsa_s%d" % seed
                if not res.done("runs", key):
                    Q.log("== P2 spsa s%d (lr %g)" % (seed, mezo_lr))
                    Q.reset_peak()
                    sock = Sock(lm, seed=seed, rms=rms)
                    o = run_spsa(lm, sock, sub, order, {"code": ev, "wiki": wiki}, seed,
                                 steps, mezo_lr, eval_every=ee)
                    o["peak_vram"] = Q.peak_vram_gb()
                    o["protocol"] = proto
                    o["distinct_windows"] = len(set(order))
                    res.put(["runs", key], o)
                    Q.log("== P2 spsa s%d final code %.4f wiki %.4f (best %.4f @%s)" %
                          (seed, o["dev_ce"]["code"], o["dev_ce"]["wiki"], o["best_code"],
                           o["best_step"]))

    # ---- summary: one row per (protocol, arm), averaged over seeds
    rows = []
    for proto in ("P1", "P2"):
        for arm in arms + ["spsa"]:
            vs = [res.get("runs", "%s_%s_s%d" % (proto, arm, s)) for s in seeds]
            vs = [v for v in vs if v]
            if not vs:
                continue
            rows.append(dict(protocol=proto, arm=arm, n=len(vs),
                             code=round(sum(v["dev_ce"]["code"] for v in vs) / len(vs), 4),
                             wiki=round(sum(v["dev_ce"]["wiki"] for v in vs) / len(vs), 4),
                             best_code=round(sum(v["best_code"] for v in vs) / len(vs), 4),
                             ms_window=round(sum(v["ms_per_step"] for v in vs) / len(vs), 1),
                             extra_fwd=vs[0].get("extra_forwards", 0),
                             socket_kb=round(vs[0].get("socket_bytes", 0) / 1024, 1)))
    frozen = {r["protocol"]: r["code"] for r in rows if r["arm"] == "frozen"}
    for r in rows:
        if r["arm"] != "frozen" and r["protocol"] in frozen:
            r["delta_vs_frozen"] = round(r["code"] - frozen[r["protocol"]], 4)
    res.put_raw(["summary"], dict(rows=rows, lr=adam_lr, spsa_lr=mezo_lr,
                                  cosine=res.get("cosine"), cost=res.get("cost")))
    Q.table(rows, ["protocol", "arm", "n", "code", "wiki", "best_code", "delta_vs_frozen",
                   "ms_window", "extra_fwd", "socket_kb"])
    res.save("final")
    Q.log("done in %s -> %s" % (Q.hms(), args.dest))


if __name__ == "__main__":
    main()
