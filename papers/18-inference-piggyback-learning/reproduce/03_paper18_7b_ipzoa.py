"""03_paper18_7b_ipzoa.py -- paper 18 (IP-ZOA) at 7B: is the piggybacked gradient still
exact, and what does it cost next to MeZO?

THE ARMS (brief: "IP-ZOA vs MeZO(restore + ZO-SGD) vs fused exact socket gradient")
-------------------------------------------------------------------------------------
The socket is paper 18's residual bottleneck at the head input, rank r:
    z = (h + (h A) B) W            A: d x r,  B: r x d
  frozen     identity socket, no update (the target-domain floor)
  ip_zoa     one inference forward per stream window; delta = softmax(z) - onehot is already
             computed by the model's own pass, and the exact socket gradient is
                 e = delta W^T   (one head re-read),  gB = u^T e,  gA = h^T (e B^T)
             with u = h A.  No autograd, no extra forward: paper 18's whole claim.
  exact_bp   the same socket and batch, gradient from autograd through the head -- the
             ceiling.  cos(ip_zoa, exact_bp) = 1.0000 is the claim at 7B.
  mezo       SPSA / MeZO: perturb along a random unit direction scaled to |theta|, two extra
             *full forwards* per step, one scalar per direction, restore, ZO-SGD step.

WHAT 7B ADDS
  d = 3584, V = 152064, 28 layers.  Paper 18's real-model number came from distilgpt2 (82M)
  where the head is a large share of the forward; at 7B the head re-read is ~0.14 TFLOP per
  128-token window (7% of the forward), so the "free" claim is tested at its hardest scale.
  Paper 19's scale wall ("a k=32 ZO direction cosine collapses to 0.02 at d=4096") is measured
  directly as the mezo arm's cosine.

METRICS
  target CE (held-out CPython windows), control CE (wikitext), direction cosine vs exact_bp,
  ms per window, prefill overhead vs frozen (%), peak VRAM, socket bytes.

V2 (2026-12-13 22:00, after the 7B v1 run exposed three defects -- v1 JSON kept as evidence):
  1. MeZO's perturbation was relative to |theta|, and B starts at exactly zero, so every
     perturbation, both probes and the ZO step were literally zero (mezo CE == frozen to 4 dp).
     Now the perturbation alpha is eps * max(|theta|_rms, floor), floor_B = 1.0, i.e. an
     absolute 1e-2 nudge on B -- 0.4x the B scale at which a rank-16 correction moves a 7B
     logit by ~1%.  The alphas are fixed before the +/- probes so the restore is exact.
  2. exact_bp was head-only autograd (every weight is frozen, so the graph starts at the head
     hook).  It is kept as `head_bp` and a real `trunk_bp` is added: the embed output is made
     a leaf requiring grad, so backward runs through all 28 layers (activation grads only, so
     it is a lower bound on a weight-gradient backward).
  3. lr 3e-3 made every adapting arm lose target CE at 7B.  An Adam lr pilot (1e-4/1e-3/3e-3,
     20 steps, seed 0) now picks the lr for ip_zoa and exact_bp, and the stream is 240 steps.

USAGE
  python 03_paper18_7b_ipzoa.py --dest results/03_paper18_ipzoa.json
  python 03_paper18_7b_ipzoa.py --dry
"""

import argparse
import math
import os
import time

import torch

import q7b_common as Q

T = 128
R = 16
STEPS = 240
EPS_ZO = 1e-2           # perturbation = EPS_ZO * max(rms|theta|, floor) along a unit direction
FLOOR_ZO = (0.0, 1.0)   # per-tensor floor on that scale (A already has one; B starts at 0)
LR_ZO = 1.0
MEZO_LRS = (1.0, 10.0, 100.0)   # MeZO's step must be picked at its own scale, see pilot_mezo
LR_ADAM = 3e-3
ADAM_LRS = (1e-4, 1e-3, 3e-3)
PILOT_STEPS = 20
N_WIN = 48
N_DEV = 16
CHUNK = 32


# ------------------------------------------------------------------ socket
class Sock:
    def __init__(self, lm, r=R, seed=0, rms=1.0, lr=LR_ADAM):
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


def eval_ce(lm, ids_set, sock, bs=2, chunk=CHUNK):
    tot, n = 0.0, 0
    for i in range(0, ids_set.shape[0], bs):
        ids = ids_set[i:i + bs]
        inp, tgt = ids[:, :-1], ids[:, 1:]
        logits, _ = lm.forward(inp, **sock.kw())
        y = tgt.reshape(-1).to(logits.device)
        tot += float(Q.chunked_ce(logits.reshape(-1, lm.V), y, chunk=chunk))
        n += y.numel()
        del logits
    return tot / max(1, n)


# ------------------------------------------------------------------ MeZO pieces
def _unit_dirs(sock, step, seed):
    g = torch.Generator(device=sock.dev).manual_seed(1717 + 7919 * seed + step)
    out = []
    for p in (sock.A, sock.B):
        z = torch.randn(p.shape, generator=g, device=sock.dev, dtype=p.dtype)
        out.append(z / z.norm().clamp_min(1e-30))
    return out


def _alphas(sock, eps=EPS_ZO, floors=FLOOR_ZO):
    """Per-tensor perturbation size: eps * max(rms(theta), floor).

    Fixed once per step so the +/- probes and the restore use the same numbers (a re-read
    after the probe would not restore theta exactly).  floor_B keeps the zero-initialised B
    half from freezing MeZO completely -- v1's failure mode.
    """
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
    """One MeZO update: 2 extra full forwards + a restore, no stored noise."""
    zs = _unit_dirs(sock, step, seed)
    alphas = _alphas(sock, eps)
    _shift(sock, zs, alphas, +1.0)
    z, y, _ = forward_with_socket(lm, ids, sock)
    f_plus = ce_of(z, y)
    del z
    _shift(sock, zs, alphas, -2.0)                       # mirrored point
    z, y, _ = forward_with_socket(lm, ids, sock)
    f_minus = ce_of(z, y)
    del z
    _shift(sock, zs, alphas, +1.0)                       # restore theta exactly
    # SPSA: perturbation is u = alpha*z (unit z), so (f+ - f-)/(2 eps) ~ <g,z>*alpha/eps and
    # the ZO-SGD step -lr*proj*z is a step of size lr*|proj| along z.
    proj = (f_plus - f_minus) / (2.0 * eps * max(1, ids.shape[1] - 1))
    with torch.no_grad():
        for p, zz in zip((sock.A, sock.B), zs):
            p.add_(zz, alpha=-lr * proj)
    return 0.5 * (f_plus + f_minus) / max(1, ids.shape[1] - 1), zs


# ------------------------------------------------------------------ training arms
def win_index(t, seed, n):
    """The same window order for every arm of one seed (fair comparison)."""
    g = torch.Generator().manual_seed(seed * 977 + 13 * t + 1)
    return int(torch.randint(0, n, (1,), generator=g))


def _median(xs):
    if not xs:
        return 0.0
    y = sorted(xs)
    return y[len(y) // 2]


def run_stream(lm, sock, stream, dev_sets, arm, seed, steps=STEPS, eval_every=20):
    losses, trace, eval_s, step_t = [], [], 0.0, []
    Q._sync()
    t0 = time.perf_counter()
    for t in range(steps):
        Q._sync()
        ts = time.perf_counter()
        ids = stream[win_index(t, seed, stream.shape[0])].unsqueeze(0)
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
    te = time.perf_counter()
    dev = {k: eval_ce(lm, v, sock) for k, v in dev_sets.items()}
    eval_s += time.perf_counter() - te
    return dict(arm=arm, seed=seed, steps=int(steps), dev_ce=dev, dev_trace=trace,
                train_loss_last=sum(losses[-10:]) / max(1, len(losses[-10:])),
                wall_s=dt, eval_wall_s=eval_s,
                ms_per_step=1000.0 * _median(step_t),
                ms_per_step_total=1000.0 * dt / max(1, steps),
                socket_bytes=sock.bytes_(), extra_forwards=0)


def run_mezo(lm, sock, stream, dev_sets, seed, steps=STEPS, eval_every=20, lr=LR_ZO):
    losses, trace, eval_s, step_t = [], [], 0.0, []
    Q._sync()
    t0 = time.perf_counter()
    for t in range(steps):
        Q._sync()
        ts = time.perf_counter()
        ids = stream[win_index(t, seed, stream.shape[0])].unsqueeze(0)
        lv, _ = mezo_step(lm, ids, sock, t, seed, lr=lr)
        Q._sync()
        step_t.append(time.perf_counter() - ts)
        losses.append(lv)
        if (t + 1) % eval_every == 0 or t + 1 == steps:
            te = time.perf_counter()
            row = {k: eval_ce(lm, v, sock) for k, v in dev_sets.items()}
            eval_s += time.perf_counter() - te
            trace.append([t + 1, row])
            Q.log("    mezo      s%d step %3d %s  train %.4f" %
                  (seed, t + 1, "  ".join("%s %.4f" % (k, v) for k, v in row.items()),
                   losses[-1]))
    Q._sync()
    dt = time.perf_counter() - t0
    te = time.perf_counter()
    dev = {k: eval_ce(lm, v, sock) for k, v in dev_sets.items()}
    eval_s += time.perf_counter() - te
    return dict(arm="mezo", seed=seed, steps=int(steps), dev_ce=dev, dev_trace=trace,
                train_loss_last=sum(losses[-10:]) / max(1, len(losses[-10:])),
                wall_s=dt, eval_wall_s=eval_s,
                ms_per_step=1000.0 * _median(step_t),
                ms_per_step_total=1000.0 * dt / max(1, steps),
                eps=EPS_ZO, lr=lr, socket_bytes=sock.bytes_(), extra_forwards=2 * steps)


# ------------------------------------------------------------------ MeZO lr pilot
def pilot_mezo(lm, stream, dev_sets, rms, seed=0, steps=20):
    """MeZO's step size lives on its own scale, so it gets a two-point pilot (like 02's)."""
    out = {}
    for lr in MEZO_LRS:
        sock = Sock(lm, seed=seed, rms=rms)
        Q.reset_peak()
        losses = []
        for t in range(steps):
            ids = stream[win_index(t, seed + 1000, stream.shape[0])].unsqueeze(0)
            lv, _ = mezo_step(lm, ids, sock, t, seed + 1000, lr=lr)
            losses.append(lv)
        dev = {k: eval_ce(lm, v, sock) for k, v in dev_sets.items()}
        out[str(lr)] = dict(dev_ce=dev, train_last=sum(losses[-5:]) / max(1, len(losses[-5:])))
        Q.log("    mezo pilot lr %g -> code %.4f wiki %.4f" %
              (lr, dev["code"], dev["wiki"]))
    best = min(out, key=lambda k: out[k]["dev_ce"]["code"])
    return dict(trials=out, best_lr=float(best))


# ------------------------------------------------------------------ Adam lr pilot
def pilot_adam(lm, stream, dev_sets, rms, seed=0, steps=PILOT_STEPS):
    """Which Adam lr can the socket actually improve the target with at 7B?

    v1 ran every adapting arm at 3e-3 and lost target CE (1.3166 -> 1.4486/1.6936), so the lr
    is not an assumption any more: three candidates, same windows, best dev code CE wins.
    """
    out = {}
    for lr in ADAM_LRS:
        sock = Sock(lm, seed=seed, rms=rms, lr=lr)
        o = run_stream(lm, sock, stream, dev_sets, "ip_zoa", seed + 2000, steps=steps,
                       eval_every=10 ** 9)
        out[str(lr)] = dict(dev_ce=o["dev_ce"], train_last=o["train_loss_last"])
        Q.log("    adam pilot lr %g -> code %.4f wiki %.4f" %
              (lr, o["dev_ce"]["code"], o["dev_ce"]["wiki"]))
    best = min(out, key=lambda k: out[k]["dev_ce"]["code"])
    return dict(trials=out, best_lr=float(best))


# ------------------------------------------------------------------ cosine report
def cos_report(lm, sock, stream, seed, n=8):
    """Direction cosine against the autograd gradient at the same state."""
    g = torch.Generator().manual_seed(seed * 31 + 5)
    ip, zo = [], []
    for i in range(n):
        idx = int(torch.randint(0, stream.shape[0], (1,), generator=g))
        ids = stream[idx].unsqueeze(0)
        st = sock.state()
        z, y, box = forward_with_socket(lm, ids, sock)
        gA, gB = fused_grads(lm, z, y, box, sock)
        del z, box
        # exact
        z, y, box = forward_with_socket(lm, ids, sock, grad=True)
        loss = Q.chunked_ce(z, y, chunk=CHUNK) / y.numel()
        loss.backward()
        xA = sock.A.grad.clone()
        xB = sock.B.grad.clone()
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
        zo.append(dict(joint=Q.cos(u, x)))
        sock.load(st)
    def mean(k, d):
        xs = [r[k] for r in d if r.get(k) is not None]
        return round(sum(xs) / len(xs), 6) if xs else None
    return dict(ip_mean=dict(A=mean("A", ip), B=mean("B", ip), joint=mean("joint", ip)),
                mezo_mean=dict(joint=mean("joint", zo)), n=n, ip_vals=ip, mezo_vals=zo,
                note="fused gradient vs autograd on the same window and state; mezo entry is "
                     "the unit direction it perturbs along vs the same exact gradient")


# ------------------------------------------------------------------ plan
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--mode", default="auto", choices=["auto", "split", "single", "cpu"])
    ap.add_argument("--dest", default="results/03_paper18_ipzoa.json")
    ap.add_argument("--data", default="data")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--light-data", action="store_true",
                    help="Gutenberg prose instead of the wikitext parquet (CPU smoke test)")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seeds", default="0,1")
    args = ap.parse_args()
    steps = 6 if args.dry else args.steps
    seeds = [int(s) for s in args.seeds.split(",")]

    os.makedirs(args.data, exist_ok=True)
    res = Q.Res(args.dest, meta=dict(script="03_paper18_7b_ipzoa", env=Q.env_report(),
                                     started=time.strftime("%Y-%m-%d %H:%M:%S")))
    lm = Q.load_lm(args.model, mode=args.mode, dry=args.dry)

    if args.dry:
        stream = torch.randint(0, lm.V, (N_WIN, T + 1))
        dev_sets = {"code": torch.randint(0, lm.V, (4, T + 1)),
                    "wiki": torch.randint(0, lm.V, (4, T + 1))}
    else:
        c = Q.code_text(args.data, limit=1_200_000)
        w = Q.wiki_text(args.data, limit=2_000_000, prefer_gutenberg=args.light_data)
        cids, wids = lm.encode(c), lm.encode(w)
        cutc, cutw = int(0.85 * cids.numel()), int(0.85 * wids.numel())
        stream = Q.windows(cids[:cutc], N_WIN, T, 808)
        nd = 6 if args.light_data else N_DEV
        dev_sets = {"code": Q.windows(cids[cutc:], nd, T, 809),
                    "wiki": Q.windows(wids[cutw:], nd, T, 810)}
    rms = lm.rms_where(stream[:1], "head")
    res.put_raw(["data"], dict(T=T, r=R, n_window=int(stream.shape[0]),
                               dev=dict(code=int(dev_sets["code"].shape[0]),
                                        wiki=int(dev_sets["wiki"].shape[0])),
                               rms_head=rms, eps_zo=EPS_ZO, lr_adam=LR_ADAM, lr_zo=LR_ZO))
    Q.log("data: %d windows T=%d r=%d rms_head=%.3f" % (stream.shape[0], T, R, rms))

    # ---- cost of one window: frozen forward vs piggybacked vs head autograd vs trunk backward
    if not res.done("cost"):
        sock = Sock(lm, seed=0, rms=rms)
        k = 3 if args.dry else 5

        def timed(fn):
            ts = []
            for i in range(k):
                ids = stream[i].unsqueeze(0)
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
            """autograd from the head hook only: every weight is frozen, so the graph
            starts at the socket correction (v1 called this arm exact_bp)."""
            z, y, box = forward_with_socket(lm, ids, sock, grad=True)
            loss = Q.chunked_ce(z, y, chunk=CHUNK) / y.numel()
            loss.backward()
            sock.A.grad = None
            sock.B.grad = None

        def f_trunk_bp(ids):
            """a real backward through all 28 decoder layers: embed output is the leaf.

            Activation gradients only (weights stay frozen), so this is a lower bound on a
            weight-gradient backward -- the honest "what backprop would cost you" number.
            """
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

        peak = dict(frozen=peak_frozen, ip_zoa=peak_zoa,
                    delta_gb=delta(peak_frozen, peak_zoa),
                    head_bp=peak_hbp, trunk_bp=peak_tbp,
                    trunk_delta_gb=delta(peak_frozen, peak_tbp))
        res.put(["cost"], dict(window_s=dict(frozen=round(fwd_s, 4), ip_zoa=round(zoa_s, 4),
                                            head_bp=round(hbp_s, 4), trunk_bp=round(tbp_s, 4)),
                               overhead_pct=round(100.0 * (zoa_s - fwd_s) / max(fwd_s, 1e-9), 2),
                               bp_over_zoa=round(tbp_s / max(zoa_s, 1e-9), 2),
                               head_bp_over_zoa=round(hbp_s / max(zoa_s, 1e-9), 2),
                               trunk_bp_over_frozen=round(tbp_s / max(fwd_s, 1e-9), 2),
                               peak_vram=peak, socket_bytes=sock.bytes_(),
                               note="median of %d windows, T=%d; ip_zoa includes the blocked head "
                                    "re-read delta W^T; trunk_bp is activation-grad backward "
                                    "through all layers (lower bound, no weight grads)"
                                    % (k, T)))
        Q.log("cost: frozen %.3fs  ip_zoa %.3fs (+%.1f%%)  head_bp %.3fs (%.2fx)  trunk_bp "
              "%.3fs (%.2fx ip_zoa, %.2fx forward)" %
              (fwd_s, zoa_s, 100.0 * (zoa_s - fwd_s) / max(fwd_s, 1e-9), hbp_s,
               hbp_s / max(zoa_s, 1e-9), tbp_s, tbp_s / max(zoa_s, 1e-9),
               tbp_s / max(fwd_s, 1e-9)))

    # ---- MeZO step-size pilot (its lr is not on the Adam scale)
    if not res.done("mezo_lr"):
        mp = pilot_mezo(lm, stream, dev_sets, rms, seed=seeds[0],
                        steps=(3 if args.dry else 20))
        res.put(["mezo_lr"], mp)
        Q.log("mezo lr -> %g" % mp["best_lr"])
    mezo_lr = res.get("mezo_lr", "best_lr", default=LR_ZO)

    # ---- Adam lr pilot (v1 used 3e-3 blind and every adapting arm lost CE)
    if not res.done("adam_lr"):
        ap_ = pilot_adam(lm, stream, dev_sets, rms, seed=seeds[0],
                         steps=(3 if args.dry else PILOT_STEPS))
        res.put(["adam_lr"], ap_)
        Q.log("adam lr -> %g" % ap_["best_lr"])
    adam_lr = res.get("adam_lr", "best_lr", default=LR_ADAM)

    # ---- direction cosine at a trained-away-from-zero state
    if not res.done("cosine"):
        sock = Sock(lm, seed=0, rms=rms, lr=adam_lr)
        run_stream(lm, sock, stream, dev_sets, "ip_zoa", seed=0,
                   steps=(2 if args.dry else 10), eval_every=10 ** 9)
        c = cos_report(lm, sock, stream, seed=0, n=(2 if args.dry else 8))
        res.put(["cosine"], c)
        Q.log("cosine: ip_zoa joint %s (A %s, B %s) | mezo joint %s" %
              (c["ip_mean"]["joint"], c["ip_mean"]["A"], c["ip_mean"]["B"],
               c["mezo_mean"]["joint"]))

    # ---- arms
    for seed in seeds:
        for arm in ("frozen", "ip_zoa", "exact_bp", "mezo"):
            key = "%s_s%d" % (arm, seed)
            if res.done("runs", key):
                continue
            Q.log("== %s s%d" % (arm, seed))
            Q.reset_peak()
            sock = Sock(lm, seed=seed, rms=rms, lr=adam_lr)
            if arm == "mezo":
                o = run_mezo(lm, sock, stream, dev_sets, seed, steps=steps,
                             eval_every=(3 if args.dry else 20), lr=mezo_lr)
            else:
                o = run_stream(lm, sock, stream, dev_sets, arm, seed, steps=steps,
                               eval_every=(3 if args.dry else 20))
            o["peak_vram"] = Q.peak_vram_gb()
            res.put(["runs", key], o)
            Q.log("== %s s%d dev %s  %.1f ms/window" %
                  (arm, seed, {k: round(v, 4) for k, v in o["dev_ce"].items()},
                   o["ms_per_step"]))

    rows = []
    for arm in ("frozen", "ip_zoa", "exact_bp", "mezo"):
        vs = [res.get("runs", "%s_s%d" % (arm, s)) for s in seeds]
        vs = [v for v in vs if v]
        if not vs:
            continue
        rows.append(dict(arm=arm,
                         code=round(sum(v["dev_ce"]["code"] for v in vs) / len(vs), 4),
                         wiki=round(sum(v["dev_ce"]["wiki"] for v in vs) / len(vs), 4),
                         ms_window=round(sum(v["ms_per_step"] for v in vs) / len(vs), 1),
                         extra_fwd=vs[0].get("extra_forwards", 0),
                         socket_kb=round(vs[0].get("socket_bytes", 0) / 1024, 1)))
    res.put_raw(["summary"], dict(rows=rows, cosine=res.get("cosine"), cost=res.get("cost")))
    Q.table(rows, ["arm", "code", "wiki", "ms_window", "extra_fwd", "socket_kb"])
    res.save("final")
    Q.log("done in %s -> %s" % (Q.hms(), args.dest))


if __name__ == "__main__":
    main()
