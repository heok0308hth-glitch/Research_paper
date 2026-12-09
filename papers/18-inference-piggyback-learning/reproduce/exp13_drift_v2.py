"""Experiment 13 - Drift Guard v2: keeping the healthy adaptation while still
catching a real drift.

The v1 guard (hair-trigger: 32 anchors, relative tolerance 0.15, patience 1,
learning-rate halved on every rollback) protects the speech domain under heavy
label corruption but shaves a healthy LLM run from 0.860 to 0.801, because the
anchor loss of 32 rows is noisier than the progress it is auditing.

This script keeps the streaming loop of piggyback.run_stream byte-for-byte the
same and swaps only the *decision rule*, so every guard sees the identical
request stream, socket initialisation, probe sequence and learning rate as the
no-guard run:

    none    no guard
    v1      32 anchors, rel. tol 0.15, patience 1, lr x 0.5 on rollback
    v2      32 anchors, rel. tol 0.05, patience 3, lr x 0.5 on rollback
    ema     EMA(0.6) anchor loss, rel. tol 0.03 vs its own best, patience 2
    hyst    hysteresis band (enter 0.06, leave 0.02), patience 2
    slope   rel. tol 0.04 but only when the anchor loss is not still falling
    v3      EMA + hysteresis + noise-relative tolerance + slope gate
    v3m     v3 and the Adam moments are reset on a rollback
    v3r     v3 with re-anchoring: after 4 consecutive rollbacks the anchor set
            is replaced by fresh self-consistent samples (treats a real domain
            change as a new normal instead of fighting it forever)

The noise-relative tolerance is
    tol_t = max(tol_floor, z * sd_t / mean_t)
with sd_t the running standard deviation of the last eight audit losses, so a
noisy audit raises its own bar instead of rolling back on a 1-sigma wobble.

usage: python exp13_drift_v2.py <domain> <guard> <noise> <seed> [switch]
       python exp13_drift_v2.py summarize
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
PATH = os.path.join(HERE, "results_drift_v2.json")

STEPS = 2000
AUDIT = 25
CAP = 32
GUARDS = {
    "none":  dict(kind="none"),
    "v1":    dict(kind="fixed", tol=0.15, patience=1, shrink=0.5),
    "v2":    dict(kind="fixed", tol=0.05, patience=3, shrink=0.5),
    "ema":   dict(kind="ema", beta=0.6, tol=0.03, patience=2, shrink=0.8),
    "hyst":  dict(kind="hyst", hi=0.06, lo=0.02, patience=2, shrink=0.8),
    "slope": dict(kind="slope", tol=0.04, patience=2, shrink=0.8),
    "v3":    dict(kind="v3", hi=0.05, lo=0.02, patience=2, shrink=0.85),
    "v3m":   dict(kind="v3", hi=0.05, lo=0.02, patience=2, shrink=0.85,
                  reset_mom=True),
    "v3r":   dict(kind="v3", hi=0.05, lo=0.02, patience=2, shrink=0.85,
                  reanchor=4),
    # v4: rolling baseline instead of the global best, bounded rollback window
    "v4":    dict(kind="v4", hi=0.08, patience=2, shrink=0.85, win=12),
    "v4n":   dict(kind="v4", hi=0.08, patience=2, shrink=0.85, win=12,
                  reset_mom=False),
    "v4t":   dict(kind="v4", hi=0.15, patience=2, shrink=0.85, win=12),
    # v5: audit the served decision (anchor accuracy) instead of the anchor CE
    "v5":    dict(kind="acc", drop=2, patience=2, shrink=0.85, win=12, cap=64),
    "v5d1":  dict(kind="acc", drop=1, patience=2, shrink=0.85, win=12, cap=64),
    "v5d4":  dict(kind="acc", drop=4, patience=2, shrink=0.85, win=12, cap=64),
}


def load():
    return json.load(open(PATH)) if os.path.exists(PATH) else {}


def save(d):
    tmp = PATH + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, PATH)


class Guard:
    """Anchor audit with a pluggable decision rule (the only thing that varies)."""

    def __init__(self, pb, cfg, rng):
        self.pb, self.cfg, self.rng = pb, cfg, rng
        self.kind = cfg["kind"]
        self.Hs, self.ys = [], []
        self.t = 0
        self.best = None
        self.ckpt = None
        self.hist = []
        self.viol = 0
        self.ema = None
        self.ema_best = None
        self.rollbacks = 0
        self.reanchors = 0
        self.cur = None
        self.last_clear = None
        self.ckpts = []          # (A, B, raw L) at each audit, bounded window
        self.emas = []
        self.errs = []           # anchor errors at each audit (accuracy monitor)

    # -- anchors ----------------------------------------------------------
    def observe(self, x, y, present, L_main):
        cap = self.cfg.get("cap", CAP)
        if not present or L_main is None or len(self.Hs) >= cap:
            return
        if self.pb.loss != "xent" or self.cur is None:
            return
        h = self.pb.prefix(x)
        A, B = self.cur
        logits = self.pb.tail(P.adapt(h, A, B))
        pred = logits.reshape(-1, logits.shape[-1]).argmax(1)
        if float((pred == np.asarray(y).reshape(-1)).mean()) < 0.999:
            return
        self.Hs.append(h)
        self.ys.append(np.array(y, copy=True))

    def reanchor(self):
        self.Hs, self.ys = [], []
        self.best = self.ema_best = None
        self.ema = None
        self.hist = []
        self.viol = 0
        self.reanchors += 1

    def loss(self, A, B):
        if not self.Hs:
            return None
        h = np.concatenate(self.Hs, 0)
        y = np.concatenate([np.asarray(v).reshape(-1) for v in self.ys])
        logits = self.pb.tail(P.adapt(h, A, B))
        return float(P.loss_of(self.pb, logits, y))

    def due(self):
        self.t += 1
        return self.t % AUDIT == 0

    # -- decision ---------------------------------------------------------
    def check(self, A, B):
        L = self.loss(A, B)
        if L is None:
            return True, A, B, 1.0, dict(L=None)
        self.hist.append(L)
        c = self.cfg
        roll, lrmult = False, 1.0
        info = dict(L=L)

        if self.best is None or L < self.best:
            self.best = L
            self.ckpt = (A.copy(), B.copy())
        if self.kind == "fixed":
            if L > self.best * (1 + c["tol"]):
                self.viol += 1
            else:
                self.viol = 0
            info["viol"] = self.viol
            if self.viol >= c["patience"]:
                roll, lrmult = True, c["shrink"]
        elif self.kind == "ema":
            self.ema = L if self.ema is None else c["beta"] * self.ema + (1 - c["beta"]) * L
            if self.ema_best is None or self.ema < self.ema_best:
                self.ema_best = self.ema
            if self.ema > self.ema_best * (1 + c["tol"]):
                self.viol += 1
            else:
                self.viol = 0
            info.update(ema=self.ema, viol=self.viol)
            if self.viol >= c["patience"]:
                roll, lrmult = True, c["shrink"]
        elif self.kind == "acc":
            h = np.concatenate(self.Hs, 0)
            yy = np.concatenate([np.asarray(v).reshape(-1) for v in self.ys])
            logits = self.pb.tail(P.adapt(h, A, B))
            pred = logits.reshape(-1, logits.shape[-1]).argmax(1)
            err = int((pred != yy).sum())
            self.ckpts.append((A.copy(), B.copy(), err))
            if len(self.ckpts) > c["win"]:
                self.ckpts.pop(0)
            self.errs.append(err)
            if len(self.errs) > c["win"]:
                self.errs.pop(0)
            base = min(self.errs[:-1]) if len(self.errs) > 1 else err
            up = err >= base + c["drop"]
            self.viol = self.viol + 1 if up else 0
            info.update(err=err, base=base, viol=self.viol)
            if self.viol >= c["patience"]:
                j = int(np.argmin([w[2] for w in self.ckpts]))
                A2, B2, _ = self.ckpts[j]
                self.rollbacks += 1
                self.viol = 0
                self.errs = []
                del self.ckpts[j:]
                return False, A2.copy(), B2.copy(), c["shrink"], info
        elif self.kind == "v4":
            self.ckpts.append((A.copy(), B.copy(), L))
            if len(self.ckpts) > c["win"]:
                self.ckpts.pop(0)
            self.ema = L if self.ema is None else 0.5 * self.ema + 0.5 * L
            self.emas.append(self.ema)
            if len(self.emas) > c["win"]:
                self.emas.pop(0)
            base = min(self.emas[:-1]) if len(self.emas) > 1 else self.ema
            sd = float(np.std(self.emas, ddof=1)) if len(self.emas) > 3 else 0.0
            mean = float(np.mean(self.emas))
            tol = max(c["hi"], 3.0 * sd / max(mean, 1e-9))
            up = self.ema > base * (1 + tol)
            self.viol = self.viol + 1 if up else 0
            slope = float(self.emas[-1] - self.emas[-3]) if len(self.emas) >= 3 else 0.0
            info.update(ema=self.ema, base=base, tol=tol, viol=self.viol,
                        slope=slope)
            if self.viol >= c["patience"] and slope > 0:
                # restore the lowest-loss state inside the window (bounded undo)
                j = int(np.argmin([w[2] for w in self.ckpts]))
                A2, B2, _ = self.ckpts[j]
                self.rollbacks += 1
                self.viol = 0
                self.ema = None
                self.emas = []
                del self.ckpts[j:]
                return False, A2.copy(), B2.copy(), c["shrink"], info
        else:                                   # hyst, slope, v3* share a band
            hi = c.get("hi", c.get("tol", 0.05))
            lo = c.get("lo", hi * 0.4)
            if self.ema is None:
                self.ema = L
            else:
                beta = 0.6
                self.ema = beta * self.ema + (1 - beta) * L
            if self.ema_best is None or self.ema < self.ema_best:
                self.ema_best = self.ema
            h = self.hist[-8:]
            sd = float(np.std(h, ddof=1)) if len(h) > 2 else 0.0
            mean = float(np.mean(h))
            tol_noise = max(0.02, 2.0 * sd / max(mean, 1e-9))
            tol = hi
            if self.kind in ("v3", "v3m", "v3r"):
                tol = max(hi if False else lo, tol_noise)
            info.update(ema=self.ema, sd=sd, tol=tol)
            up = self.ema > self.ema_best * (1 + tol)
            down = self.ema < self.ema_best * (1 + lo)
            if up:
                self.viol += 1
            elif down:
                self.viol = 0
            info["viol"] = self.viol
            gate = True
            if self.kind in ("slope", "v3", "v3m", "v3r") and len(self.hist) >= 6:
                s = float(np.mean(self.hist[-2:]) - np.mean(self.hist[-6:-4]))
                gate = not (s < 0)              # still improving -> no rollback
                info["slope"] = s
            if self.viol >= c["patience"] and gate:
                roll, lrmult = True, c["shrink"]

        if not roll:
            self.last_clear = L
            return True, A, B, 1.0, info

        self.rollbacks += 1
        A2, B2 = self.ckpt
        if self.kind == "v3r" and self.rollbacks % c["reanchor"] == 0:
            self.reanchor()
        self.viol = 0
        self.ema = None
        self.ema_best = None
        return False, A2.copy(), B2.copy(), lrmult, info


def run(domain, gname, noise, seed, switch_at=None, task2="L3b", steps=STEPS, k=32,
        verbose=False):
    cfg = E1.DOM[domain]
    pb = build_cached(domain, tap=cfg["tap"])
    gcfg = GUARDS[gname]
    rng = np.random.default_rng(seed + 999)
    A, B = P.init_socket(rng, pb.d, 8)
    opt = PG.Adam([A.shape, B.shape], 3e-3)
    warm_lr = 3e-3
    gen = P.stream(domain, cfg["target"], seed, p_noise=noise)
    gen2 = P.stream(domain, task2, seed + 7777) if switch_at else None
    guard = None if gcfg["kind"] == "none" else Guard(pb, gcfg, rng)
    stats = dict(steps=0, rollbacks=0, reanchors=0, skipped=0)
    trace = []
    lr_now = 3e-3
    for s in range(steps):
        if switch_at and s >= switch_at:
            x, y, present = next(gen2)
        else:
            x, y, present = next(gen)
        _ = rng.random()          # the gate draw of piggyback.run_stream (p_learn = 1)
        if not present:
            stats["skipped"] += 1
            continue
        dA, dB, info = PG.ghost_step(pb, x, y, A, B, 1e-2, rng, "two", k=k)
        step = opt.step([dA, dB])
        A = A + step[0] * (lr_now / 3e-3)
        B = B + step[1] * (lr_now / 3e-3)
        stats["steps"] += 1
        if guard is not None:
            guard.cur = (A, B)
            guard.observe(x, y, present, info.get("L_main"))
            if guard.due():
                ok, A2, B2, lrmult, ginfo = guard.check(A, B)
                if not ok:
                    A, B = A2, B2
                    if gcfg.get("reset_mom"):
                        opt.m = [np.zeros_like(m) for m in opt.m]
                        opt.v = [np.zeros_like(v) for v in opt.v]
                    lr_now = lr_now * lrmult
                    stats["rollbacks"] += 1
                elif gname not in ("v1", "v2"):
                    lr_now = min(3e-3, lr_now * 1.02)
        if s % 250 == 0 or s == steps - 1:
            tgt = task2 if (switch_at and s >= switch_at) else cfg["target"]
            trace.append([s, float(P.score(pb, A, B, tgt, n=192))])
    ev = cfg["target"] if not switch_at else task2
    out = dict(domain=domain, guard=gname, noise=noise, seed=seed,
               switch_at=switch_at, task2=task2 if switch_at else None,
               score=float(P.score(pb, A, B, ev, n=512)),
               ood=float(P.score(pb, A, B, cfg["ood"], n=512)),
               stats=stats, trace=trace, lr_end=lr_now)
    if guard is not None:
        out["rollbacks"] = guard.rollbacks
        out["reanchors"] = guard.reanchors
    return out


def add(domain, gname, noise, seed, switch_at=None, task2="L3b"):
    res = load()
    key = f"{domain}|{gname}|noise{noise}|switch{switch_at or 0}"
    ent = res.setdefault(key, dict(runs=[]))
    if any(r["seed"] == seed for r in ent["runs"]):
        return None
    o = run(domain, gname, noise, seed, switch_at, task2)
    ent["runs"].append(o)
    save(res)
    print("%-40s seed %d  score %.4f  rollbacks %s" %
          (key, seed, o["score"], o.get("rollbacks")), flush=True)
    return o


def summarize():
    res = load()
    out = {}
    for key, ent in sorted(res.items()):
        sc = np.array([r["score"] for r in ent["runs"]], float)
        rb = np.array([r.get("rollbacks", 0) for r in ent["runs"]], float)
        n = len(sc)
        rec = dict(n=n, mean=float(sc.mean()),
                   std=float(sc.std(ddof=1)) if n > 1 else 0.0,
                   ci95=float(2.447 * sc.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                   rb_mean=float(rb.mean()), seeds=[round(float(v), 4) for v in sc])
        out[key] = rec
        print("%-40s n=%d  %.4f +- %.4f  ci %.4f  rb %.1f" %
              (key, n, rec["mean"], rec["std"], rec["ci95"], rec["rb_mean"]))
    json.dump(out, open(os.path.join(HERE, "results_drift_v2_summary.json"), "w"),
              indent=1)
    print("saved results_drift_v2_summary.json")


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        summarize()
    else:
        dm, g, noise, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
        sw = int(sys.argv[5]) if len(sys.argv) > 5 else None
        add(dm, g, noise, seed, sw)
