"""Experiment 16 - Drift Guard v6.

The v5 guard audits the *served decision* (anchor accuracy) and therefore keeps
a healthy run clean and stops label damage.  It cannot, however, tell

    (a) the user's task really changed   (new input distribution, new labels)
    (b) the feedback labels got damaged  (same inputs, corrupt y)

apart, because in both cases the accuracy on the *old* anchors collapses.  v5
answers a collapse with a rollback, so on a real task change it fights the
legitimate adaptation (L5 -> L3b at step 1000: 0.8645 -> 0.7418).

v6 adds a second, entirely label-free sensor: a running monitor of the raw
input P(x).  It never sees y and never runs another model pass; it keeps a ring
buffer of the incoming requests and compares their feature distribution with a
reference pool collected while the guard was confident.

    discrete inputs (token ids)   bigram co-occurrence histogram, total variation
    continuous inputs             per-dimension mean shift, Hotelling T^2

The threshold is calibrated on the reference pool alone (bootstrap of disjoint
chunks of the same size as the live window), so no labelled data is used and no
magic constant is tuned on the test stream.

Decision table (evaluated every AUDIT = 25 served requests):

    anchor accuracy falls  +  input shift      -> new task: release the rollback,
                                                  re-anchor on the new stream
                                                  (grace period, then strict)
    anchor accuracy falls  +  no input shift   -> label damage: v5 behaviour
                                                  (rollback to best-in-window)
    no accuracy fall                          -> nothing

usage: python exp16_drift_v6.py <domain> <guard> <noise> <seed> [switch]
       python exp16_drift_v6.py summarize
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
PATH = os.path.join(HERE, "results_drift_v6.json")

STEPS = 2000
AUDIT = 25
W_RECENT = 128          # live window of the input monitor (requests)
N_POOL = 384            # reference pool = 3 x W_RECENT
N_BOOT = 400
GRACE = 400             # requests of unguarded adaptation after a detected shift
MIN_ANCHOR = 24
CAP = 64

GUARDS = {
    # v6: v5 accuracy audit + label-free input monitor
    "v6":   dict(monitor=True, k_sd=6.0),
    # ablation: shift detection releases the rollback but anchors are NOT re-anchored
    "v6a":  dict(monitor=True, k_sd=6.0, reanchor=False),
    # threshold sensitivity: 2.25 sd (hair trigger) and 9 sd (very conservative)
    "v6h":  dict(monitor=True, k_sd=2.25),
    "v6l":  dict(monitor=True, k_sd=9.0),
    # monitor only, no accuracy audit (shows what the monitor alone buys)
    "v6m":  dict(monitor=True, k_sd=6.0, audit=False),
    # short grace window: limits the unguarded stretch after a detected shift
    "v6s":  dict(monitor=True, k_sd=6.0, grace=150),
    # trust region: during the release window the socket moves at 0.3x lr, so a
    # damaged stream that arrives together with a real shift cannot run away
    "v6d":  dict(monitor=True, k_sd=6.0, grace_lr=0.3),
    # local re-implementations of the baselines, for conditions exp13 never ran
    "none": dict(monitor=False, audit=False),
    "v5":   dict(monitor=False),
}


def load():
    return json.load(open(PATH)) if os.path.exists(PATH) else {}


def save(d):
    tmp = PATH + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, PATH)


# ------------------------------------------- pure relabel (information limit)
def relabel_stream(domain, task_x, task_y, seed):
    """x keeps task_x's distribution, the labels follow task_y's map.

    A genuine task change whose *inputs* do not move at all.  No label-free
    input monitor can see it; it is here to measure the boundary of v6.
    """
    import core_models as CM
    Pmap = CM._family_perm(CM.TASKS_LLM[task_y]["nch"], CM.TASKS_LLM[task_y]["seed"])
    base = P.stream(domain, task_x, seed)
    while True:
        x, _y, present = next(base)
        y = Pmap[np.asarray(x)]
        yield x, y, present


# ----------------------------------------------------------------- monitor
class InputMonitor:
    """Label-free P(x) monitor: reference pool + live window + bootstrap threshold."""

    def __init__(self, disc, n_cells, dim, seed=0, k_sd=4.5, boot_rng=None):
        self.disc = disc
        self.V = n_cells
        self.dim = dim
        self.pool = []              # feature rows of the reference
        self.recent = []            # feature rows of the live window
        self.thr = None
        self.thr0 = None            # first calibration (burn-in null)
        self.null0 = None
        self.null = None            # (mean, sd) of the bootstrap null
        self.last_d = None
        self.calibrations = 0
        self.k_sd = float(k_sd)
        self.rng = boot_rng if boot_rng is not None else np.random.default_rng(seed)
        self.shifts = []            # [step, d, thr]

    # -- features ---------------------------------------------------------
    def featurize(self, x):
        x = np.asarray(x)
        if x.ndim > 1:
            x = x[0]
        if self.disc:
            a = x[:-1].astype(int)
            b = x[1:].astype(int)
            return a * self.V + b
        return x.astype(float)

    # -- statistic --------------------------------------------------------
    def _hist(self, rows):
        idx = np.concatenate(rows) if rows else np.zeros(0, int)
        h = np.bincount(idx, minlength=self.V * self.V).astype(float)
        s = h.sum()
        return h / s if s > 0 else h

    def stat(self, rows_a, rows_b):
        if self.disc:
            pa, pb = self._hist(rows_a), self._hist(rows_b)
            return 0.5 * float(np.abs(pa - pb).sum())
        A = np.asarray(rows_a, float)
        B = np.asarray(rows_b, float)
        n1, n2 = A.shape[0], B.shape[0]
        m1, m2 = A.mean(0), B.mean(0)
        v1, v2 = A.var(0, ddof=1), B.var(0, ddof=1)
        sp = ((n1 - 1) * v1 + (n2 - 1) * v2) / max(n1 + n2 - 2, 1)
        se = sp / n1 + sp / n2
        return float(np.sum((m1 - m2) ** 2 / np.maximum(se, 1e-12)))

    # -- reference --------------------------------------------------------
    def observe(self, x):
        f = self.featurize(x)
        if len(self.pool) < N_POOL:
            self.pool.append(f)
            if len(self.pool) == N_POOL:
                self.calibrate()
            return
        self.recent.append(f)
        if len(self.recent) > W_RECENT:
            self.recent.pop(0)

    def calibrate(self):
        """Null of the statistic from the reference pool alone: a random
        128-request chunk against the remaining 256 requests.  This mirrors the
        live comparison (window vs reference) and is mildly conservative
        because the live reference holds 384 requests, not 256."""
        pool = self.pool
        n = len(pool)
        ds = []
        for _ in range(N_BOOT):
            perm = self.rng.permutation(n)
            a = [pool[j] for j in perm[:W_RECENT]]
            b = [pool[j] for j in perm[W_RECENT:3 * W_RECENT]]
            ds.append(self.stat(b, a))
        ds = np.asarray(ds)
        m, s = float(ds.mean()), float(ds.std(ddof=1))
        self.null = (m, s)
        self.thr = max(m + self.k_sd * s, 1.45 * m)
        if self.thr0 is None:
            self.thr0, self.null0 = self.thr, self.null
        self.calibrations += 1

    def reset_reference(self):
        """the detected shift becomes the new normal."""
        self.pool, self.recent = list(self.recent), []
        self.thr = None
        self.null = None

    # -- decision ---------------------------------------------------------
    def shifted(self, step):
        if self.thr is None or len(self.recent) < W_RECENT or len(self.pool) < N_POOL:
            return False
        d = self.stat(self.pool, self.recent)
        self.last_d = d
        if d > self.thr:
            self.shifts.append([int(step), float(d), float(self.thr)])
            return True
        return False


# ------------------------------------------------------------------- guard
class Guard:
    """v5 accuracy audit + input monitor gate + re-anchoring on a real shift."""

    def __init__(self, pb, cfg, mon):
        self.pb, self.cfg, self.mon = pb, cfg, mon
        self.Hs, self.ys = [], []
        self.t = 0
        self.ckpts = []
        self.errs = []
        self.viol = 0
        self.rollbacks = 0
        self.reanchors = 0
        self.cur = None
        self.phase = "burn"          # burn -> strict <-> grace
        self.shift_until = -1
        self.shift_votes = 0
        self.shift_step = None
        self.log = []                # per-audit trace (diagnostic only)

    # -- anchors ----------------------------------------------------------
    def observe(self, x, y, present, L_main):
        if not present or L_main is None or len(self.Hs) >= CAP:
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

    def clear_anchors(self):
        self.Hs, self.ys = [], []
        self.ckpts, self.errs = [], []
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
        step = self.t
        c = self.cfg
        info = dict(phase=self.phase, n_anchor=len(self.Hs))
        rec = dict(t=step, phase=self.phase, n_anchor=len(self.Hs),
                   d=self.mon.last_d if self.mon.last_d is not None else None,
                   thr=self.mon.thr)
        # 1) shift sensor (label free, live in every phase with a valid threshold)
        if c["monitor"] and self.phase in ("strict", "grace") and self.mon.pool:
            if self.mon.shifted(step):
                self.shift_votes += 1
            else:
                self.shift_votes = 0
            info.update(shift_votes=self.shift_votes, d=self.mon.last_d)
            rec.update(d=self.mon.last_d, thr=self.mon.thr)
            if self.shift_votes >= 2 and self.phase == "strict":
                self.phase = "grace"
                self.shift_until = step + c.get("grace", GRACE)
                self.shift_step = step
                self.shift_votes = 0
                if c.get("reanchor", True):
                    self.clear_anchors()
                else:
                    self.ckpts, self.errs = [], []
                self.mon.reset_reference()
                info["event"] = "shift->grace"
                rec.update(event="shift->grace", d=self.mon.last_d,
                           thr=info.get("thr", self.mon.thr))
                self.log.append(rec)
                return True, A, B, 1.0, info
        if self.phase == "burn":
            # the audit state is deliberately NOT reset here: the guard behaves
            # exactly like v5 until the input monitor has a calibrated threshold
            if len(self.mon.pool) >= N_POOL:
                self.phase = "strict"
                info["phase"] = "strict"

        # 2) during the grace window the guard only watches; no rollback
        if self.phase == "grace":
            if (step >= self.shift_until and self.mon.thr is not None
                    and len(self.Hs) >= MIN_ANCHOR):
                self.phase = "strict"
                self.ckpts, self.errs = [], []
                self.viol = 0
                info["phase"] = "strict"
            else:
                rec["phase"] = "grace"
                self.log.append(rec)
                return True, A, B, 1.0, info

        if not c.get("audit", True):
            self.log.append(rec)
            return True, A, B, 1.0, info

        # 3) v5 rule: audit the served decision on the anchors
        L = self.loss(A, B)
        if L is None:
            return True, A, B, 1.0, info
        h = np.concatenate(self.Hs, 0)
        yy = np.concatenate([np.asarray(v).reshape(-1) for v in self.ys])
        logits = self.pb.tail(P.adapt(h, A, B))
        pred = logits.reshape(-1, logits.shape[-1]).argmax(1)
        err = int((pred != yy).sum())
        self.ckpts.append((A.copy(), B.copy(), err))
        if len(self.ckpts) > 12:
            self.ckpts.pop(0)
        self.errs.append(err)
        if len(self.errs) > 12:
            self.errs.pop(0)
        base = min(self.errs[:-1]) if len(self.errs) > 1 else err
        up = err >= base + 2
        self.viol = self.viol + 1 if up else 0
        info.update(err=err, base=base, viol=self.viol)
        rec.update(err=err, base=base, viol=self.viol, n_anchor=len(self.Hs))
        if self.viol >= 2:
            j = int(np.argmin([w[2] for w in self.ckpts]))
            A2, B2, _ = self.ckpts[j]
            self.rollbacks += 1
            self.viol = 0
            self.errs = []
            del self.ckpts[j:]
            rec.update(event="rollback")
            self.log.append(rec)
            return False, A2.copy(), B2.copy(), 0.85, info
        self.log.append(rec)
        return True, A, B, 1.0, info


# ---------------------------------------------------------------- run loop
def run(domain, gname, noise, seed, switch_at=None, task2="L3b", steps=STEPS, k=32,
        noise2=None, corrupt_at=None, damage=0.8, relabel_at=None):
    cfg = E1.DOM[domain]
    pb = build_cached(domain, tap=cfg["tap"])
    gcfg = GUARDS[gname]
    rng = np.random.default_rng(seed + 999)
    A, B = P.init_socket(rng, pb.d, 8)
    opt = PG.Adam([A.shape, B.shape], 3e-3)
    gen = P.stream(domain, cfg["target"], seed, p_noise=noise)
    # NOTE: by default the post-switch stream is clean (p_noise=0), which matches
    # the exp13 v5 protocol exactly.  noise2=noise makes the damage continue
    # across the switch (the genuinely concurrent case).
    gen2 = P.stream(domain, task2, seed + 7777, p_noise=(noise if noise2 else 0.0)) \
        if switch_at else None
    # a second, later change of conditions: the new task's feedback starts to be
    # damaged at corrupt_at (tests that the guard re-arms after a shift)
    gen3 = P.stream(domain, task2 if switch_at else cfg["target"], seed + 8888,
                    p_noise=damage) if corrupt_at else None
    genr = relabel_stream(domain, cfg["target"], task2, seed + 6666) \
        if relabel_at else None
    disc = (domain == "llm")
    mon = InputMonitor(disc, 32 if disc else 0, pb.d,
                       boot_rng=np.random.default_rng(seed + 5150),
                       k_sd=gcfg.get("k_sd", 6.0))
    guard = Guard(pb, gcfg, mon)
    stats = dict(steps=0, rollbacks=0, reanchors=0, skipped=0)
    trace = []
    lr_now = 3e-3
    for s in range(steps):
        if relabel_at and s >= relabel_at:
            x, y, present = next(genr)
        elif corrupt_at and s >= corrupt_at:
            x, y, present = next(gen3)
        elif switch_at and s >= switch_at:
            x, y, present = next(gen2)
        else:
            x, y, present = next(gen)
        _ = rng.random()          # the gate draw of piggyback.run_stream
        if not present:
            stats["skipped"] += 1
            continue
        dA, dB, info = PG.ghost_step(pb, x, y, A, B, 1e-2, rng, "two", k=k)
        eff = lr_now
        if guard.phase == "grace" and gcfg.get("grace_lr"):
            eff = lr_now * gcfg["grace_lr"]
        step = opt.step([dA, dB])
        A = A + step[0] * (eff / 3e-3)
        B = B + step[1] * (eff / 3e-3)
        stats["steps"] += 1
        mon.observe(x)
        guard.cur = (A, B)
        guard.observe(x, y, present, info.get("L_main"))
        if guard.due():
            ok, A2, B2, lrmult, ginfo = guard.check(A, B)
            if not ok:
                A, B = A2, B2
                lr_now = lr_now * lrmult
                stats["rollbacks"] += 1
            else:
                lr_now = min(3e-3, lr_now * 1.02)
        if s % 250 == 0 or s == steps - 1:
            tgt = task2 if (switch_at and s >= switch_at) else cfg["target"]
            trace.append([s, float(P.score(pb, A, B, tgt, n=192))])
    ev = cfg["target"] if not switch_at else task2
    out = dict(domain=domain, guard=gname, noise=noise, seed=seed,
               switch_at=switch_at, task2=task2 if switch_at else None,
               score=float(P.score(pb, A, B, ev, n=512)),
               ood=float(P.score(pb, A, B, cfg["ood"], n=512)),
               stats=stats, trace=trace, lr_end=lr_now,
               rollbacks=guard.rollbacks, reanchors=guard.reanchors,
               noise2=(noise if noise2 else 0.0), corrupt_at=corrupt_at,
               relabel_at=relabel_at,
               shifts=mon.shifts, thr=mon.thr, thr0=mon.thr0, null0=mon.null0,
               k_sd=mon.k_sd, w_recent=W_RECENT, calibrations=mon.calibrations,
               guard_log=guard.log)
    return out


def add(domain, gname, noise, seed, switch_at=None, task2="L3b", noise2=None,
        corrupt_at=None, relabel_at=None):
    nlab = f"{noise}x{noise}" if noise2 else f"{noise}"
    slab = f"{switch_at or 0}" + (f"d{corrupt_at}" if corrupt_at else "") \
        + (f"r{relabel_at}" if relabel_at else "")
    key = f"{domain}|{gname}|noise{nlab}|switch{slab}"
    tag = key.replace("|", "_").replace(".", "p")
    shard_dir = os.path.join(HERE, "results_v6_parts")
    os.makedirs(shard_dir, exist_ok=True)
    shard = os.path.join(shard_dir, f"{tag}_s{seed}.json")
    if os.path.exists(shard):
        return None
    o = run(domain, gname, noise, seed, switch_at, task2, noise2=noise2,
            corrupt_at=corrupt_at, relabel_at=relabel_at)
    # per-run shard: the aggregate file is only rebuilt in summarize(), so
    # parallel workers cannot clobber each other
    json.dump(o, open(shard, "w"), indent=1)
    sh = o["shifts"][0][0] if o["shifts"] else None
    print("%-36s seed %d  score %.4f  rb %d  reanchor %d  shift@%s  d=%s" %
          (key, seed, o["score"], o["rollbacks"], o["reanchors"], sh,
           round(o["shifts"][0][1], 3) if o["shifts"] else "-"), flush=True)
    return o


# -------------------------------------------------------------- summarize
def _load_ref():
    """v5 / none reference numbers, same protocol (exp13 results)."""
    p13 = os.path.join(HERE, "results_drift_v2.json")
    if not os.path.exists(p13):
        return {}
    return json.load(open(p13))


def load_shards():
    d = os.path.join(HERE, "results_v6_parts")
    res = {}
    if not os.path.isdir(d):
        return res
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".json"):
            continue
        o = json.load(open(os.path.join(d, fn)))
        n2 = o.get("noise2", 0.0)
        nlab = f"{o['noise']}x{n2}" if n2 else f"{o['noise']}"
        ca = o.get("corrupt_at")
        rl = o.get("relabel_at")
        slab = f"{o['switch_at'] or 0}" + (f"d{ca}" if ca else "") \
            + (f"r{rl}" if rl else "")
        key = (f"{o['domain']}|{o['guard']}|noise{nlab}|switch{slab}")
        res.setdefault(key, dict(runs=[]))["runs"].append(o)
    for ent in res.values():
        ent["runs"].sort(key=lambda r: r["seed"])
    return res


def summarize():
    from scipy import stats as SS
    res = load_shards()
    ref = _load_ref()
    lookup = dict(ref)
    lookup.update(res)          # baselines for conditions exp13 never ran
    out = {}
    for key, ent in sorted(res.items()):
        runs = ent["runs"]
        sc = np.array([r["score"] for r in runs], float)
        seeds = [r["seed"] for r in runs]
        rb = float(np.mean([r.get("rollbacks", 0) for r in runs]))
        n = len(sc)
        rec = dict(n=n, mean=float(sc.mean()),
                   std=float(sc.std(ddof=1)) if n > 1 else 0.0,
                   ci95=float(2.447 * sc.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                   rb_mean=rb, seeds=seeds, scores=[round(float(v), 4) for v in sc],
                   shifts=[[r["shifts"][0][0], round(r["shifts"][0][1], 3)]
                           if r["shifts"] else None for r in runs])
        dm, g, ns, sw = key.split("|")
        for other, label in (("none", "none"), ("v5", "v5")):
            # match by the same domain / noise / switch with the baseline guard
            base_key = f"{dm}|{other}|{ns}|{sw}"
            if base_key not in lookup:
                continue
            bruns = {r["seed"]: r["score"] for r in lookup[base_key]["runs"]}
            pairs = [(r["score"], bruns[r["seed"]]) for r in runs if r["seed"] in bruns]
            if len(pairs) > 2:
                a = np.array([p[0] for p in pairs])
                b = np.array([p[1] for p in pairs])
                t, p = SS.ttest_rel(a, b)
                rec[f"vs_{label}_mean"] = float(b.mean())
                rec[f"vs_{label}_diff"] = float((a - b).mean())
                rec[f"vs_{label}_t"] = float(t)
                rec[f"vs_{label}_p"] = float(p)
                rec[f"vs_{label}_n"] = len(pairs)
        out[key] = rec
        print("%-36s n=%d  %.4f +- %.4f  rb %.1f  | vs none %+.4f (p=%.2g)  vs v5 %+.4f (p=%.2g)"
              % (key, n, rec["mean"], rec["std"], rb,
                 rec.get("vs_none_diff", float("nan")), rec.get("vs_none_p", float("nan")),
                 rec.get("vs_v5_diff", float("nan")), rec.get("vs_v5_p", float("nan"))))
    json.dump(out, open(os.path.join(HERE, "results_drift_v6_summary.json"), "w"),
              indent=1)
    json.dump(res, open(PATH, "w"), indent=1)          # merged per-run raw results
    print("saved results_drift_v6_summary.json + results_drift_v6.json")


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        summarize()
    else:
        dm, g, noise, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
        sw = int(sys.argv[5]) if len(sys.argv) > 5 else None
        # extra flags:  n2 | d<step> (damage starts later) | r<step> (pure relabel)
        n2, ca, rl = False, None, None
        for a in sys.argv[6:]:
            if a == "n2":
                n2 = True
            elif a.startswith("d"):
                ca = int(a[1:])
            elif a.startswith("r"):
                rl = int(a[1:])
        add(dm, g, noise, seed, sw, noise2=n2, corrupt_at=ca, relabel_at=rl)
