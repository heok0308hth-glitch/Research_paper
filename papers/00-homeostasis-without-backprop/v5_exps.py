"""v5_exps.py -- the experiments review v3 asked for that are not yet on disk.

  bp        blueprint alone (no setpoint restore) on the norm-wounded row,
            three seeds, 16-window set.  Separates the blueprint's own share.
  patchrep  the same fit, evaluated on 8 and on 16 windows, twice: is the
            0.215 vs 0.004 gap chaos at the stability boundary or a change of
            the evaluation set?
  mid       the middle regime (W4 + doubled norms) on the remaining streams.
  E22s      the remaining seed cells of Table 1 (lnbp / patch / bppatch).

Every task writes results/v5/<name>.json and prints its own log lines.
"""
import argparse
import gc
import json
import os
import time

import numpy as np

import bio_lib as B
import bio_lib2 as B2
import bio_lib3 as B3
import pilot02_bio as P2
import pilot03_bio as P3
import pilot04_v3 as P4

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
V5 = os.path.join(RES, "v5")
os.makedirs(V5, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def dump(name, obj):
    B.jdump(obj, os.path.join(V5, name + ".json"))
    log("wrote", name)


def rec(c0, cd, ch):
    return P2.rec(c0, cd, ch)


# ------------------------------------------------------------------ blueprint alone
def stage_bp(model, si, name):
    """Blueprint only: no setpoint restore, so the whole recovery is its share."""
    s = P4.SEEDS[si]
    D = P4.setup_seed(model, s)
    lm = B3.load3(model)
    ce0 = B.eval_text(lm, D["te"])
    keep = {l: B.get_W(lm, l, "mlp.f2").copy() for l in range(lm.NL)}
    Xc = {l: B3.svd32_fast(keep[l], 256) for l in range(lm.NL)}
    P3.apply_dmg(lm, name)
    ce_d = B.eval_text(lm, D["te"])
    d = {l: B.get_W(lm, l, "mlp.f2").copy() for l in range(lm.NL)}
    Xd = {l: B3.svd32_fast(d[l], 256) for l in range(lm.NL)}
    out = {}
    nb = 0
    for l in range(lm.NL):
        m, n = d[l].shape
        nb += B2.bp_bytes(256, m, n, "int8")
        U2, s2, V2, _ = B2.bp_roundtrip(Xc[l][0][:, :256], Xc[l][1][:256],
                                        Xc[l][2][:256], "int8")
        out[l] = B.heal_subspace(d[l], B.tri(Xd[l], 256), dict(s=s2, U=U2, Vt=V2), 256)
    for l in range(lm.NL):
        B.set_W(lm, l, "mlp.f2", out[l])
    B3.set_act(None)
    ce = B.eval_text(lm, D["te"])
    row = dict(dmg=name, seed=si, stage="bp", clean=ce0, ce_dmg=ce_d, dCE=ce_d - ce0,
               heals=dict(bp256=dict(ce=ce, rec=rec(ce0, ce_d, ce), bytes=nb)))
    del lm, keep, Xc, d, Xd, out
    gc.collect()
    B.M.trim()
    log("bp", model, f"seed{si}", name, "dCE", round(ce_d - ce0, 3),
        "rec", None if row["heals"]["bp256"]["rec"] is None else
        round(row["heals"]["bp256"]["rec"], 3))
    return row


# ------------------------------------------------------------------ patch determinism
def patch_repeat(model="distilgpt2", name="w4a4", n_fit=2):
    """One damage, one window set, the same patch seed fitted twice.

    The 16-window set and its first 8 windows are scored separately with the very
    same fitted patch, which is the pair the paper compares (0.215 vs 0.004).
    """
    s = P4.SEEDS[0]
    lm = B3.load3(model)
    ids = B.text_ids(lm)
    n = len(ids)
    al = B.text_ids(lm, path=B.ALICE)
    te16 = B.windows(ids, 16, 128, start=int(n * 0.55), stride=997)
    te8 = B.windows(ids, 8, 128, start=int(n * 0.55), stride=997)
    D = dict(tr=B.windows(ids, 12, 128, start=int(n * s["tr"]), stride=353),
             va=B.windows(ids, 4, 128, start=int(n * s["va"]), stride=991),
             te=te16, evB=B.windows(al, 6, 128, start=int(len(al) * s["al"]), stride=991))
    assert [w[0] for w in te8] == [w[0] for w in te16[:8]]
    ce0_16 = B.eval_text(lm, te16)
    ce0_8 = B.eval_text(lm, te8)
    P3.apply_dmg(lm, name)
    ce_d_16 = B.eval_text(lm, te16)
    ce_d_8 = B.eval_text(lm, te8)
    fits = []
    for i in range(n_fit):
        p, o = P2.train_patch(lm, D, r=8, steps=1200, seed=s["seed"])
        q16 = [B3.window_ces(lm, p, w) for w in te16]
        q8 = [B3.window_ces(lm, p, w) for w in te8]
        base16 = float(np.mean([q[0] for q in q16]))
        pat16 = float(np.mean([q[1] for q in q16]))
        base8 = float(np.mean([q[0] for q in q8]))
        pat8 = float(np.mean([q[1] for q in q8]))
        fits.append(dict(fit=i, base16=base16, pat16=pat16, base8=base8, pat8=pat8,
                         rec16=rec(ce0_16, ce_d_16, pat16),
                         rec8=rec(ce0_8, ce_d_8, pat8),
                         t_best=o.get("t_best"), ce_te=o.get("ce_te")))
        del p
        gc.collect()
        B.M.trim()
        log("patchrep fit", i, "rec16", round(fits[-1]["rec16"], 4),
            "rec8", round(fits[-1]["rec8"], 4), "t_best", fits[-1]["t_best"])
    B3.set_act(None)
    del lm
    gc.collect()
    B.M.trim()
    out = dict(model=model, dmg=name, seed=s["seed"], ce_clean_16=ce0_16, ce_clean_8=ce0_8,
               ce_dmg_16=ce_d_16, ce_dmg_8=ce_d_8, fits=fits,
               identical=all(abs(f["rec16"] - fits[0]["rec16"]) < 1e-9 for f in fits))
    return out


# ------------------------------------------------------------------ queue
def tasks():
    T = []
    for d, seeds, stages in [
        ("w3g32", (0, 1, 2), ("lnbp", "patch")),
        ("kv4", (0, 1, 2), ("lnbp", "patch")),
        ("w4a4_kv4", (0, 1, 2), ("lnbp", "patch")),
        ("w4a4_pt", (0, 1, 2), ("lnbp", "patch")),
        ("w4a4", (1, 2), ("bppatch",)),
    ]:
        for s in seeds:
            for st in stages:
                out = os.path.join(P4.V3DIR, f"E22s_distilgpt2_s{s}_{d}_{st}.json")
                if not os.path.exists(out):
                    T.append(("E22s", out, ["--exp", "E22s", "--model", "distilgpt2",
                                            "--seed", str(s), "--dmg", d, "--stage", st]))
    for s in (0, 1, 2):
        out = os.path.join(V5, f"bp_w4a4_ln4_s{s}.json")
        if not os.path.exists(out):
            T.append(("bp", out, ["--exp", "bp", "--seed", str(s), "--dmg", "w4a4_ln4"]))
    for s in (2, 3, 4):
        out = os.path.join(V5, f"mid_s{s}.json")
        if not os.path.exists(out):
            T.append(("mid", out, ["--exp", "mid", "--streams", str(s)]))
    for d in ("w4a4", "w3a4", "w4a4_ln4", "w3g32", "w4a4_pt", "w4a4_kv4", "kv3"):
        for s in (0, 1, 2):
            out = os.path.join(V5, f"patch_trn12_{d}_s{s}.json")
            if not os.path.exists(out):
                T.append(("patch12", out, ["--exp", "patch12", "--seed", str(s),
                                           "--dmg", d]))
    for s in (0, 1, 2):
        out = os.path.join(V5, f"bppatch_trn12_w4a4_s{s}.json")
        if not os.path.exists(out):
            T.append(("bppatch12", out, ["--exp", "bppatch12", "--seed", str(s)]))
    for s in (0, 1, 2):
        for st in ("healthy", "damaged"):
            out = os.path.join(V5, f"gate_trn12_s{s}_{st}.json")
            if not os.path.exists(out):
                T.append(("gate12", out, ["--exp", "gate12", "--seed", str(s),
                                          "--state", st]))
    out = os.path.join(V5, "patchrep_done.flag")
    if not os.path.exists(out):
        T.append(("patchrep", out, ["--exp", "patchrep"]))
    return T


def run_one(a):
    if a.exp == "E22s":
        row = P4.row_strata_stage(a.model, a.seed, a.dmg, a.stage)
        P4._dump(f"E22s_{a.model}_s{a.seed}_{a.dmg}_{a.stage}", row)
    elif a.exp == "bp":
        dump(f"bp_{a.dmg}_s{a.seed}", stage_bp("distilgpt2", a.seed, a.dmg))
    elif a.exp == "mid":
        d = P4.E21("distilgpt2", "mid", (a.streams,))
        dump(f"mid_s{a.streams}", d)
    elif a.exp == "patch12":
        # the same patch stage, but fitted on 12 training windows instead of 6
        os.environ["TRN"] = "12"
        row = P4.row_strata_stage(a.model, a.seed, a.dmg, "patch")
        row["trn"] = 12
        dump(f"patch_trn12_{a.dmg}_s{a.seed}", row)
    elif a.exp == "bppatch12":
        os.environ["TRN"] = "12"
        row = P4.row_strata_stage(a.model, a.seed, "w4a4", "bppatch")
        row["trn"] = 12
        dump(f"bppatch_trn12_w4a4_s{a.seed}", row)
    elif a.exp == "gate12":
        os.environ["TRN"] = "12"
        row = P4.row_gate(a.model, a.seed, a.state)
        row["trn"] = 12
        dump(f"gate_trn12_s{a.seed}_{a.state}", row)
    elif a.exp == "patchrep":
        dump("patchrep_w4a4", patch_repeat())
    else:
        raise SystemExit(a.exp)


def queue(budget=270.0):
    T = tasks()
    log(len(T), "v5 settings left")
    t0 = time.time()
    done = 0
    while T and time.time() - t0 < budget:
        group, out, cmd = T.pop(0)
        logf = open(os.path.join(V5, os.path.basename(out) + ".log"), "w")
        import subprocess
        import sys
        p = subprocess.Popen([sys.executable, os.path.join(HERE, "v5_exps.py")] + cmd,
                             cwd=HERE, stdout=logf, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(2)
            if time.time() - t0 > budget + 90:
                p.kill()
                log("killed", os.path.basename(out))
                break
        logf.close()
        ok = os.path.exists(out)
        log(("ok  " if ok else "FAIL"), os.path.basename(out), f"{time.time()-t0:.0f}s")
        if ok:
            done += 1
    log("done", done, "left", len(T), f"{time.time()-t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="")
    ap.add_argument("--queue", action="store_true")
    ap.add_argument("--budget", type=float, default=270.0)
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dmg", default="w4a4")
    ap.add_argument("--stage", default="patch")
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--state", default="damaged")
    a = ap.parse_args()
    if a.queue:
        queue(a.budget)
    else:
        run_one(a)


if __name__ == "__main__":
    main()
