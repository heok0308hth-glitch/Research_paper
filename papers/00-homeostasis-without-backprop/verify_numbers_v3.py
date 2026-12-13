"""verify_numbers.py -- independent re-derivation of the paper's numbers (v3).

This checker does NOT import make_assets.py.  It re-reads the raw JSON with its own
code and recomputes the numbers the paper leans on, then compares them with the
macros in paper/numbers.tex.  Any mismatch is printed and the exit code is 1.

  python3 verify_numbers.py
"""
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
V3 = os.path.join(RES, "v3")
NUM = os.path.join(HERE, "paper", "numbers.tex")


def load(path):
    with open(path) as f:
        return json.load(f)


def macros():
    out = {}
    for line in open(NUM):
        m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


M = macros()
P1 = load(os.path.join(RES, "pilot01_bio.json"))
P2 = load(os.path.join(RES, "pilot02_bio.json"))
P3 = load(os.path.join(RES, "pilot03_bio.json"))
P4 = load(os.path.join(RES, "pilot04_bio.json"))
V = {}
for fn in glob.glob(os.path.join(V3, "*.json")):
    b = os.path.basename(fn)[:-5]
    try:
        V[b] = load(fn)
    except Exception:
        pass
E11 = {}
for fn in glob.glob(os.path.join(RES, "E11_*.json")):
    E11[os.path.basename(fn)[4:-5]] = load(fn)

FAIL = []


def chk(name, value, tol=0.006):
    if name not in M:
        FAIL.append((name, "missing macro", value))
        return
    got = float(M[name])
    if abs(got - float(value)) > tol:
        FAIL.append((name, f"paper={got}", f"recomputed={float(value):.4f}"))


def mean_sd(xs):
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return None, None
    return float(np.mean(xs)), (float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)


# ---------------------------------------------------------------- 1. ledger (pilot01)
pairs = []
for comp, rows in P1["E2"].items():
    for r in rows:
        it = {int(k): v for k, v in r["acct"]["in_topk"].items()}
        for K, hv in r["heals"]["subspace"].items():
            K = int(K)
            if K in it and hv["rec"] is not None:
                pairs.append((it[K], float(hv["rec"])))
r = float(np.corrcoef([p[0] for p in pairs], [p[1] for p in pairs])[0, 1])
chk("ledgerR", r)
chk("ledgerN", len(pairs))
law = P2["E13"]["law"]
chk("poolR", law["r"])
chk("poolN", law["n"])
chk("poolRMSE", law["rmse"])
chk("fitA", law["a"])
chk("fitB", law["b"])

# ---------------------------------------------------------------- 2. seeded strata
rows_by_dmg = {}
for b, d in V.items():
    if not b.startswith("E22s_distilgpt2_"):
        continue
    k = d["dmg"]
    rows_by_dmg.setdefault(k, {}).setdefault(d["seed"], {}).update(
        {kk: vv for kk, vv in d.items() if kk != "heals"})
    rows_by_dmg[k][d["seed"]].setdefault("heals", {}).update(d.get("heals", {}))

TAG = {"w4a4": "WfourAfour", "w3a4": "WthreeAfour", "w4a4_ln4": "WfourAfourLn",
       "kv3": "KvThree"}
for dmg, pre in TAG.items():
    live = [v for v in rows_by_dmg.get(dmg, {}).values() if v.get("heals")]
    if not live:
        continue
    for heal, sfx in (("ln", "Ln"), ("bp256", "Bp"), ("patch", "Pa")):
        mu, sd = mean_sd([v["heals"].get(heal, {}).get("rec") for v in live])
        if mu is None:
            continue
        chk(pre + sfx + "Mu", mu)
        chk(pre + sfx + "Sd", sd)
        chk(pre + sfx + "N", len([v for v in live
                                  if v["heals"].get(heal, {}).get("rec") is not None]))
    dces = [v["dCE"] for v in live if "dCE" in v]
    mu, sd = mean_sd(dces)
    chk(pre + "DceMu", mu)
    chk(pre + "DceSd", sd)

# ---------------------------------------------------------------- 3. audit of the setpoint bytes
b24 = P4["E24_distilgpt2"]["bytes"]
chk("DisLnRestoredFloats", b24["restored_floats"])
chk("DisLnBytesAll", b24["restored_bytes_f32"])
chk("DisLnBytesAllI", b24["restored_bytes_i8"])
chk("DisLnFloats", b24["n1_floats"])
chk("DisLnPct", b24["frac_of_tissue"] * 100, tol=1e-3)

# ---------------------------------------------------------------- 4. online streams
KEY = f"E21_{{m}}_{{w}}"


def arm_by_stream(model, which, arm):
    d = P4.get(f"E21_{model}_{which}")
    if not d:
        return {}
    out = {}
    for rr in d["arms"].get(arm, []):
        out[rr["stream"]] = rr["summary"]
    return out


def stat(model, which, arm, field):
    return mean_sd([v.get(field) for v in arm_by_stream(model, which, arm).values()])


for model, pre in (("distilgpt2", "Cat"), ("gpt2", "Gpt"), ("smollm2", "Smo")):
    for arm, tag in (("raw", "Raw"), ("heal_flush", "Flush")):
        mu, sd = stat(model, "cat", arm, "last8")
        if mu is not None:
            chk(f"{pre}{tag}Last", mu)
            chk(f"{pre}{tag}LastSd", sd)
    mu, sd = stat(model, "cat", "healthy", "damaged")
    if mu is not None:
        chk(f"{pre}RefDam", mu)
    mu, sd = stat(model, "cat", "raw", "damaged")
    if mu is not None:
        chk(f"{pre}RawDam", mu)

# drift (last8 - first4) across streams
dr = []
for v in arm_by_stream("distilgpt2", "cat", "raw").values():
    if v.get("first4") is not None and v.get("last8") is not None:
        dr.append(v["last8"] - v["first4"])
mu, sd = mean_sd(dr)
chk("CatDriftM", mu)
chk("CatDriftSd", sd)
drn = []
for v in arm_by_stream("distilgpt2", "cat", "raw_nocache").values():
    if v.get("first4") is not None and v.get("last8") is not None:
        drn.append(v["last8"] - v["first4"])
mu, sd = mean_sd(drn)
chk("CatNoCacheDriftM", mu)
chk("CatNoCacheDriftSd", sd)
# flush cost at injection
mu1 = stat("distilgpt2", "cat", "raw_flush", "damaged")[0]
mu0 = stat("distilgpt2", "cat", "raw", "damaged")[0]
chk("CatFlushCost", mu1 - mu0)
# realistic wound shift
for model, pre in (("distilgpt2", ""), ("gpt2", "RealGpt"), ("smollm2", "RealSmo")):
    a = stat(model, "real", "raw", "damaged")[0]
    h = stat(model, "real", "healthy", "damaged")[0]
    if a is not None and h is not None:
        chk((pre or "Real") + "Shift", a - h)
        chk((pre or "Real") + "RawDam", a)
# gate firing rates on the realistic wound
chk("RealPainOn", 100 * stat("distilgpt2", "real", "heal", "on_frac")[0], tol=0.6)
chk("RealCusumOn", 100 * stat("distilgpt2", "real", "cusum", "on_frac")[0], tol=0.6)

# ---------------------------------------------------------------- 5. gate table (E22g)
G = {"healthy": [], "damaged": []}
for b, d in V.items():
    if b.startswith("E22g_"):
        G.setdefault(d["state"], []).append(d)
for st, pre in (("healthy", "h"), ("damaged", "d")):
    for g, nm in (("none", "None"), ("pain", "Pain"), ("benefit", "Benefit"),
                  ("pain+benefit", "Both"), ("cusum+benefit", "Cusum")):
        mu, sd = mean_sd([x["gates"][g]["smith"]["d_vs_model"] for x in G[st]])
        if mu is not None:
            chk(f"gate{pre}{nm}Smith", mu)
            mu, sd = mean_sd([x["gates"][g]["alice"]["d_vs_model"] for x in G[st]])
            chk(f"gate{pre}{nm}Alice", mu)

# ---------------------------------------------------------------- 6. blueprint harm (E23)
E23 = V.get("E23_smollm2", {}).get("rows", {})
for st, nm in (("clean", "Clean"), ("w4_all", "WfourAll"), ("w4_f2", "WfourFtwo"),
               ("w4_other", "WfourOther")):
    if st not in E23:
        continue
    if st == "clean":
        chk("SmolBpCleanInt", E23[st]["heals"]["int8"]["dCE"])
        chk("SmolBpCleanFp", E23[st]["heals"]["fp32"]["dCE"])
    else:
        chk(f"Smol{nm}BpInt", E23[st]["heals"]["int8"]["dCE"])
        chk(f"Smol{nm}BpFp", E23[st]["heals"]["fp32"]["dCE"])
        chk(f"Smol{nm}DCE", E23[st]["dCE"])

# ---------------------------------------------------------------- 7. E15 single-run cells
E15 = {}
for k, v in P3.items():
    if k.startswith("E15_") and isinstance(v, dict) and "rows" in v:
        for row in v["rows"]:
            E15[row["dmg"]] = row
chk("WfourAfourRPa", E15["w4a4"]["heals"]["patch"]["rec"])
chk("WfourAfourRBoth", E15["w4a4"]["heals"]["bp256+patch"]["rec"])
chk("WfourAfourLnInc", E15["w4a4_ln4"]["dCE"] - E15["w4a4"]["dCE"])
chk("WfourAfourPtInc", E15["w4a4_pt"]["dCE"] - E15["w4a4"]["dCE"])
chk("WfourAfourBytes", E15["w4a4"]["heals"]["bp256"]["bytes"] / 1e6)
chk("KvFourShort", [x for x in P3["E16"]["rows"] if x["W"] == 128 and x["bits"] == 4][0]["dCE"])
chk("KvFourLong", [x for x in P3["E16"]["rows"] if x["W"] == 512 and x["bits"] == 4][0]["dCE"])

# ---------------------------------------------------------------- 8. compression, steps, tail
def q(dmg, K, mode, field):
    for rr in P2["E10"]["rows"]:
        if rr["dmg"] == dmg:
            for it in rr["items"]:
                if it["K"] == K and it["mode"] == mode and it.get("kind", "layer") == "layer":
                    return it[field]
    return None


chk("bluSatKBigRec", q("q4sat", 384, "int8", "rec"))
chk("bpIntFourLoss", q("q4sat", 256, "int8", "rec") - q("q4sat", 256, "int4", "rec"))
chk("stepsTwentyDelta", E11["q4_damaged_2400_trn12"]["rec"] - E11["q4_damaged_120_trn12"]["rec"])
e14 = P2["E14"]["rows"][1]
chk("patchTailX", e14["max_norm"] / e14["med_norm"])
chk("patchSpeedX", (P2["TIMING"]["forward_h_ms"] + P2["TIMING"]["logits_ms"])
    / P2["TIMING"]["step_cached_ms"], tol=0.06)

# ---------------------------------------------------------------- 9. law test counts
LAW = P4["E24_distilgpt2"]["law"]
chk("lawTestN", LAW["n_kept"])
chk("lawRowBig", LAW["rows_over_0p1"])
chk("lawCellN", LAW["n_cells"])

# ---------------------------------------------------------------- 10. coverage check
used = set()
tex = open(os.path.join(HERE, "paper", "paper.tex")).read()
used |= set(re.findall(r"\\([A-Z][A-Za-z]+)", tex))
for name in sorted(used):
    if name in ("Delta", "Rec", "Wd", "W", "E", "S", "Sigma", "Rightarrow"):
        continue
    if name not in M:
        FAIL.append((name, "used in paper but not defined", ""))

print(f"macros in numbers.tex: {len(M)}")
print(f"checks failed: {len(FAIL)}")
for f in FAIL:
    print("  MISMATCH", *f)
sys.exit(1 if FAIL else 0)
