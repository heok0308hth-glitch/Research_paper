"""verify_numbers_v5.py -- independent re-derivation of the numbers v5 changed.

Like verify_numbers_v3.py this does not import the generator; it re-reads the raw
JSON with its own code and compares with paper/numbers.tex.  It also checks that
every macro the paper uses is defined.

  python3 verify_numbers_v5.py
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
V5 = os.path.join(RES, "v5")
NUM = os.path.join(HERE, "paper", "numbers.tex")
TEX = os.path.join(HERE, "paper", "paper_v5.tex")

M = {}
for line in open(NUM):
    m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", line.strip())
    if m:
        M[m.group(1)] = m.group(2)

P4 = json.load(open(os.path.join(RES, "pilot04_bio.json")))
FAIL = []


def chk(name, value, tol=0.006):
    if name not in M:
        FAIL.append((name, "missing", value))
        return
    got = float(M[name])
    if abs(got - float(value)) > tol:
        FAIL.append((name, got, value))


def ms(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)), (float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0), len(xs)


# ---- 1. table 1: patch on 12 training windows, three seeds
for d, mu, sd in (("w4a4", "WfourAfourPaMu", "WfourAfourPaSd"),
                  ("w3a4", "WthreeAfourPaMu", "WthreeAfourPaSd"),
                  ("w4a4_ln4", "WfourAfourLnPaMu", "WfourAfourLnPaSd"),
                  ("w3g32", "WthreeGthreeTwoPaMu", "WthreeGthreeTwoPaSd"),
                  ("w4a4_kv4", "WfourAfourKvPaMu", "WfourAfourKvPaSd")):
    recs = []
    for s in (0, 1, 2):
        p = os.path.join(V5, f"patch_trn12_{d}_s{s}.json")
        recs.append(json.load(open(p))["heals"]["patch"]["rec"])
    m, s_, n = ms(recs)
    chk(mu, m)
    chk(sd, s_)

# ---- 2. the 6-window patch (the number the earlier round reported)
six = [json.load(open(os.path.join(V3, f"E22s_distilgpt2_s{s}_w4a4_patch.json")))
       ["heals"]["patch"]["rec"] for s in (0, 1, 2)]
m6, s6, _ = ms(six)
chk("PaTrnSixMu", m6)
chk("PaTrnSixSd", s6)
chk("WfourAfourPaSeedZero", six[0])
tw = [json.load(open(os.path.join(V5, f"patch_trn12_w4a4_s{s}.json")))
      ["heals"]["patch"]["rec"] for s in (0, 1, 2)]
chk("PaTrnTwelveMu", ms(tw)[0])

# ---- 3. patch determinism: the three repeats are the same number
rep = json.load(open(os.path.join(V5, "patchrep.json")))
singles = [f["rec16"] for f in rep["single6"]]
chk("PaRepeatN", len(singles), tol=0)
chk("PaRepeatSd", float(np.std(singles)), tol=1e-3)

# ---- 4. blueprint alone vs after the setpoints on the norm row
bp = [json.load(open(os.path.join(V5, f"bp_w4a4_ln4_s{s}.json")))["heals"]["bp256"]["rec"]
      for s in (0, 1, 2)]
chk("LnBpOnlyMu", ms(bp)[0])
chk("LnBpOnlySd", ms(bp)[1], tol=0.01)
inc = []
for s in (0, 1, 2):
    d = json.load(open(os.path.join(V3, f"E22s_distilgpt2_s{s}_w4a4_ln4_lnbp.json")))
    inc.append(d["heals"]["bp256"]["rec"] - d["heals"]["ln"]["rec"])
chk("LnBpAloneMu", ms(inc)[0])
chk("LnBpAloneSd", ms(inc)[1], tol=0.01)

# ---- 5. drift: per-stream paired difference and sign test
by = {}
for arm, runs in P4["E21_distilgpt2_cat"]["arms"].items():
    for r in runs:
        by.setdefault(r["stream"], {})[arm] = r["summary"]
diffs = []
for si, a in by.items():
    diffs.append((a["raw"]["last8"] - a["raw"]["first4"])
                 - (a["raw_nocache"]["last8"] - a["raw_nocache"]["first4"]))
chk("CatDriftPairMu", np.mean(diffs), tol=0.01)
chk("CatDriftPairSd", np.std(diffs, ddof=1), tol=0.01)
chk("CatDriftPairPos", sum(1 for x in diffs if x > 0), tol=0)
chk("CatDriftPairP", 0.0625, tol=0.001)

# ---- 6. domain switch over five streams (gated patch against the same model)
xs = []
for arm_runs in [P4["E21_distilgpt2_cat"]["arms"]["heal"]]:
    for r in arm_runs:
        xs.append(r["summary"]["switch"] - r["summary"]["switch_model"])
chk("SwitchDisHealMu", np.mean(xs), tol=0.01)
chk("SwitchDisHealSd", np.std(xs, ddof=1), tol=0.01)

# ---- 7. CUSUM alarm fraction on the 30-layer realistic wound
alc, alr = [], []
for arm, acc in (("cusum", alc), ("healthy", alr)):
    byst = {}
    for r in P4["E21_smollm2_real"]["arms"][arm]:
        byst[r["stream"]] = r
    for si, r in byst.items():
        dm = [x for x in r["rows"] if x.get("phase") == "damaged"]
        acc.append(np.mean([1.0 if x.get("pain_cusum") else 0.0 for x in dm]))
chk("RealSmoCusumAlarm", np.mean(alc) * 100, tol=0.6)
chk("RealSmoCusumAlarmRef", np.mean(alr) * 100, tol=0.6)

# ---- 8. the surgery and the weights
W = json.load(open(os.path.join(V5, "e23_weight_smollm2.json")))["rows"]["w4_f2"]
chk("SmolFtwoDwInt", W["mean"]["dw_int8"], tol=0.06)
chk("SmolFtwoDwdInt", W["mean"]["dwd_int8"], tol=0.06)
chk("SmolFtwoRot", W["mean"]["rot"], tol=0.001)
chk("SmolWfourFtwoBpFp", W["heals"]["fp32"]["dCE"], tol=0.006)
chk("SmolWfourFtwoDCE", W["dCE"], tol=0.006)

# ---- 9. gate table is the 12-window protocol
G = {}
for f in glob.glob(os.path.join(V5, "gate_trn12_*.json")):
    d = json.load(open(f))
    G.setdefault(d["state"], []).append(d)
chk("gatehNoneSmith", ms([r["gates"]["none"]["smith"]["d_vs_model"] for r in G["healthy"]])[0])
chk("gatehNoneAlice", ms([r["gates"]["none"]["alice"]["d_vs_model"] for r in G["healthy"]])[0])
chk("gatedBothSmith", ms([r["gates"]["pain+benefit"]["smith"]["d_vs_model"]
                          for r in G["damaged"]])[0])
chk("gatedNoneSmith", ms([r["gates"]["none"]["smith"]["d_vs_model"] for r in G["damaged"]])[0])

# ---- 10. coverage: every macro the paper uses is defined
tex = open(TEX).read()
used = set(re.findall(r"\\([A-Z][A-Za-z]+)", tex))
skip = {"Delta", "Rec", "Wd", "W", "E", "S", "Sigma", "Rightarrow", "Theta"}
for name in sorted(used - skip):
    if name not in M:
        FAIL.append((name, "used in paper but not defined", ""))

print(f"macros in numbers.tex: {len(M)}")
print(f"checks failed: {len(FAIL)}")
for f in FAIL:
    print("  MISMATCH", *f)
sys.exit(1 if FAIL else 0)
