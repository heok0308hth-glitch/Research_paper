"""verify_numbers_v7.py -- re-derive the v7 numbers from the raw files, by definition.

The v6 failure this guards against was not a typo but a *wrong name*: the E23 macros
read `dwd_int8` (distance to the damaged matrix) where the text said distance to the
clean one, and generator and checker both read the same field. So every check here
recomputes the quantity from the arrays it is defined on and reports the definition,
not the field name.

  python verify_numbers_v7.py
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
V5, V6, V7 = (os.path.join(RES, d) for d in ("v5", "v6", "v7"))
NUM = os.path.join(HERE, "paper", "numbers.tex")

M = {}
for line in open(NUM):
    import re
    m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}", line.strip())
    if m:
        M[m.group(1)] = m.group(2)

BAD = []
N = [0]


def chk(name, got, want, tol=5e-4, note=""):
    N[0] += 1
    try:
        g, w = float(got), float(want)
    except Exception:
        g, w = got, want
    ok = (abs(g - w) <= tol) if isinstance(g, float) or isinstance(w, float) else (g == w)
    if not ok:
        BAD.append((name, got, want, note))
    print(("  ok  " if ok else "  FAIL") + f" {name}: recomputed {got} | paper {want} {note}")


def macro(name):
    return M.get(name)


def jl(p):
    with open(p) as f:
        return json.load(f)


print("== E23 weight audit (definition: mean over the 30 blocks)")
E23 = jl(os.path.join(V5, "e23_weight_smollm2.json"))["rows"]["w4_f2"]
en = np.array([l["e_norm"] for l in E23["layers"]])          # ||W~ - W||
dw = np.array([l["dw_fp32"] for l in E23["layers"]])         # ||W' - W||
dwd = np.array([l["dwd_fp32"] for l in E23["layers"]])       # ||W' - W~||
chk("SmolFtwoENorm", round(float(en.mean()), 1), macro("SmolFtwoENorm"), 0.051,
    "<- ||W~-W|| before surgery")
chk("SmolFtwoDwInt", round(float(dw.mean()), 1), macro("SmolFtwoDwInt"), 0.051,
    "<- ||W'-W|| after surgery (clean reference)")
chk("SmolFtwoWeightRisePct", round(100 * (dw.mean() / en.mean() - 1), 1),
    macro("SmolFtwoWeightRisePct"), 0.051, "<- 100*(dw/e - 1)")
chk("SmolFtwoWorseN", int((dw > en).sum()), macro("SmolFtwoWorseN"), 0)
assert (dw > en).all(), "the audit must worsen in every block"
chk("SmolFtwoDwdInt(still the distance to the damaged matrix)",
    round(float(dwd.mean()), 1), macro("SmolFtwoDwdInt"), 0.051)

print("== E-A nine pairs (definition: rec = (CE_dmg - CE_heal)/(CE_dmg - CE_clean))")
PAIRS = []
for model, key in (("6", "ea_pairs9_distilgpt2"), ("12", "ea_pairs9_gpt2"),
                   ("30", "ea_pairs9_smollm2")):
    d = jl(os.path.join(V7, key + ".json"))
    for dmg, r in d["rows"].items():
        for op in ("topk", "proj", "white"):
            a = r["arms"][op]
            if a.get("ce") is None:
                continue
            rec = (r["ce_dmg"] - a["ce"]) / (r["ce_dmg"] - d["clean"])
            PAIRS.append(dict(model=model, dmg=dmg, op=op, rec=rec, d=a["dCE"],
                              it=r["in_topk"], itC=r["in_topk_C"],
                              ident=r["arms"]["proj"].get("identity_maxrel"),
                              out=a.get("out_err_ratio")))
            if dmg == "w4" and model == "30":
                chk(f"  30L-W4 rec[{op}] stored vs recomputed",
                    round(a["rec"], 6), round(rec, 6), 1e-9,
                    "<- the JSON's rec must equal the CE definition")
harm = {op: sum(1 for p in PAIRS if p["op"] == op and p["d"] > 0.02)
        for op in ("topk", "proj", "white")}
chk("OpHarmTopk", harm["topk"], macro("OpHarmTopk"), 0)
chk("OpHarmProj", harm["proj"], macro("OpHarmProj"), 0)
chk("OpHarmWhite", harm["white"], macro("OpHarmWhite"), 0)
worst = {op: max(p["d"] for p in PAIRS if p["op"] == op) for op in ("topk", "proj", "white")}
chk("TopkWorstDCE", round(worst["topk"], 3), macro("TopkWorstDCE"), 0.001)
chk("ProjWorstDCE", round(worst["proj"], 3), macro("ProjWorstDCE"), 0.001)
chk("SmoWfourBpMu (30L W4, swap)", round([p["rec"] for p in PAIRS
                                          if p["model"] == "30" and p["dmg"] == "w4"
                                          and p["op"] == "topk"][0], 3),
    macro("SmoWfourBpMu"), 0.001)
chk("SmoWfourOpProj (30L W4, block replacement)", round([p["rec"] for p in PAIRS
                                                        if p["model"] == "30" and p["dmg"] == "w4"
                                                        and p["op"] == "proj"][0], 3),
    macro("SmoWfourOpProj"), 0.001)
ident = max(p["ident"] for p in PAIRS if p["ident"] is not None)
chk("OpIdentMax", round(ident, 4), float(macro("OpIdentMax")), 5e-4,
    "<- measured max | ||W'-W|| / (||E||sqrt(1-in_topk)) - 1 |")
ratio = [p["out"] for p in PAIRS if p["model"] == "30" and p["dmg"] == "w4" and p["op"] == "topk"][0]
chk("SmoWfourOutTopk", round(ratio, 1), macro("SmoWfourOutTopk"), 0.051)

print("== the 84-repair ledger (definition: Pearson over (in_topk, rec) pairs)")
LED = jl(os.path.join(V7, "ea_ledger84_distilgpt2.json"))["rows"]
PAPER = ("ablate", "gain50", "q4", "q4sat", "spec_dir", "spec_gain")
rows = [dict(it=x["in_topk"], itC=x["in_topk_C"], **{op: x[op]["rec"] for op in
                                                   ("topk", "proj", "white")})
        for r in LED.values() if r["dmg"] in PAPER for x in r["items"]]
chk("LedgerRepairs", len(rows), macro("LedgerRepairs"), 0)
for op, name in (("topk", "LedgerRTopk"), ("proj", "LedgerRProj"), ("white", "LedgerRWhite")):
    m = [i for i, r in enumerate(rows) if r[op] is not None]
    r_ = float(np.corrcoef([rows[i]["it"] for i in m], [rows[i][op] for i in m])[0, 1])
    chk(name, round(r_, 3), macro(name), 0.001, f"<- Pearson(in_topk, rec_{op}) over the repairs")
    r_c = float(np.corrcoef([rows[i]["itC"] for i in m], [rows[i][op] for i in m])[0, 1])
    chk(name.replace("LedgerR", "LedgerRC"), round(r_c, 3), macro(name.replace("LedgerR", "LedgerRC")), 0.001)

print("== cross-model Spearman (definition: rank correlation over the 9 pairs)")
def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


for op, name in (("topk", "XModelRhoTopk"), ("proj", "XModelRhoProj"), ("white", "XModelRhoWhite")):
    ps = [p for p in PAIRS if p["op"] == op]
    chk(name, round(spearman([p["it"] for p in ps], [p["rec"] for p in ps]), 2),
        macro(name), 0.005)
for op, name in (("topk", "XModelRhoCTopk"), ("proj", "XModelRhoCProj"), ("white", "XModelRhoCWhite")):
    ps = [p for p in PAIRS if p["op"] == op]
    chk(name, round(spearman([p["itC"] for p in ps], [p["rec"] for p in ps]), 2),
        macro(name), 0.005)

print("== online: the counterfactual column and the 20-stream drift")
P4 = jl(os.path.join(RES, "pilot04_bio.json"))


def uniq(d):
    out = {}
    for arm, runs in d["arms"].items():
        seen, keep = set(), []
        for r in runs:
            if r["stream"] in seen:
                continue
            seen.add(r["stream"])
            keep.append(r)
        out[arm] = keep
    return out


def last8(r, key):
    dm = [x for x in r["rows"] if x["phase"] == "damaged"]
    return float(np.mean([x[key] for x in dm[-8:]]))


for tag, key, mname in (("Smo", "E21_smollm2_cat", "SmoFlushModelLast"),
                        ("Gpt", "E21_gpt2_cat", "GptFlushModelLast"),
                        ("Cat", "E21_distilgpt2_cat", "onCatFlushModelLast")):
    d = uniq(P4[key])
    v = [last8(r, "ce_m") for r in d["heal_flush"]]
    chk(mname, round(float(np.mean(v)), 2), macro(mname), 0.006,
        "<- mean over streams of CE_m on the last 8 damaged chunks")
    sh = [last8(r, "ce") - last8(r, "ce_m") for r in d["heal_flush"]]
    chk(mname.replace("FlushModelLast", "PatchShare"),
        round(float(np.mean(sh)), 2), macro(mname.replace("FlushModelLast", "PatchShare")), 0.006,
        "<- applied CE minus CE_m, per stream")

EC = jl(os.path.join(V7, "ec_cat20.json"))
st = {}
for arm, runs in EC["arms"].items():
    for r in runs:
        st.setdefault(r["stream"], {})[arm] = r
diffs = []
for si, a in st.items():
    if "raw" in a and "raw_nocache" in a:
        dr = a["raw"]["summary"]["last8"] - a["raw"]["summary"]["first4"]
        dn = a["raw_nocache"]["summary"]["last8"] - a["raw_nocache"]["summary"]["first4"]
        diffs.append(dr - dn)
pos = sum(1 for x in diffs if x > 0)
n = len(diffs)
k = min(pos, n - pos)
p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
chk("CatPairTwentyN", n, macro("CatPairTwentyN"), 0)
chk("CatPairTwentyPos", pos, macro("CatPairTwentyPos"), 0)
chk("CatPairTwentyMu", round(float(np.mean(diffs)), 2), macro("CatPairTwentyMu"), 0.006,
    "<- per-stream paired drift difference")
chk("CatPairTwentyP", float(f"{p:.1e}"), float(macro("CatPairTwentyP")), 1e-6,
    "<- two-sided exact sign test")

print("== 7B: recovery recomputed from CE, not from the run's stored field")
S7 = jl(os.path.join(RES, "v6", "01_paper0_heal.json"))
clean = S7["clean"]["ce_smith"]
w4 = S7["w4a4"]["ce_smith"]
pat = S7["w4a4"]["patch"]["ce_smith"]
chk("SevenPatchCost", round(pat - w4, 3), macro("SevenPatchCost"), 0.001,
    "<- patch CE minus the W4A4 CE it was meant to heal")
chk("SevenPatchRecAbs", round(abs((w4 - pat) / (w4 - clean)), 3), macro("SevenPatchRecAbs"), 0.001,
    "<- recomputed from CE (the stored 'recovery' is the same expression)")
chk("SevenLnRecovered", round((S7['ln4']['ce_smith'] - S7['ln4']['heal']['ce_smith']) /
                              max(1e-9, S7['ln4']['ce_smith'] - w4), 3),
    macro("SevenLnRecovered"), 0.001,
    "<- share of the LN-only wound the setpoint restores")
chk("SevenLnBytesHalf", S7["ln4"]["ln"]["bytes_clean"], macro("SevenLnBytesHalf"), 0,
    "<- 204288 gains x 2 bytes (fp16)")

print()
print(f"checked {N[0]} quantities, mismatches {len(BAD)}")
for b in BAD:
    print("  MISMATCH", b)
sys.exit(1 if BAD else 0)
