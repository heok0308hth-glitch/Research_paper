"""verify_numbers_v9.py -- re-derive every v9 number from the raw files, by definition.

The rule is the one v6 taught: a check that reads the same field name as the generator
can agree with a wrong name. So every quantity is recomputed from the arrays or rows it
is *defined* on, and the definition is printed with the result.

What this adds over verify_numbers_v7.py:
  * the middle regime from the five streams that exist (v7's macro came from two);
  * the cross-model rank correlation with average ranks for ties;
  * int8 against fp32 per operator, from results/v8/ (the v7 text had no measurement)
    and, in v9, the CE gap beside the recovery gap (CertDCEMax);
  * the held-out law over the rows of the table it cites, and in v9 the INT3 wound
    sizes and the best ratio on the largest of them;
  * the gate's largest seed-to-seed SD, the KV4 three-seed wound, and the patch range.

  python3 verify_numbers_v9.py
"""
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
V3, V5, V6, V7, V8 = (os.path.join(RES, d) for d in ("v3", "v5", "v6", "v7", "v8"))
NUM = os.path.join(HERE, "paper", "numbers.tex")
PAPER = os.path.join(HERE, "paper")

M = {}
for line in open(NUM):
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


def avgrank(v):
    v = np.asarray(v, float)
    o = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), float)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]:
            j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def spear(x, y):
    return float(np.corrcoef(avgrank(x), avgrank(y))[0, 1])


def pear(x, y):
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


print("== the middle regime: five streams, not two")
MID = {}
for path in (os.path.join(V3, "E21_distilgpt2_mid_s0.json"),
             os.path.join(V3, "E21_distilgpt2_mid_s1.json"),
             os.path.join(V5, "mid_s2.json"), os.path.join(V5, "mid_s3.json"),
             os.path.join(V5, "mid_s4.json")):
    d = jl(path)
    for arm, runs in d["arms"].items():
        for r in runs:
            MID.setdefault(arm, {})[r["stream"]] = r["summary"]
raw_d = float(np.mean([s["damaged"] for s in MID["raw"].values()]))
ref_d = float(np.mean([s["damaged"] for s in MID["healthy"].values()]))
fl_d = float(np.mean([s["damaged"] for s in MID["cusum_flush"].values()]))
diffs = [MID["cusum_flush"][s]["damaged"] - MID["raw"][s]["damaged"] for s in sorted(MID["raw"])]
chk("MidN", len(MID["raw"]), macro("MidN"), 0)
chk("MidRefDam", round(ref_d, 2), macro("MidRefDam"), 0.006, "<- mean damaged CE, arm healthy")
chk("MidRawDam", round(raw_d, 2), macro("MidRawDam"), 0.006, "<- mean damaged CE, arm raw")
chk("MidShift", round(raw_d - ref_d, 2), macro("MidShift"), 0.006, "<- raw-ref")
chk("MidPainOn", round(100 * np.mean([s["on_frac"] for s in MID["heal"].values()]), 0),
    macro("MidPainOn"), 0.5, "<- mean on_frac, arm heal")
chk("MidCusumOn", round(100 * np.mean([s["on_frac"] for s in MID["cusum"].values()]), 0),
    macro("MidCusumOn"), 0.5, "<- mean on_frac, arm cusum")
chk("MidCusumFlushDam", round(fl_d, 2), macro("MidCusumFlushDam"), 0.006)
chk("MidFlush", round(float(np.mean(diffs)), 2), macro("MidFlush"), 0.006,
    "<- per-stream cusum_flush-raw on the damaged phase")
chk("MidFlushSd", round(float(np.std(diffs, ddof=1)), 2), macro("MidFlushSd"), 0.006)
chk("MidFlushAbs", round(abs(float(np.mean(diffs))), 2), macro("MidFlushAbs"), 0.006)

print("== online arms: the patch's own share, stream by stream")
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


cat = uniq(P4["E21_distilgpt2_cat"])
shares = [last8(r, "ce") - last8(r, "ce_m") for r in cat["heal_flush"]]
chk("onCatPatchShare", round(float(np.mean(shares)), 2), macro("onCatPatchShare"), 0.006,
    "<- mean over streams of last8(ce)-last8(ce_m)")
chk("onCatPatchShareSd", round(float(np.std(shares, ddof=1)), 2), macro("onCatPatchShareSd"), 0.006)
chk("onCatPatchShareN", len(shares), macro("onCatPatchShareN"), 0)
chk("onCatPatchShareHelp", sum(1 for x in shares if x < 0), macro("onCatPatchShareHelp"), 0,
    "<- streams on which the patch lowers the CE")
for tag, key, mname in (("Smo", "E21_smollm2_cat", "SmoFlushModelLast"),
                        ("Gpt", "E21_gpt2_cat", "GptFlushModelLast"),
                        ("Cat", "E21_distilgpt2_cat", "onCatFlushModelLast")):
    d = uniq(P4[key])
    v = [last8(r, "ce_m") for r in d["heal_flush"]]
    chk(mname, round(float(np.mean(v)), 2), macro(mname), 0.006,
        "<- mean over streams of CE_m on the last 8 damaged chunks")
    sh = [last8(r, "ce") - last8(r, "ce_m") for r in d["heal_flush"]]
    chk(mname.replace("FlushModelLast", "PatchShare"), round(float(np.mean(sh)), 2),
        macro(mname.replace("FlushModelLast", "PatchShare")), 0.006,
        "<- applied minus CE_m, per stream")

print("== twenty streams: the healthy reference's own drift")
EC = jl(os.path.join(V7, "ec_cat20.json"))
st = {}
for arm, runs in EC["arms"].items():
    for r in runs:
        st.setdefault(r["stream"], {})[arm] = r
dr = [a["healthy"]["summary"]["last8"] - a["healthy"]["summary"]["first4"] for a in st.values()
      if "healthy" in a]
chk("CatRefTwentyM", round(float(np.mean(dr)), 2), macro("CatRefTwentyM"), 0.006,
    "<- healthy last8-first4, 20 streams")
chk("CatRefTwentySd", round(float(np.std(dr, ddof=1)), 2), macro("CatRefTwentySd"), 0.006,
    "<- the same SD")
dd = [a["raw"]["summary"]["last8"] - a["raw"]["summary"]["first4"]
      - (a["raw_nocache"]["summary"]["last8"] - a["raw_nocache"]["summary"]["first4"])
      for a in st.values() if "raw" in a and "raw_nocache" in a]
pos = sum(1 for x in dd if x > 0)
n = len(dd)
k = min(pos, n - pos)
p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
chk("CatPairTwentyMu", round(float(np.mean(dd)), 2), macro("CatPairTwentyMu"), 0.006)
chk("CatPairTwentyN", n, macro("CatPairTwentyN"), 0)
chk("CatPairTwentyPos", pos, macro("CatPairTwentyPos"), 0)
chk("CatPairTwentyP", float(f"{p:.1e}"), float(macro("CatPairTwentyP")), 1e-9)

print("== seeded cells: KV4, the gate's SD, the patch range, the activation increment")
kv4 = [jl(os.path.join(V3, f"E22s_distilgpt2_s{s}_kv4_patch.json"))["dCE"] for s in (0, 1, 2)]
chk("KvFourDceThreeMu", round(float(np.mean(kv4)), 3), macro("KvFourDceThreeMu"), 0.0005,
    "<- mean dCE over the three seeds")
chk("KvFourDceThreeSd", round(float(np.std(kv4, ddof=1)), 3), macro("KvFourDceThreeSd"), 0.0005)

G = [jl(os.path.join(V5, f"gate_trn12_s{s}_{st_}.json"))
     for s in (0, 1, 2) for st_ in ("healthy", "damaged")]
sds = []
for stt in ("healthy", "damaged"):
    rows = [g for g in G if g["state"] == stt]
    for gname in ("none", "pain", "benefit", "pain+benefit", "cusum+benefit"):
        for dom in ("smith", "alice"):
            xs = [g["gates"][gname][dom]["d_vs_model"] for g in rows]
            sds.append(float(np.std(xs, ddof=1)))
chk("GateMaxSd", round(max(sds), 2), macro("GateMaxSd"), 0.005,
    "<- largest seed-to-seed SD over the 20 cells")
chk("GateCellsN", len(sds), macro("GateCellsN"), 0)

S = {}
for fn in os.listdir(V3):
    if fn.startswith("E22s_distilgpt2_") and fn.endswith(".json"):
        d = jl(os.path.join(V3, fn))
        S.setdefault(d["dmg"], []).append(d)
pt = float(np.mean([r["dCE"] for r in S["w4a4_pt"]]))
wa = float(np.mean([r["dCE"] for r in S["w4a4"]]))
chk("WfourAfourPtIncSeed", round(pt - wa, 2), macro("WfourAfourPtIncSeed"), 0.006,
    "<- mean dCE(w4a4+per-tensor A) - mean dCE(W4A4)")
recs = {}
for dmg in ("w4a4", "w4a4_pt", "w3a4", "w3g32", "w4a4_ln4", "w4a4_kv4"):
    xs = [jl(os.path.join(V5, f"patch_trn12_{dmg}_s{s}.json"))["heals"]["patch"]["rec"]
          for s in (0, 1, 2)]
    recs[dmg] = float(np.mean(xs))
chk("PatchRangeLo", round(min(recs.values()), 2), macro("PatchRangeLo"), 0.005,
    "<- lowest row mean of the 12-window patch column")
chk("PatchRangeHi", round(max(recs.values()), 2), macro("PatchRangeHi"), 0.005)

print("== nine pairs: harm at the 0.02-nat threshold, and average-rank Spearman")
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
                              it=r["in_topk"], itC=r["in_topk_C"]))
            if dmg == "w4" and model == "30" and op == "topk":
                chk("  30L-W4 rec[topk] stored vs recomputed", round(a["rec"], 6),
                    round(rec, 6), 1e-9, "<- the JSON's rec must equal the CE definition")
for op in ("topk", "proj", "white"):
    got = sum(1 for q in PAIRS if q["op"] == op and q["d"] > 0.02)
    chk("OpHarm" + {"topk": "Topk", "proj": "Proj", "white": "White"}[op], got,
        macro("OpHarm" + {"topk": "Topk", "proj": "Proj", "white": "White"}[op]), 0,
        "<- pairs whose healed CE is worse than the wound by more than 0.02")
chk("OpHarmThreshold", 0.02, float(macro("OpHarmThreshold")), 1e-9)
for op, nm in (("topk", "Topk"), ("proj", "Proj"), ("white", "White")):
    ps = [q for q in PAIRS if q["op"] == op]
    chk("XModelRho" + nm, round(spear([q["it"] for q in ps], [q["rec"] for q in ps]), 2),
        macro("XModelRho" + nm), 0.005, "<- Spearman on in_topk, average ranks")
    chk("XModelRhoC" + nm, round(spear([q["itC"] for q in ps], [q["rec"] for q in ps]), 2),
        macro("XModelRhoC" + nm), 0.005, "<- Spearman on in_topk_C, average ranks")

print("== the 84-repair ledger")
LED = jl(os.path.join(V7, "ea_ledger84_distilgpt2.json"))["rows"]
SET = ("ablate", "gain50", "q4", "q4sat", "spec_dir", "spec_gain")
LR = [dict(it=x["in_topk"], itC=x["in_topk_C"], **{op: x[op]["rec"] for op in ("topk", "proj", "white")})
      for r in LED.values() if r["dmg"] in SET for x in r["items"]]
chk("LedgerRepairs", len(LR), macro("LedgerRepairs"), 0)
for op, nm in (("topk", "Topk"), ("proj", "Proj"), ("white", "White")):
    m = [i for i, q in enumerate(LR) if q[op] is not None]
    chk("LedgerR" + nm, round(pear([LR[i]["it"] for i in m], [LR[i][op] for i in m]), 3),
        macro("LedgerR" + nm), 0.001, f"<- Pearson(in_topk, rec_{op})")

print("== int8 against fp32, per operator, from results/v8")
CERT = {}
for mname in ("distilgpt2", "gpt2", "smollm2"):
    CERT[mname] = jl(os.path.join(V8, f"ea_fp32_vs_int8_{mname}.json"))
arms = [(mm, dmg, op, r["arms"][op]) for mm, dd in CERT.items() for dmg, r in dd["rows"].items()
        for op in ("topk", "proj", "white")]
for mm, dd in CERT.items():
    for dmg, r in dd["rows"].items():
        for op in ("topk", "proj", "white"):
            a = r["arms"][op]
            for mode in ("int8", "fp32"):
                rec = (r["ce_dmg"] - a[mode]["ce"]) / (r["ce_dmg"] - dd["clean"])
                chk(f"  rec[{mm}/{dmg}/{op}/{mode}] stored vs CE definition",
                    round(a[mode]["rec"], 6), round(rec, 6), 1e-9)
chk("CertArmsN", len(arms), macro("CertArmsN"), 0)
chk("CertDiffAllMax", round(max(abs(a[3]["diff"]) for a in arms), 2), macro("CertDiffAllMax"), 0.006,
    "<- max |rec(int8)-rec(fp32)|")
chk("CertDCEMax", round(max(abs(a[3]["int8"]["ce"] - a[3]["fp32"]["ce"]) for a in arms), 2),
    macro("CertDCEMax"), 0.006, "<- max |CE(int8)-CE(fp32)|, the CE behind the recovery gap")
r30 = CERT["smollm2"]["rows"]["w4"]["arms"]
chk("CertTopkFp", round(r30["topk"]["fp32"]["rec"], 3), macro("CertTopkFp"), 0.001,
    "<- 30L W4 swap, fp32 certificate")
chk("CertTopkInt", round(r30["topk"]["int8"]["rec"], 3), macro("CertTopkInt"), 0.001)
r12 = CERT["gpt2"]["rows"]["w4"]["arms"]["topk"]
chk("CertTwelveWfourFp", round(r12["fp32"]["rec"], 3), macro("CertTwelveWfourFp"), 0.001)

print("== the held-out table and the law it carries")
H = jl(os.path.join(V7, "ea_heldout12_distilgpt2.json"))
sel = [r for r in H["rows"].values() if r["ce_dmg"] - H["clean"] >= 0.10]
chk("LawHeldN", len(sel), macro("LawHeldN"), 0, "<- rows of Table 3 with dCE >= 0.1")
chk("LawHeldRho", round(spear([[x for x in r["items"] if x["K"] == 64][0]["in_topk"] for r in sel],
                              [[x for x in r["items"] if x["K"] == 256][0]["topk"]["rec"] for r in sel]), 2),
    macro("LawHeldRho"), 0.005, "<- Spearman(in_topk(64), rec256), average ranks")
gain = [r for r in H["rows"].values() if r["dmg"] == "gaink4"]
gd = [r["ce_dmg"] - H["clean"] for r in gain]
gr = [x[op]["rec"] for r in gain for x in r["items"] if x["K"] == 256
      for op in ("topk", "proj", "white") if x[op]["rec"] is not None]
chk("HeldGainLo", round(min(gd), 2), macro("HeldGainLo"), 0.005, "<- smallest pure gain wound")
chk("HeldGainHi", round(max(gd), 2), macro("HeldGainHi"), 0.005)
chk("HeldGainRecLo", round(min(gr), 2), macro("HeldGainRecLo"), 0.005)
chk("HeldGainRecHi", round(max(gr), 2), macro("HeldGainRecHi"), 0.005)
i3 = [r for r in H["rows"].values() if r["dmg"] == "int3_g32"]
ir = [x[op]["rec"] for r in i3 for x in r["items"] if x["K"] == 256
      for op in ("topk", "proj", "white") if x[op]["rec"] is not None]
chk("HeldIntThreeLo", round(min(ir), 2), macro("HeldIntThreeLo"), 0.005)
chk("HeldIntThreeHi", round(max(ir), 2), macro("HeldIntThreeHi"), 0.005)
chk("HeldIntThreeNeg", sum(1 for x in ir if x < 0), macro("HeldIntThreeNeg"), 0)
chk("HeldIntThreeN", len(ir), macro("HeldIntThreeN"), 0)
iw = [r["ce_dmg"] - H["clean"] for r in i3]
chk("HeldIntThreeWoundLo", round(min(iw), 2), macro("HeldIntThreeWoundLo"), 0.005,
    "<- smallest INT3 wound (dCE) of the three parts")
chk("HeldIntThreeWoundHi", round(max(iw), 2), macro("HeldIntThreeWoundHi"), 0.005)
big = max(i3, key=lambda r: r["ce_dmg"] - H["clean"])
chk("HeldIntThreeBestMax", round(max(x[op]["rec"] for x in big["items"] if x["K"] == 256
                                  for op in ("topk", "proj", "white")), 2),
    macro("HeldIntThreeBestMax"), 0.005,
    "<- best operator on the INT3 part above 0.1 nats (%s)" % big["comp"])

print("== 7B: recovery recomputed from CE, and the setpoint cell")
S7 = jl(os.path.join(V6, "01_paper0_heal.json"))
clean, w4 = S7["clean"]["ce_smith"], S7["w4a4"]["ce_smith"]
pat = S7["w4a4"]["patch"]["ce_smith"]
chk("SevenPatchCost", round(pat - w4, 3), macro("SevenPatchCost"), 0.001,
    "<- patch CE minus the W4A4 CE it was meant to heal")
chk("SevenLnRecovered", round((S7["ln4"]["ce_smith"] - S7["ln4"]["heal"]["ce_smith"]) /
                              max(1e-9, S7["ln4"]["ce_smith"] - w4), 3),
    macro("SevenLnRecovered"), 0.001, "<- share of the norm wound the setpoint restores")
chk("SevenWfourAfourDce", round(w4 - clean, 2), macro("SevenWfourAfourDce"), 0.005,
    "<- the + setpoint row's dCE: the W4A4 CE it lands on")

print("== the editable steps, and the patch's tail")
e120 = jl(os.path.join(RES, "E11_q4_damaged_120_trn12.json"))
e2400 = jl(os.path.join(RES, "E11_q4_damaged_2400_trn12.json"))
chk("stepsTwentyDelta", round(e2400["rec"] - e120["rec"], 3), macro("stepsTwentyDelta"), 0.001,
    "<- rec(2400 steps) - rec(120 steps)")
tail = jl(os.path.join(RES, "pilot02_bio.json"))["E14"]["rows"][1]
chk("patchTailX", round(tail["max_norm"] / tail["med_norm"], 2), macro("patchTailX"), 0.005)

print("== the built paper")
pdf = next((os.path.join(PAPER, n) for n in ("paper_v9.pdf", "paper.pdf")
            if os.path.exists(os.path.join(PAPER, n))), os.path.join(PAPER, "paper_v9.pdf"))
if os.path.exists(pdf):
    import pymupdf
    doc = pymupdf.open(pdf)
    body = None
    for i, page in enumerate(doc):
        if "Conclusion" in page.get_text():
            body = i + 1
    chk("body pages (Conclusion must be on page 8)", body, 8, 0,
        "<- ICML limit: 8 pages of body")
    chk("total pages", doc.page_count, 12, 0)
    txt = " ".join(p.get_text() for p in doc)
    chk("undefined references in the PDF", txt.count("??"), 0, 0)
    log = os.path.join(PAPER, "paper_v9.log")
    if not os.path.exists(log):
        log = os.path.join(PAPER, "paper.log")
    if os.path.exists(log):
        over = open(log, encoding="utf-8", errors="ignore").read().count("Overfull")
        chk("Overfull boxes in the log", over, 0, 0)
else:
    print("  (paper_v9.pdf not built yet; skipped the build checks)")

print()
print(f"checked {N[0]} quantities, mismatches {len(BAD)}")
for b in BAD:
    print("  MISMATCH", b)
sys.exit(1 if BAD else 0)
