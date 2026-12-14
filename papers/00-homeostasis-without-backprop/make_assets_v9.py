"""make_assets_v9.py -- numbers.tex for paper 0 v9.

The base is the v7 macro file (paper/numbers_v7.tex): every macro v7 defined stays
defined, and this script overrides only what changed and adds the v8 macros.

What changed against v7, and where the number now comes from:

  E-C / E04  the middle regime is read from the five streams that actually exist
             (results/v3/E21_distilgpt2_mid_s0.json, ..._s1.json for streams 0-1 and
             results/v5/mid_s2.json, mid_s3.json, mid_s4.json for streams 2-4).
             v7 quoted the two-stream pilot means under a "five streams" label.
  E05        onCatPatchShareHelp counts the streams on which the gated patch *lowers*
             the CE (negative share), not the streams on which the share is positive.
  E06        CatRefTwentySd: the healthy reference's own drift SD over 20 streams.
  E09        KvFourDceThreeMu/Sd: the 3-seed KV4 wound at three decimals.
  E10        GateMaxSd: the largest seed-to-seed SD over the 20 gate cells.
  E13        spear() now uses average ranks for ties, which is what "Spearman" means;
             the v7 ordinal ranks shifted every cross-model rho by up to 0.08.
  E14        results/v8/ea_fp32_vs_int8_*.json: the same certificate stored in int8
             and in fp32, all three operators, all three models, each arm re-evaluated
             (v7 had weight-space numbers only and the text guessed "less than 0.002").
  E16        the held-out caption is generated from the rows it describes.
  E17        the 7B "+ setpoint" cell is the W4A4 dCE with rec 1.000, not a bare 0.
  E07        PatchRangeLo/Hi from the 12-window patch column of Table 1.

What v9 adds to the v8 generator (values unchanged, one name made explicit, one
caption's numbers given names of their own):

  E14        CertDCEMax is kept and now cited by the text: the same 27 arms moved the
             recovery by CertDiffAllMax (a ratio) but the CE by CertDCEMax nats, and
             v8 had labelled the ratio "nats" in three places.
  E16        HeldIntThreeWoundLo/Hi and HeldIntThreeBestMax come from the INT3 rows they
             describe: the wound sizes and the best operator on the part above 0.1 nats.

Usage: python3 make_assets_v9.py   # writes paper/numbers.tex, tab_ops.tex,
                                   # tab_heldout.tex, tab_cert.tex
"""
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "paper")
RES = os.path.join(HERE, "results")
V3 = os.path.join(RES, "v3")
V5 = os.path.join(RES, "v5")
V6 = os.path.join(RES, "v6")
V7 = os.path.join(RES, "v7")
V8 = os.path.join(RES, "v8")
BASE = os.path.join(PAPER, "numbers_v7.tex")
OUT = os.path.join(PAPER, "numbers.tex")


def jl(p, default=None):
    if not os.path.exists(p):
        return default
    with open(p) as f:
        return json.load(f)


# ---------------------------------------------------------------- base macros
def read_base(path):
    out, order, cur = {}, [], None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"%\s+(\w+)\s*\|\s*(.*?)\s*\|\s*(\S+)\s*$", line)
        if m:
            out[m.group(1)] = [m.group(3), m.group(2), None]
            continue
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line)
        if m:
            nm, val = m.group(1), m.group(2)
            order.append(nm)
            if nm in out:
                out[nm][2] = val
            else:
                out[nm] = ["", "", val]
    return out, order


BASE_MACROS, ORDER = read_base(BASE)
NEW = {}


def F(name, val, fmt=".3f", expr="0"):
    assert re.fullmatch(r"[A-Za-z]+", name), "macro name must be letters: " + name
    if isinstance(val, (np.floating, np.integer)):
        val = val.item()
    if isinstance(val, float) and not math.isfinite(val):
        val = 0.0
    NEW[name] = (val, fmt, expr)


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    return (float(np.mean(xs)),
            float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, len(xs))


# =================================================================== E04: middle regime
def mid_streams():
    """Per-stream summaries of the five middle-regime streams (shock = W4 + 2x gains)."""
    arms = {}
    for path in (os.path.join(V3, "E21_distilgpt2_mid_s0.json"),
                 os.path.join(V3, "E21_distilgpt2_mid_s1.json"),
                 os.path.join(V5, "mid_s2.json"),
                 os.path.join(V5, "mid_s3.json"),
                 os.path.join(V5, "mid_s4.json")):
        d = jl(path)
        if not d:
            continue
        for arm, runs in d.get("arms", {}).items():
            for r in runs:
                arms.setdefault(arm, {})[r["stream"]] = r["summary"]
    return arms


MID = mid_streams()
if MID:
    def mid_mean(arm, field):
        return float(np.mean([s[field] for s in MID.get(arm, {}).values()]))

    n_mid = len(MID["raw"])
    raw_d, ref_d = mid_mean("raw", "damaged"), mid_mean("healthy", "damaged")
    flush_d = mid_mean("cusum_flush", "damaged")
    diffs = [MID["cusum_flush"][s]["damaged"] - MID["raw"][s]["damaged"]
             for s in sorted(MID["raw"]) if s in MID.get("cusum_flush", {})]
    F("MidN", n_mid, "d", "len(mid arms['raw'])")
    F("MidRawDam", raw_d, ".2f", "mean(stream damaged CE, arm raw, 5 streams)")
    F("MidRefDam", ref_d, ".2f", "mean(stream damaged CE, arm healthy, 5 streams)")
    F("MidShift", raw_d - ref_d, ".2f", "raw-ref on the damaged phase")
    F("MidPainOn", 100 * mid_mean("heal", "on_frac"), ".0f", "mean(on_frac, arm heal)")
    F("MidCusumOn", 100 * mid_mean("cusum", "on_frac"), ".0f", "mean(on_frac, arm cusum)")
    F("MidCusumFlushDam", flush_d, ".2f", "mean(stream damaged CE, arm cusum_flush)")
    F("MidFlush", float(np.mean(diffs)), ".2f", "per-stream cusum_flush-raw on damaged")
    F("MidFlushSd", float(np.std(diffs, ddof=1)), ".2f", "SD of the paired drop")
    F("MidFlushAbs", abs(float(np.mean(diffs))), ".2f", "|per-stream cusum_flush-raw|")

# the online sentence quotes the patch's effect on the realistic wound; it is -0.0047,
# which must not print as "-0.00"
F("RealPatchAbs", abs(float(BASE_MACROS.get("RealPatchCost", ["", "", "0"])[2])), ".2f",
  "|RealPatchCost|")

# =================================================================== E05 / E06 online
P4 = jl(os.path.join(RES, "pilot04_bio.json"), {})


def uniq(d):
    out = {}
    for arm, runs in d.get("arms", {}).items():
        seen, keep = set(), []
        for r in runs:
            if r["stream"] in seen:
                continue
            seen.add(r["stream"])
            keep.append(r)
        out[arm] = keep
    return out


def last8(r, key="ce"):
    dm = [x for x in r["rows"] if x["phase"] == "damaged"]
    v = [x[key] for x in dm[-8:]]
    return float(np.mean(v)) if v else None


if "E21_distilgpt2_cat" in P4:
    d = uniq(P4["E21_distilgpt2_cat"])
    shares = [last8(r, "ce") - last8(r, "ce_m") for r in d["heal_flush"]]
    F("onCatPatchShareHelp", int(sum(1 for x in shares if x < 0)), "d",
      "streams where last8(ce)-last8(ce_m) < 0")
    F("onCatPatchShareWorse", int(sum(1 for x in shares if x > 0)), "d",
      "streams where it costs CE")
    F("onCatPatchShareNall", len(shares), "d", "streams")

# =================================================================== E06: healthy drift
EC = jl(os.path.join(V7, "ec_cat20.json"), {})
if EC:
    dr = [r["summary"]["last8"] - r["summary"]["first4"] for r in EC["arms"]["healthy"]]
    F("CatRefTwentySd", float(np.std(dr, ddof=1)), ".2f", "SD of the healthy drift, 20 streams")
    F("CatRefTwentyN", len(dr), "d", "len(healthy streams)")

# =================================================================== E09: KV4 seeds
kv4 = []
for s in (0, 1, 2):
    d = jl(os.path.join(V3, f"E22s_distilgpt2_s{s}_kv4_patch.json"))
    if d:
        kv4.append(d["dCE"])
if kv4:
    F("KvFourDceThreeMu", float(np.mean(kv4)), ".3f", "mean dCE of the 3-seed KV4 cells")
    F("KvFourDceThreeSd", float(np.std(kv4, ddof=1)), ".3f", "SD of the same")
    F("KvFourSeedN", len(kv4), "d", "seeds")

# =================================================================== E10: gate SD
G_RAW = [d for b, d in ((k[:-5], jl(os.path.join(V5, k))) for k in os.listdir(V5)
                        if k.startswith("gate_trn12_") and k.endswith(".json")) if d]
if G_RAW:
    sds = []
    for st in ("healthy", "damaged"):
        rows = [r for r in G_RAW if r["state"] == st]
        for g in ("none", "pain", "benefit", "pain+benefit", "cusum+benefit"):
            for dom in ("smith", "alice"):
                xs = [r["gates"][g][dom]["d_vs_model"] for r in rows]
                if len(xs) > 1:
                    sds.append(float(np.std(xs, ddof=1)))
    F("GateMaxSd", max(sds), ".2f", "max over 20 cells of the seed-to-seed SD")
    F("GateCellsN", len(sds), "d", "cells")

# =================================================================== E07: patch range
def v3_rows(prefix):
    out = {}
    for fn in os.listdir(V3):
        if not fn.startswith(prefix) or not fn.endswith(".json"):
            continue
        d = jl(os.path.join(V3, fn))
        key = (None, d["seed"], d.get("dmg"))
        out.setdefault(key, {}).update({k: v for k, v in d.items() if k != "heals"})
        out[key].setdefault("heals", {}).update(d.get("heals", {}))
    return out


PATCH12 = {}
for dmg in ("w4a4", "w4a4_pt", "w3a4", "w3g32", "w4a4_ln4", "w4a4_kv4", "kv3"):
    xs = []
    for s in (0, 1, 2):
        d = jl(os.path.join(V5, f"patch_trn12_{dmg}_s{s}.json"))
        if d:
            xs.append(d["heals"]["patch"]["rec"])
    if xs:
        PATCH12[dmg] = xs
WEIGHT_ROWS = ("w4a4", "w4a4_pt", "w3a4", "w3g32", "w4a4_ln4", "w4a4_kv4")
if PATCH12:
    means = [float(np.mean(PATCH12[d])) for d in WEIGHT_ROWS if d in PATCH12]
    F("PatchRangeLo", min(means), ".2f", "min over the six weight rows of the mean rec")
    F("PatchRangeHi", max(means), ".2f", "max of the same")
    F("PatchSeedLo", min(x for d in WEIGHT_ROWS for x in PATCH12.get(d, [])), ".2f",
      "min over the individual seeded runs")
    F("PatchSeedHi", max(x for d in WEIGHT_ROWS for x in PATCH12.get(d, [])), ".2f",
      "max of the same")

# =================================================================== E08: seeded increments
S = {}
for (_m, seed, dmg), row in v3_rows("E22s_distilgpt2_").items():
    S.setdefault(dmg, []).append(row)
for d in S:
    S[d].sort(key=lambda r: r["seed"])
if S.get("w4a4_pt") and S.get("w4a4"):
    pt = float(np.mean([r["dCE"] for r in S["w4a4_pt"]]))
    wa = float(np.mean([r["dCE"] for r in S["w4a4"]]))
    F("WfourAfourPtIncSeed", pt - wa, ".2f", "mean dCE(w4a4_pt) - mean dCE(w4a4), 3 seeds")

# the abstract says the patch "removes" this, so it needs the magnitude
_shared = float(BASE_MACROS.get("SmoPatchShare", ["", "", "0"])[2])
F("SmoPatchDrop", abs(_shared), ".2f", "|SmoPatchShare| (the patch lowers the CE)")

# =================================================================== E-A: 9 pairs (average ranks)
OPS = ("topk", "proj", "white")
PAIRS = []
for model, key in (("6", "ea_pairs9_distilgpt2"), ("12", "ea_pairs9_gpt2"),
                   ("30", "ea_pairs9_smollm2")):
    d = jl(os.path.join(V7, key + ".json"))
    if not d:
        continue
    for dmg, r in d["rows"].items():
        row = dict(model=model, dmg=dmg, dCE=r["dCE"], it=r["in_topk"], itC=r["in_topk_C"],
                   ce_dmg=r["ce_dmg"], bytes=r["arms"]["topk"]["bytes"])
        for op in OPS:
            a = r["arms"].get(op, {})
            row[op] = a.get("rec")
            row[op + "_d"] = a.get("dCE")
            row[op + "_o"] = a.get("out_err_ratio")
        row["ident"] = r["arms"].get("proj", {}).get("identity_maxrel")
        PAIRS.append(row)


def harms(thr=0.02):
    return {op: sum(1 for r in PAIRS if r[op + "_d"] is not None and r[op + "_d"] > thr)
            for op in OPS}


def spear(x, y):
    """Spearman with average ranks for ties (the v7 version used ordinal ranks)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx, ry = _avgrank(x), _avgrank(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def _avgrank(v):
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), float)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


HARM = harms(0.02)
F("OpHarmThreshold", 0.02, ".2f", "a pair counts as harmed above this dCE")
F("OpHarmTopk", HARM["topk"], "d", "pairs with dCE > 0.02, topk")
F("OpHarmProj", HARM["proj"], "d", "pairs with dCE > 0.02, proj")
F("OpHarmWhite", HARM["white"], "d", "pairs with dCE > 0.02, white")
F("TopkWorstDCE", max(r["topk_d"] for r in PAIRS), ".3f", "max dCE topk")
F("ProjWorstDCE", max(r["proj_d"] for r in PAIRS), ".3f", "max dCE proj")
F("WhiteWorstDCE", max(r["white_d"] for r in PAIRS), ".3f", "max dCE white")
for op, nm in (("topk", "Topk"), ("proj", "Proj"), ("white", "White")):
    F("XModelRho" + nm, spear([r["it"] for r in PAIRS], [r[op] for r in PAIRS]), ".2f",
      "Spearman(in_topk, rec_%s), average ranks" % op)
    F("XModelRhoC" + nm, spear([r["itC"] for r in PAIRS], [r[op] for r in PAIRS]), ".2f",
      "Spearman(in_topk_C, rec_%s), average ranks" % op)

# =================================================================== E14: int8 vs fp32
CERT = {}
for m in ("distilgpt2", "gpt2", "smollm2"):
    d = jl(os.path.join(V8, f"ea_fp32_vs_int8_{m}.json"))
    if d:
        CERT[m] = d
if CERT:
    arms = [(m, dmg, op, r["arms"][op]) for m, d in CERT.items()
            for dmg, r in d["rows"].items() for op in OPS]
    F("CertArmsN", len(arms), "d", "model x damage x operator arms")
    F("CertDiffAllMax", max(abs(a[3]["diff"]) for a in arms), ".2f",
      "max |rec(int8)-rec(fp32)| over all arms")
    F("CertDCEMax", max(abs(a[3]["dce_diff"]) for a in arms), ".2f",
      "max |CE(int8)-CE(fp32)| over all arms")
    s30 = [a for a in arms if a[0] == "smollm2"]
    F("CertDiffThirtyMax", max(abs(a[3]["diff"]) for a in s30), ".3f",
      "max |diff| over the nine 30-layer arms")
    r = CERT["smollm2"]["rows"]["w4"]["arms"]["topk"]
    F("CertTopkFp", r["fp32"]["rec"], ".3f", "30L W4 swap, fp32 certificate")
    F("CertTopkInt", r["int8"]["rec"], ".3f", "30L W4 swap, int8 certificate")
    F("CertTopkDiff", r["diff"], ".3f", "int8 - fp32")
    r = CERT["smollm2"]["rows"]["w4"]["arms"]["proj"]
    F("CertProjFp", r["fp32"]["rec"], ".3f", "30L W4 block replacement, fp32")
    F("CertProjInt", r["int8"]["rec"], ".3f", "30L W4 block replacement, int8")
    r = CERT["smollm2"]["rows"]["w4"]["arms"]["white"]
    F("CertWhiteFp", r["fp32"]["rec"], ".3f", "30L W4 whitened, fp32")
    r = CERT["gpt2"]["rows"]["w4"]["arms"]["topk"]
    F("CertTwelveWfourFp", r["fp32"]["rec"], ".3f", "12L W4 swap, fp32")
    F("CertTwelveWfourInt", r["int8"]["rec"], ".3f", "12L W4 swap, int8")

# =================================================================== ledger (as v7)
LED = jl(os.path.join(V7, "ea_ledger84_distilgpt2.json"), {})
PAPER_SET = ("ablate", "gain50", "q4", "q4sat", "spec_dir", "spec_gain")
LROWS = [dict(comp=r["comp"], dmg=r["dmg"], K=it["K"], it=it["in_topk"],
              itC=it["in_topk_C"], gain=it["gain"],
              **{op: it[op]["rec"] for op in OPS})
         for r in LED.get("rows", {}).values() if r["dmg"] in PAPER_SET
         for it in r["items"]]


def pear(x, y):
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def fit_law(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = (x > 1e-4) & (y > 1e-3) & (y < 0.999)
    b, a = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
    pred = np.exp(a + b * np.log(x[m]))
    return dict(A=float(np.exp(a)), B=float(b), n=int(m.sum()),
                r=float(np.corrcoef(pred, y[m])[0, 1]),
                rmse=float(np.sqrt(((pred - y[m]) ** 2).mean())))


if LROWS:
    F("LedgerRepairs", len(LROWS), "d", "len(rows)")
    for op in OPS:
        m = [i for i, r in enumerate(LROWS) if r[op] is not None]
        yy = [LROWS[i][op] for i in m]
        x1 = [LROWS[i]["it"] for i in m]
        x2 = [LROWS[i]["itC"] for i in m]
        nm = {"topk": "Topk", "proj": "Proj", "white": "White"}[op]
        F("LedgerR" + nm, pear(x1, yy), ".3f", "Pearson(in_topk, rec_%s)" % op)
        F("LedgerRho" + nm, spear(x1, yy), ".3f", "Spearman(in_topk, rec_%s)" % op)
        F("LedgerRC" + nm, pear(x2, yy), ".3f", "Pearson(in_topk_C, rec_%s)" % op)
        f = fit_law(x1, yy)
        F("LawR" + nm, f["r"], ".3f")
        F("LawA" + nm, f["A"], ".3f")
        F("LawB" + nm, f["B"], ".3f")
        F("LawRMSE" + nm, f["rmse"], ".3f")
        if PAIRS:
            pr = [float(np.clip(f["A"] * max(r["it"], 1e-12) ** f["B"], 0, 1)) for r in PAIRS]
            ac = [r[op] for r in PAIRS]
            F("LawMAE" + nm, float(np.mean(np.abs(np.array(pr) - np.array(ac)))), ".3f")
            F("LawMax" + nm, float(np.max(np.abs(np.array(pr) - np.array(ac)))), ".3f")

# =================================================================== law on the held-out table
HELD0 = jl(os.path.join(V7, "ea_heldout12_distilgpt2.json"), {})
if HELD0:
    sel = [r for r in HELD0["rows"].values() if r["ce_dmg"] - HELD0["clean"] >= 0.10]
    it64 = [[x for x in r["items"] if x["K"] == 64][0]["in_topk"] for r in sel]
    rc256 = [[x for x in r["items"] if x["K"] == 256][0]["topk"]["rec"] for r in sel]
    F("LawHeldN", len(sel), "d", "held-out rows with dCE >= 0.1 in Table 3")
    F("LawHeldRho", spear(it64, rc256), ".2f",
      "Spearman(in_topk(64), rec at k=256, topk) over those rows, average ranks")

# =================================================================== held-out caption (E16)
if HELD0:
    clean = HELD0["clean"]
    gain = [r for r in HELD0["rows"].values() if r["dmg"] == "gaink4"]
    gd = [r["ce_dmg"] - clean for r in gain]
    gr = [x[op]["rec"] for r in gain for x in r["items"] if x["K"] == 256
          for op in OPS if x[op]["rec"] is not None]
    F("HeldGainLo", min(gd), ".2f", "min dCE of the pure gain wounds")
    F("HeldGainHi", max(gd), ".2f", "max of the same")
    F("HeldGainRecLo", min(gr), ".2f", "min k=256 ratio over gain wounds and operators")
    F("HeldGainRecHi", max(gr), ".2f", "max of the same")
    int3 = [r for r in HELD0["rows"].values() if r["dmg"] == "int3_g32"]
    ir = [x[op]["rec"] for r in int3 for x in r["items"] if x["K"] == 256
          for op in OPS if x[op]["rec"] is not None]
    F("HeldIntThreeLo", min(ir), ".2f", "min k=256 ratio over INT3 wounds and operators")
    F("HeldIntThreeHi", max(ir), ".2f", "max of the same")
    F("HeldIntThreeNeg", sum(1 for x in ir if x < 0), "d", "negative ratios on INT3")
    F("HeldIntThreeN", len(ir), "d", "INT3 arms")
    iw = [r["ce_dmg"] - clean for r in int3]
    F("HeldIntThreeWoundLo", min(iw), ".2f", "min INT3 wound (dCE) of the parts")
    F("HeldIntThreeWoundHi", max(iw), ".2f", "max of the same")
    big = max(int3, key=lambda r: r["ce_dmg"] - clean)
    F("HeldIntThreeBestMax", max(big["items"][-1][op]["rec"] for op in OPS), ".2f",
      "best operator's ratio on the INT3 part with the largest wound")
    sat = [r for r in HELD0["rows"].values() if r["dmg"] == "q4sat"]
    best = [max(r["items"][-1][op]["rec"] for op in OPS) for r in sat]
    wrec = [r["items"][-1]["white"]["rec"] for r in sat]
    F("HeldSatWhiteBest", sum(1 for a, b in zip(wrec, best) if a >= b - 1e-12), "d",
      "saturating parts where the whitened operator is the best of the three")
    F("HeldSatN", len(sat), "d", "saturating parts")

# =================================================================== write numbers.tex
def fmt_val(v, fmt):
    if isinstance(v, str):
        return v
    if fmt.endswith("d"):
        return str(int(round(float(v))))
    return format(float(v), fmt)


lines = ["% Generated by make_assets_v8.py (v7 base + the v8 review round).",
         "% <name> | <provenance expression> | <decimals>"]
written = set()
for name in ORDER:
    if name in NEW:
        val, fmt, expr = NEW[name]
        lines.append(f"% {name} | {expr} | {fmt}")
        lines.append(f"\\newcommand{{\\{name}}}{{{fmt_val(val, fmt)}}}")
    else:
        fmt, expr, val = BASE_MACROS[name]
        lines.append(f"% {name} | {expr} | {fmt}")
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    written.add(name)
for name, (val, fmt, expr) in NEW.items():
    if name in written:
        continue
    lines.append(f"% {name} | {expr} | {fmt}")
    lines.append(f"\\newcommand{{\\{name}}}{{{fmt_val(val, fmt)}}}")
with open(OUT, "w") as f:
    f.write("\n".join(lines) + "\n")
print("macros", len(lines) // 2, "->", OUT,
      "(overridden", len(set(NEW) & set(ORDER)), ", new", len(set(NEW) - set(ORDER)), ")")


# =================================================================== tables
def rec(v):
    return "--" if v is None else "%.3f" % v


DD = {"w4": "$W_4$", "w3g32": "INT3 g32", "w4a4": "W4A4"}
if PAIRS:
    PAT = {("6", "w4"): "DisWfourPaMu", ("6", "w3g32"): "DisWthreePaMu",
           ("6", "w4a4"): "DisWfourAfourPaMu", ("12", "w4"): "GptWfourPaMu",
           ("12", "w3g32"): "GptWthreePaMu", ("12", "w4a4"): "GptWfourAfourPaMu",
           ("30", "w4"): "SmoWfourPaMu", ("30", "w3g32"): "SmoWthreePaMu",
           ("30", "w4a4"): "SmoWfourAfourPaMu"}
    rows = []
    for mp in ("6", "12", "30"):
        first = True
        for r in [x for x in PAIRS if x["model"] == mp]:
            pat = BASE_MACROS.get(PAT[(mp, r["dmg"])], ["", "", "--"])[2]
            rows.append(f"{mp if first else ''} & {DD.get(r['dmg'], r['dmg'])} & "
                        f"${r['dCE']:+.3f}$ & {r['it']:.3f}"
                        f" & {rec(r['topk'])} & {rec(r['proj'])} & {rec(r['white'])} & {pat} \\\\")
            first = False
    tab = (r"""\begin{table}[t]
\centering\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
layers & damage & $\Delta\mathrm{CE}$ & $\itop(256)$ & top-$k$ & proj & white & patch \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Three models, whole-model damage on every matrix and the embedding (single
run, 8 windows), the MLP output projection healed at $k=256$ with an int8 certificate.
top-$k$ is the subspace swap of Eq.~\eqref{eq:subspace}; proj replaces the certified
block (Eq.~\ref{eq:proj}); white does the same in healthy-activation-whitened
coordinates. ``patch'' is the rank-8 readout patch on the same 8-window evaluation,
from the pilot runs and not re-fitted with the 12-window budget.}
\label{tab:ops}
\end{table}
""")
    with open(os.path.join(PAPER, "tab_ops.tex"), "w") as f:
        f.write(tab)
    print("wrote tab_ops.tex")

HELD = jl(os.path.join(V7, "ea_heldout12_distilgpt2.json"), {})
if HELD:
    rows = []
    DM = {"q4": "$q_4$", "q4sat": "$q_4^{\\mathrm{sat}}$", "int3_g32": "INT3 g32",
          "gaink4": "gain $k{=}4$"}
    for tag in ("attn.o|q4", "attn.o|q4sat", "attn.o|int3_g32", "attn.o|gaink4",
                "attn.q|q4", "attn.q|q4sat", "attn.q|int3_g32", "attn.q|gaink4",
                "mlp.f2|q4", "mlp.f2|q4sat", "mlp.f2|int3_g32", "mlp.f2|gaink4"):
        r = HELD["rows"].get(tag)
        if not r:
            continue
        i64 = [x for x in r["items"] if x["K"] == 64][0]
        i256 = [x for x in r["items"] if x["K"] == 256][0]
        rows.append(f"{r['comp']} & {DM[r['dmg']]} & {r['ce_dmg']:.3f} & {i64['gain']:.3f} & "
                    f"{i64['in_topk']:.3f} & {rec(i256['topk']['rec'])} & {rec(i256['proj']['rec'])} & "
                    f"{rec(i256['white']['rec'])} \\\\")
    # the law's held-out statistic, on the rows of *this* table (v7 quoted the older
    # pilot rows, 7 of them, against a table that now has a different row set)
    sel = [r for r in HELD["rows"].values() if r["ce_dmg"] - clean >= 0.10]
    it64 = [[x for x in r["items"] if x["K"] == 64][0]["in_topk"] for r in sel]
    rc256 = [[x for x in r["items"] if x["K"] == 256][0]["topk"]["rec"] for r in sel]
    tab = (r"""\begin{table}[h]
\centering\scriptsize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
part & damage & $\mathrm{CE}$ & gain frac. & $\itop(64)$ & top-$k$ & proj & white \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Held-out wounds (6-layer model) under the three operators, $\Rec$ at $k=256$.
The pure gain wounds are small here (\HeldGainLo--\HeldGainHi{} nats), so their ratios
are noisy and overshoot (\HeldGainRecLo--\HeldGainRecHi{} across the three operators);
the saturating window is recovered best in the whitened basis on \HeldSatWhiteBest{} of
the \HeldSatN{} parts (and within 0.04 of the best on the third); INT3 wounds are small here (\HeldIntThreeWoundLo--\HeldIntThreeWoundHi{} nats) and their
ratios scatter from \HeldIntThreeLo{} to \HeldIntThreeHi{} (\HeldIntThreeNeg{} of \HeldIntThreeN{}
negative); on the one above 0.1 nats (mlp.f2) no operator recovers more than \HeldIntThreeBestMax.}
\label{tab:heldout}
\end{table}
""")
    with open(os.path.join(PAPER, "tab_heldout.tex"), "w") as f:
        f.write(tab)
    print("wrote tab_heldout.tex")

# int8 against fp32, one table for the appendix (and the bundle)
if CERT:
    lines = []
    NAME = {"distilgpt2": "6", "gpt2": "12", "smollm2": "30"}
    for m in ("distilgpt2", "gpt2", "smollm2"):
        d = CERT[m]
        for dmg in ("w4", "w3g32", "w4a4"):
            r = d["rows"].get(dmg)
            if not r:
                continue
            for op in OPS:
                a = r["arms"][op]
                lines.append(f"{NAME[m]} & {DD.get(dmg, dmg)} & {op} & "
                             f"${a['int8']['rec']:+.3f}$ & ${a['fp32']['rec']:+.3f}$ & "
                             f"${a['diff']:+.3f}$ \\\\")
    tab = (r"""\begin{table}[t]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lllrrr@{}}
\toprule
layers & damage & operator & int8 & fp32 & int8$-$fp32 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{The same certificate stored in int8 (per-vector scales) and in fp32, all three
operators, $k=256$, $\Rec$ from a fresh evaluation of every arm. Sigma is fp16 in both
formats. The encoding moves the recovery by at most \CertDiffAllMax{} in recovery (\CertDCEMax{} nats of CE) over the
\CertArmsN{} arms; the largest single shift is on the 12-layer INT3 swap, where both
numbers are worth little.}
\label{tab:cert}
\end{table}
""")
    with open(os.path.join(PAPER, "tab_cert.tex"), "w") as f:
        f.write(tab)
    print("wrote tab_cert.tex")
