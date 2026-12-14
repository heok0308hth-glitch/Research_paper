"""make_assets_v7.py -- numbers.tex for paper 0 v7.

Reads the v6 numbers.tex as the base (every macro v6 defined stays defined), then
overrides the macros the v7 review changed and adds the E-A / E-C ones, all computed
from the raw JSON with the same files the checker reads:

  results/v5/e23_weight_smollm2.json      E23 weight audit    (P0-1)
  results/pilot04_bio.json                online loop, 5 streams (ce_m column, P0-3)
  results/v7/ec_cat20.json                20-stream drift test (E-C)
  results/v7/ea_pairs9_*.json             9 model x damage pairs, 3 operators (E-A)
  results/v7/ea_ledger84_distilgpt2.json  the 84 single-matrix repairs (E-A.3)
  results/v7/ea_heldout12_distilgpt2.json appendix A, three operators (E-A.2)
  results/v7/ea_table1_distilgpt2.json    seeded rows with the white blueprint (E-A.4)
  results/v6/01_paper0_heal.json          7B pass (v6; replaced by v7 pass if present)

Usage: python make_assets_v7.py    # writes paper/numbers.tex + tables
"""
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "paper")
RES = os.path.join(HERE, "results")
V5 = os.path.join(RES, "v5")
V6 = os.path.join(RES, "v6")
V7 = os.path.join(RES, "v7")
BASE = os.path.join(PAPER, "numbers.tex")
OUT = os.path.join(PAPER, "numbers.tex")


def jl(p, default=None):
    if not os.path.exists(p):
        return default
    with open(p) as f:
        return json.load(f)


# ---------------------------------------------------------------- base macros
def read_base(path):
    """name -> (fmt, provenance, value) from a generated numbers.tex."""
    out = {}
    order = []
    cur = None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"%\s+(\w+)\s*\|\s*(.*?)\s*\|\s*(\S+)\s*$", line)
        if m:
            cur = m.group(1)
            out[cur] = [m.group(3), m.group(2), None]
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


# =================================================================== E23 (P0-1)
E23 = jl(os.path.join(V5, "e23_weight_smollm2.json"), {})
W4F2 = E23.get("rows", {}).get("w4_f2", {})
if W4F2:
    L = W4F2["layers"]
    en = [x["e_norm"] for x in L]
    dw = [x["dw_fp32"] for x in L]
    dwi = [x["dw_int8"] for x in L]
    dwd = [x["dwd_fp32"] for x in L]
    F("SmolFtwoENorm", float(np.mean(en)), ".1f", "mean([l['e_norm'] for l in E23W['w4_f2']['layers']])")
    F("SmolFtwoDwInt", float(np.mean(dw)), ".1f", "mean([l['dw_fp32'] for l in E23W['w4_f2']['layers']])")
    F("SmolFtwoDwSiInt", float(np.mean(dwi)), ".1f", "mean([l['dw_int8'] for l in E23W['w4_f2']['layers']])")
    F("SmolFtwoDwdInt", float(np.mean(dwd)), ".1f", "mean([l['dwd_fp32'] for l in E23W['w4_f2']['layers']])")
    F("SmolFtwoWeightRisePct", 100.0 * (float(np.mean(dw)) / float(np.mean(en)) - 1.0), ".1f",
      "100*(mean(dw_fp32)/mean(e_norm)-1)")
    F("SmolFtwoWeightDropPct", 100.0 * (1.0 - float(np.mean(dw)) / float(np.mean(dwd))), ".1f",
      "100*(1-mean(dw_fp32)/mean(dwd_fp32))")
    F("SmolFtwoWorseN", int(sum(1 for a, b in zip(dw, en) if a > b)), "d",
      "sum(1 for dw,e in zip(dw_fp32,e_norm) if dw>e)")
    F("SmolFtwoWorseRatio", float(max(a / b for a, b in zip(dw, en))), ".2f",
      "max(dw/e)")
    F("SmolFtwoRot", float(np.mean([x["rot"] for x in L])), ".3f",
      "mean([l['rot'] for l in E23W['w4_f2']['layers']])")

# =================================================================== E-A: 9 pairs
OPS = ("topk", "proj", "white")
PAIRS = []
for model, key in (("6", "ea_pairs9_distilgpt2"), ("12", "ea_pairs9_gpt2"),
                   ("30", "ea_pairs9_smollm2")):
    d = jl(os.path.join(V7, key + ".json"))
    if not d:
        continue
    for dmg, r in d["rows"].items():
        row = dict(model=model, dmg=dmg, dCE=r["dCE"], it=r["in_topk"], itC=r["in_topk_C"],
                   ce_dmg=r["ce_dmg"], bytes=r["arms"]["topk"]["bytes"],
                   bytes_white=r["arms"]["white"]["bytes"])
        for op in OPS:
            a = r["arms"].get(op, {})
            row[op] = a.get("rec")
            row[op + "_d"] = a.get("dCE")
            row[op + "_o"] = a.get("out_err_ratio")
            row[op + "_dw"] = a.get("dw_mean")
        row["ident"] = r["arms"].get("proj", {}).get("identity_maxrel")
        row["e"] = r["arms"]["topk"]["e_mean"]
        PAIRS.append(row)

if PAIRS:
    def harm(op, thr=0.02):
        return int(sum(1 for r in PAIRS if r[op + "_d"] is not None and r[op + "_d"] > thr))

    F("OpPairsN", len(PAIRS), "d", "len(pairs)")
    F("OpHarmTopk", harm("topk"), "d", "pairs with dCE>0.02, topk")
    F("OpHarmProj", harm("proj"), "d", "pairs with dCE>0.02, proj")
    F("OpHarmWhite", harm("white"), "d", "pairs with dCE>0.02, white")
    F("OpBestTopk", float(min(r["topk_d"] for r in PAIRS)), ".3f", "min dCE topk")
    F("OpBestProj", float(min(r["proj_d"] for r in PAIRS)), ".3f", "min dCE proj")
    F("OpBestWhite", float(min(r["white_d"] for r in PAIRS)), ".3f", "min dCE white")
    F("OpIdentMax", float(max(r["ident"] for r in PAIRS if r["ident"] is not None)), ".1e",
      "max identity_maxrel")
    sm = [r for r in PAIRS if r["model"] == "30"]
    if sm:
        F("SmoWfourBpMu", [r for r in sm if r["dmg"] == "w4"][0]["topk"], ".3f")
        F("SmoWthreeBpMu", [r for r in sm if r["dmg"] == "w3g32"][0]["topk"], ".3f")
        F("SmoWfourAfourBpMu", [r for r in sm if r["dmg"] == "w4a4"][0]["topk"], ".3f")
        F("SmoWfourOpProj", [r for r in sm if r["dmg"] == "w4"][0]["proj"], ".3f")
        F("SmoWfourOpWhite", [r for r in sm if r["dmg"] == "w4"][0]["white"], ".3f")
        F("SmoWfourAfourOpWhite", [r for r in sm if r["dmg"] == "w4a4"][0]["white"], ".3f")
        F("SmoWfourAfourOpProj", [r for r in sm if r["dmg"] == "w4a4"][0]["proj"], ".3f")
        F("SmoWthreeOpProj", [r for r in sm if r["dmg"] == "w3g32"][0]["proj"], ".3f")
        F("SmoWthreeOpWhite", [r for r in sm if r["dmg"] == "w3g32"][0]["white"], ".3f")
        r = [r for r in sm if r["dmg"] == "w4"][0]
        F("SmoWfourOutTopk", r["topk_o"], ".1f")
        F("SmoWfourOutProj", r["proj_o"], ".2f")
        F("SmoWfourOutWhite", r["white_o"], ".2f")
        F("SmoWfourDCEf", r["dCE"], ".3f")
    mx = max(PAIRS, key=lambda r: r["white_d"] if r["white_d"] is not None else -9)
    F("WhiteWorstDCE", mx["white_d"], ".3f")
    F("WhiteWorstModel", mx["model"], "d")
    F("ProjWorstDCE", max(r["proj_d"] for r in PAIRS), ".3f", "max dCE proj (most harmful)")
    F("TopkWorstDCE", max(r["topk_d"] for r in PAIRS), ".3f", "max dCE topk (most harmful)")

# =================================================================== E-A: ledger
LED = jl(os.path.join(V7, "ea_ledger84_distilgpt2.json"), {})
PAPER_SET = ("ablate", "gain50", "q4", "q4sat", "spec_dir", "spec_gain")


def led_rows():
    out = []
    for tag, r in LED.get("rows", {}).items():
        if r["dmg"] not in PAPER_SET:
            continue
        for it in r["items"]:
            out.append(dict(comp=r["comp"], dmg=r["dmg"], K=it["K"], it=it["in_topk"],
                            itC=it["in_topk_C"], gain=it["gain"],
                            **{op: it[op]["rec"] for op in OPS}))
    return out


LROWS = led_rows()


def pear(x, y):
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def spear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])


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
        y = [r[op] for r in LROWS]
        m = [i for i, v in enumerate(y) if v is not None]
        x1 = [LROWS[i]["it"] for i in m]
        x2 = [LROWS[i]["itC"] for i in m]
        yy = [y[i] for i in m]
        nm = {"topk": "Topk", "proj": "Proj", "white": "White"}[op]
        F("LedgerR" + nm, pear(x1, yy), ".3f", "pearson(in_topk, rec_%s)" % op)
        F("LedgerRho" + nm, spear(x1, yy), ".3f", "spearman(in_topk, rec_%s)" % op)
        F("LedgerRC" + nm, pear(x2, yy), ".3f", "pearson(in_topk_C, rec_%s)" % op)
        f = fit_law(x1, yy)
        F("LawR" + nm, f["r"], ".3f")
        F("LawRMSE" + nm, f["rmse"], ".3f")
        # cross-model scale error with this operator's own law
        if PAIRS:
            pr = [float(np.clip(f["A"] * max(r["it"], 1e-12) ** f["B"], 0, 1)) for r in PAIRS]
            ac = [r[op] for r in PAIRS]
            F("LawMAE" + nm, float(np.mean(np.abs(np.array(pr) - np.array(ac)))), ".3f")
            F("LawMax" + nm, float(np.max(np.abs(np.array(pr) - np.array(ac)))), ".3f")
    if PAIRS:
        for op in OPS:
            nm = {"topk": "Topk", "proj": "Proj", "white": "White"}[op]
            F("XModelRho" + nm, spear([r["it"] for r in PAIRS], [r[op] for r in PAIRS]), ".2f")
            F("XModelRhoC" + nm, spear([r["itC"] for r in PAIRS], [r[op] for r in PAIRS]), ".2f")
    # the saturating wound, three operators at k=64 and k=256
    for tag, comp, dmg in (("mlp.f2|q4sat", "mlp.f2", "q4sat"), ("attn.o|q4sat", "attn.o", "q4sat")):
        rows = [r for r in LROWS if r["comp"] == comp and r["dmg"] == dmg]
        for r in rows:
            if r["K"] in (64, 256):
                sfx = "Small" if r["K"] == 64 else "Big"
                nm = "Mlp" if comp == "mlp.f2" else "AttnO"
                F(f"Sat{nm}{sfx}Topk", r["topk"], ".3f")
                F(f"Sat{nm}{sfx}Proj", r["proj"], ".3f")
                F(f"Sat{nm}{sfx}White", r["white"], ".3f")

# =================================================================== E-A: appendix A
HELD = jl(os.path.join(V7, "ea_heldout12_distilgpt2.json"), {})
if HELD:
    HR = HELD.get("rows", {})
    F("HeldN", len(HR), "d", "len(rows)")
    for r in HR.values():
        it256 = [x for x in r["items"] if x["K"] == 256][0]
        if it256["topk"]["rec"] is not None:
            pass

# =================================================================== E-A: table 1 white
T1 = jl(os.path.join(V7, "ea_table1_distilgpt2.json"), {})
if T1:
    by = {}
    for tag, r in T1["rows"].items():
        by.setdefault(r["dmg"], []).append(r)
    NAME = {"w4a4": "WfourAfour", "w3a4": "WthreeAfour", "w3g32": "WthreeGthreeTwo",
            "w4a4_pt": "WfourAfourPt", "w4a4_ln4": "WfourAfourLn"}
    for dmg, rows in by.items():
        if dmg not in NAME:
            continue
        w = mean_sd([r["arms"]["white"]["rec"] for r in rows])
        p = mean_sd([r["arms"]["proj"]["rec"] for r in rows])
        F("OpWhite" + NAME[dmg] + "Mu", w[0], ".3f")
        F("OpWhite" + NAME[dmg] + "Sd", w[1], ".3f")
        F("OpProj" + NAME[dmg] + "Mu", p[0], ".3f")
        F("OpProj" + NAME[dmg] + "Sd", p[1], ".3f")
        F("OpWhite" + NAME[dmg] + "N", w[2], "d")

# =================================================================== P0-3 / P1-1 / P1-3 / E-C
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


def patch_share(d, arm):
    rows = []
    for r in d.get(arm, []):
        a, m = last8(r, "ce"), last8(r, "ce_m")
        rows.append((a, m, a - m))
    dd = [x[2] for x in rows]
    return (float(np.mean([x[0] for x in rows])), float(np.std([x[0] for x in rows], ddof=1)),
            float(np.mean([x[1] for x in rows])), float(np.std([x[1] for x in rows], ddof=1)),
            float(np.mean(dd)), float(np.std(dd, ddof=1)),
            int(sum(1 for x in dd if x < 0)), int(sum(1 for x in dd if x > 0)), len(dd))


ON = {}
for tag, key in (("Cat", "E21_distilgpt2_cat"), ("Gpt", "E21_gpt2_cat"), ("Smo", "E21_smollm2_cat")):
    if key not in P4:
        continue
    d = uniq(P4[key])
    a, asd, m, msd, dsh, dshsd, neg, pos, n = patch_share(d, "heal_flush")
    ON[tag] = dict(applied=a, applied_sd=asd, model=m, model_sd=msd, share=dsh,
                   share_sd=dshsd, neg=neg, pos=pos, n=n,
                   raw=float(np.mean([last8(r) for r in d["raw"]])),
                   fl=float(np.mean([last8(r) for r in d["heal_flush"]])),
                   ref=float(np.mean([last8(r) for r in d["healthy"]])))
    if "heal" in d:
        a2, asd2, m2, msd2, d2, d2sd, neg2, pos2, n2 = patch_share(d, "heal")
        ON[tag].update(heal_applied=a2, heal_model=m2, heal_share=d2, heal_share_sd=d2sd,
                       heal_neg=neg2, heal_pos=pos2, heal_n=n2)
for tag, d_ in ON.items():
    PFX = "on" if tag == "Cat" else ""
    tag = PFX + tag
    F(tag + "FlushModelLast", d_["model"], ".2f")
    F(tag + "FlushModelLastSd", d_["model_sd"], ".2f")
    F(tag + "PatchShare", d_["share"], ".2f")
    F(tag + "PatchShareSd", d_["share_sd"], ".2f")
    F(tag + "PatchShareNeg", d_["neg"], "d")
    F(tag + "PatchSharePos", d_["pos"], "d")
    F(tag + "PatchShareN", d_["n"], "d")
    if "heal_model" in d_:
        F(tag + "HealModelLast", d_["heal_model"], ".2f")
        F(tag + "HealLast", d_["heal_applied"], ".2f")
        F(tag + "HealShare", d_["heal_share"], ".2f")
        F(tag + "HealShareSd", d_["heal_share_sd"], ".2f")
        F(tag + "HealShareNeg", d_["heal_neg"], "d")
        F(tag + "HealShareN", d_["heal_n"], "d")
if "Cat" in ON:
    # share of the gap closed, with and without the patch
    d = uniq(P4["E21_distilgpt2_cat"])
    ce0 = 2.9995
    ref = ON["Cat"]["ref"]
    sh_setpt = (ON["Cat"]["raw"] - ON["Cat"]["model"]) / (ON["Cat"]["raw"] - ref) * 100
    sh_patch = (ON["Cat"]["raw"] - ON["Cat"]["applied"]) / (ON["Cat"]["raw"] - ref) * 100
    F("CatShareSetpt", sh_setpt, ".1f", "(raw-ce_m)/(raw-ref)*100")
    F("CatShare", sh_patch, ".1f", "(raw-applied)/(raw-ref)*100")
    F("CatPatchDCE", ON["Cat"]["share"], ".2f")
if "Smo" in ON:
    F("SmoShareSetpt", (ON["Smo"]["raw"] - ON["Smo"]["model"]) / (ON["Smo"]["raw"] - ON["Smo"]["ref"]) * 100,
      ".1f", "(raw-ce_m)/(raw-ref)*100")

# healthy cache-free arm (P1-1)
if "E21_distilgpt2_cat" in P4:
    d = uniq(P4["E21_distilgpt2_cat"])
    hn = [last8(r) for r in d.get("healthy_nocache", [])]
    if hn:
        F("CatHealthyNoCache", float(np.mean(hn)), ".2f")
        F("CatHealthyNoCacheSd", float(np.std(hn, ddof=1)), ".2f")
        F("CatHealthyNoCacheN", len(hn), "d")
    f4 = [r["summary"]["first4"] - s["summary"]["first4"] for r, s in
          zip(d["raw"], d.get("raw_nocache", []))]
    if f4:
        F("CatFirstFourCacheMin", float(np.min(f4)), ".2f")
        F("CatFirstFourCacheMax", float(np.max(f4)), ".2f")

# gate thresholds per seed (P1-3)
GS = []
for s in (0, 1, 2):
    g = jl(os.path.join(V5, f"gate_trn12_s{s}_healthy.json"))
    if g:
        GS.append((g["ref"]["mu"], g["ref"]["sigma"], g["ref"]["thr"]))
if GS:
    F("GateThrSZero", GS[0][2], ".3f")
    F("GateThrSOne", GS[1][2], ".3f")
    F("GateThrSTwo", GS[2][2], ".3f")
    F("GateSigSZero", GS[0][1], ".3f")
    F("GateSigSOne", GS[1][1], ".3f")
    F("GateSigSTwo", GS[2][1], ".3f")
    F("GateSigRatio", max(x[1] for x in GS) / min(x[1] for x in GS), ".1f")

# E-C: twenty streams
EC = jl(os.path.join(V7, "ec_stats.json"), {})


def sign_test(diffs):
    pos = sum(1 for d in diffs if d > 0)
    n = len(diffs)
    k = min(pos, n - pos)
    return pos, n, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


if EC:
    d20 = EC["drift20"]
    F("CatDriftTwentyM", d20["raw_mean"], ".2f", "mean drift, 20 streams")
    F("CatDriftTwentySd", d20["raw_sd"], ".2f")
    F("CatPairTwentyMu", d20["paired_mean"], ".2f")
    F("CatPairTwentySd", d20["paired_sd"], ".2f")
    F("CatPairTwentyPos", d20["sign_pos"], "d")
    F("CatPairTwentyN", d20["n"], "d")
    F("CatPairTwentyP", d20["sign_p"], ".1e")
    F("CatNoCacheTwentyM", d20["nocache_mean"], ".2f")
    F("CatNoCacheTwentySd", d20["nocache_sd"], ".2f")
    F("CatRefTwentyM", d20["ref_mean"], ".2f")
    dcv = EC["damaged_cache_vs_nocache_last8"]
    F("CatCacheBetterN", dcv["cached_lt_nocache"], "d")
    F("CatCacheBetterOf", dcv["n"], "d")
    F("CatCacheVsNocache", dcv["cached"], ".2f")
    F("CatNoCacheTail", dcv["nocache"], ".2f")
    f4c = EC["first4_cached_minus_nocache"]
    F("CatFirstFourCacheMean", f4c["mean"], ".2f")
    F("CatFirstFourCacheWorst", f4c["min"], ".2f")

# =================================================================== 7B pass
S7P = os.path.join(V7, "01_paper0_heal_v7.json")
S7 = jl(S7P) or jl(os.path.join(V6, "01_paper0_heal.json"), {})
NEW7B = os.path.exists(S7P)
if S7:
    st = S7.get("setup", {})
    if NEW7B:
        F("SevenTrainWindows", st.get("n_train", 12), "d")
        F("SevenPatchSteps", st.get("steps_per_window", 25) * 0, "d")
    w = S7.get("w4a4", {})
    ln = S7.get("ln4", {})
    if w.get("ce_smith"):
        F("SevenPatchCost", (w.get("patch", {}).get("cost_vs_w4a4")
                                 if NEW7B else
                                 w["patch"]["ce_smith"] - w["ce_smith"]), ".3f",
          "patch.ce - w4a4.ce")
    if ln.get("ln"):
        F("SevenLnBytesHalf", ln["ln"].get("bytes_fp16", ln["ln"].get("bytes_clean")), "d")
        F("SevenLnBytesFloat", ln["ln"].get("bytes_fp32", 2 * ln["ln"].get("bytes_clean", 0)), "d")
        F("SevenLnKB", ln["ln"].get("bytes_fp16", ln["ln"].get("bytes_clean")) / 1024, ".1f")

# =================================================================== write numbers.tex
def fmt_val(v, fmt):
    if isinstance(v, str):
        return v
    if fmt.endswith("d"):
        return str(int(round(float(v))))
    return format(float(v), fmt)


lines = ["% Generated by make_assets_v7.py (v6 base + v7 review overrides).",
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
print("macros", len(lines) // 2, "->", OUT, "(overridden", len(set(NEW) & set(ORDER)), ")")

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
top-$k$ is the subspace swap of Eq.~\eqref{eq:subspace} (what v6 reported); proj
replaces the certified block (Eq.~\ref{eq:proj}); white does the same in
healthy-activation-whitened coordinates. ``patch'' is the rank-8 readout patch on the
same 8-window evaluation, unchanged from v6.}
\label{tab:ops}
\end{table}
""")
    with open(os.path.join(PAPER, "tab_ops.tex"), "w") as f:
        f.write(tab)
    print("wrote tab_ops.tex")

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
A pure gain wound is recovered exactly by the subspace swap; the saturating window is
recovered best in the whitened basis; a broadband 4-bit or INT3 wound is not, and on
some parts the swap is worse than nothing.}
\label{tab:heldout}
\end{table}
""")
    with open(os.path.join(PAPER, "tab_heldout.tex"), "w") as f:
        f.write(tab)
    print("wrote tab_heldout.tex")
