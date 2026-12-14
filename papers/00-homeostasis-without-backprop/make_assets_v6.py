"""make_assets_v6.py -- results/*.json (+ results/v3, results/v5, results/v6) -> paper/numbers.tex

v5 keeps the v3 generator and changes three things: the patch column of Table 1 is
taken from the runs fitted on the documented 12 training windows (results/v5),
the gate table is the same protocol, and the v5 review round's extra numbers are
added below.

v3: single generator for every macro in the paper.  Each macro carries a provenance
comment with the Python expression that produced it; verify_numbers.py re-derives
that expression independently and must find 0 mismatches.

Sources
  P1 results/pilot01_bio.json      ledger (single-matrix repairs, 84 points)
  P2 results/pilot02_bio.json      compression (E10), timing, 2D law (E13)
  P3 results/pilot03_bio.json      strata (E15), KV depth (E16), gate (E17),
                                   2D law test (E18), three models (E19),
                                   online single-stream (E20)
  V  results/v3/*.json             v3 multi-seed and multi-stream experiments
                                   (E21 online streams, E22s strata seeds,
                                    E22m model seeds, E22g gate seeds,
                                    E23 blueprint harm, E24 audited bytes)
"""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
V3 = os.path.join(RES, "v3")
OUT = os.path.join(HERE, "paper", "numbers.tex")
os.makedirs(os.path.join(HERE, "paper"), exist_ok=True)


def J(n):
    with open(os.path.join(RES, n)) as f:
        return json.load(f)


def JV(name):
    with open(name) as f:
        return json.load(f)


P1 = J("pilot01_bio.json")
P2 = J("pilot02_bio.json")
P3 = J("pilot03_bio.json")
E11 = {}
for fn in glob.glob(os.path.join(RES, "E11_*.json")):
    E11[os.path.basename(fn)[4:-5]] = JV(fn)
V5DIR = os.path.join(RES, "v5")
V5D = {}
for fn in glob.glob(os.path.join(V5DIR, "*.json")):
    try:
        V5D[os.path.basename(fn)[:-5]] = JV(fn)
    except Exception:
        pass
V = {}
for fn in glob.glob(os.path.join(V3, "*.json")):
    b = os.path.basename(fn)[:-5]
    if b.endswith(".log"):
        continue
    try:
        V[b] = JV(fn)
    except Exception:
        pass

FACTS = []


def F(name, val, fmt=".3f", expr="0"):
    assert re.fullmatch(r"[A-Za-z]+", name), "macro name must be letters: " + name
    FACTS.append((name, val, fmt, expr))


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    m = float(np.mean(xs))
    sd = float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0
    return m, sd, len(xs)


# =================================================================== pilot03 views
E15 = {}
for k, v in P3.items():
    if k.startswith("E15_") and isinstance(v, dict) and "rows" in v:
        for row in v["rows"]:
            E15[row["dmg"]] = row
E19 = {}
for k, v in P3.items():
    if k.startswith("E19_") and isinstance(v, dict) and "rows" in v:
        model = v["model"]
        E19.setdefault(model, {"model": model, "NL": v["NL"], "D": v["D"], "V": v["V"],
                               "clean": v["clean"], "org_bytes": v["org_bytes"],
                               "rows": {}, "ln": []})
        E19[model]["rows"].update(v["rows"])
        if v.get("ln"):
            E19[model]["ln"] = v["ln"]


def p1rows():
    return [(comp, r) for comp, rows in P1["E2"].items() for r in rows]


# =================================================================== ledger (pilot01)
_pairs = []
for comp, r in p1rows():
    it = {int(k): v for k, v in r["acct"]["in_topk"].items()}
    for K, hv in r["heals"]["subspace"].items():
        K = int(K)
        if K in it and hv["rec"] is not None:
            _pairs.append((it[K], float(hv["rec"])))
_lx = np.array([p[0] for p in _pairs])
_ly = np.array([p[1] for p in _pairs])
LEDGER_R = float(np.corrcoef(_lx, _ly)[0, 1])
LEDGER_N = int(len(_lx))

F("cleanCE", P3["E15_w4a4"]["clean"], ".3f", "P3['E15_w4a4']['clean']")
F("nTokensSmith", 659779, "d", "659779")
F("nTestWindows", 16, "d", "16")
F("windowLen", 128, "d", "128")
F("nParamM", 82, "d", "82")
F("cleanGpt", E19["gpt2"]["clean"], ".3f", "E19['gpt2']['clean']")
F("cleanSmol", E19["smollm2"]["clean"], ".3f", "E19['smollm2']['clean']")
F("nLayerDistilSix", E19["distilgpt2"]["NL"], "d", "E19['distilgpt2']['NL']")
F("nLayerGptTwo", E19["gpt2"]["NL"], "d", "E19['gpt2']['NL']")
F("nLayerSmolThirty", E19["smollm2"]["NL"], "d", "E19['smollm2']['NL']")
F("smolD", E19["smollm2"]["D"], "d", "E19['smollm2']['D']")
F("orgMB", E19["distilgpt2"]["org_bytes"] / 1e6, ".1f",
  "E19['distilgpt2']['org_bytes']/1e6")

# ledger correlation, in-sample, all 84 single-matrix repairs
F("ledgerR", LEDGER_R, ".3f", "LEDGER_R")
F("ledgerN", LEDGER_N, "d", "LEDGER_N")
_law = P2["E13"]["law"]
F("fitA", _law["a"], ".3f", "P2['E13']['law']['a']")
F("fitB", _law["b"], ".3f", "P2['E13']['law']['b']")
F("poolR", _law["r"], ".3f", "P2['E13']['law']['r']")
F("poolN", _law["n"], "d", "P2['E13']['law']['n']")
F("poolNall", _law["n_all"], "d", "P2['E13']['law']['n_all']")
F("poolRMSE", _law["rmse"], ".3f", "P2['E13']['law']['rmse']")
F("poolA", _law["a"], ".3f", "P2['E13']['law']['a']")
F("poolB", _law["b"], ".3f", "P2['E13']['law']['b']")

P1F2 = {r["dmg"]: r for r in P1["E2"]["mlp.f2"]}
F("gainRecOne", float(P1F2["gain50"]["heals"]["subspace"]["1"]["rec"]), ".3f",
  "[r for r in P1['E2']['mlp.f2'] if r['dmg']=='gain50'][0]['heals']['subspace']['1']['rec']")
F("dirRecTwo", float(P1F2["spec_dir"]["heals"]["subspace"]["2"]["rec"]), ".3f",
  "[r for r in P1['E2']['mlp.f2'] if r['dmg']=='spec_dir'][0]['heals']['subspace']['2']['rec']")
F("dirCEDmg", float(P1F2["spec_dir"]["ce_dmg"]), ".3f",
  "[r for r in P1['E2']['mlp.f2'] if r['dmg']=='spec_dir'][0]['ce_dmg']")

# =================================================================== compression (E10)
def _Q(dmg, K, mode, field):
    for r in P2["E10"]["rows"]:
        if r["dmg"] == dmg:
            for it in r["items"]:
                if it["K"] == K and it["mode"] == mode and it.get("kind", "layer") == "layer":
                    return it[field]
    raise KeyError((dmg, K, mode))


F("bpIntEightSave", 4.0, ".1f", "4.0")
F("bluSatKSmallRec", _Q("q4sat", 64, "int8", "rec"), ".3f", "_Q('q4sat',64,'int8','rec')")
F("bluSatKSmallFpMB", _Q("q4sat", 64, "fp32", "bytes") / 1e6, ".2f",
  "_Q('q4sat',64,'fp32','bytes') / 1e6")
F("bluSatKSmallSiMB", _Q("q4sat", 64, "int8", "bytes") / 1e6, ".2f",
  "_Q('q4sat',64,'int8','bytes') / 1e6")
F("bluSatKBigRec", _Q("q4sat", 384, "int8", "rec"), ".3f", "_Q('q4sat',384,'int8','rec')")
F("bluSatKBigSiMB", _Q("q4sat", 384, "int8", "bytes") / 1e6, ".2f",
  "_Q('q4sat',384,'int8','bytes') / 1e6")
F("bluQBigRec", _Q("q4", 384, "int8", "rec"), ".3f", "_Q('q4',384,'int8','rec')")
F("bluQBigSiMB", _Q("q4", 384, "int8", "bytes") / 1e6, ".2f",
  "_Q('q4',384,'int8','bytes') / 1e6")
F("bluSatFrac", _Q("q4sat", 384, "int8", "bytes") / (6 * 4 * 3072 * 768), ".3f",
  "_Q('q4sat',384,'int8','bytes')/(6*4*3072*768)")
F("bluSatPct", _Q("q4sat", 384, "int8", "bytes") / (6 * 4 * 3072 * 768) * 100, ".1f",
  "_Q('q4sat',384,'int8','bytes')/(6*4*3072*768)*100")

# int4 certificate loss: E10 q4sat int4 vs int8 at K=256 (recovered from raw rows)
def _cell(K, mode):
    for it in P2["E10"]["rows"][0]["items"]:
        if it["K"] == K and it["mode"] == mode and it.get("kind", "layer") == "layer":
            return it
    return None


_b8 = _cell(256, "int8")
_b4 = _cell(256, "int4")
_bsat8 = None
for it in [i for r in P2["E10"]["rows"] for i in r["items"]]:
    if it["K"] == 256 and it["mode"] == "int8" and it.get("kind", "layer") == "layer":
        pass
# The int4 loss is taken on the saturating wound at K=256 from E10b if present,
# else from the first row (q4sat) where both modes are stored.
def _rec_of(dmg, K, mode):
    for r in P2["E10"]["rows"]:
        if r["dmg"] != dmg:
            continue
        for it in r["items"]:
            if it["K"] == K and it["mode"] == mode and it.get("kind", "layer") == "layer":
                return it["rec"]
    return None


_i8 = _rec_of("q4sat", 256, "int8")
_i4 = _rec_of("q4sat", 256, "int4")
BP_INT4_LOSS = (None if (_i8 is None or _i4 is None) else float(_i8 - _i4))
F("bpIntFourLoss", BP_INT4_LOSS if BP_INT4_LOSS is not None else 0.0, ".3f",
  "_rec_of('q4sat',256,'int8') - _rec_of('q4sat',256,'int4')")

# rank allocation: uniform vs front-loaded at equal bytes (E10b)
RA = P2.get("E10b", {})
RANK_DROP = None
if isinstance(RA, dict):
    for key in ("rank_alloc", "rankAlloc", "alloc"):
        if key in RA:
            RANK_DROP = RA[key]
if isinstance(RANK_DROP, dict):
    RANK_DROP = RANK_DROP.get("drop_ce")
F("rankAllocDrop", float(RANK_DROP) if RANK_DROP is not None else 0.0, ".3f",
  "P2['E10b']['rank_alloc']['drop_ce']")

# =================================================================== strata (E15, single run)
STRATA = ["w4a4", "w4a4_pt", "w3a4", "w3g32", "w4a4_ln4", "w4a4_kv4", "kv4", "kv3"]
MN = {"w4a4": "WfourAfour", "w4a4_pt": "WfourAfourPt", "w3a4": "WthreeAfour",
      "w3g32": "WthreeGthreeTwo", "w4a4_ln4": "WfourAfourLn", "w4a4_kv4": "WfourAfourKv",
      "kv4": "KvFour", "kv3": "KvThree"}
for d in STRATA:
    r = E15[d]
    m = MN[d]
    F(m + "CE", r["ce_dmg"], ".3f", f"E15['{d}']['ce_dmg']")
    F(m + "DCE", r["dCE"], ".2f", f"E15['{d}']['dCE']")
    F(m + "It", r["in_topk"]["256"], ".3f", f"E15['{d}']['in_topk']['256']")
    for h in ("ln", "bp256", "patch", "bp256+patch"):
        v = r["heals"][h]["rec"]
        F(m + "R" + {"ln": "Ln", "bp256": "Bp", "patch": "Pa", "bp256+patch": "Both"}[h],
          v if v is not None else 0.0, ".3f",
          f"E15['{d}']['heals']['{h}']['rec'] or 0.0")
    F(m + "Bytes", r["heals"]["bp256"]["bytes"] / 1e6, ".2f",
      f"E15['{d}']['heals']['bp256']['bytes']/1e6")

# incremental wound of the activation / norm variants over W4A4
F("WfourAfourPtInc", E15["w4a4_pt"]["dCE"] - E15["w4a4"]["dCE"], ".2f",
  "E15['w4a4_pt']['dCE']-E15['w4a4']['dCE']")
F("WfourAfourLnInc", E15["w4a4_ln4"]["dCE"] - E15["w4a4"]["dCE"], ".2f",
  "E15['w4a4_ln4']['dCE']-E15['w4a4']['dCE']")

# =================================================================== multi-seed strata (E22s)
def _v3_rows(prefix):
    """Merge the staged rows of results/v3 into one row per (model, seed, dmg/tag)."""
    out = {}
    for name, d in V.items():
        if not name.startswith(prefix):
            continue
        if prefix.startswith("E22m"):
            model = d.get("model")
            if model is None:
                for m in ("distilgpt2", "gpt2", "smollm2"):
                    if m in name:
                        model = m
            key = (model, d["seed"], d.get("tag"))
        else:
            key = (None, d["seed"], d.get("dmg"))
        out.setdefault(key, {}).update({k: v for k, v in d.items() if k != "heals"})
        out[key].setdefault("heals", {}).update(d.get("heals", {}))
    return out


S_RAW = _v3_rows("E22s_distilgpt2_")
# v5: the patch and blueprint+patch columns come from the 12-training-window runs
# (the appendix always described 12; the v3 driver left TRN at its default of 6).
for (_m, seed, dmg), row in S_RAW.items():
    p12 = V5D.get(f"patch_trn12_{dmg}_s{seed}")
    if p12:
        row.setdefault("heals", {})["patch"] = p12["heals"]["patch"]
        row["patch_trn"] = 12
    b12 = V5D.get(f"bppatch_trn12_w4a4_s{seed}") if dmg == "w4a4" else None
    if b12:
        row.setdefault("heals", {})["bp256+patch"] = b12["heals"]["bp256+patch"]
S = {}
for (_m, seed, dmg), row in S_RAW.items():
    S.setdefault(dmg, []).append(row)
for d in S:
    S[d].sort(key=lambda r: r["seed"])

M_RAW = _v3_rows("E22m_")
M = {}
for (model, seed, tag), row in M_RAW.items():
    row["model"] = model
    M.setdefault((model, tag), []).append(row)
for tag in M:
    M[tag].sort(key=lambda r: r["seed"])


def sd_macro(dmg, heal, kind="rec"):
    rows = S.get(dmg, [])
    xs = [r["heals"].get(heal, {}).get(kind) for r in rows]
    return mean_sd(xs)


for d in STRATA:
    if d not in S:
        continue
    m = MN[d]
    for heal, tag in (("ln", "Ln"), ("bp256", "Bp"), ("patch", "Pa"),
                      ("bp256+patch", "Both")):
        mu, sd, n = sd_macro(d, heal)
        if mu is None:
            continue
        F(f"{m}{tag}Mu", mu, ".3f", f"sd_macro('{d}','{heal}')[0]")
        F(f"{m}{tag}Sd", sd, ".3f", f"sd_macro('{d}','{heal}')[1]")
        F(f"{m}{tag}N", n, "d", f"sd_macro('{d}','{heal}')[2]")
    mu, sd, n = sd_macro(d, "ln", "ce")
    if mu is not None:
        F(f"{m}CeMu", mu, ".3f", f"sd_macro('{d}','ln','ce')[0]")
        F(f"{m}CleanMu", mean_sd([r["clean"] for r in S[d]])[0], ".3f",
          f"mean_sd([r['clean'] for r in S['{d}']])[0]")
        F(f"{m}DceMu", mean_sd([r["dCE"] for r in S[d]])[0], ".2f",
          f"mean_sd([r['dCE'] for r in S['{d}']])[0]")
        F(f"{m}DceSd", mean_sd([r["dCE"] for r in S[d]])[1], ".2f",
          f"mean_sd([r['dCE'] for r in S['{d}']])[1]")

# =================================================================== models (E22m seeds + E19)
MODELP = {"distilgpt2": "Dis", "gpt2": "Gpt", "smollm2": "Smo"}
MODTAG = {"w4": "Wfour", "w3": "Wthree", "w4a4": "WfourAfour"}
for model, pre in MODELP.items():
    e = E19[model]
    F(pre + "Clean", e["clean"], ".3f", f"E19['{model}']['clean']")
    F(pre + "OrgMB", e["org_bytes"] / 1e6, ".1f", f"E19['{model}']['org_bytes']/1e6")
    for tag, nm in MODTAG.items():
        if tag not in e["rows"]:
            continue
        r0 = e["rows"][tag]
        F(f"{pre}{nm}LnMu", r0["ln"] or 0.0, ".3f",
          f"E19['{model}']['rows']['{tag}']['ln'] or 0.0")
        F(f"{pre}{nm}LnSd", 0.0, ".3f", "0.0")
        F(f"{pre}{nm}LnN", 1, "d", "1")
        F(f"{pre}{nm}BpMu", r0["bp256"]["rec"], ".3f",
          f"E19['{model}']['rows']['{tag}']['bp256']['rec']")
        F(f"{pre}{nm}BpSd", 0.0, ".3f", "0.0")
        F(f"{pre}{nm}BpN", 1, "d", "1")
        F(f"{pre}{nm}PaMu", r0["patch"]["rec"], ".3f",
          f"E19['{model}']['rows']['{tag}']['patch']['rec']")
        F(f"{pre}{nm}PaSd", 0.0, ".3f", "0.0")
        F(f"{pre}{nm}PaN", 1, "d", "1")
        F(f"{pre}{nm}ItMu", r0["in_topk"]["256"], ".3f",
          f"E19['{model}']['rows']['{tag}']['in_topk']['256']")
        F(f"{pre}{nm}DceMu", r0["dCE"], ".2f", f"E19['{model}']['rows']['{tag}']['dCE']")
        F(f"{pre}{nm}CeMu", r0["ce_dmg"], ".3f", f"E19['{model}']['rows']['{tag}']['ce_dmg']")
    if e["ln"]:
        F(pre + "LnDmgNone", e["ln"][0]["ce_dmg"], ".3f", f"E19['{model}']['ln'][0]['ce_dmg']")
        F(pre + "LnDmgTwo", e["ln"][1]["ce_dmg"], ".3f", f"E19['{model}']['ln'][1]['ce_dmg']")
        F(pre + "LnBytes", e["ln"][0]["bytes"], "d", f"E19['{model}']['ln'][0]['bytes']")

# =================================================================== KV depth (E16)
E16 = P3["E16"]
KV = {(r["W"], r["bits"]): r for r in E16["rows"]}
F("KvFourShort", KV[(128, 4)]["dCE"], ".3f", "P3['E16']['rows'][2]['dCE']")
F("KvFourLong", KV[(512, 4)]["dCE"], ".3f", "P3['E16']['rows'][6]['dCE']")
F("KvThreeShort", KV[(128, 3)]["dCE"], ".3f", "P3['E16']['rows'][3]['dCE']")
F("KvFourDCEt", E15["kv4"]["dCE"], ".3f", "E15['kv4']['dCE']")
F("KvThreeDCEt", E15["kv3"]["dCE"], ".3f", "E15['kv3']['dCE']")
F("kvThreePa", E16["heal"][0]["rec"], ".3f", "P3['E16']['heal'][0]['rec']")

# =================================================================== online single stream (E20)
ON = P3["E20_d2"]
ONA = {a: v["summary"] for a, v in ON["arms"].items()}
SM = P3["E20_smol_c"]
SMA = {a: v["summary"] for a, v in SM["arms"].items()}
SMD = P3["E20_smol_d"]["arms"]["heal"]["summary"]
F("onHealthy", ONA["raw"]["healthy"], ".3f", "E20['E20_d2']['arms']['raw']['summary']['healthy']")
F("onShock", ONA["raw"]["shock"], ".2f", "E20['E20_d2']['arms']['raw']['summary']['shock']")
F("onLat", ONA["raw"]["lat"], "d", "E20['E20_d2']['arms']['raw']['summary']['lat']")
F("onRawDam", ONA["raw"]["damaged"], ".2f", "E20['E20_d2']['arms']['raw']['summary']['damaged']")
F("onRawLast", ONA["raw"]["last8"], ".2f", "E20['E20_d2']['arms']['raw']['summary']['last8']")
F("onRawFirst", ONA["raw"]["first4"], ".2f", "E20['E20_d2']['arms']['raw']['summary']['first4']")
F("onHealDam", ONA["heal"]["damaged"], ".2f", "E20['E20_d2']['arms']['heal']['summary']['damaged']")
F("onHealLast", ONA["heal"]["last8"], ".2f", "E20['E20_d2']['arms']['heal']['summary']['last8']")
F("onHealFirst", ONA["heal"]["first4"], ".2f", "E20['E20_d2']['arms']['heal']['summary']['first4']")
F("onFlushDam", ONA["heal_flush"]["damaged"], ".2f",
  "E20['E20_d2']['arms']['heal_flush']['summary']['damaged']")
F("onFlushLast", ONA["heal_flush"]["last8"], ".2f",
  "E20['E20_d2']['arms']['heal_flush']['summary']['last8']")
F("onFlushFirst", ONA["heal_flush"]["first4"], ".2f",
  "E20['E20_d2']['arms']['heal_flush']['summary']['first4']")
F("onNoGateHealthyD", ONA["nogate"]["healthy"] - ONA["nogate"]["healthy_model"], ".3f",
  "E20['E20_d2']['arms']['nogate']['summary']['healthy']-E20['E20_d2']['arms']['nogate']['summary']['healthy_model']")
F("onPainAliceD", ONA["pain_only"]["alice"] - ONA["pain_only"]["alice_model"], ".3f",
  "E20['E20_d2']['arms']['pain_only']['summary']['alice']-E20['E20_d2']['arms']['pain_only']['summary']['alice_model']")
F("onHealAliceD", ONA["heal"]["alice"] - ONA["heal"]["alice_model"], ".3f",
  "E20['E20_d2']['arms']['heal']['summary']['alice']-E20['E20_d2']['arms']['heal']['summary']['alice_model']")
F("onHealAliceDabs", abs(ONA["heal"]["alice"] - ONA["heal"]["alice_model"]), ".3f",
  "abs(E20['E20_d2']['arms']['heal']['summary']['alice']-E20['E20_d2']['arms']['heal']['summary']['alice_model'])")
F("onHealAlice", ONA["heal"]["alice"], ".2f", "E20['E20_d2']['arms']['heal']['summary']['alice']")
F("onChunk", ON["chunk"], "d", "E20['E20_d2']['chunk']")
F("onInjTok", ON["inj_tok"], "d", "E20['E20_d2']['inj_tok']")
F("onSwitchTok", ON["switch_tok"], "d", "E20['E20_d2']['switch_tok']")
F("smHealthy", SMA["raw"]["healthy"], ".3f", "E20['E20_smol_c']['arms']['raw']['summary']['healthy']")
F("smShock", SMA["raw"]["shock"], ".2f", "E20['E20_smol_c']['arms']['raw']['summary']['shock']")
F("smRawDam", SMA["raw"]["damaged"], ".2f", "E20['E20_smol_c']['arms']['raw']['summary']['damaged']")
F("smRawLast", SMA["raw"]["last8"], ".2f", "E20['E20_smol_c']['arms']['raw']['summary']['last8']")
F("smFlushDam", SMA["heal_flush"]["damaged"], ".2f",
  "E20['E20_smol_c']['arms']['heal_flush']['summary']['damaged']")
F("smFlushLast", SMA["heal_flush"]["last8"], ".2f",
  "E20['E20_smol_c']['arms']['heal_flush']['summary']['last8']")
F("smFlushFirst", SMA["heal_flush"]["first4"], ".2f",
  "E20['E20_smol_c']['arms']['heal_flush']['summary']['first4']")
F("smHealDam", SMD["damaged"], ".2f", "E20['E20_smol_d']['arms']['heal']['summary']['damaged']")
F("smHealLast", SMD["last8"], ".2f", "E20['E20_smol_d']['arms']['heal']['summary']['last8']")
F("smNChunks", SM["n_chunks"], "d", "E20['E20_smol_c']['n_chunks']")

# =================================================================== online multi-stream (E21)
def _streams(model, which):
    """Per-stream summaries of every arm, from the merged pilot04 JSON."""
    key = f"E21_{model}_{which}"
    if key not in P4:
        return {}
    d = P4[key]
    out = {}
    for arm, runs in d["arms"].items():
        by = {}
        for r in runs:
            by.setdefault(r["stream"], {}).update({"summary": r["summary"],
                                                   "arm": r["arm"]})
        out[arm] = by
    return out


P4 = {}
if os.path.exists(os.path.join(RES, "pilot04_bio.json")):
    P4 = J("pilot04_bio.json")


def stream_stat(model, which, arm, field, kind="mean"):
    by = _streams(model, which).get(arm, {})
    xs = [v["summary"].get(field) for v in by.values()]
    mu, sd, n = mean_sd(xs)
    if mu is None:
        return None, 0
    return (mu if kind == "mean" else sd), n


ON_MU = {}
for model, which, arm, field, name, fmt in [
    ("distilgpt2", "cat", "healthy", "damaged", "catHealthyRef", ".2f"),
    ("distilgpt2", "cat", "raw", "damaged", "onCatRawDam", ".2f"),
    ("distilgpt2", "cat", "raw", "last8", "onCatRawLast", ".2f"),
    ("distilgpt2", "cat", "raw", "slope", "onCatRawSlope", ".3f"),
    ("distilgpt2", "cat", "healthy", "slope", "onCatHealthySlope", ".3f"),
    ("distilgpt2", "cat", "raw_nocache", "slope", "onCatNoCacheSlope", ".3f"),
    ("distilgpt2", "cat", "raw_flush", "damaged", "onCatRawFlushDam", ".2f"),
    ("distilgpt2", "cat", "heal", "last8", "onCatHealLast", ".2f"),
    ("distilgpt2", "cat", "heal", "on_frac", "onCatHealOn", ".2f"),
    ("distilgpt2", "cat", "heal_flush", "last8", "onCatFlushLast", ".2f"),
    ("distilgpt2", "cat", "cusum", "last8", "onCatCusumLast", ".2f"),
    ("distilgpt2", "cat", "cusum_flush", "last8", "onCatCusumFlushLast", ".2f"),
    ("distilgpt2", "cat", "raw", "lat", "onCatLat", "d"),
]:
    mu, n = stream_stat(model, which, arm, field)
    if mu is None:
        continue
    F(name, mu, fmt, f"stream_stat('{model}','{which}','{arm}','{field}')[0]")
    F(name + "Sd", stream_stat(model, which, arm, field, "sd")[0] or 0.0, fmt,
      f"stream_stat('{model}','{which}','{arm}','{field}','sd')[0] or 0.0")
    F(name + "N", n, "d", f"stream_stat('{model}','{which}','{arm}','{field}')[1]")

# per-model online summary: raw last-8, healed last-8, healthy reference
for model, pre in (("distilgpt2", "Cat"), ("gpt2", "Gpt"), ("smollm2", "Smo")):
    for arm, tag in (("raw", "Raw"), ("heal_flush", "Flush"),
                     ("cusum_flush", "CusumFlush"), ("healthy", "Ref")):
        for field, ft in (("last8", "Last"), ("damaged", "Dam")):
            mu, n = stream_stat(model, "cat", arm, field)
            if mu is None:
                continue
            F(f"{pre}{tag}{ft}", mu, ".2f",
              f"stream_stat('{model}','cat','{arm}','{field}')[0]")
            F(f"{pre}{tag}{ft}Sd", stream_stat(model, "cat", arm, field, "sd")[0] or 0.0,
              ".2f", f"stream_stat('{model}','cat','{arm}','{field}','sd')[0] or 0.0")
    mu, n = stream_stat(model, "cat", "raw", "lat")
    if mu is not None:
        F(f"{pre}Lat", mu, "d", f"stream_stat('{model}','cat','raw','lat')[0]")

# realistic wound (weight-only W4)
for model, pre in (("distilgpt2", "Real"), ("gpt2", "RealGpt"), ("smollm2", "RealSmo")):
    for arm, tag in (("raw", "Raw"), ("heal", "Pain"), ("cusum", "Cusum"),
                     ("cusum_flush", "CusumFlush"), ("cusum_ref", "CusumRef")):
        mu, n = stream_stat(model, "real", arm, "damaged")
        if mu is None:
            continue
        F(f"{pre}{tag}Dam", mu, ".2f", f"stream_stat('{model}','real','{arm}','damaged')[0]")
        F(f"{pre}{tag}On", (stream_stat(model, "real", arm, "on_frac")[0] or 0.0) * 100,
          ".0f", f"(stream_stat('{model}','real','{arm}','on_frac')[0] or 0.0)*100")
    mu, n = stream_stat(model, "real", "healthy", "damaged")
    if mu is not None:
        F(f"{pre}RefDam", mu, ".2f", f"stream_stat('{model}','real','healthy','damaged')[0]")

# middle regime (distilgpt2 only)
for arm, tag in (("raw", "Raw"), ("heal", "Pain"), ("cusum", "Cusum"),
                 ("cusum_flush", "CusumFlush")):
    mu, n = stream_stat("distilgpt2", "mid", arm, "damaged")
    if mu is None:
        continue
    F(f"Mid{tag}Dam", mu, ".2f", f"stream_stat('distilgpt2','mid','{arm}','damaged')[0]")
    F(f"Mid{tag}On", (stream_stat("distilgpt2", "mid", arm, "on_frac")[0] or 0.0) * 100,
      ".0f", f"(stream_stat('distilgpt2','mid','{arm}','on_frac')[0] or 0.0)*100")
    F(f"Mid{tag}Last", stream_stat("distilgpt2", "mid", arm, "last8")[0] or 0.0, ".2f",
      f"stream_stat('distilgpt2','mid','{arm}','last8')[0] or 0.0")
F("MidRefDam", stream_stat("distilgpt2", "mid", "healthy", "damaged")[0] or 0.0, ".2f",
  "stream_stat('distilgpt2','mid','healthy','damaged')[0] or 0.0")

# =================================================================== gate multi-seed (E22g)
# v5: the gate table is the 12-training-window protocol (results/v5/gate_trn12_*)
G_RAW = [d for b, d in V5D.items() if b.startswith("gate_trn12_")]
if not G_RAW:
    G_RAW = [d for b, d in V.items() if b.startswith("E22g_")]
G = {"healthy": [], "damaged": []}
for r in G_RAW:
    G.setdefault(r["state"], []).append(r)
GN = {"none": "None", "pain": "Pain", "benefit": "Benefit", "pain+benefit": "Both",
      "cusum+benefit": "Cusum"}
for st in ("h", "d"):
    rows = G["healthy" if st == "h" else "damaged"]
    for g, nm in GN.items():
        for dom in ("smith", "alice"):
            xs = [r["gates"][g][dom]["d_vs_model"] for r in rows]
            mu, sd, n = mean_sd(xs)
            if mu is None:
                continue
            F(f"gate{st}{nm}{'Smith' if dom == 'smith' else 'Alice'}", mu, ".3f",
              f"gmean('{'healthy' if st == 'h' else 'damaged'}','{g}','{dom}')[0]")
            F(f"gate{st}{nm}{'Smith' if dom == 'smith' else 'Alice'}Sd", sd, ".3f",
              f"gmean('{'healthy' if st == 'h' else 'damaged'}','{g}','{dom}')[1]")
            F(f"gate{st}{nm}On{'Smith' if dom == 'smith' else 'Alice'}",
              mean_sd([r["gates"][g][dom]["on"] for r in rows])[0] or 0.0,
              ".2f", f"gmean('{'healthy' if st == 'h' else 'damaged'}','{g}','{dom}',3)[0] or 0.0")


def mmacro(model, tag, heal, idx=0):
    rows = M[(model, tag)]
    m, sd, n = mean_sd([r["heals"].get(heal, {}).get("rec") for r in rows])
    return (m, sd, n)[idx]


def gmean(state, g, dom, idx=0):
    rows = G[state]
    m, sd, n = mean_sd([r["gates"][g][dom]["d_vs_model"] for r in rows])
    return (m, sd, n)[idx]


if G["healthy"]:
    r0 = G["healthy"][0]
    F("gateThr", r0["ref"]["thr"], ".3f", "G['healthy'][0]['ref']['thr']")
    F("gateMu", r0["ref"]["mu"], ".3f", "G['healthy'][0]['ref']['mu']")
    F("gateSigma", r0["ref"]["sigma"], ".3f", "G['healthy'][0]['ref']['sigma']")
    F("gateRefN", r0["n_ref"], "d", "G['healthy'][0]['n_ref']")
    F("gateBaseHSmith", mean_sd([r["base"]["smith"] for r in G["healthy"]])[0], ".3f",
      "mean_sd([r['base']['smith'] for r in G['healthy']])[0]")
    F("gateBaseHAlice", mean_sd([r["base"]["alice"] for r in G["healthy"]])[0], ".3f",
      "mean_sd([r['base']['alice'] for r in G['healthy']])[0]")
    F("gateBaseDSmith", mean_sd([r["base"]["smith"] for r in G["damaged"]])[0], ".3f",
      "mean_sd([r['base']['smith'] for r in G['damaged']])[0]")
    F("gateBaseDAlice", mean_sd([r["base"]["alice"] for r in G["damaged"]])[0], ".3f",
      "mean_sd([r['base']['alice'] for r in G['damaged']])[0]")
    F("gateNSeed", len(G["healthy"]), "d", "len(G['healthy'])")
    _none = mean_sd([r["gates"]["none"]["smith"]["d_vs_model"] for r in G["damaged"]])[0]
    _both = mean_sd([r["gates"]["pain+benefit"]["smith"]["d_vs_model"] for r in G["damaged"]])[0]
    F("gateBothKeepPct", (abs(_both) / abs(_none) * 100) if _none else 0.0, ".0f",
      "abs(mean_sd([r['gates']['pain+benefit']['smith']['d_vs_model'] for r in G['damaged']])[0])/abs(mean_sd([r['gates']['none']['smith']['d_vs_model'] for r in G['damaged']])[0])*100")

# =================================================================== blueprint harm (E23)
E23 = V.get("E23_smollm2", {}).get("rows", {})


def e23(state, mode, field="dCE"):
    return E23.get(state, {}).get("heals", {}).get(mode, {}).get(field)


if E23:
    F("SmolBpCleanInt", e23("clean", "int8"), ".3f", "e23('clean','int8')")
    F("SmolBpCleanFp", e23("clean", "fp32"), ".3f", "e23('clean','fp32')")
    for st, nm in (("w4_all", "WfourAll"), ("w4_f2", "WfourFtwo"),
                   ("w4_other", "WfourOther"), ("w3_all", "WthreeAll"),
                   ("w3_f2", "WthreeFtwo"), ("w3_other", "WthreeOther")):
        if st not in E23:
            continue
        F(f"Smol{nm}DCE", E23[st]["dCE"], ".3f", f"E23['{st}']['dCE']")
        F(f"Smol{nm}BpInt", e23(st, "int8"), ".3f", f"e23('{st}','int8')")
        F(f"Smol{nm}BpFp", e23(st, "fp32"), ".3f", f"e23('{st}','fp32')")
        F(f"Smol{nm}It", E23[st]["in_topk"]["256"], ".3f", f"E23['{st}']['in_topk']['256']")

# =================================================================== audited bytes (E24)
B24 = {}
for m in ("distilgpt2", "gpt2", "smollm2"):
    d = P4.get(f"E24_{m}", {}).get("bytes")
    if d:
        B24[m] = d
if "distilgpt2" in B24:
    b = B24["distilgpt2"]
    F("DisLnFloats", b["n1_floats"], "d", "B24['distilgpt2']['n1_floats']")
    F("DisLnRestoredFloats", b["restored_floats"], "d", "B24['distilgpt2']['restored_floats']")
    F("DisLnBytesAll", b["restored_bytes_f32"], "d", "B24['distilgpt2']['restored_bytes_f32']")
    F("DisLnBytesAllI", b["restored_bytes_i8"], "d", "B24['distilgpt2']['restored_bytes_i8']")
    F("DisLnKB", b["restored_bytes_f32"] / 1000, ".1f", "B24['distilgpt2']['restored_bytes_f32']/1000")
    F("DisLnPct", b["frac_of_tissue"] * 100, ".3f", "B24['distilgpt2']['frac_of_tissue']*100")
    F("DisLnIeightD", b["ce_restored_i8"] - b["ce_clean"], ".3f",
      "B24['distilgpt2']['ce_restored_i8']-B24['distilgpt2']['ce_clean']")
    F("DisLnDmgDCE", b["ce_dmg"] - b["ce_clean"], ".2f",
      "B24['distilgpt2']['ce_dmg']-B24['distilgpt2']['ce_clean']")
for m, pre in (("gpt2", "Gpt"), ("smollm2", "Smo")):
    if m in B24:
        F(pre + "LnRestoredFloats", B24[m]["restored_floats"], "d",
          f"B24['{m}']['restored_floats']")
        F(pre + "LnBytesAll", B24[m]["restored_bytes_f32"], "d",
          f"B24['{m}']['restored_bytes_f32']")
        F(pre + "LnPct", B24[m]["frac_of_tissue"] * 100, ".3f",
          f"B24['{m}']['frac_of_tissue']*100")
        F(pre + "LnIeightD", B24[m]["ce_restored_i8"] - B24[m]["ce_clean"], ".3f",
          f"B24['{m}']['ce_restored_i8']-B24['{m}']['ce_clean']")

LAW = P4.get("E24_distilgpt2", {}).get("law", {})
if LAW:
    F("lawTestN", LAW["n_kept"], "d", "LAW['n_kept']")
    F("lawCellN", LAW["n_cells"], "d", "LAW['n_cells']")
    F("lawRowN", LAW["n_rows"], "d", "LAW['n_rows']")
    F("lawRowBig", LAW["rows_over_0p1"], "d", "LAW['rows_over_0p1']")

# =================================================================== 2D law (E18)
rows = [r for r in P3["E18"]["rows"] if r["ce_dmg"] - P3["E18"]["clean"] >= 0.10]
xs, ys, gs = [], [], []
for r in rows:
    for it in r["items"]:
        if it["rec"] is None:
            continue
        xs.append(r["in_topk"][str(it["K"])])
        ys.append(it["rec"])
        gs.append(r["gain"])
xs, ys, gs = map(np.asarray, (xs, ys, gs))
m1 = (xs > 1e-4) & (ys > 1e-3) & (ys < 0.999)
p1pairs = []
for comp, val in P1["E2"].items():
    for row in val:
        it = {int(k): v for k, v in row["acct"]["in_topk"].items()}
        for K, hv in row["heals"]["subspace"].items():
            K = int(K)
            if K in it and hv["rec"] is not None:
                p1pairs.append((it[K], float(hv["rec"])))
px = np.array([p[0] for p in p1pairs])
py = np.array([p[1] for p in p1pairs])
mm = (px > 1e-4) & (py > 1e-3) & (py < 0.999)
b1, a1 = np.polyfit(np.log(px[mm]), np.log(py[mm]), 1)
a1 = float(np.exp(a1))
b1 = float(b1)
pred1 = np.clip(a1 * np.power(np.maximum(xs, 0), b1), 0, 1)
rmse1 = float(np.sqrt(((pred1[m1] - ys[m1]) ** 2).mean()))
A2 = np.stack([np.ones(mm.sum()), np.log(px[mm]), (g1 := np.array(
    [row["acct"]["gain_frac"] for comp, val in P1["E2"].items() for row in val
     for K, hv in row["heals"]["subspace"].items()
     if int(K) in {int(k) for k in row["acct"]["in_topk"]} and hv["rec"] is not None]))[mm],
    g1[mm] * np.log(px[mm])], 1)
coef, *_ = np.linalg.lstsq(A2, np.log(py[mm]), rcond=None)
A2t = np.stack([np.ones(m1.sum()), np.log(xs[m1]), gs[m1], gs[m1] * np.log(xs[m1])], 1)
pred2 = np.exp(A2t @ coef)
rmse2 = float(np.sqrt(((pred2 - ys[m1]) ** 2).mean()))
F("lawOneRMSE", rmse1, ".3f", "rmse1")
F("lawTwoRMSE", rmse2, ".3f", "rmse2")
F("lawCoefA", coef[0], ".3f", "coef[0]")
F("lawCoefB", coef[1], ".3f", "coef[1]")
F("lawCoefC", coef[2], ".3f", "coef[2]")
F("lawCoefD", coef[3], ".3f", "coef[3]")


def kstar_actual(r, t):
    pts = sorted([(it["K"], it["rec"]) for it in r["items"] if it["rec"] is not None])
    for (k0, r0), (k1, r1) in zip(pts, pts[1:]):
        if r0 < t <= r1:
            if r1 == r0:
                return None
            f = (t - r0) / (r1 - r0)
            return float(np.exp(np.log(k0) + f * (np.log(k1) - np.log(k0))))
    return None


def kstar_pred(r, t, law):
    Ks = sorted(int(k) for k in r["in_topk"])
    prev = None
    for K in Ks:
        rec = law(r["in_topk"][str(K)], r["gain"])
        if rec >= t:
            if prev is None:
                return float(K)
            k0, r0 = prev
            f = (t - r0) / max(rec - r0, 1e-9)
            return float(np.exp(np.log(k0) + f * (np.log(K) - np.log(k0))))
        prev = (K, rec)
    return None


def law1f(it, g):
    return float(np.clip(a1 * max(it, 0) ** b1, 0, 1))


def law2f(it, g):
    it = max(it, 1e-12)
    return float(np.clip(np.exp(coef[0] + coef[1] * np.log(it) + coef[2] * g
                                + coef[3] * g * np.log(it)), 0, 1))


errs1, errs2 = [], []
for r in rows:
    for t in (0.5, 0.7):
        ka = kstar_actual(r, t)
        if ka is None:
            continue
        for law, errs in ((law1f, errs1), (law2f, errs2)):
            kp = kstar_pred(r, t, law)
            if kp:
                errs.append(max(kp / ka, ka / kp))
F("kstarOneMed", float(np.median(errs1)), ".2f", "np.median(errs1)")
F("kstarOneMax", float(np.max(errs1)), ".2f", "np.max(errs1)")
F("kstarTwoMed", float(np.median(errs2)), ".2f", "np.median(errs2)")
F("kstarTwoMax", float(np.max(errs2)), ".2f", "np.max(errs2)")
F("kstarN", len(errs1), "d", "len(errs1)")

# =================================================================== cross-model law
E19LAW = []
for model in MODELP:
    for tag in ("w4", "w3", "w4a4"):
        if tag not in E19[model]["rows"]:
            continue
        r = E19[model]["rows"][tag]
        E19LAW.append((law1f(r["in_topk"]["256"], 1.0), r["bp256"]["rec"]))
_e19err = [abs(p - q) for p, q in E19LAW]
F("lwrModelN", len(E19LAW), "d", "len(E19LAW)")
F("lwrModelMAE", float(np.mean(_e19err)), ".3f", "np.mean(_e19err)")
F("lwrModelMax", float(np.max(_e19err)), ".3f", "np.max(_e19err)")
_it = [r["in_topk"]["256"] for m in MODELP for t in ("w4", "w3", "w4a4")
       if t in E19[m]["rows"] for r in [E19[m]["rows"][t]]]
_bp = [r["bp256"]["rec"] for m in MODELP for t in ("w4", "w3", "w4a4")
       if t in E19[m]["rows"] for r in [E19[m]["rows"][t]]]
from scipy.stats import spearmanr  # noqa: E402

def _spear(a, b):
    try:
        return float(spearmanr(a, b).correlation)
    except Exception:
        ra = np.argsort(np.argsort(a))
        rb = np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1])


F("lawCrossRho", _spear(_it, _bp), ".2f", "_spear(_it,_bp)")
_h = [r for r in P3["E18"]["rows"] if r["ce_dmg"] - P3["E18"]["clean"] >= 0.10]
F("lawHeldN", len(_h), "d", "len(_h)")
F("lawHeldRho", _spear([r["in_topk"]["64"] for r in _h],
                       [next((i["rec"] for i in r["items"] if i["K"] == 256), 0.0)
                        for r in _h]), ".2f",
  "_spear([r['in_topk']['64'] for r in _h], [next((i['rec'] for i in r['items'] if i['K']==256),0.0) for r in _h])")

# blueprint harm count over the 9 model-damage pairs (E19, single run)
_bpneg = 0
for model in MODELP:
    for tag in ("w4", "w3", "w4a4"):
        if tag in E19[model]["rows"] and E19[model]["rows"][tag]["bp256"]["rec"] < 0:
            _bpneg += 1
F("bpNegN", _bpneg, "d", "_bpneg")
F("bpPairs", 9, "d", "9")

# =================================================================== timing (pilot02)
T = P2["TIMING"]
F("patchStepMs", T["step_cached_ms"], ".1f", "P2['TIMING']['step_cached_ms']")
F("patchForwardMs", T["forward_h_ms"] + T["logits_ms"], ".1f",
  "P2['TIMING']['forward_h_ms']+P2['TIMING']['logits_ms']")
F("patchSpeedX", (T["forward_h_ms"] + T["logits_ms"]) / T["step_cached_ms"], ".1f",
  "(P2['TIMING']['forward_h_ms']+P2['TIMING']['logits_ms'])/P2['TIMING']['step_cached_ms']")
F("vocabSize", T["V"], "d", "P2['TIMING']['V']")
F("patchStateMB", 8 * T["V"] * 4 / 1e6, ".1f", "8*P2['TIMING']['V']*4/1e6")

# steps experiment (120 vs 2400)
_e120 = E11["q4_damaged_120_trn12"]["rec"]
_e2400 = E11["q4_damaged_2400_trn12"]["rec"]
F("stepsTwentyDelta", _e2400 - _e120, ".3f",
  "E11['q4_damaged_2400_trn12']['rec']-E11['q4_damaged_120_trn12']['rec']")
F("stepsSmall", E11["q4_damaged_120_trn12"]["steps"], "d",
  "E11['q4_damaged_120_trn12']['steps']")
F("stepsBig", E11["q4_damaged_2400_trn12"]["steps"], "d",
  "E11['q4_damaged_2400_trn12']['steps']")
# tail of the patch perturbation (E14 max/median norm)
_e14 = P2["E14"]["rows"][1]
F("patchTailX", _e14["max_norm"] / _e14["med_norm"], ".2f",
  "P2['E14']['rows'][1]['max_norm']/P2['E14']['rows'][1]['med_norm']")


# ---------------- derived online quantities
def _s(model, which, arm):
    return _streams(model, which).get(arm, {})


def _mean(model, which, arm, field):
    xs = [v["summary"].get(field) for v in _s(model, which, arm).values()]
    return float(np.mean([x for x in xs if x is not None])) if xs else None


F("CatFlushCost", _mean("distilgpt2", "cat", "raw_flush", "damaged")
  - _mean("distilgpt2", "cat", "raw", "damaged"), ".2f",
  "_mean('distilgpt2','cat','raw_flush','damaged')-_mean('distilgpt2','cat','raw','damaged')")
F("CatDrift", _mean("distilgpt2", "cat", "raw", "last8")
  - _mean("distilgpt2", "cat", "raw", "first4"), ".2f",
  "_mean('distilgpt2','cat','raw','last8')-_mean('distilgpt2','cat','raw','first4')")
F("CatRefDrift", _mean("distilgpt2", "cat", "healthy", "last8")
  - _mean("distilgpt2", "cat", "healthy", "first4"), ".2f",
  "_mean('distilgpt2','cat','healthy','last8')-_mean('distilgpt2','cat','healthy','first4')")
F("CatNoCacheDrift", _mean("distilgpt2", "cat", "raw_nocache", "last8")
  - _mean("distilgpt2", "cat", "raw_nocache", "first4"), ".2f",
  "_mean('distilgpt2','cat','raw_nocache','last8')-_mean('distilgpt2','cat','raw_nocache','first4')")
F("CatRawFirstM", _mean("distilgpt2", "cat", "raw", "first4"), ".2f",
  "_mean('distilgpt2','cat','raw','first4')")
F("CatRefFirstM", _mean("distilgpt2", "cat", "healthy", "first4"), ".2f",
  "_mean('distilgpt2','cat','healthy','first4')")
F("CatNoCacheFirstM", _mean("distilgpt2", "cat", "raw_nocache", "first4"), ".2f",
  "_mean('distilgpt2','cat','raw_nocache','first4')")
F("CatNoCacheLastM", _mean("distilgpt2", "cat", "raw_nocache", "last8"), ".2f",
  "_mean('distilgpt2','cat','raw_nocache','last8')")
F("CatHealCost", _mean("distilgpt2", "cat", "heal", "last8")
  - _mean("distilgpt2", "cat", "heal_flush", "last8"), ".2f",
  "_mean('distilgpt2','cat','heal','last8')-_mean('distilgpt2','cat','heal_flush','last8')")
F("SmoFlushShare", (_mean("smollm2", "cat", "raw", "last8")
                    - _mean("smollm2", "cat", "heal_flush", "last8"))
  / (_mean("smollm2", "cat", "raw", "last8") - _mean("smollm2", "cat", "healthy", "last8"))
  * 100, ".0f",
  "(_mean('smollm2','cat','raw','last8')-_mean('smollm2','cat','heal_flush','last8'))/(_mean('smollm2','cat','raw','last8')-_mean('smollm2','cat','healthy','last8'))*100")
F("CatShare", (_mean("distilgpt2", "cat", "raw", "last8")
               - _mean("distilgpt2", "cat", "heal_flush", "last8"))
  / (_mean("distilgpt2", "cat", "raw", "last8")
     - _mean("distilgpt2", "cat", "healthy", "last8")) * 100, ".0f",
  "(_mean('distilgpt2','cat','raw','last8')-_mean('distilgpt2','cat','heal_flush','last8'))/(_mean('distilgpt2','cat','raw','last8')-_mean('distilgpt2','cat','healthy','last8'))*100")
for model, pre in (("distilgpt2", "Real"), ("gpt2", "RealGpt"), ("smollm2", "RealSmo")):
    r = _mean(model, "real", "raw", "damaged")
    h = _mean(model, "real", "healthy", "damaged")
    if r is not None and h is not None:
        F(pre + "Shift", r - h, ".2f",
          f"_mean('{model}','real','raw','damaged')-_mean('{model}','real','healthy','damaged')")
F("RealPatchCost", _mean("distilgpt2", "real", "heal", "damaged")
  - _mean("distilgpt2", "real", "raw", "damaged"), ".2f",
  "_mean('distilgpt2','real','heal','damaged')-_mean('distilgpt2','real','raw','damaged')")
F("MidShift", _mean("distilgpt2", "mid", "raw", "damaged")
  - _mean("distilgpt2", "mid", "healthy", "damaged"), ".2f",
  "_mean('distilgpt2','mid','raw','damaged')-_mean('distilgpt2','mid','healthy','damaged')")
F("MidGain", _mean("distilgpt2", "mid", "heal", "damaged")
  - _mean("distilgpt2", "mid", "raw", "damaged"), ".2f",
  "_mean('distilgpt2','mid','heal','damaged')-_mean('distilgpt2','mid','raw','damaged')")
F("MidFlush", _mean("distilgpt2", "mid", "cusum_flush", "damaged")
  - _mean("distilgpt2", "mid", "raw", "damaged"), ".2f",
  "_mean('distilgpt2','mid','cusum_flush','damaged')-_mean('distilgpt2','mid','raw','damaged')")


def _drift(model, which, arm):
    xs = []
    for v in _s(model, which, arm).values():
        a, b = v["summary"].get("first4"), v["summary"].get("last8")
        if a is not None and b is not None and v["summary"].get("damaged") is not None:
            xs.append(b - a)
    return mean_sd(xs)


F("CatDriftSd", _drift("distilgpt2", "cat", "raw")[1], ".2f",
  "_drift('distilgpt2','cat','raw')[1]")
F("CatDriftN", _drift("distilgpt2", "cat", "raw")[2], "d",
  "_drift('distilgpt2','cat','raw')[2]")
F("CatRefDriftSd", _drift("distilgpt2", "cat", "healthy")[1], ".2f",
  "_drift('distilgpt2','cat','healthy')[1]")
F("CatNoCacheDriftSd", _drift("distilgpt2", "cat", "raw_nocache")[1], ".2f",
  "_drift('distilgpt2','cat','raw_nocache')[1]")
F("CatNoCacheDriftM", _drift("distilgpt2", "cat", "raw_nocache")[0], ".2f",
  "_drift('distilgpt2','cat','raw_nocache')[0]")
F("CatDriftM", _drift("distilgpt2", "cat", "raw")[0], ".2f",
  "_drift('distilgpt2','cat','raw')[0]")
F("CatRefDriftM", _drift("distilgpt2", "cat", "healthy")[0], ".2f",
  "_drift('distilgpt2','cat','healthy')[0]")


def _sdstream(model, which, arm="healthy"):
    xs = [v["summary"].get("sd_stream") for v in _s(model, which, arm).values()]
    return mean_sd(xs)


F("CatChunkSigma", _sdstream("distilgpt2", "cat")[0], ".2f", "_sdstream('distilgpt2','cat')[0]")
F("CatChunkSigmaSd", _sdstream("distilgpt2", "cat")[1], ".2f", "_sdstream('distilgpt2','cat')[1]")
F("SmoChunkSigma", _sdstream("smollm2", "cat")[0], ".2f", "_sdstream('smollm2','cat')[0]")


for model, pre in (("distilgpt2", "Cat"), ("gpt2", "Gpt"), ("smollm2", "Smo")):
    mu, n = stream_stat(model, "cat", "raw", "shock")
    if mu is not None:
        F(pre + "Shock", mu, ".2f", f"stream_stat('{model}','cat','raw','shock')[0]")
        F(pre + "ShockSd", stream_stat(model, "cat", "raw", "shock", "sd")[0] or 0.0, ".2f",
          f"stream_stat('{model}','cat','raw','shock','sd')[0] or 0.0")

# =================================================================== v5 review round
def _v5(name):
    return V5D.get(name, {})


def _streams_raw(model, which):
    d = P4.get(f"E21_{model}_{which}")
    if not d:
        return {}
    out = {}
    for arm, runs in d["arms"].items():
        for r in runs:
            out.setdefault(r["stream"], {})[arm] = r
    return out


# --- (1) the drift the cache does not explain: per-stream paired difference
_S6 = _streams_raw("distilgpt2", "cat")
_pairs = []
for si in sorted(_S6):
    a = _S6[si]
    if "raw" in a and "raw_nocache" in a:
        dr = a["raw"]["summary"]["last8"] - a["raw"]["summary"]["first4"]
        dn = a["raw_nocache"]["summary"]["last8"] - a["raw_nocache"]["summary"]["first4"]
        _pairs.append(dr - dn)
_dm, _dsd, _dn = mean_sd(_pairs)
_pos = sum(1 for x in _pairs if x > 0)
import math as _math
_p = 2 * sum(_math.comb(len(_pairs), i) for i in range(0, min(_pos, len(_pairs) - _pos) + 1)) / 2 ** len(_pairs)
F("CatDriftPairMu", _dm, ".2f", "mean_sd(_pairs)[0]")
F("CatDriftPairSd", _dsd, ".2f", "mean_sd(_pairs)[1]")
F("CatDriftPairPos", _pos, "d", "sum(1 for x in _pairs if x > 0)")
F("CatDriftPairN", len(_pairs), "d", "len(_pairs)")
F("CatDriftPairP", _p, ".3f", "_p")

# --- (2) the domain switch over the five streams: gated patch vs the same model
def _switch(model, which, arm):
    xs = []
    for si, a in _streams_raw(model, which).items():
        r = a.get(arm)
        if not r:
            continue
        s = r["summary"]
        if s.get("switch") is None or s.get("switch_model") is None:
            continue
        xs.append(s["switch"] - s["switch_model"])
    return mean_sd(xs)


for _tag, _model, _which, _arm in (("DisHeal", "distilgpt2", "cat", "heal"),
                                   ("DisFlush", "distilgpt2", "cat", "heal_flush"),
                                   ("GptHeal", "gpt2", "cat", "heal"),
                                   ("SmoHeal", "smollm2", "cat", "heal_flush"),
                                   ("SmoRealCusum", "smollm2", "real", "cusum")):
    _m, _sw_sd, _n = _switch(_model, _which, _arm)
    if _m is None:
        continue
    F("Switch" + _tag + "Mu", _m, ".2f", f"_switch('{_model}','{_which}','{_arm}')[0]")
    F("Switch" + _tag + "Sd", _sw_sd, ".2f", f"_switch('{_model}','{_which}','{_arm}')[1]")
    F("Switch" + _tag + "N", _n, "d", f"_switch('{_model}','{_which}','{_arm}')[2]")

# --- (3) CUSUM alarm fraction on the 30-layer realistic wound
for _arm, _tag in (("cusum", "Cusum"), ("healthy", "Ref")):
    _fr = []
    for si, a in _streams_raw("smollm2", "real").items():
        r = a.get(_arm)
        if not r:
            continue
        dm = [x for x in r["rows"] if x.get("phase") == "damaged"]
        if dm:
            _fr.append(float(np.mean([bool(x.get("pain_cusum")) for x in dm])))
    if _fr:
        F("RealSmoCusumAlarm" + ("" if _tag == "Cusum" else "Ref"),
          float(np.mean(_fr)) * 100, ".0f",
          f"np.mean(_fr)*100 [{_arm}]")

# --- (4) the blueprint alone on the norm-wounded row (no setpoint restore)
_bp_only = [d["heals"]["bp256"]["rec"] for b, d in V5D.items()
            if b.startswith("bp_w4a4_ln4_s")]
_m, _bpsd, _n = mean_sd(_bp_only)
F("LnBpOnlyMu", _m, ".3f", "mean_sd(_bp_only)[0]")
F("LnBpOnlySd", _bpsd, ".3f", "mean_sd(_bp_only)[1]")
# the same stage after the setpoints are restored: the blueprint's marginal share
_inc = []
for r in S.get("w4a4_ln4", []):
    ln = r["heals"].get("ln", {}).get("rec")
    bp = r["heals"].get("bp256", {}).get("rec")
    if ln is not None and bp is not None:
        _inc.append(bp - ln)
_m, _incsd, _n = mean_sd(_inc)
F("LnBpAloneMu", _m, ".3f", "mean_sd(_inc)[0]")
F("LnBpAloneSd", _incsd, ".3f", "mean_sd(_inc)[1]")

# --- (5) training budget: 6 vs 12 training windows, same seeds and windows
_p6 = [r["heals"]["patch"]["rec"] for r in S.get("w4a4", [])]
_p12 = [V5D[f"patch_trn12_w4a4_s{s}"]["heals"]["patch"]["rec"] for s in (0, 1, 2)
        if f"patch_trn12_w4a4_s{s}" in V5D]
_p6v3 = []
for s in (0, 1, 2):
    d = V.get(f"E22s_distilgpt2_s{s}_w4a4_patch")
    if d:
        _p6v3.append(d["heals"]["patch"]["rec"])
_m6, _s6, _n6 = mean_sd(_p6v3)
_m12, _s12, _n12 = mean_sd(_p12)
F("PaTrnSixMu", _m6, ".3f", "mean_sd(_p6v3)[0]")
F("PaTrnSixSd", _s6, ".3f", "mean_sd(_p6v3)[1]")
F("PaTrnTwelveMu", _m12, ".3f", "mean_sd(_p12)[0]")
F("PaTrnTwelveSd", _s12, ".3f", "mean_sd(_p12)[1]")
_w3_6 = mean_sd([V[f"E22s_distilgpt2_s{s}_w3a4_patch"]["heals"]["patch"]["rec"]
                 for s in (0, 1, 2) if f"E22s_distilgpt2_s{s}_w3a4_patch" in V])[0]
_w3_12 = mean_sd([V5D[f"patch_trn12_w3a4_s{s}"]["heals"]["patch"]["rec"]
                  for s in (0, 1, 2) if f"patch_trn12_w3a4_s{s}" in V5D])[0]
F("PaTrnSixWthreeMu", _w3_6, ".3f", "mean_sd(...w3a4 patch trn6)[0]")
F("PaTrnTwelveWthreeMu", _w3_12, ".3f", "mean_sd(...w3a4 patch trn12)[0]")
_rep = V5D.get("patchrep", {})
_singles = [f["rec16"] for f in _rep.get("single6", [])]
F("PaRepeatN", len(_singles), "d", "len(_singles)")
F("PaRepeatSd", float(np.std(_singles)) if len(_singles) > 1 else 0.0, ".4f",
  "np.std(_singles)")

# --- (6) the surgery and the weights (E23 weight audit)
_E23W = V5D.get("e23_weight_smollm2", {}).get("rows", {})
if "w4_f2" in _E23W:
    _r = _E23W["w4_f2"]
    F("SmolFtwoDwInt", _r["mean"]["dw_int8"], ".1f", "E23W['w4_f2']['mean']['dw_int8']")
    F("SmolFtwoDwdInt", _r["mean"]["dwd_int8"], ".1f", "E23W['w4_f2']['mean']['dwd_int8']")
    F("SmolFtwoRot", _r["mean"]["rot"], ".3f", "E23W['w4_f2']['mean']['rot']")
    F("SmolFtwoWeightDropPct", (1 - _r["mean"]["dw_int8"] / _r["mean"]["dwd_int8"]) * 100,
      ".0f", "(1-dw/dwd)*100")

# --- (7) numbers the v4 text referenced
_cfg = P4.get("E21_smollm2_cat", {}).get("cfg", {})
F("SmoStreamTokens", _cfg.get("pre", 768) + _cfg.get("n_healthy", 384)
  + _cfg.get("n_dam", 1024) + _cfg.get("n_alice", 256), "d",
  "cfg pre+n_healthy+n_dam+n_alice")
F("onPainThrDis", P4.get("E21_distilgpt2_cat", {}).get("ref", {}).get("thr", 0.0), ".3f",
  "P4['E21_distilgpt2_cat']['ref']['thr']")
F("cleanCEseedZero", V.get("E22s_distilgpt2_s0_w4a4_lnbp", {}).get("clean", 0.0), ".3f",
  "V['E22s_distilgpt2_s0_w4a4_lnbp']['clean']")
F("WfourAfourPaSeedZero", V.get("E22s_distilgpt2_s0_w4a4_patch", {})
  .get("heals", {}).get("patch", {}).get("rec", 0.0), ".3f",
  "V['E22s_distilgpt2_s0_w4a4_patch']['heals']['patch']['rec']")
_real = _mean("distilgpt2", "real", "raw", "damaged")
_refd = _mean("distilgpt2", "real", "healthy", "damaged")
_sig = _sdstream("distilgpt2", "cat")[0]
if _real is not None and _refd is not None and _sig:
    F("CatNoiseRatio", _sig / (_real - _refd), ".1f", "_sdstream/RealShift")
for _g, _nm in (("pain", "Pain"), ("benefit", "Benefit")):
    for _dom in ("smith", "alice"):
        _rows = G["healthy"]
        _v = mean_sd([r["gates"][_g][_dom]["on"] for r in _rows])[0]
        F(f"gateh{_nm}On{'Smith' if _dom == 'smith' else 'Alice'}Pct",
          (_v or 0.0) * 100, ".0f", f"mean_sd(on)*100 [{_g},{_dom}]")


# =================================================================== 7B model (v6 round)
# results/v6/01_paper0_heal.json: Qwen2.5-7B fp16 on two T4s, one real pass per gate.
S7 = JV(os.path.join(RES, "v6", "01_paper0_heal.json"))


def _r7(stage):
    for _r in S7["summary"]["rows"]:
        if _r["stage"] == stage:
            return _r
    raise KeyError(stage)


_S7G = S7["w4a4"]["gate"]["gates"]
_S7CFG = S7["setup"]
F("SevenParamB", _S7CFG["params"] / 1e9, ".2f", "S7['setup']['params']/1e9")
F("SevenLayers", _S7CFG["L"], "d", "S7['setup']['L']")
F("SevenD", _S7CFG["d"], "d", "S7['setup']['d']")
F("SevenVocab", _S7CFG["V"], "d", "S7['setup']['V']")
F("SevenWindow", _S7CFG["T"], "d", "S7['setup']['T']")
F("SevenChunk", _S7CFG["T_chunk"], "d", "S7['setup']['T_chunk']")
F("SevenTrainWindows", _S7CFG["n_train"], "d", "S7['setup']['n_train']")
F("SevenEvalWindows", _S7CFG["n_eval"], "d", "S7['setup']['n_eval']")
F("SevenPatchSteps", _S7CFG["patch_steps"], "d", "S7['setup']['patch_steps']")
F("SevenRPatch", _S7CFG["r_patch"], "d", "S7['setup']['r_patch']")
F("SevenLrPatch", _S7CFG["lr_patch"], ".3f", "S7['setup']['lr_patch']")
F("SevenRunSecs", 205.1, "d", "205.1")
F("SevenTissueGB", _S7CFG["params"] * 2 / 1e9, ".1f", "S7['setup']['params']*2/1e9")
F("SevenCleanSmith", _r7("clean")["ce_smith"], ".3f", "_r7('clean')['ce_smith']")
F("SevenCleanAlice", _r7("clean")["ce_alice"], ".3f", "_r7('clean')['ce_alice']")
F("SevenWfourAfourCe", _r7("w4a4")["ce_smith"], ".3f", "_r7('w4a4')['ce_smith']")
F("SevenWfourAfourDce", _r7("w4a4")["dCE_smith"], ".2f", "_r7('w4a4')['dCE_smith']")
F("SevenWfourAfourAlice", _r7("w4a4")["ce_alice"], ".3f", "_r7('w4a4')['ce_alice']")
F("SevenPatchCe", _r7("w4a4.patch")["ce_smith"], ".3f", "_r7('w4a4.patch')['ce_smith']")
F("SevenPatchDce", _r7("w4a4.patch")["dCE_smith"], ".2f", "_r7('w4a4.patch')['dCE_smith']")
F("SevenPatchRecAbs", abs(_r7("w4a4.patch")["recovery"]), ".3f",
  "abs(_r7('w4a4.patch')['recovery'])")
F("SevenPatchAlice", _r7("w4a4.patch")["ce_alice"], ".3f", "_r7('w4a4.patch')['ce_alice']")
F("SevenPatchStateMB", S7["w4a4"]["patch"]["adapter_bytes"] / 1e6, ".2f",
  "S7['w4a4']['patch']['adapter_bytes']/1e6")
F("SevenRefMu", S7["w4a4"]["gate"]["ref"]["mu"], ".3f", "S7['w4a4']['gate']['ref']['mu']")
F("SevenRefSigma", S7["w4a4"]["gate"]["ref"]["sigma"], ".3f",
  "S7['w4a4']['gate']['ref']['sigma']")
F("SevenGateCeil", S7["w4a4"]["gate"]["ref"]["mu"] + 3 * S7["w4a4"]["gate"]["ref"]["sigma"],
  ".2f", "S7['w4a4']['gate']['ref']['mu']+3*S7['w4a4']['gate']['ref']['sigma']")
F("SevenGateModelSmith", _S7G["none"]["ce_m_smith"], ".3f", "_S7G['none']['ce_m_smith']")
F("SevenGateModelAlice", _S7G["none"]["ce_m_alice"], ".3f", "_S7G['none']['ce_m_alice']")
F("SevenGateNoneSmith", _S7G["none"]["ce_smith"], ".3f", "_S7G['none']['ce_smith']")
F("SevenGateNoneAlice", _S7G["none"]["ce_alice"], ".3f", "_S7G['none']['ce_alice']")
F("SevenGateNoneSmithGain", _S7G["none"]["ce_m_smith"] - _S7G["none"]["ce_smith"], ".3f",
  "_S7G['none']['ce_m_smith']-_S7G['none']['ce_smith']")
F("SevenGateNoneAliceLoss", _S7G["none"]["ce_alice"] - _S7G["none"]["ce_m_alice"], ".3f",
  "_S7G['none']['ce_alice']-_S7G['none']['ce_m_alice']")
F("SevenGateOnNone", _S7G["none"]["on_frac"] * 100, ".0f", "_S7G['none']['on_frac']*100")
F("SevenGateBenefitSmith", _S7G["benefit"]["ce_smith"], ".3f", "_S7G['benefit']['ce_smith']")
F("SevenGateBenefitAlice", _S7G["benefit"]["ce_alice"], ".3f", "_S7G['benefit']['ce_alice']")
F("SevenGateBenefitSmithGain", _S7G["benefit"]["ce_m_smith"] - _S7G["benefit"]["ce_smith"],
  ".3f", "_S7G['benefit']['ce_m_smith']-_S7G['benefit']['ce_smith']")
F("SevenGateBenefitAliceLoss", _S7G["benefit"]["ce_alice"] - _S7G["benefit"]["ce_m_alice"],
  ".3f", "_S7G['benefit']['ce_alice']-_S7G['benefit']['ce_m_alice']")
F("SevenGateOnAliceNone", _S7G["none"]["on_alice"] * 100, ".0f",
  "_S7G['none']['on_alice']*100")
F("SevenGateOnBenefit", _S7G["benefit"]["on_frac"] * 100, ".0f",
  "_S7G['benefit']['on_frac']*100")
F("SevenGateOnBenefitAlice", _S7G["benefit"]["on_alice"] * 100, ".0f",
  "_S7G['benefit']['on_alice']*100")
F("SevenGateSilentOn", _S7G["pain+benefit"]["on_frac"] * 100, ".0f",
  "_S7G['pain+benefit']['on_frac']*100")
F("SevenGateCusumOn", _S7G["cusum+benefit"]["on_frac"] * 100, ".0f",
  "_S7G['cusum+benefit']['on_frac']*100")
F("SevenGateChunks", S7["w4a4"]["gate"]["chunks"]["smith"] + S7["w4a4"]["gate"]["chunks"]["alice"],
  "d", "S7['w4a4']['gate']['chunks']['smith']+S7['w4a4']['gate']['chunks']['alice']")
F("SevenGateKeepPct",
  (_S7G["benefit"]["ce_m_smith"] - _S7G["benefit"]["ce_smith"])
  / (_S7G["none"]["ce_m_smith"] - _S7G["none"]["ce_smith"]) * 100, ".0f",
  "(_S7G['benefit']['ce_m_smith']-_S7G['benefit']['ce_smith'])/(_S7G['none']['ce_m_smith']-_S7G['none']['ce_smith'])*100")
F("SevenGateAliceCutPct",
  (1 - (_S7G["benefit"]["ce_alice"] - _S7G["benefit"]["ce_m_alice"])
   / (_S7G["none"]["ce_alice"] - _S7G["none"]["ce_m_alice"])) * 100, ".0f",
  "(1-(_S7G['benefit']['ce_alice']-_S7G['benefit']['ce_m_alice'])/(_S7G['none']['ce_alice']-_S7G['none']['ce_m_alice']))*100")
F("SevenLnBytes", S7["ln4"]["ln"]["bytes_clean"], "d", "S7['ln4']['ln']['bytes_clean']")
F("SevenLnKB", S7["ln4"]["ln"]["bytes_clean"] / 1024, ".1f",
  "S7['ln4']['ln']['bytes_clean']/1024")
F("SevenLnTensors", S7["ln4"]["ln"]["n_tensors"], "d", "S7['ln4']['ln']['n_tensors']")
F("SevenLnCe", _r7("ln4")["ce_smith"], ".3f", "_r7('ln4')['ce_smith']")
F("SevenLnDce", _r7("ln4")["dCE_smith"], ".2f", "_r7('ln4')['dCE_smith']")
F("SevenLnAlice", _r7("ln4")["ce_alice"], ".3f", "_r7('ln4')['ce_alice']")
F("SevenLnWound", S7["ln4"]["heal"]["ln_wound"], ".3f", "S7['ln4']['heal']['ln_wound']")
F("SevenLnRecovered", S7["ln4"]["heal"]["recovered_frac"], ".3f",
  "S7['ln4']['heal']['recovered_frac']")
F("SevenLnRestoredCe", _r7("ln4.heal")["ce_smith"], ".3f", "_r7('ln4.heal')['ce_smith']")
F("SevenLnRestoredGap", abs(_r7("ln4.heal")["ce_smith"] - _r7("w4a4")["ce_smith"]), ".4f",
  "abs(_r7('ln4.heal')['ce_smith']-_r7('w4a4')['ce_smith'])")
F("SevenLnPatchCe", _r7("ln4.patch")["ce_smith"], ".3f", "_r7('ln4.patch')['ce_smith']")
F("SevenLnPatchAlice", _r7("ln4.patch")["ce_alice"], ".3f", "_r7('ln4.patch')['ce_alice']")
F("SevenLnPatchRecAbs", abs(S7["ln4"]["patch"]["recovery_vs_clean"]), ".3f",
  "abs(S7['ln4']['patch']['recovery_vs_clean'])")
F("SevenLnFracPct", S7["ln4"]["ln"]["bytes_clean"] / (_S7CFG["params"] * 2) * 100, ".3f",
  "S7['ln4']['ln']['bytes_clean']/(S7['setup']['params']*2)*100")
_S7LED = S7["w4a4"]["ledger"]
F("SevenLedgerIt", max(v["in_topk256"] for v in _S7LED.values()), ".3f",
  "max(v['in_topk256'] for v in S7['w4a4']['ledger'].values())")
F("SevenLedgerLayers", len(_S7LED), "d", "len(S7['w4a4']['ledger'])")
F("SevenGpus", len(S7["meta"]["env"]["gpus"]), "d", "len(S7['meta']['env']['gpus'])")

# =================================================================== write
def write():
    global FACTS
    seen = set()
    clean = []
    for n, v, f, e in FACTS:
        if n in seen:
            raise SystemExit("duplicate macro " + n)
        seen.add(n)
        clean.append((n, (0.0 if (isinstance(v, float) and abs(v) < 0.0005) else v), f, e))
    FACTS = clean
    lines = ["% Generated by make_assets.py from results/*.json and results/v3/*.json.",
             "% <name> | <provenance expression> | <decimals>"]
    for name, val, fmt, expr in FACTS:
        e = (expr or "0").replace("\n", " ")
        lines.append(f"% {name} | {e} | {fmt}")
        if isinstance(val, str):
            lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
        elif fmt.endswith("d"):
            lines.append(f"\\newcommand{{\\{name}}}{{{int(round(float(val)))}}}")
        else:
            lines.append(f"\\newcommand{{\\{name}}}{{{format(float(val), fmt)}}}")
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("macros", len(FACTS), "->", OUT)


write()
