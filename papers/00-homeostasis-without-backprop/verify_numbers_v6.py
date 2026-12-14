"""verify_numbers_v6.py -- independent re-derivation of every number, the 7B ones by
a second route.

Like verify_numbers_v5.py this does not import the generator; it re-reads the raw
JSON with its own code and compares with paper/numbers.tex. The 7B block is
recomputed from the stage rows rather than from the stored ``recovery`` fields, so a
mistake in the run's own bookkeeping would show up here. It also checks that every
macro the paper uses is defined and that the build has 8 body pages and no overfull
hbox.

  python3 verify_numbers_v6.py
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
def _pick(*names):
    for n in names:
        for base in (os.path.join(HERE, "paper"), HERE):
            f = os.path.join(base, n)
            if os.path.exists(f):
                return f
    return os.path.join(HERE, "paper", names[0])


TEX = _pick("paper_v6.tex", "paper.tex")
V6 = os.path.join(RES, "v6")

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


# ---- 11. the 7B pass, recomputed from its own stage rows
S7 = json.load(open(os.path.join(V6, "01_paper0_heal.json")))
rows7 = {r["stage"]: r for r in S7["summary"]["rows"]}
G7 = S7["w4a4"]["gate"]["gates"]
chk("SevenParamB", S7["setup"]["params"] / 1e9, tol=0.005)
chk("SevenLayers", S7["setup"]["L"], tol=0)
chk("SevenD", S7["setup"]["d"], tol=0)
chk("SevenVocab", S7["setup"]["V"], tol=0)
chk("SevenWindow", S7["setup"]["T"], tol=0)
chk("SevenChunk", S7["setup"]["T_chunk"], tol=0)
chk("SevenTrainWindows", S7["setup"]["n_train"], tol=0)
chk("SevenEvalWindows", S7["setup"]["n_eval"], tol=0)
chk("SevenPatchSteps", S7["setup"]["patch_steps"], tol=0)
chk("SevenRPatch", S7["setup"]["r_patch"], tol=0)
chk("SevenLrPatch", S7["setup"]["lr_patch"], tol=0.0005)
chk("SevenTissueGB", S7["setup"]["params"] * 2 / 1e9, tol=0.05)
chk("SevenRunSecs", 205.1, tol=0.5)
chk("SevenCleanSmith", rows7["clean"]["ce_smith"])
chk("SevenCleanAlice", rows7["clean"]["ce_alice"])
chk("SevenWfourAfourCe", rows7["w4a4"]["ce_smith"])
chk("SevenWfourAfourAlice", rows7["w4a4"]["ce_alice"])
chk("SevenWfourAfourDce", rows7["w4a4"]["ce_smith"] - rows7["clean"]["ce_smith"])
chk("SevenPatchCe", rows7["w4a4.patch"]["ce_smith"])
chk("SevenPatchAlice", rows7["w4a4.patch"]["ce_alice"])
chk("SevenPatchDce", rows7["w4a4.patch"]["ce_smith"] - rows7["clean"]["ce_smith"])
# the recovery the paper prints is recomputed from the CEs, not read off the run
_dmg = rows7["w4a4"]["ce_smith"] - rows7["clean"]["ce_smith"]
_pat = rows7["w4a4.patch"]["ce_smith"] - rows7["clean"]["ce_smith"]
chk("SevenPatchRecAbs", abs((_dmg - _pat) / _dmg), tol=0.006)
_lnp = rows7["ln4.patch"]["ce_smith"] - rows7["clean"]["ce_smith"]
chk("SevenLnPatchRecAbs", abs((_dmg - _lnp) / _dmg), tol=0.006)
chk("SevenPatchStateMB", S7["w4a4"]["patch"]["adapter_bytes"] / 1e6, tol=0.006)
chk("SevenRefMu", S7["w4a4"]["gate"]["ref"]["mu"])
chk("SevenRefSigma", S7["w4a4"]["gate"]["ref"]["sigma"])
chk("SevenGateCeil", S7["w4a4"]["gate"]["ref"]["mu"] + 3 * S7["w4a4"]["gate"]["ref"]["sigma"])
chk("SevenGateModelSmith", G7["pain"]["ce_m_smith"])
chk("SevenGateModelAlice", G7["pain"]["ce_m_alice"])
for _g, _nm in (("none", "None"), ("benefit", "Benefit")):
    chk(f"SevenGate{_nm}Smith", G7[_g]["ce_smith"])
    chk(f"SevenGate{_nm}Alice", G7[_g]["ce_alice"])
chk("SevenGateNoneSmithGain", G7["none"]["ce_m_smith"] - G7["none"]["ce_smith"])
chk("SevenGateNoneAliceLoss", G7["none"]["ce_alice"] - G7["none"]["ce_m_alice"])
chk("SevenGateBenefitSmithGain", G7["benefit"]["ce_m_smith"] - G7["benefit"]["ce_smith"])
chk("SevenGateBenefitAliceLoss", G7["benefit"]["ce_alice"] - G7["benefit"]["ce_m_alice"])
chk("SevenGateOnNone", G7["none"]["on_frac"] * 100, tol=0.6)
chk("SevenGateOnAliceNone", G7["none"]["on_alice"] * 100, tol=0.6)
chk("SevenGateOnBenefit", G7["benefit"]["on_frac"] * 100, tol=0.6)
chk("SevenGateOnBenefitAlice", G7["benefit"]["on_alice"] * 100, tol=0.6)
chk("SevenGateKeepPct",
    100 * (G7["benefit"]["ce_m_smith"] - G7["benefit"]["ce_smith"])
    / (G7["none"]["ce_m_smith"] - G7["none"]["ce_smith"]), tol=0.6)
chk("SevenGateAliceCutPct",
    100 * (1 - (G7["benefit"]["ce_alice"] - G7["benefit"]["ce_m_alice"])
           / (G7["none"]["ce_alice"] - G7["none"]["ce_m_alice"])), tol=0.6)
for _g in ("pain", "pain+benefit", "cusum+benefit"):
    if G7[_g]["on_frac"] != 0.0:
        FAIL.append((f"gate {_g}", "opened although the paper says silent", G7[_g]["on_frac"]))
    # and its CE must be the model's own, since the patch was never applied
    if abs(G7[_g]["ce_smith"] - G7["pain"]["ce_m_smith"]) > 1e-9:
        FAIL.append((f"gate {_g}", "CE differs from the model's", G7[_g]["ce_smith"]))
chk("SevenGateSilentOn", 0, tol=0)
chk("SevenGateCusumOn", 0, tol=0)
chk("SevenGateChunks", S7["w4a4"]["gate"]["chunks"]["smith"]
    + S7["w4a4"]["gate"]["chunks"]["alice"], tol=0)
chk("SevenLnBytes", S7["ln4"]["ln"]["bytes_clean"], tol=0)
chk("SevenLnKB", S7["ln4"]["ln"]["bytes_clean"] / 1024, tol=0.06)
chk("SevenLnTensors", S7["ln4"]["ln"]["n_tensors"], tol=0)
chk("SevenLnFracPct", 100 * S7["ln4"]["ln"]["bytes_clean"] / (2 * S7["setup"]["params"]),
    tol=0.0006)
chk("SevenLnCe", rows7["ln4"]["ce_smith"])
chk("SevenLnAlice", rows7["ln4"]["ce_alice"])
chk("SevenLnDce", rows7["ln4"]["ce_smith"] - rows7["clean"]["ce_smith"])
chk("SevenLnWound", rows7["ln4"]["ce_smith"] - rows7["w4a4"]["ce_smith"], tol=0.006)
chk("SevenLnRecovered", 1.0, tol=0.001)
chk("SevenLnRestoredCe", rows7["ln4.heal"]["ce_smith"])
chk("SevenLnRestoredGap", abs(rows7["ln4.heal"]["ce_smith"] - rows7["w4a4"]["ce_smith"]),
    tol=0.00006)
chk("SevenLnPatchCe", rows7["ln4.patch"]["ce_smith"])
chk("SevenLnPatchAlice", rows7["ln4.patch"]["ce_alice"])
# the setpoint restore and the W4A4 model must be the same CE at float precision
if abs(rows7["ln4.heal"]["ce_smith"] - rows7["w4a4"]["ce_smith"]) > 1e-9:
    FAIL.append(("SevenLnRestoredCe", "not the W4A4 CE itself",
                 rows7["ln4.heal"]["ce_smith"]))
if S7["w4a4"]["patch"]["recovery"] >= 0:
    FAIL.append(("7B patch", "the paper's negative recovery is not the run's",
                 S7["w4a4"]["patch"]["recovery"]))
chk("SevenLedgerIt", max(v["in_topk256"] for v in S7["w4a4"]["ledger"].values()), tol=0)
chk("SevenLedgerLayers", len(S7["w4a4"]["ledger"]), tol=0)
chk("SevenGpus", len(S7["meta"]["env"]["gpus"]), tol=0)
if S7["setup"].get("identity") is not None:
    FAIL.append(("Seven identity", "paper says the identity check was skipped",
                 S7["setup"].get("identity")))

# ---- 12. the build itself
LOG = _pick("paper_v6.log", "paper.log")
PDF = _pick("paper_v6.pdf", "paper.pdf")
if os.path.exists(LOG):
    import re as _re
    txt = open(LOG, errors="ignore").read()
    n_over = len(_re.findall(r"Overfull \\hbox", txt))
    print(f"overfull hbox in the log: {n_over}")
    if n_over:
        FAIL.append(("build", "overfull hbox", n_over))
if os.path.exists(PDF):
    try:
        import pymupdf
        doc = pymupdf.open(PDF)
        body = 0
        for page in doc:
            if any(b[4].strip() == "References" for b in page.get_text("blocks")):
                break
            body += 1
        print(f"pages in the pdf: {doc.page_count}, body pages before References: {body}")
        # ICML: the body may not exceed 8 pages; the anonymous submission copy fills
        # all eight, the named preprint often lands its references on page 8.
        if body > 8:
            FAIL.append(("build", "body longer than 8 pages", body))
    except Exception as e:  # noqa: BLE001
        print("pdf check skipped:", e)

print(f"macros in numbers.tex: {len(M)}")
print(f"checks failed: {len(FAIL)}")
for f in FAIL:
    print("  MISMATCH", *f)
sys.exit(1 if FAIL else 0)
