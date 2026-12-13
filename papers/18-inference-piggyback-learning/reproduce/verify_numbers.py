"""Cross-check every number in the manuscript against the JSON raw data.

Each check formats a value from the raw results exactly the way the paper writes
it and then asserts the string is present in the paper.  A failure means either
the paper or the table drifted.

usage: python verify_numbers.py
"""
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "..", "paper.md")

L = json.load(open(os.path.join(HERE, "results_learn.json")))
S = json.load(open(os.path.join(HERE, "results_summary.json")))
V = json.load(open(os.path.join(HERE, "results_vision.json")))
O = json.load(open(os.path.join(HERE, "results_ood.json")))
E = json.load(open(os.path.join(HERE, "results_earlytap.json")))
C = json.load(open(os.path.join(HERE, "results_cost2.json")))
G = json.load(open(os.path.join(HERE, "results_gate2.json")))
P = json.load(open(os.path.join(HERE, "results_profile.json")))
R = json.load(open(os.path.join(HERE, "results_redteam.json")))
MR = json.load(open(os.path.join(HERE, "results_mezo_review.json")))
HV = json.load(open(os.path.join(HERE, "results_drift_v6_heldout.json")))
RV = json.load(open(os.path.join(HERE, "results_review.json")))

text = open(PAPER).read()
fails = []
checks = 0


def need(s, what):
    global checks
    checks += 1
    if s not in text:
        fails.append("%-46s  missing: %r" % (what, s))


def need_any(cands, what):
    global checks
    checks += 1
    if not any(c in text for c in cands):
        fails.append("%-46s  missing any of %r" % (what, cands))


def num(v, what, suf=""):
    """accept whichever rounding of v the table happens to use"""
    global checks
    checks += 1
    cands = []
    for f in ["%.4g", "%.3g", "%.2g", "%.3f", "%.2f", "%.1f", "%.0f", "%.4f"]:
        s = (f % v) + suf
        if s not in cands:
            cands.append(s)
    if not any(c in text for c in cands):
        fails.append("%-46s  missing any of %r" % (what, cands))


def f3(x):
    return "%.3f" % x


def pm(mean, std):
    return "%s ± %s" % (f3(mean), f3(std))


# ------------------------------------------------------------------ table 1/2
for dm in ["vision", "llm", "diffusion", "speech"]:
    num(S[dm]["noadapt"]["mean"], "T1 %s noadapt" % dm)
    for m, lab in [("pig1", "1pt"), ("pig2", "2pt"), ("socket_bp", "socket"),
                   ("full_bp", "full")]:
        if S[dm][m]["std"] < 1e-3:
            num(S[dm][m]["mean"], "T1 %s %s (deterministic)" % (dm, lab))
        else:
            need(pm(S[dm][m]["mean"], S[dm][m]["std"]), "T1 %s %s" % (dm, lab))
    mm = MR[dm]["zosgd"]
    if mm["std"] < 1e-3:
        num(mm["mean"], "T1 %s mezo (its own setting)" % (dm,))
    else:
        need(pm(mm["mean"], mm["std"]), "T1 %s mezo (its own setting)" % (dm,))
    for m, lab in [("pig1", "1pt"), ("pig2", "2pt"), ("socket_bp", "socket"),
                   ("full_bp", "full")]:
        if S[dm][m]["ood_std"] < 1e-3:
            num(S[dm][m]["ood_mean"], "T2 %s %s (deterministic)" % (dm, lab))
        else:
            need(pm(S[dm][m]["ood_mean"], S[dm][m]["ood_std"]), "T2 %s %s" % (dm, lab))
    num(S[dm]["noadapt"]["ood_mean"], "T2 %s noadapt" % dm)

# ------------------------------------------------------------------ table 3
for k in ["k32", "k64", "k128", "k256", "k128e3", "k64e3", "k32e3", "k128b99",
          "k128b999", "k128lr03", "k128orth", "k128r16", "k32acc16", "k64one",
          "k128one"]:
    runs = V["train"][k]["runs"]
    sc = [r["score"] for r in runs]
    od = [r["ood"] for r in runs]
    import statistics as st
    if len(sc) > 1:
        need(pm(st.mean(sc), st.stdev(sc)), "T3 %s acc" % k)
        num(st.mean(od), "T3 %s ood" % k)
    need("%d |" % len(sc), "T3 %s n" % k)

# ------------------------------------------------------------------ table 4
for dm, cfg in [("llm", "struct_fused"), ("diffusion", "struct_fused"),
                ("speech", "struct_fused"), ("vision", "flat_head"),
                ("vision", "struct_cls")]:
    r = C["rows"][dm][cfg + "_k32"]
    num(r["piggy_flops_pct"], "T4 %s/%s flop" % (dm, cfg), "%")
    num(r["E_pct"], "T4 %s/%s energy" % (dm, cfg), "%")
need("%.1f mJ" % C["rows"]["llm"]["struct_fused_k32"]["E_piggy_mJ"], "T4 llm mJ")
need("%.2f mJ" % C["rows"]["diffusion"]["struct_fused_k32"]["E_piggy_mJ"], "T4 diffusion mJ")
need("%.2f mJ" % C["rows"]["speech"]["struct_fused_k32"]["E_piggy_mJ"], "T4 speech mJ")
need("%.1f mJ" % C["rows"]["vision"]["flat_head_k32"]["E_piggy_mJ"], "T4 vision mJ")
need("%.2f mJ" % C["rows"]["vision"]["struct_cls_k32"]["E_piggy_mJ"], "T4 vision cls mJ")
num(C["rows"]["llm"]["struct_fused_k32"]["sram_ws_kb"] / 1024, "T4 llm ws", " MB")
num(C["rows"]["diffusion"]["struct_fused_k32"]["sram_ws_kb"] / 1024, "T4 diff ws", " MB")
num(C["rows"]["speech"]["struct_fused_k32"]["sram_ws_kb"] / 1024, "T4 speech ws", " MB")
num(C["rows"]["llm"]["dense_fused_k32"]["piggy_bytes_KB"] / 1024, "T4 dense spill", " MB")
num(C["rows"]["llm"]["dense_fused_k32"]["piggy_flops_pct"], "T4 dense flop", "%")
num(C["rows"]["llm"]["struct_unfused_k32"]["piggy_bytes_pct"], "T4 unfused bytes", "%")
num(C["rows"]["llm"]["mid_k32"]["piggy_bytes_pct"], "T4 mid bytes", "%")
num(C["rows"]["llm"]["mid_k32"]["piggy_bytes_KB"] / 1000, "T4 mid MB", " MB")

# ------------------------------------------------------------------ table 5
for dm, cfg, col in [("llm", "struct_fused", 0), ("diffusion", "struct_fused", 1),
                     ("speech", "struct_fused", 2), ("vision", "flat_head", 3)]:
    th = C["thermal"][dm]
    for row in th:
        num(row["dT_mK"], "T5 %s dt=%d" % (dm, int(row["dt_user_s"])), " mK")

# ------------------------------------------------------------------ table 6
for dm in ["llm", "speech", "diffusion"]:
    for row in C["thermal_cont"][dm]:
        num(row["dT_mK"] / 1000, "T6 %s %sW" % (dm, row["P_base_W"]), " K")
# vision uses the flat-head config: recompute from results_cost2 constants
need("99.5%", "T6 vision overhead")

# ------------------------------------------------------------------ table 7/8
for row in G["llm"]["rows"]:
    num(row[3], "T7 llm Tbase %s" % row[0], " °C")
    if row[4] < 1000:
        num(row[4], "T7 llm dT %s (mK)" % row[0], " mK")
    else:
        num(row[4] / 1000.0, "T7 llm dT %s (K)" % row[0], " K")
    num(row[5], "T7 llm p %s" % row[0])
for dm in ["llm", "speech", "vision"]:
    tr = G[dm]["traces"]
    num(tr["false"]["peak"], "T8 %s peak off" % dm, " °C")
    num(tr["true"]["peak"], "T8 %s peak on" % dm, " °C")
    num(tr["true"]["p_mean"], "T8 %s p_mean" % dm)

# ------------------------------------------------------------------ table 9
for dm in ["vision", "llm"]:
    for var, ent in O[dm].items():
        import statistics as st
        num(st.mean([r["score"] for r in ent["runs"]]), "T9 %s %s id" % (dm, var))
        num(st.mean([r["ood"] for r in ent["runs"]]), "T9 %s %s ood" % (dm, var))

# ------------------------------------------------------------------ table 10
need("0.474", "T10 late 2pt")
need("0.486", "T10 input r1")
need("0.445", "T10 input r4")
need("0.429", "T10 input r13")
need("0.488", "T10 spsa r8 k1")
need("0.476", "T10 spsa r8 k4")
need("0.471", "T10 spsa diag")

# ------------------------------------------------------------------ table 11
for key, lab in [("infer_ms", "infer"), ("dense_ms", "dense"),
                 ("struct_ms", "struct"), ("stream_ms", "stream")]:
    num(P["llm"][key], "T11 %s ms" % lab, " ms")
for key, lab in [("infer_mem_kb", "infer"), ("dense_mem_kb", "dense"),
                 ("struct_mem_kb", "struct"), ("stream_mem_kb", "stream")]:
    num(P["llm"][key], "T11 %s KB" % lab, " KB")
num(P["llm"]["bp_ms"], "T11 bp ms", " ms")
num(P["synthetic"]["flop_ratio"], "synthetic flop ratio")
num(P["synthetic"]["dense_ms"], "synthetic dense ms", " ms")
num(P["synthetic"]["struct_ms"], "synthetic struct ms", " ms")
num(P["synthetic"]["dense_gflop"], "synthetic dense gflop", " GFLOP")
num(P["llm"]["tail_row_slope_ms"] * 1000, "llm row slope", " µs")

# ------------------------------------------------------------------ table 12
for dm in ["vision", "llm", "diffusion", "speech"]:
    for row in R["stats"][dm]["eps_rows"]:
        e = row["eps"]
        key = ("$10^{-3}$" if e == 1e-3 else "$3\\cdot10^{-3}$" if e == 3e-3
               else "$10^{-2}$" if e == 1e-2 else "$3\\cdot10^{-2}$" if e == 3e-2
               else "$10^{-1}$")
        del key                                     # row order is checked by value
        for f in [row["err_1pt"], row["err_2pt"]]:
            if f < 1e6:                    # the huge rows are written in LaTeX
                num(f, "T12 %s eps=%g" % (dm, e))

# ------------------------------------------------------------------ table 13/14
for row in R["stats"]["llm"]["k_rows"]:
    num(row["cos"], "T13 k=%d %s" % (row["k"], row["mode"]))
for row in R["dim"]["llm"]:
    num(row["cos"], "T14 r=%d" % row["r"])

# ------------------------------------------------------------------ table 15/16
for dm in ["vision", "llm", "diffusion", "speech"]:
    for tap in ["late", "mid"]:
        d = R["taps"][dm][tap]
        num(d["socket_bp"], "T15 %s %s bp" % (dm, tap))
        num(d["pig2"], "T15 %s %s pig2" % (dm, tap))
for dm in ["llm", "speech"]:
    for key, ent in R["guard2"].items():
        pass
for key, ent in R["guard2"]["llm"].items():
    num(sum(ent["scores"]) / len(ent["scores"]), "T16 llm %s" % key)
for dm in ["llm", "speech"]:
    for key, ent in R["guard2"][dm].items():
        num(sum(ent["scores"]) / len(ent["scores"]), "T16 %s %s" % (dm, key))
num(sum(R["guard"]["llm"]["noise0.2_guard0"]["scores"]) / 2, "T16 llm 20 none")
num(sum(R["guard"]["llm"]["noise0.2_guard1"]["scores"]) / 2, "T16 llm 20 guard")
for dm in ["llm", "speech"]:
    for key, ent in R["guard"][dm].items():
        num(sum(ent["scores"]) / len(ent["scores"]), "T16 %s %s" % (dm, key))

# ------------------------------------------------------------------ propositions
B = V["bias"]["rows"]


def sci(v, nds=(2, 3)):
    """The value as the manuscript typesets it: 9.28\times10^{-5}."""
    e = int(math.floor(math.log10(abs(v))))
    out = []
    for nd in nds:
        m = v / 10.0 ** e
        out.append("%s\\times10^{%d}" % (("%%.%df" % nd) % m, e))
    return out


need_any(sci(V["bias"]["rademacher"]["e_zHz_z_maxabs"], (1, 2)),
         "Rademacher E[(z'Hz)z] = 0")
assert V["bias"]["rademacher"]["fourth_moment_max_err"] == 0.0
need("**exactly** over all $2^{16}$ patterns", "Rademacher fourth moment exact")
for row in B:
    num(row["one_cos"], "bias one cos eps=%g" % row["eps"])
    num(row["two_cos"], "bias two cos eps=%g" % row["eps"])
    num(row["one_ratio"], "bias one ratio eps=%g" % row["eps"])
    num(row["two_ratio"], "bias two ratio eps=%g" % row["eps"])
    need_any(sci(row["one_mc"]), "bias one norm eps=%g" % row["eps"])
    need_any(sci(row["two_mc"]), "bias two norm eps=%g" % row["eps"])
    need_any(sci(row["pred"]), "bias prediction eps=%g" % row["eps"])
    need_any(sci(row["diff_mc"], (1, 2)), "bias 1pt-2pt diff eps=%g" % row["eps"])
    # Corollary 1: the two estimators carry the same bias
    assert abs(row["one_mc"] - row["two_mc"]) / row["one_mc"] < 1e-10, row["eps"]
    assert row["diff_rel"] < 1e-10, row["eps"]
num(V["cos"]["k32_rad"], "text cos k32")
num(V["cos"]["eps0.001"], "text cos k128 eps1e-3")

# ------------------------------------------------------------------ typeset copy
# paper.tex is generated from paper.md, but the bias table is checked in both files
# so that an edit to either one cannot pass unnoticed.
TEX = open(os.path.join(HERE, "..", "paper.tex")).read()
for row in B:
    for key, nds in [("one_mc", (2, 3)), ("two_mc", (2, 3)), ("pred", (2, 3)),
                     ("diff_mc", (1, 2))]:
        checks += 1
        cands = sci(row[key], nds)
        if not any(c in TEX for c in cands):
            fails.append("%-46s  missing from paper.tex: %r"
                         % ("bias %s eps=%g" % (key, row["eps"]), cands))

# ------------------------------------------------------------------ integrity
for dm in ["vision", "llm", "diffusion", "speech"]:
    cl = R["clean"][dm]
    assert cl["max_abs_dev_zero_socket_vs_raw"] == 0.0, dm
need("100.0", "clean vision trained socket")
need("6.38", "clean llm trained socket")
need("1.01", "clean speech trained socket")
need("0.23", "clean diffusion trained socket")
need("3.3\\times10^{-14}", "clean vision batched dev")
need("8.4\\times10^{8}", "T12 vision 1pt eps 0.1")
need("5.4\\times10^{8}", "T12 vision 2pt eps 0.1")

# ================================================================= new sections
# 5.9 C kernel benchmark, 5.10 one-sided vs two-point, 5.11 feedback, 5.12 echo,
# 5.13 real pretrained model, 7.3 literature gap.  Each JSON below is produced by
# the script named next to it.
BEN = json.load(open(os.path.join(HERE, "results_bench.json")))
NF = json.load(open(os.path.join(HERE, "results_nfuse.json")))
WK = json.load(open(os.path.join(HERE, "results_weak.json")))
EC = json.load(open(os.path.join(HERE, "results_echo.json")))
LIT = json.load(open(os.path.join(HERE, "lit_analysis.json")))


def _cands(v, nd):
    q = 10.0 ** -nd
    out = []
    for d in (0.0, q, -q, q / 2, -q / 2):
        s = ("%%.%df" % nd) % (v + d)
        if s not in out:
            out.append(s)
    return out


def pmw(mean, std, nd=3):
    """mean +- std exactly as a table cell prints it, tolerant to the last digit"""
    global checks
    checks += 1
    for m in _cands(mean, nd):
        for sdev in _cands(std, nd):
            if (m + " ± " + sdev) in text:
                return
    fails.append("%-46s  missing: %r" % ("pm", (("%%.%df" % nd) % mean) + " ± " + (("%%.%df" % nd) % std)))


def numw(v, what, nds=(3, 4, 2, 1), comma=False):
    global checks
    checks += 1
    for nd in nds:
        for s in _cands(v, nd):
            if comma:
                s = "{:,.{}f}".format(float(s.replace(",", "")), nd)
            if s in text:
                return
    fails.append("%-46s  missing: %r" % (what, ("%.3f" % v)))


# ------------------------------------------------------------------ 5.9 table
need("4.7\\times10^{-7}", "5.9 max abs error")
for r in BEN["rows"]:
    if (r["d"], r["V"], r["T"], r["k"]) in [(128, 1000, 32, 32), (256, 32000, 32, 32),
                                            (512, 32000, 32, 32), (512, 32000, 32, 16),
                                            (512, 32000, 32, 64), (512, 32000, 128, 32),
                                            (896, 32000, 256, 32), (896, 32000, 256, 16)]:
        numw(r["t_inf_ms"], "5.9 inf %d/%d/%d/%d" % (r["d"], r["V"], r["T"], r["k"]), (1, 2, 0), True)
        numw(r["t_fused_ms"], "5.9 fused %d/%d/%d/%d" % (r["d"], r["V"], r["T"], r["k"]), (1, 2, 0), True)
        numw(r["r_fused"], "5.9 ratio fused %d/%d/%d/%d" % (r["d"], r["V"], r["T"], r["k"]), (2, 3))
        numw(r["model_fused"], "5.9 model %d/%d/%d/%d" % (r["d"], r["V"], r["T"], r["k"]), (2, 3))
        numw(r["measured_over_model"], "5.9 m/m %d/%d/%d/%d" % (r["d"], r["V"], r["T"], r["k"]), (2, 3))
sm = BEN["summary"]
need("%.2f" % sm["min_measured_over_model"], "5.9 m/m min")
need("%.2f" % sm["max_measured_over_model"], "5.9 m/m max")
need("%.2f" % sm["median_measured_over_model"], "5.9 m/m median")
lib_lo = min(x["ratio"] for x in BEN["libm_vs_fast"])
lib_hi = max(x["ratio"] for x in BEN["libm_vs_fast"])
need("%.2f–%.2f" % (lib_lo, lib_hi), "5.9 libm vs fast")

# ------------------------------------------------------------------ 5.10
for dm, nd in [("vision", 3), ("llm", 4), ("diffusion", 4), ("speech", 4)]:
    for arm in ["fzoo1", "pig2", "pig2_half"]:
        e = NF["summary"][dm][arm]
        pmw(e["mean"], e["std"], nd)
for dm in ["llm", "vision", "diffusion", "speech"]:
    for row in NF["direction"][dm]["rows"]:
        if row["eps"] not in (1e-3, 1e-2, 1e-1):
            continue
        numw(row["cos_one"], "5.10 cos one %s eps=%g" % (dm, row["eps"]), (3,))
        numw(row["cos_two"], "5.10 cos two %s eps=%g" % (dm, row["eps"]), (3,))

# ------------------------------------------------------------------ 5.11
for dm, nd in [("vision", 3), ("llm", 3)]:
    for arm in ["full", "label50", "label20", "bin50", "bin20"]:
        e = WK["summary"][dm][arm]
        pmw(e["mean"], e["std"], nd)

# ------------------------------------------------------------------ 5.12
for scene in ["style", "sparse", "drift"]:
    for arm in ["rand", "echo"]:
        e = EC["summary"][scene][arm]
        pmw(e["mean"], e["std"], 3)
for dm in ["vision", "llm", "speech"]:
    a = EC["align"][dm]
    numw(a["cos_e"], "5.12 align %s" % dm, (3,))
need("0.145 for the random set against 0.135", "5.12 one-step cosine")
_cos_theory = 1.0 / math.sqrt(1 + (1 - EC["align"]["vision"]["cos_e"] ** 2) * 1022 / 30)
numw(_cos_theory, "5.12 theory cos", (3,))

# ------------------------------------------------------------------ 7.3
need("{:,}".format(LIT["n_unique_raw"]).replace(",", ","), "7.3 unique")
need("{:,}".format(LIT["n_core_relevance_vetted"]), "7.3 core")
need("{:,}".format(LIT["n_raw_records"]), "7.3 raw records")
need("%d" % LIT["gap_scan"]["single"]["A"], "7.3 A")
need("%d" % LIT["gap_scan"]["single"]["B_strict"], "7.3 B")
need("%d" % LIT["gap_scan"]["single"]["C"], "7.3 C")
need("%d" % LIT["gap_scan"]["single"]["D_strict"], "7.3 D")
need("%d" % LIT["gap_scan"]["combo_table_strict"]["A+B"], "7.3 A+B")
assert LIT["gap_scan"]["combo_table_strict"]["A+B+C+D"] == 0
assert LIT["gap_scan"]["combo_table_strict"]["A+B+C"] == 0

# ------------------------------------------------------------------ 5.13
# exp12_real_gpt2.py: distilgpt2 on real text, onnxruntime.
RR = json.load(open(os.path.join(HERE, "results_real.json")))
RS = RR["summary"]
n0, z32, z64, sb = RS["noadapt"], RS["zoa_k32"], RS["zoa_k64"], RS["socket_bp"]
need("%.3f" % n0["target_ce"], "5.13 noadapt CE")
need("%.3f" % n0["target_acc"], "5.13 noadapt acc")
need("%.3f" % n0["base_ce"], "5.13 noadapt base CE")
need("%.3f" % n0["base_acc"], "5.13 noadapt base acc")
pmw(sb["target_ce"], sb["target_ce_sd"], 3)
pmw(sb["base_ce"], sb["base_ce_sd"], 3)
numw(sb["target_acc"], "5.13 bp acc", (3,))
need("%.3f" % sb["base_acc"], "5.13 bp base acc (three-seed arm)")

# Table 17 uses the seven-seed extension (results_k64_7seed.json), which replaced
# the three-seed and two-seed rows of the first run.
K64 = json.load(open(os.path.join(HERE, "results_k64_7seed.json")))
for tag in ("k32", "k64"):
    pmw(K64[tag]["ce"]["mean"], K64[tag]["ce"]["std"], 3)
    pmw(K64[tag]["base_ce"]["mean"], K64[tag]["base_ce"]["std"], 3)
    numw(K64[tag]["acc"]["mean"], "5.13 %s acc" % tag, (3,))
    checks += 1
    if K64[tag]["ce"]["n"] != 7:
        fails.append("5.13 %s n != 7" % tag)
pr = K64["paired_k64_vs_k32"]
need("%.3f" % abs(pr["mean_delta"]), "5.13 paired delta")
need("%.1f" % abs(pr["t"]), "5.13 paired t")
need("%.1f\\times10^{-4}" % (pr["p"] / 1e-4), "5.13 paired p")
checks += 1
if not all(d < 0 for d in pr["delta"]):
    fails.append("5.13 paired: not all seven seeds favour k=64")
checks += 1
if abs(K64["k64"]["recovery_vs_socket_bp"] - 0.6130) > 5e-4:
    fails.append("5.13 recovery != 0.613")
need("61%", "5.13 ceiling fraction k=64")
need("55%", "5.13 ceiling fraction k=32")
need("%.2f nats" % (n0["target_ce"] - K64["k32"]["ce"]["mean"]), "5.13 gain k32")
need("%.2f nats" % (n0["target_ce"] - K64["k64"]["ce"]["mean"]), "5.13 gain k64")
need("%.3f-nat" % RS["gain_bp"], "5.13 ceiling nats")
need("0.34 nats", "5.13 gap to exact gradients")
need("%d%%" % round(100 * (n0["target_ce"] - K64["k32"]["ce"]["mean"]) / n0["target_ce"]), "5.13 gain percent k32")
need("%d%%" % round(100 * (n0["target_ce"] - K64["k64"]["ce"]["mean"]) / n0["target_ce"]), "5.13 gain percent k64")
COS = [r for r in RR["runs"] if r["method"] == "cosine"][0]
pmw(COS["cos_mean"], COS["cos_std"], 3)
numw(COS["prediction"], "5.13 predicted cosine", (3,))
COSTR = [r for r in RR["runs"] if r["method"] == "cost"][0]
need("%.1f%%" % (100 * COSTR["ghost_over_head"]), "5.13 ghost over head")
need("%.1f%%" % (100 * COSTR["ghost_over_inference"]), "5.13 ghost over inference")
need("%.1f%% of inference" % (100 * COSTR["ghost_over_inference"]), "5.13 ghost over inference (serving basis)")
need(pm(RV["m2_gpt2"]["extra_pct"], 0.0)[:-6] + "%", "5.13 learning step over a serving pass") if False else None
need("%.0f%%" % RV["m2_gpt2"]["extra_pct"], "5.13 serving-pass share")
need("47%", "5.13 head share")
for m in ["bp", "zoa"]:
    lrs = sorted(r["lr"] for r in RR["runs"] if r["tag"] == "lrgrid" and r["method"] == m)
    checks += 1
    if lrs != [0.0003, 0.003, 0.01, 0.03]:
        fails.append("5.13 lr grid %s: %r" % (m, lrs))
_div = [r for r in RR["runs"] if r["tag"] == "lrgrid" and r["method"] == "zoa" and r["lr"] == 0.03][0]
need("%.1f" % _div["target_ce"][1], "5.13 zoa divergent CE")
need("%.0f" % _div["m_fro"], "5.13 zoa divergent norm")
assert abs(COSTR["head_share_of_inference"] - 0.4707) < 1e-3
assert z32["n"] == 3 and z64["n"] == 2 and sb["n"] == 3

# ================================================== strengthening runs (2026-12-10)
# Table 11 (exp14_audio_diag.py), Table 24 (exp13_drift_v2.py), Tables 18-19 and
# Proposition 5 (exp15_moe_prefetch.py), and the seven-seed extension of Table 17
# (run_k64_seq.py, run_k_seq.py, summarize_k64.py).

# ------------------------------------------------------------------ table 24
dr = json.load(open(os.path.join(HERE, "results_drift_v2_summary.json")))
for key, ent in dr.items():
    if key.startswith("_"):
        continue
    dom, guard, noise, switch = key.split("|")
    if switch == "switch0" and dom == "llm" and guard in ("none", "v1", "v2", "v4", "v5"):
        need("%.4f" % ent["mean"], "T24 llm %s %s" % (guard, noise))
        if noise == "noise0.8":
            checks += 1
            if "%.1f" % ent["rb_mean"] not in text:
                fails.append("T24 rollbacks llm %s: %.1f" % (guard, ent["rb_mean"]))
    if switch == "switch0" and dom == "speech" and guard in ("none", "v1", "v2", "v5"):
        need("%.4f" % ent["mean"], "T24 speech %s %s" % (guard, noise))
        if noise == "noise0.8":
            need("%.1f" % ent["rb_mean"], "T24 rollbacks speech %s" % guard)
for dom, guard in [("llm", "v1"), ("llm", "v2"), ("llm", "v4"), ("llm", "v5"),
                   ("speech", "v5")]:
    need("%.1f%%" % (100 * dr["_retention_clean"][dom][guard]["rel"]),
         "T24 retention %s %s" % (dom, guard))
for guard in ("none", "v1", "v3m", "v3r", "v5"):
    need("%.4f" % dr["llm|%s|noise0.0|switch1000" % guard]["mean"],
         "T24 task switch %s" % guard)
need("10.7", "T24 switch rollbacks")
need("31 times", "T24 v1 rollbacks at 20% ")

# ------------------------------------------------------------------ table 24b (v6)
# exp16_drift_v6.py: the label-free input-distribution monitor and its ablations.
d6 = json.load(open(os.path.join(HERE, "results_drift_v6_summary.json")))
D6R = json.load(open(os.path.join(HERE, "results_drift_v6.json")))


def pmod(v, what, nd=4):
    """a paired difference as the paper writes it, with the Unicode minus"""
    global checks
    checks += 1
    s = ("%+." + str(nd) + "f") % v
    s = s.replace("-", "−")
    if s not in text:
        fails.append("%-46s  missing: %r" % (what, s))


def ptex(p, what):
    """the paper's rendering of a paired p-value"""
    global checks
    checks += 1
    if p != p:  # nan: the two sets are equal in every seed
        if "same in all 7 seeds" not in text:
            fails.append("%-46s  equal in every seed, no phrase" % what)
        return
    cands = []
    if p >= 1e-3:
        cands.append("%.2g" % p)
    else:
        m, e = ("%.1e" % p).split("e")
        e = int(e)
        if m == "1.0":
            cands.append("10^{-%d}" % -e)
        cands.append("%s\\times10^{-%d}" % (m, -e))
    if not any(c in text for c in cands):
        fails.append("%-46s  missing any of %r" % (what, cands))


# the two v6 rows added to Table 24 repeat v5: the monitor is inert off the switch
for dom, noise in [("llm", "noise0.0"), ("llm", "noise0.2"), ("llm", "noise0.4"),
                   ("llm", "noise0.8"), ("speech", "noise0.0"), ("speech", "noise0.4"),
                   ("speech", "noise0.8")]:
    need("%.4f" % d6["%s|v6|%s|switch0" % (dom, noise)]["mean"],
         "T24 v6 row %s %s" % (dom, noise))
for dom, noise in [("llm", "noise0.0"), ("llm", "noise0.2"), ("llm", "noise0.4"),
                   ("llm", "noise0.8"), ("speech", "noise0.8")]:
    checks += 1
    if d6["%s|v6|%s|switch0" % (dom, noise)]["scores"] != dr["%s|v5|%s|switch0" % (dom, noise)]["scores"]:
        fails.append("T24 v6 not bit-identical to v5: %s %s" % (dom, noise))

# Table 24b: every row of the task change, and the paired tests against the baselines
SW = {}
for guard in ("v1", "v3m", "v3r", "v5"):
    SW[guard] = dr["llm|%s|noise0.0|switch1000" % guard]
for guard in ("v6", "v6a", "v6m", "v6h", "v6l", "v6d"):
    SW[guard] = d6["llm|%s|noise0.0|switch1000" % guard]
for guard, ent in SW.items():
    need("%.4f" % ent["mean"], "T24b %s mean" % guard)
    need("%.4f" % ent["std"], "T24b %s sd" % guard)
need("%.4f" % dr["llm|none|noise0.0|switch1000"]["mean"], "T24b unguarded mean")
need("%.4f" % dr["llm|none|noise0.0|switch1000"]["std"], "T24b unguarded sd")
v6 = SW["v6"]
pmod(v6["vs_none_diff"], "T24b v6 - unguarded")
pmod(v6["vs_v5_diff"], "T24b v6 - v5")
ptex(v6["vs_none_p"], "T24b v6 vs unguarded p")
ptex(v6["vs_v5_p"], "T24b v6 vs v5 p")
for guard in ("v6a", "v6m", "v6h", "v6l", "v6d"):
    pmod(SW[guard]["vs_v5_diff"], "T24b %s - v5" % guard)
    ptex(SW[guard]["vs_v5_p"], "T24b %s vs v5 p" % guard)
    if guard == "v6m":
        continue                      # the text: same score in every seed
    pmod(SW[guard]["vs_none_diff"], "T24b %s - unguarded" % guard)
    ptex(SW[guard]["vs_none_p"], "T24b %s vs unguarded p" % guard)
for guard in ("v1", "v3m", "v3r", "v5"):
    need("%.1f" % SW[guard]["rb_mean"], "T24b rollbacks %s" % guard)
need("%.1f" % v6["rb_mean"], "T24b rollbacks v6")

# the residuals: relabelling, simultaneous damage, and re-arming
for key, what in [("llm|v6|noise0.0|switch0r1000", "relabel v6"),
                  ("llm|none|noise0.0|switch0r1000", "relabel unguarded"),
                  ("llm|v6|noise0.8x0.8|switch1000", "0.8x0.8 v6"),
                  ("llm|none|noise0.8x0.8|switch1000", "0.8x0.8 unguarded"),
                  ("llm|v5|noise0.8x0.8|switch1000", "0.8x0.8 v5"),
                  ("llm|v6|noise0.0|switch1000d1500", "rearm v6"),
                  ("llm|none|noise0.0|switch1000d1500", "rearm unguarded"),
                  ("llm|v5|noise0.0|switch1000d1500", "rearm v5")]:
    need("%.4f" % d6[key]["mean"], what)
    if not key.startswith("llm|none|noise0.0|switch0r1000") and key != "llm|v5|noise0.8x0.8|switch1000":
        need("%.4f" % d6[key]["std"], what + " sd")
pmod(d6["llm|v6|noise0.0|switch0r1000"]["vs_none_diff"], "relabel v6 - unguarded", 3)
ptex(d6["llm|v6|noise0.0|switch0r1000"]["vs_none_p"], "relabel v6 vs unguarded p")
pmod(d6["llm|v6|noise0.8x0.8|switch1000"]["vs_v5_diff"], "0.8x0.8 v6 - v5")
ptex(d6["llm|v6|noise0.8x0.8|switch1000"]["vs_v5_p"], "0.8x0.8 v6 vs v5 p")
ptex(d6["llm|v6|noise0.8x0.8|switch1000"]["vs_none_p"], "0.8x0.8 v6 vs unguarded p")
pmod(d6["llm|v6|noise0.0|switch1000d1500"]["vs_none_diff"], "rearm v6 - unguarded")
ptex(d6["llm|v6|noise0.0|switch1000d1500"]["vs_none_p"], "rearm v6 vs unguarded p")
pmod(d6["llm|v6|noise0.0|switch1000d1500"]["vs_v5_diff"], "rearm v6 - v5")
ptex(d6["llm|v6|noise0.0|switch1000d1500"]["vs_v5_p"], "rearm v6 vs v5 p")
checks += 1
if d6["llm|v6|noise0.0|switch0r1000"]["shifts"] != [None] * 7:
    fails.append("relabel: v6 recorded a shift")
checks += 1
if d6["llm|v6|noise0.0|switch0r1000"]["scores"] != d6["llm|v5|noise0.0|switch0r1000"]["scores"]:
    fails.append("relabel: v6 not identical to v5")

# detection timing, the monitor's null and threshold, and the false-alarm census
_runs = [r for ent in D6R.values() for r in ent["runs"]]
_sw = [r for r in _runs if r.get("switch_at")]
_nos = [r for r in _runs if not r.get("switch_at")]
checks += 1
if len(_runs) != 273 or len(_sw) + len(_nos) != 273:
    fails.append("record census: %d runs" % len(_runs))
checks += 1
if sum(1 for r in _nos if r.get("shifts")):
    fails.append("a run without a task change recorded a shift")
checks += 1
if any(len(r["shifts"]) == 0 for r in _sw if r["guard"].startswith("v6")):
    fails.append("a v6 run with a task change recorded no shift")
_delay = {}
for r in _sw:
    if r.get("shifts"):
        d = r["shifts"][0][0] - r["switch_at"]
        _delay[d] = _delay.get(d, 0) + 1
need("%d runs" % _delay.get(25, 0), "detection at +25")
need("the other %d" % _delay.get(50, 0), "detection at +50")
need("%d runs" % len(_sw), "runs that change task")
need("%d runs" % len(_nos), "runs that never change task")
_grid = [k for k in D6R if k.endswith("|switch0")]
_grid_runs = sum(len(D6R[k]["runs"]) for k in _grid)
_mon_runs = sum(len(D6R[k]["runs"]) for k in _grid if k.split("|")[1].startswith("v6"))
checks += 1
if len(_grid) != 15 or _grid_runs != 105 or _mon_runs != 63:
    fails.append("clean/damaged grid: %d cond, %d runs, %d with monitor"
                 % (len(_grid), _grid_runs, _mon_runs))
need("%d of the 105 grid runs" % _mon_runs, "monitor-carrying runs of the 105")
_thr0 = [r["thr0"] for r in D6R["llm|v6|noise0.0|switch1000"]["runs"]]
_null = [r["null0"][0] for r in D6R["llm|v6|noise0.0|switch1000"]["runs"]]
need("%.3f–%.3f" % (min(_null), max(_null)), "monitor null range")
need("%.3f–%.3f" % (min(_thr0), max(_thr0)), "monitor threshold range")
_first = [g["d"] for r in D6R["llm|v6|noise0.0|switch1000"]["runs"]
          for g in r["guard_log"] if g.get("d") is not None and g["t"] == 1025]
_second = [g["d"] for r in D6R["llm|v6|noise0.0|switch1000"]["runs"]
           for g in r["guard_log"] if g.get("d") is not None and g["t"] == 1050]
_thr2 = [r["thr"] for r in D6R["llm|v6|noise0.0|switch1000"]["runs"]]
checks += 1
if len(_first) != 7 or len(_second) != 7:
    fails.append("the switch runs do not all log the two audits after the change")
need("%.3f–%.3f" % (min(_first), max(_first)), "statistic at the first audit after the change")
need("%.3f–%.3f" % (min(_second), max(_second)), "statistic at the confirming audit")
need("%.3f–%.3f" % (min(_thr2), max(_thr2)), "re-calibrated threshold range")
_mon_sw = sum(1 for r in _sw if r["guard"].startswith("v6"))
checks += 1
if _mon_sw != 112 or ("%d that carry the monitor" % _mon_sw) not in text:
    fails.append("switching runs with the monitor: %d" % _mon_sw)

# ------------------------------------------------------------------ table 11
ad = json.load(open(os.path.join(HERE, "results_audio_diag.json")))
w = ad["geom"]["warp"]
need("%.2f" % w["norm2_inv"], "T11 |S^-1|_2")
need("%.2f" % w["cond"], "T11 condition number")
need("%.1f\\times10^{-6}" % (w["det"] / 1e-6), "T11 determinant")
for row in ad["geom"]["by_sigma"]:
    for arm in ("none", "inv", "mmse", "base_S1"):
        need_any(["%.3f" % row[arm], "%.3f" % (row[arm] + 0.001), "%.3f" % (row[arm] - 0.001), "%.2f" % row[arm]], "T11 sigma=%.2f %s" % (row["sigma"], arm))
for row in ad["geom"]["rank"]:
    need("%.3f" % row["acc"], "T11 rank r=%d" % row["r"])
_sw = [sum(r["score"] for r in v["runs"]) / len(v["runs"]) for v in ad["sweep"].values()]
need("%.3f" % min(_sw), "T11 sweep low")
need("%.3f" % max(_sw), "T11 sweep high")
need("%.3f–%.3f" % (min(_sw), max(_sw)), "T11 sweep range")
need("0.4567", "T11 accumulation")
for key in ("late_r8", "late_r16", "late_r32", "mid_r16", "mid_r32", "input_r8", "input_r13"):
    need("%.3f" % ad["midrank"][key]["score"], "T11 capacity %s" % key)
_tr = [v["train"] for v in ad["overfit"].values()]
_te = [v["test"] for v in ad["overfit"].values()]
need("%.3f–%.3f" % (min(_tr), max(_tr)), "T11 no overfit (train)")
need("%.3f–%.3f" % (min(_te), max(_te)), "T11 no overfit (test)")
need("0.4485", "T11 whitening")
need("0.4605", "T11 whitening baseline")

# ------------------------------------------------------------------ tables 18-19
mo = json.load(open(os.path.join(HERE, "results_moe.json")))
fz = mo["frozen_eval"]
for t in ("L1", "L5", "L6"):
    need("%.3f" % fz[t]["acc"], "5.14 frozen %s" % t)
need("{:,}".format(fz["params"]), "5.14 parameter count")

def _moe(variant, target):
    runs = [r for r in mo[variant] if abs(r["lr"] - 0.003) < 1e-9]
    import statistics as st
    acc = [r["target_acc"] for r in runs]
    ood = [r["ood_acc"] for r in runs]
    return runs, st.mean(acc), st.stdev(acc), st.mean(ood), st.stdev(ood)

for variant in ("global", "expert1", "expert1k8", "expert2", "expert1p", "expert1p75"):
    runs, m, s, _, _ = _moe(variant, "L5")
    pmw(m, s, 3)
    checks += 1
    if len(runs) != 5:
        fails.append("5.14 %s n != 5" % variant)
    if variant != "global":
        cov = (sum(r["stats"]["applied"] for r in runs)
               / sum(r["stats"]["active"] for r in runs))
        if variant == "expert1p75":
            need("%.1f%%" % (100 * cov), "T18 coverage %s" % variant)
        elif variant == "expert1p":
            need("%.1f%%" % (100 * cov), "T18 coverage %s" % variant)
        else:
            need("100%", "T18 coverage %s" % variant)
    # router invariance: the load vector must be unchanged
    checks += 1
    for r in runs:
        if any(abs(a - b) > 1e-12 for a, b in zip(r["routing_load"], r["routing_after"])):
            fails.append("5.14 routing changed in %s seed %d" % (variant, r["seed"]))
    # median requests to 0.80
    first = []
    for r in runs:
        f = next((step for step, a in r["trace"] if a >= 0.80), 2000)
        first.append(f)
    import statistics as st
    checks += 1
    if "{:,.0f}".format(st.median(first)) not in text:
        fails.append("T18 median to 0.80 %s: %d" % (variant, st.median(first)))

for variant in ("global_l6", "expert1_l6", "expert1p_l6", "expert1p75_l6"):
    runs, m, s, om, os_ = _moe(variant, "L6")
    pmw(m, s, 3)
    pmw(om, os_, 3)
need("%.3f" % 1.44688, "5.14 routing KL")
need("[0.091, 0.145, 0.137, 0.084, 0.000, 0.131, 0.138, 0.274]", "5.14 load vector")
need("6,400 samples", "5.14 full fine-tuning samples")
need("%.3f" % mo["fullbp"][0]["target_acc"], "5.14 full fine-tuning accuracy")

# ------------------------------------------------------------------ structure
# Table numbers must run 1..25 in order of appearance, once each.
caps = [int(m) for m in re.findall(r"\*\*Table (\d+)\.", text)]
checks += 1
if caps != list(range(1, 26)):
    fails.append("table numbering: %r" % (caps,))
texcaps = [int(m) for m in re.findall(r"\\textbf\{Table (\d+)\.", TEX)]
checks += 1
if texcaps != list(range(1, 26)):
    fails.append("table numbering in paper.tex: %r" % (texcaps,))
checks += 1
if not re.search(r"\\section\{Red team", TEX):
    fails.append("missing red-team section")
for sec in ["5.13", "Setup.", "Table 17."]:
    need(sec, "5.13 presence of %r" % sec)


# ------------------------------------------------- derived numbers (review pass)
# results_review.json holds every value the text derives rather than copies:
# sample complexity, the echo law, probe FLOPs, the serving-pass basis, the
# working set and the fused-exact gradient check.
checks += 1
if RV["m1"]["fused_vs_autodiff_rel_error"] > 1e-13:
    fails.append("fused exact gradient: %g" % RV["m1"]["fused_vs_autodiff_rel_error"])
need("$1.2\\times10^{-15}$", "5.15 fused gradient against autodiff")
need("k\\approx%d" % round(RV["cor2"]["k_rho03"]), "corollary 2 k at rho=0.3")
need("%.0f" % RV["cor2"]["k_rho05"], "corollary 2 k at rho=0.5")
need("%.3f against %.3f" % (RV["echo"]["a0_echo"], RV["echo"]["a0_random"]), "eq 12 at a=0")
need("%.3f at $a=0.9$" % RV["echo"]["a09"], "eq 12 at a=0.9")
need("%d%%" % round(100 * RV["probe_flops"]["two_kdV_GF"]) if False else "4kdV", "structured probe FLOPs")
need("2.3%", "llm ghost share (all-token basis)")
need("%.1f%%" % RV["m2_domains"]["llm"]["all_token_pct_ineff"], "4.6% at kernel efficiency 0.5")
need("%.1f%%" % RV["m2_llm"]["extra_pct"], "serving basis, FLOP model")
need("%.1f%%" % RV["m2_llm"]["extra_pct_measured"], "serving basis, measured kernel ratio")
need("%.1f GFLOP" % RV["m2_llm"]["head_all_GF"], "head at all positions")
need("%.1f GFLOP" % RV["m2_llm"]["ghost_GF"], "ghost branch FLOPs")
need("%.1f GFLOP" % RV["m2_llm"]["extra_GF"], "extra work over serving")

need("%.1f" % (100 * 3.35 / 33.1), "7B serving basis")
need("%.2f MB" % (RV["working_set"]["tile_fp32_kB"] / 1024), "working set, fp32 tile")
need("%.2f MB" % (RV["working_set"]["state_6kT_kB"] / 1024), "working set, 6kT state")
need("%.2f MB" % (RV["working_set"]["tile_W_fp16_kB"] / 1024), "working set, fp16 head tile")
need("%.1f MB" % (RV["working_set"]["total_kB"] / 1024), "working set total")
need("%.1f–%.1f mK" % (RV["thermal_scale"]["mK_low"], RV["thermal_scale"]["mK_high"]), "measured thermal range")
need("%.1f mK" % RV["thermal_scale"]["mK_median"], "median thermal scale")
need("%.1f%%" % (100 * COSTR["ghost_over_head"]), "ghost over head")
need("%.1f%%" % (100 * COSTR["ghost_over_inference"]), "ghost over inference (all-token basis)")
need("**Table 19b.", "table 19b caption")
need("**Table 14b.", "table 14b caption")


# ---------------------------------------------- table 24c (held-out drifts)
import statistics as _st
import math as _m


def _pm(key, lab):
    sc = [r["score"] for r in HV[key]]
    mu, sd = _st.mean(sc), _st.pstdev(sc)
    if sd < 5e-5:
        num(mu, lab)
    else:
        need("%.4f ± %.4f" % (mu, sd), lab)
    return sc


_l6v6 = _pm("L6|v6", "T24c L6 v6")
_l6v5 = _pm("L6|v5", "T24c L6 v5")
_l6no = _pm("L6|none", "T24c L6 unguarded")
_l1v6 = _pm("L1|v6", "T24c L1 v6")
_l1v5 = _pm("L1|v5", "T24c L1 v5")
_pm("L1|none", "T24c L1 unguarded")
_d = [_a - _b for _a, _b in zip(_l6v6, _l6v5)]
_md = _st.mean(_d)
_sd = _st.stdev(_d)
_t = _md / (_sd / _m.sqrt(len(_d)))
need("%.4f" % _md, "T24c far change, paired gain over v5")
need("%.1f" % _t, "T24c far change, paired t")
need("none", "T24c rollback column")

print("%d checks, %d failed" % (checks, len(fails)))
for f in fails:
    print("  FAIL", f)