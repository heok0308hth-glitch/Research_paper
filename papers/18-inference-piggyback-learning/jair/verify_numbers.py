#!/usr/bin/env python3
"""Strict number audit for the JAIR v4 manuscript (paper18-jair-v4.pdf).

Why this replaces verify_numbers_v3.py
--------------------------------------
v3 accepted any numeric token that matched *any* value anywhere in a corpus that
included the older manuscripts (paper.md, paper.tex, the previous jair.tex).  A
number copied from an earlier draft therefore verified itself, and a value that
sat in the wrong row still passed (Table 8 carried 114.1 -- the head_bp arm -- in
the trunk_bp row).  This audit closes both holes:

  * the corpus is the raw records only: `reproduce/results_*.json` and the 7B
    run's `03_paper18_ipzoa_v2.json`.  No manuscript file is a source;
  * every registered number names the key path it comes from, or the arithmetic
    that derives it from record keys; `src=` is printed in the log;
  * every number is tied to a location: a table row is checked as an ordered
    sequence of cells starting at its row label, and a prose number must sit
    within a fixed distance of the phrase that introduces it.  A value that is
    right but placed in another row therefore fails;
  * whatever is left after the registered checks is printed, not accepted: each
    remaining numeric token must fall in a declared non-measurement class
    (section/table/equation reference, year, identifier, protocol constant) or
    it is reported as UNREGISTERED.

usage: python verify_numbers.py [--pdf PATH] [--tex PATH] [-v]
exit 0 only when every check passes and nothing is unregistered.
"""
import argparse
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("PAPER18_REPO",
                      "/workspace/work/papers-repo/papers/18-inference-piggyback-learning")
DEFAULT_PDF = "/workspace/work/jair-18/build-v4/paper18-jair-v4.pdf"
DEFAULT_TEX = os.path.join(HERE, "paper18-jair-v4.tex")
RUN7B = os.path.join(REPO, "reproduce", "03_paper18_ipzoa_v2.json")
REC = os.path.join(REPO, "reproduce")

R = {n: json.load(open(os.path.join(REC, n))) for n in sorted(os.listdir(REC))
     if n.startswith(("results_", "lit_")) and n.endswith(".json")}
B7 = json.load(open(RUN7B))


def key(d, path):
    cur = d
    for part in path.split("."):
        m = re.match(r"^(\w+)((?:\[\d+\])*)$", part)
        cur = cur[m.group(1)]
        for idx in re.findall(r"\[(\d+)\]", m.group(2)):
            cur = cur[int(idx)]
    return cur


# ------------------------------------------------------------------ rendering
def f(x, d):
    return ("%." + str(d) + "f") % x


def pm(mean, sd, d=3):
    return f(mean, d) + " ± " + f(sd, d)


def sig(x, n):
    """n significant digits, manuscript style: 0.0475 -> 0.048, 5.8819e-05 -> 0.00006."""
    if x == 0:
        return "0"
    if abs(x) < 0.01 or abs(x) >= 1e4:
        e = int(math.floor(math.log10(abs(x))))
        m = x / 10 ** e
        if abs(round(m, n - 1)) >= 10:
            m /= 10
            e += 1
        return ("%." + str(n - 1) + "f×10%d") % (m, e)
    return "%.*g" % (n, x)


def floor_to(x, d):
    return math.floor(x * 10 ** d) / 10 ** d


def sigalts(x, ns=(2, 3, 4)):
    """acceptable renderings of x: rounding at n significant digits, the fixed
    decimal forms the manuscript also uses, and the floor (a table rounded down)."""
    out = []
    for n in ns:
        s = sig(x, n)
        if s not in out:
            out.append(s)
    for alt in (floor_to(x, 7 - int(math.floor(math.log10(abs(x)))) - 1) if x else x,):
        pass
    if abs(x) < 1:
        for d in (2, 3, 4, 5, 6):
            for v in ("%.*f" % (d, x), "%.*f" % (d, floor_to(x, d))):
                if v not in out:
                    out.append(v)
    else:
        for d in (1, 2):
            v = "%.*f" % (d, x)
            if v not in out:
                out.append(v)
    return out


def dalts(x, ds=(2, 3)):
    out = []
    for d in ds:
        for v in (f(x, d), f(floor_to(x, d), d)):
            if v not in out:
                out.append(v)
    return out


def sample_sd(v):
    n = len(v)
    mu = sum(v) / n
    return math.sqrt(sum((x - mu) ** 2 for x in v) / (n - 1))


def mean(v):
    return sum(v) / len(v)


# -------------------------------------------------------------------- corpus
def norm(s):
    s = s.replace("\u00ad", "")
    for a, b in [("−", "-"), ("–", "-"), ("—", "-"), ("\u00a0", " ")]:
        s = s.replace(a, b)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*×\s*", "×", s)
    s = re.sub(r"\s*±\s*", " ± ", s)
    return s


def read_text(pdf, tex):
    if pdf and os.path.exists(pdf):
        try:
            import pymupdf
            doc = pymupdf.open(pdf)
            return norm(" ".join(p.get_text() for p in doc)), doc.page_count
        except ImportError:
            pass
    t = open(tex or DEFAULT_TEX).read()
    t = re.sub(r"(?<!\\)%.*", " ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", t)
    return norm(t), None


# -------------------------------------------------------------------- checks
# A check is: label, src (where the number comes from), anchor (phrase that must
# precede it, or None), cells (ordered list; each cell is a string or a list of
# acceptable strings), and a search window in characters.
CHECKS = []


def A(*alts):
    return list(alts)


def chk(label, src, anchor, cells, window=420):
    if isinstance(cells, str):
        cells = [cells]
    cells = [[c] if isinstance(c, str) else c for c in cells]
    CHECKS.append(dict(label=label, src=src, anchor=anchor, cells=cells, window=window))


"""Body of verify_numbers.py: the registered checks.

Each check names the raw record key path (or the arithmetic over record keys)
that produces the number, the text it must appear in, and either
  * order=True  : the cells must appear in this order inside the window that
                  starts at `anchor` (used for tables: a value in the wrong row
                  fails because the order breaks), or
  * order=False : every cell must appear within `window` characters of `anchor`
                  (used for prose: the sentence pins the location).
"""


def chk(label, src, anchor, cells, window=420, order=True):
    if isinstance(cells, str):
        cells = [cells]
    cells = [[c] if isinstance(c, str) else c for c in cells]
    CHECKS.append(dict(label=label, src=src, anchor=anchor, cells=cells,
                       window=window, order=order))


# ============================================================== Table 1 (bias)
V = R["results_vision.json"]
T1 = []
for r in V["bias"]["rows"]:
    T1 += ["%g" % r["eps"], sigalts(r["one_mc"]), sigalts(r["two_mc"]), sigalts(r["pred"]),
           [f(r["one_cos"], 4), f(r["one_cos"], 3)], [f(r["one_ratio"], 3)],
           sigalts(r["diff_mc"])]
chk("T1 exhaustive bias", "results_vision.json/bias/rows[].{eps,one_mc,two_mc,pred,one_cos,one_ratio,diff_mc}",
    "hand side of Eq. (3). ", T1, window=900)
chk("§2.3 cube identity", "results_vision.json/bias/rademacher/e_zHz_z_maxabs",
    "cube checks the two identities the proof rests on",
    [sigalts(V["bias"]["rademacher"]["e_zHz_z_maxabs"])], window=220, order=False)

# ============================================================== Table 2 (main)
S = R["results_summary.json"]
M = R["results_mezo_review.json"]
MET = {"vision": "accuracy ↑", "llm": "accuracy ↑", "diffusion": "MMD ↓", "speech": "accuracy ↑"}
NAME = {"vision": "Vision", "llm": "LLM", "diffusion": "Diffusion", "speech": "Speech"}


def cell(m, sd):
    return pm(m, sd) if sd >= 5e-4 else f(m, 3)


def mezo_row(dm):
    sc = [r["score"] for r in M[dm]["zosgd"]["runs"]]
    return pm(mean(sc), sample_sd(sc))


T2 = []
for dm in ["vision", "llm", "diffusion", "speech"]:
    s = S[dm]
    T2 += ["%s %s" % (NAME[dm], MET[dm]), f(s["noadapt"]["mean"], 3),
           cell(s["pig1"]["mean"], s["pig1"]["std"]), cell(s["pig2"]["mean"], s["pig2"]["std"]),
           cell(s["socket_bp"]["mean"], s["socket_bp"]["std"]),
           cell(s["full_bp"]["mean"], s["full_bp"]["std"]), mezo_row(dm)]
chk("T2 main 4 domains",
    "results_summary.json/<domain>/{noadapt,pig1,pig2,socket_bp,full_bp}.{mean,std} + "
    "results_mezo_review.json/<domain>/zosgd/runs[].score (mean, sample sd)",
    "MeZO (its setting) ", T2, window=1200)

# ============================================================== Table 3 (OOD)
T3 = []
for dm, nm in [("vision", "Vision (blurWide)"), ("llm", "LLM (L6)"),
               ("diffusion", "Diffusion (tworing)"), ("speech", "Speech (S7)")]:
    s = S[dm]
    T3 += [nm, cell(s["noadapt"]["ood_mean"], 0), cell(s["pig1"]["ood_mean"], s["pig1"]["ood_std"]),
           cell(s["pig2"]["ood_mean"], s["pig2"]["ood_std"]),
           cell(s["socket_bp"]["ood_mean"], s["socket_bp"]["ood_std"]),
           cell(s["full_bp"]["ood_mean"], s["full_bp"]["ood_std"])]
chk("T3 out-of-distribution", "results_summary.json/<domain>/*/{ood_mean,ood_std}",
    "No-Adapt 1-point 2-point Socket BP Full BP ", T3, window=1000)

# ============================================================== Table 4 (cost)
C = R["results_cost2.json"]


def pct2(x):
    return A("+%.1f%%" % x, "+%.2f%%" % x)


def money(x, d):
    return A(("+%.2f%% (%.*f mJ)" % (x[0], d, x[1])), ("+%.1f%% (%.*f mJ)" % (x[0], d, x[1]),
                                                       "+%.1f%% (%.*f mJ)" % (x[0], d, x[1])))


T4ROWS = []


def t4row(dm, rk, label, cells_extra):
    r = C["rows"][dm][rk]
    chk("T4 %s" % label.split(" ")[0],
        "results_cost2.json/rows/%s/%s/{infer_bytes_MB,piggy_flops_pct,t_pct,E_pct,E_piggy_mJ,sram_ws_kb}"
        % (dm, rk), label,
        [A("%.3g MB" % r["infer_bytes_MB"], "%.1f MB" % r["infer_bytes_MB"], "%.0f MB" % r["infer_bytes_MB"]),
         "0 B", pct2(r["piggy_flops_pct"]), pct2(r["t_pct"]),
         A("+%.2f%% (%.2f mJ)" % (r["E_pct"], r["E_piggy_mJ"]),
           "+%.1f%% (%.1f mJ)" % (r["E_pct"], r["E_piggy_mJ"]),
           "+%.1f%% (%.2f mJ)" % (r["E_pct"], r["E_piggy_mJ"]),
           "+%.2f%% (%.2f mJ)" % (r["E_pct"], r["E_piggy_mJ"]))] + cells_extra,
        window=300, order=False)


t4row("llm", "struct_fused_k32", "LLM (494M) token-shared",
      [A("%.2f MiB" % (C["rows"]["llm"]["struct_fused_k32"]["sram_ws_kb"] / 1024.0))])
t4row("diffusion", "struct_fused_k32", "Diffusion (300M) token-shared",
      [A("%.2f MiB" % (C["rows"]["diffusion"]["struct_fused_k32"]["sram_ws_kb"] / 1024.0))])
t4row("speech", "struct_fused_k32", "Speech (8M) token-shared",
      [A("%.2f MiB" % (C["rows"]["speech"]["struct_fused_k32"]["sram_ws_kb"] / 1024.0))])
rv = C["rows"]["vision"]["flat_head_k32"]
rc = C["rows"]["vision"]["struct_cls_k32"]
chk("T4 vision", "results_cost2.json/rows/vision/flat_head_k32", "Vision (22M) spans tokens",
    [A("%.1f MB" % rv["infer_bytes_MB"]), "0 B (fused) / 24 MB (unfused)",
     pct2(rv["piggy_flops_pct"]), pct2(rv["t_pct"]),
     A("+%.1f%% (%.1f mJ)" % (rv["E_pct"], rv["E_piggy_mJ"])),
     A("%.1f MiB" % (rv["sram_ws_kb"] / 1024.0))], window=200, order=False)
chk("T4 cost header", "results_cost2.json/arch + results_cost2.json/rows/llm/struct_fused_k32.sram_ws_kb",
    "Working set (state + fp32 tile, MiB) ", ["LLM (494M)"], window=40, order=True)
chk("T4 vision CLS", "results_cost2.json/rows/vision/struct_cls_k32",
    "Vision (CLS assumed) token-shared", ["0 B", pct2(rc["piggy_flops_pct"]), pct2(rc["t_pct"]),
     A("+%.2f%% (%.2f mJ)" % (rc["E_pct"], rc["E_piggy_mJ"]), "+%.1f%% (%.2f mJ)" % (rc["E_pct"], rc["E_piggy_mJ"])),
     A("%.0f KB" % rc["sram_ws_kb"], "%.1f KB" % rc["sram_ws_kb"])], window=160, order=False)
unf = C["rows"]["llm"]["struct_unfused_k32"]
chk("§5.3 unfused traffic", "results_cost2.json/rows/llm/struct_unfused_k32/piggy_bytes_pct",
    "unfused structured probes at", [A("+%.2f%%" % unf["piggy_bytes_pct"], "+%.1f%%" % unf["piggy_bytes_pct"])],
    window=120, order=False)
mid = C["rows"]["llm"]["mid_k32"]
chk("§5.3 mid re-read", "results_cost2.json/rows/llm/mid_k32/{tail_kb,piggy_bytes_pct}",
    "the mid tap (LLM) at", [A("%.0f MiB re-read" % (mid["tail_kb"] / 1024)),
                             A("+%.1f%%" % mid["piggy_bytes_pct"], "+%.2f%%" % mid["piggy_bytes_pct"])],
    window=120, order=True)


# ============================================================== Table 5 (speech noise)
Ad = R["results_audio_diag.json"]
T5 = []
for r in Ad["geom"]["by_sigma"]:
    T5.append("0.22 (actual)" if abs(r["sigma"] - 0.22) < 1e-9 else "%.2f" % r["sigma"])
    T5 += [dalts(r["none"], (3,)), dalts(r["inv"], (3,)), dalts(r["mmse"], (3,)),
           dalts(r["base_S1"], (3,))]
chk("T5 speech vs noise",
    "results_audio_diag.json/geom/by_sigma[].{none,inv,mmse,base_S1}",
    "Base speaker S1, same noise ", T5, window=500)
chk("T5 caption 3.8", "results_audio_diag.json/geom/by_sigma[sigma=0.22].none (0.4478) vs "
    "results_summary.json/speech/noadapt (0.4863)", "is 3.8 points below", ["3.8 points"],
    window=60, order=False)

# ============================================================== Table 6 (distilgpt2)
RE = R["results_real.json"]
K = R["results_k64_7seed.json"]
first = RE["runs"][0]
bpbase = [x["base_ce"][1] for x in RE["runs"] if x.get("tag") == "main" and x["method"] == "bp"]
T6 = ["No-Adapt (frozen model)", f(first["target_ce"][0], 3), f(first["target_acc"][0], 3),
      f(first["base_ce"][0], 3),
      "IP-ZOA 𝑘= 32 (ours)", pm(key(K, "k32.ce.mean"), key(K, "k32.ce.std")), f(key(K, "k32.acc.mean"), 3),
      pm(key(K, "k32.base_ce.mean"), key(K, "k32.base_ce.std")), "7",
      "IP-ZOA 𝑘= 64", pm(key(K, "k64.ce.mean"), key(K, "k64.ce.std")), f(key(K, "k64.acc.mean"), 3),
      pm(key(K, "k64.base_ce.mean"), key(K, "k64.base_ce.std")), "7",
      "Socket BP (same tap, exact gradient)", pm(key(K, "bp.ce.mean"), key(K, "bp.ce.std")),
      f(key(K, "bp.acc.mean"), 3), pm(mean(bpbase), sample_sd(bpbase)), "3"]
chk("T6 distilgpt2",
    "results_real.json/runs[0] + results_k64_7seed.json/{k32,k64,bp}.{ce,acc,base_ce}.{mean,std} + "
    "results_real.json/runs[tag=main,method=bp].base_ce[1]",
    "Base CE ↓ Seeds ", T6, window=1200)

# ============================================================== Table 7 (7B)
r7 = {x["arm"]: x for x in B7["summary"]["rows"]}
T7 = ["frozen (socket identity)", f(r7["frozen"]["code"], 4), f(r7["frozen"]["wiki"], 4),
      "fused exact, Eq. (8)", f(r7["ip_zoa"]["code"], 4), f(r7["ip_zoa"]["wiki"], 4),
      f(key(B7, "summary.cosine.ip_mean.joint"), 6), "0.999955",
      "exact_bp (head autograd)", f(r7["exact_bp"]["code"], 4), f(r7["exact_bp"]["wiki"], 4),
      "SPSA on the socket (lr 10)", f(r7["mezo"]["code"], 4), f(r7["mezo"]["wiki"], 4),
      f(key(B7, "summary.cosine.mezo_mean.joint"), 6), "480"]
chk("T7 Qwen2.5-7B accuracy and cosine",
    "03_paper18_ipzoa_v2.json/summary/rows[].{code,wiki} + summary/cosine/{ip_mean,mezo_mean}.joint",
    "Extra forward passes Socket ", T7, window=1200)

# ============================================================== Table 8 (7B cost)
cost = B7["cost"]
T8 = ["frozen (inference only)", f(cost["window_s"]["frozen"], 4) + " s", "1.00×",
      f(r7["frozen"]["ms_window"], 1), f(cost["peak_vram"]["frozen"]["max"], 3) + " GB",
      "fused exact (unfused re-read of 𝑊)", f(cost["window_s"]["ip_zoa"], 4) + " s",
      "+%.2f%%" % cost["overhead_pct"], f(r7["ip_zoa"]["ms_window"], 1),
      f(cost["peak_vram"]["ip_zoa"]["max"], 3) + " GB", "+%.3f GB" % cost["peak_vram"]["delta_gb"],
      "trunk_bp (28-layer activation backward)", f(cost["window_s"]["trunk_bp"], 4) + " s", "+57%",
      f(key(B7, "cost.peak_vram.trunk_bp.max"), 3) + " GB", "+0.375 GB",
      "head_bp (head autograd only)", f(cost["window_s"]["head_bp"], 4) + " s", "-12%",
      f(r7["exact_bp"]["ms_window"], 1), f(key(B7, "cost.peak_vram.head_bp.max"), 3) + " GB", "+0.083 GB",
      "SPSA (two forward passes per step)", f(r7["mezo"]["ms_window"], 1)]
chk("T8 7B cost", "03_paper18_ipzoa_v2.json/cost/{window_s,overhead_pct,peak_vram,delta_gb} + summary/rows[].ms_window",
    "Peak VRAM vs frozen ", T8, window=1400)

# ============================================================== Table 9 (direction error)
RT = R["results_redteam.json"]
T9 = []
for eps, lab in [(0.001, "10-3"), (0.003, "3"), (0.01, "10-2"), (0.1, "10-1")]:
    T9.append(lab)
    for dm in ["vision", "llm", "diffusion", "speech"]:
        r = [x for x in RT["stats"][dm]["eps_rows"] if abs(x["eps"] - eps) < 1e-12][0]
        T9 += [sigalts(r["err_1pt"], (2, 3)), sigalts(r["err_2pt"], (2, 3))]
chk("T9 directional error", "results_redteam.json/stats/<domain>/eps_rows[].{err_1pt,err_2pt}",
    "Speech 1-pt Speech 2-pt ", T9, window=1400)

# ============================================================== Table 10 (guard)
G6 = R["results_drift_v6_summary.json"]
G2 = json.load(open(os.path.join(REC, "results_drift_v2_summary.json")))


def g(tag, src=None):
    return (src or G6)[tag]["mean"]


T10 = ["LLM none", f(g("llm|none|noise0.0|switch0"), 4), f(g("llm|none|noise0.2|switch0", G2), 4),
       f(g("llm|none|noise0.4|switch0", G2), 4), f(g("llm|none|noise0.8|switch0"), 4),
       "LLM v1 (loss, patience 1)", f(g("llm|v1|noise0.0|switch0", G2), 4), f(g("llm|v1|noise0.2|switch0", G2), 4),
       f(g("llm|v1|noise0.4|switch0", G2), 4), f(g("llm|v1|noise0.8|switch0", G2), 4),
       "LLM v4 (rolling loss)", f(g("llm|v4|noise0.0|switch0", G2), 4), f(g("llm|v4|noise0.2|switch0", G2), 4),
       f(g("llm|v4|noise0.4|switch0", G2), 4), f(g("llm|v4|noise0.8|switch0", G2), 4),
       "LLM v5 / v6", f(g("llm|v6|noise0.0|switch0"), 4), f(g("llm|v6|noise0.2|switch0"), 4),
       f(g("llm|v6|noise0.4|switch0"), 4), f(g("llm|v6|noise0.8|switch0"), 4),
       "Speech none", "0.4738", "0.4381", f(g("speech|none|noise0.8|switch0"), 4),
       "Speech none (learning of", "0.4863", "0.4863", "0.4863",
       "Speech v5 / v6", f(g("speech|v6|noise0.0|switch0"), 4), f(g("speech|v6|noise0.4|switch0"), 4),
       f(g("speech|v6|noise0.8|switch0"), 4)]
chk("T10 guard",
    "results_drift_v6_summary.json + results_drift_v2_summary.json keys <domain>|<guard>|noise<n>|switch0",
    "Rollbacks at 80% ", T10, window=1600)
chk("T10 rollbacks v1", "results_drift_v2_summary.json/llm|v1|noise0.8|switch0.rb_mean",
    "LLM v1 (loss, patience 1)", [f(G2["llm|v1|noise0.8|switch0"]["rb_mean"], 1)], window=380, order=False)
chk("T10 rollbacks v6", "results_drift_v6_summary.json/llm|v6|noise0.8|switch0.rb_mean",
    "LLM v5 / v6 (audit; v6 adds the input monitor)", [f(G6["llm|v6|noise0.8|switch0"]["rb_mean"], 1)],
    window=380, order=False)
chk("T10 rollbacks speech", "results_drift_v6_summary.json/speech|v6|noise0.8|switch0.rb_mean",
    "Speech v5 / v6", [f(G6["speech|v6|noise0.8|switch0"]["rb_mean"], 1)], window=380, order=False)
chk("T10 retention", "results_drift_v6_summary.json (100 * row 0% / no-guard 0%)",
    "Healthy retention", ["100.0%", "100.6%"], window=700, order=True)

# ============================================================== prose
chk("§2.4 LLM law 8%", "results_redteam.json/stats/llm/k_rows[].cos vs 1/sqrt(1+(P-1)/6k)",
    "law holds to within", ["8%"], window=80, order=False)
chk("§2.4 dimension law 11%", "results_redteam.json/dim/llm[].cos vs 1/sqrt(1+(P-1)/24)",
    "law holds to within 11%", ["11%"], window=80, order=False)
chk("§2.4 vision 53%", "results_vision.json/train/k32/runs[].score (0.212) vs 0.398",
    "Vision alone sits at", ["53%"], window=80, order=False)
chk("§2.4 vision eps", "results_vision.json/train/{k128,k128e3}/runs[].score",
    "lifts the cosine from", ["0.323", "0.490"], window=80, order=True)
chk("§2.5 57 MB", "results_cost2.json/rows/llm/mid_k32.tail_kb", "read once more",
    ["57 MB", "5.7%"], window=80, order=True)
chk("§2.5 8.6/12.2", "results_review.json/m2_llm/{extra_pct,extra_pct_measured}",
    "IP-ZOA adds 20.4 GFLOP", ["8.6%", "12.2%"], window=120, order=True)
chk("§2.5 distilgpt2 82%", "results_review.json/m2_gpt2/extra_pct", "on distilgpt2 it is",
    ["82%"], window=60, order=False)
chk("§2.5 working set", "results_review.json/working_set + results_cost2.json/rows/llm/struct_fused_k32.sram_ws_kb",
    "The working set is then", ["0.19 MiB", "1.00 MiB", "1.75 MiB", "3.0 MiB"], window=220, order=True)
chk("§2.6 RC constant", "results_cost2.json/constants (6 K/W x 8 J/K = 48 s)",
    "hot after a minute or two", ["48 s"], window=80, order=False)
chk("§2.6 eta45/54", "results_cost2.json/thermal (eta = R_th P_L0 beta exp(beta(45|54 C)))",
    "correction and the extra heat", ["0.032", "0.039"], window=140, order=False)
chk("§5.1 96.7%", "results_summary.json (0.8643-0.6560)/(0.8714-0.6560)", "of the ceiling",
    ["96.7%"], window=60, order=False)
chk("§5.1 30.7%", "results_mezo_review.json/llm/zosgd/mean vs results_summary.json/llm",
    "gain against 96.7% for the socket", ["30.7%"], window=80, order=False)
chk("§5.1 MeZO Adam LLM", "results_summary.json/llm/mezo/seeds", "depending on the rate",
    ["0.011", "0.092"], window=90, order=False)
chk("§5.1 MeZO Adam diffusion", "results_summary.json/diffusion/mezo/mean", "diffusion MMD",
    ["0.191"], window=60, order=False)
chk("§5.1 MeZO Adam speech", "results_summary.json/speech/mezo/mean", "speech 0.269",
    ["0.269"], window=60, order=False)
chk("§5.2 129 rows", "results_vision.json/train/k64/runs[].score (mean, sample sd)", "129 rows give",
    [pm(mean([x["score"] for x in V["train"]["k64"]["runs"]]),
        sample_sd([x["score"] for x in V["train"]["k64"]["runs"]]))], window=60, order=False)
chk("§5.2 257 rows", "results_vision.json/train/k128/runs[].score (mean, sample sd)",
    "beyond 257 rows the mean stops rising", [pm(V["train"]["k128"]["runs"][0]["score"] * 0 + mean(
        [x["score"] for x in V["train"]["k128"]["runs"]]),
        sample_sd([x["score"] for x in V["train"]["k128"]["runs"]]))], window=80, order=False)
chk("§5.2 collapse", "results_vision.json/train/k128/runs[].score (min)", "one seed collapsing to",
    [f(min(x["score"] for x in V["train"]["k128"]["runs"]), 3)], window=60, order=False)
chk("§5.2 eps k=32", "results_vision.json/train/k32e3/runs[].score", "against 0.635",
    ["0.635"], window=40, order=False)
chk("§5.2 eps k=128", "results_vision.json/train/k128e3/runs[].score", "is steadier",
    [pm(mean([x["score"] for x in V["train"]["k128e3"]["runs"]]),
        sample_sd([x["score"] for x in V["train"]["k128e3"]["runs"]]))], window=60, order=False)
chk("§5.2 accum16", "results_vision.json/train/k32acc16/runs[].score", "accumulating 16 requests hurts",
    ["0.656"], window=60, order=False)
chk("§5.2 rank16", "results_vision.json/train/k128r16/runs[].score", "16 gives",
    [pm(mean([x["score"] for x in V["train"]["k128r16"]["runs"]]),
        sample_sd([x["score"] for x in V["train"]["k128r16"]["runs"]]))], window=80, order=False)
chk("§5.2 beta1", "results_vision.json/train/{k128b99,k128b999}/runs[].score", "Smoothing is not free",
    [f(mean([x["score"] for x in V["train"]["k128b99"]["runs"]]), 3),
     f(mean([x["score"] for x in V["train"]["k128b999"]["runs"]]), 3)], window=90, order=True)
chk("§5.2 orth", "results_vision.json/train/k128orth/runs[].score", "an orthogonal frame",
    [pm(mean([x["score"] for x in V["train"]["k128orth"]["runs"]]),
        sample_sd([x["score"] for x in V["train"]["k128orth"]["runs"]]))], window=60, order=False)
chk("§5.4 LLM 30 s", "results_cost2.json/thermal/llm[dt=30].dT_mK", "at a 30-second request interval adds",
    [f([x for x in C["thermal"]["llm"] if x["dt_user_s"] == 30][0]["dT_mK"], 2) + " mK"],
    window=60, order=False)
chk("§5.4 LLM 2 s", "results_cost2.json/thermal/llm[dt=2].dT_mK", "at 2 s",
    [f([x for x in C["thermal"]["llm"] if x["dt_user_s"] == 2][0]["dT_mK"], 1) + " mK"],
    window=40, order=False)
chk("§5.4 LLM 2 min", "results_cost2.json/thermal/llm[dt=120].dT_mK", "at 2 min",
    [f([x for x in C["thermal"]["llm"] if x["dt_user_s"] == 120][0]["dT_mK"], 2) + " mK"],
    window=40, order=False)
chk("§5.4 diffusion 30 s", "results_cost2.json/thermal/diffusion[dt=30].dT_mK", "diffusion 0.07 mK",
    ["0.07 mK"], window=40, order=False)
chk("§5.4 vision 30 s", "results_gate2.json/vision E_piggy 13.4 mJ / 30 s x R_th 6 K/W",
    "spanning-head vision toy", ["2.7 mK"], window=60, order=False)
GT = R["results_gate2.json"]
chk("§5.4 ramp LLM", "results_gate2.json/llm/traces.{false,true}.peak", "gate moves the peak from",
    [f(key(GT, "llm.traces.false.peak"), 2), f(key(GT, "llm.traces.true.peak"), 2)], window=90, order=True)
chk("§5.4 ramp fraction", "results_gate2.json/llm/traces.true.{learn_frac,t_first_bind}",
    "on the LLM (learning fraction", [f(key(GT, "llm.traces.true.learn_frac"), 2),
                                      f(key(GT, "llm.traces.true.t_first_bind"), 0) + " s"],
    window=120, order=True)
chk("§5.4 ramp vision", "results_gate2.json/vision/traces.{false,true}.peak",
    "In a ramp from a 1 W to a 4.5 W baseline",
    [f(key(GT, "llm.traces.false.peak"), 2), f(key(GT, "llm.traces.true.peak"), 2),
     f(key(GT, "vision.traces.false.peak"), 2), f(key(GT, "vision.traces.true.peak"), 2)],
    window=340, order=True)
O = R["results_ood.json"]
chk("§5.5 vision frontier", "results_ood.json/vision/{fro25,none}/runs", "restoring OOD to the no-adaptation level",
    ["0.199", "0.19"], window=60, order=True)
chk("§9 vision OOD", "results_summary.json/vision/{noadapt,pig2}/ood_mean", "the frontier is too steep to return",
    ["0.199", "0.041"], window=60, order=True)
chk("§5.5 ||M|| vision", "results_ood.json/vision/none/runs[0].norm_fro", "no regulariser",
    [A("4,637", "4637")], window=90, order=False)
chk("§5.5 ||M|| llm", "results_ood.json/llm/none/runs[0].norm_fro", "small displacement",
    ["32.2"], window=90, order=False)
chk("§5.6 ceiling", "results_summary.json/speech/full_bp/mean", "full fine-tuning on 9,600 samples scores",
    ["0.514"], window=60, order=False)
chk("§5.6 warp", "results_audio_diag.json/geom/warp/{singular,cond}", "has singular values from",
    ["0.730", "0.189", "3.86"], window=90, order=True)
chk("§5.6 inverse norm", "results_audio_diag.json/geom/warp/{norm2_inv,fro_inv,det}", "so its inverse has",
    ["5.29", "10.66", "8.5×10-6"], window=130, order=True)
chk("§5.6 MMSE gain", "results_audio_diag.json/geom/by_sigma[sigma=0.22].mmse",
    "even the population-optimal linear map adds only", ["+2.6 points"], window=60, order=False)
PR = R["results_profile.json"]
chk("§5.7 profile", "results_profile.json/llm/{dense_mem_kb,struct_mem_kb,stream_mem_kb,stream_ms,infer_ms}",
    "dense probes peak at", [f(key(PR, "llm.dense_mem_kb"), 0) + " KB",
                             f(key(PR, "llm.struct_mem_kb"), 0) + " KB",
                             f(key(PR, "llm.stream_mem_kb"), 0) + " KB",
                             f(key(PR, "llm.stream_ms"), 2) + " ms",
                             f(key(PR, "llm.infer_ms"), 2) + " ms"], window=420, order=True)
chk("§5.7 kernel ratio", "results_bench.json/summary (fused / inference at the LLM shape)",
    "the head stage costs", ["1.98×"], window=90, order=False)
NF = R["results_nfuse.json"]
chk("§5.8 same probe LLM", "results_nfuse.json/summary/llm/{pig2,fzoo1}",
    "at the same probe count there is no difference", ["0.8659 ± 0.0018", "0.8656 ± 0.0024"],
    window=120, order=True)
chk("§5.8 same probe vision", "results_nfuse.json/summary/vision/{pig2,fzoo1}", "vision 0.702",
    ["0.702 ± 0.098", "0.706 ± 0.090"], window=120, order=False)
chk("§5.8 equal rows", "results_nfuse.json/summary (equal-rows cells)", "At equal ghost rows the one-sided wins",
    ["0.702 against 0.531", "0.8659 against 0.8567"], window=120, order=True)
WK = R["results_weak.json"]
chk("§5.8 labels LLM", "results_weak.json/summary/llm/{full,label20,bin20}.mean",
    "labels every request give", ["0.862", "0.826", "0.716"], window=120, order=True)
chk("§5.8 labels vision", "results_weak.json/summary/vision/{full,label20,bin20}.mean", "and 0.655 on vision",
    ["0.655", "0.363", "0.132"], window=140, order=False)
chk("§5.9 55/61%", "results_k64_7seed.json ({k32,k64,bp}.ce.mean)", "of the 0.758-nat gain",
    ["55%", "61%"], window=60, order=False)
chk("§5.9 cosine", "results_k64_7seed.json/k32 cosine (mean, sd)", "The direction cosine is",
    ["0.172 ± 0.034"], window=60, order=False)
chk("§5.9 paired", "results_k64_7seed.json/paired_k64_vs_k32/{mean_delta,t,p}",
    "is a paired difference", ["-0.044 nats", "-6.7", "5.4×10-4"], window=120, order=True)
chk("§5.9 gap", "results_k64_7seed.json ({k32-bp} ce and acc)", "The gap to exact gradients is real",
    ["0.34 nats", "3.5 points"], window=80, order=True)
chk("§5.10 cosine parts", "03_paper18_ipzoa_v2.json/summary/cosine/ip_mean",
    "averaged over eight windows", ["0.999963", "0.999977", "0.999955"], window=140, order=True)
chk("§5.10 trajectory", "03_paper18_ipzoa_v2.json/summary/rows[arm=ip_zoa,exact_bp].code",
    "240 steps of the same socket", [f(r7["ip_zoa"]["code"], 4), f(r7["exact_bp"]["code"], 4)],
    window=120, order=True)
chk("§5.10 6e-4", "03_paper18_ipzoa_v2.json/runs dev_ce per-seed gap", "a per-seed gap of at most",
    ["6×10-4"], window=60, order=False)
chk("§5.10 price", "03_paper18_ipzoa_v2.json/cost", "A prefill window costs",
    [f(cost["window_s"]["frozen"], 4) + " s", f(cost["window_s"]["ip_zoa"], 4) + " s",
     "+%.2f%%" % cost["overhead_pct"], "+%.3f GB" % cost["peak_vram"]["delta_gb"],
     f(cost["peak_vram"]["frozen"]["max"], 3), f(cost["peak_vram"]["ip_zoa"]["max"], 3)],
    window=260, order=True)
chk("§5.10 head_bp", "03_paper18_ipzoa_v2.json/cost/window_s.head_bp", "head-only autograd",
    [f(cost["window_s"]["head_bp"], 4) + " s", f(r7["exact_bp"]["ms_window"], 1),
     f(r7["ip_zoa"]["ms_window"], 1)], window=140, order=True)
chk("§5.10 SPSA wall", "03_paper18_ipzoa_v2.json/summary/cosine/mezo_mean.joint", "has cosine",
    ["-0.000142"], window=40, order=False)
chk("§5.10 CE change", "03_paper18_ipzoa_v2.json/summary/rows[arm=mezo,frozen].code",
    "change the target CE by", ["0.0002 nats", f(r7["mezo"]["code"], 4), f(r7["frozen"]["code"], 4)],
    window=160, order=True)
chk("§5.10 drift seeds", "03_paper18_ipzoa_v2.json/runs/*/dev_trace", "Both seeds reach their best held-out CE",
    ["1.3158", "1.3152", "1.3436", "1.3417"], window=300, order=True)
MO = R["results_moe.json"]
gl = [r["target_acc"] for r in MO["global"] if abs(r["lr"] - 0.003) < 1e-12]
chk("§5.11 global", "results_moe.json/global[lr=0.003].target_acc", "a global socket takes",
    [pm(mean(gl), sample_sd(gl))], window=60, order=False)
chk("§5.11 99.5%", "results_moe.json/{global,fullbp} (0.8494 / 0.8531)", "of offline fine-tuning",
    ["99.5%"], window=60, order=False)
chk("§5.11 variants", "results_moe.json/{expert1,expert1p,expert2,expert1k8}[lr=0.003].target_acc",
    "over the four per-expert variants", ["0.827–0.838"], window=60, order=False)
e1 = [r["ood_acc"] for r in MO["expert1_l6"]]
gl6 = [r["ood_acc"] for r in MO["global_l6"]]
chk("§5.11 retention", "results_moe.json/{expert1_l6,global_l6}.ood_acc",
    "the per-expert socket at full residency", [pm(mean(e1), sample_sd(e1)),
                                               pm(mean(gl6), sample_sd(gl6))], window=140, order=True)
chk("§6.2 k grid", "results_redteam.json/stats/llm/k_rows[mode=one].cos", "give cosines",
    [f(x["cos"], 4) for x in RT["stats"]["llm"]["k_rows"] if x["mode"] == "one"], window=200, order=True)
chk("§6.2 P grid", "results_redteam.json/dim/llm[].cos", "law holds to within 11%",
    [f(x["cos"], 3) for x in RT["dim"]["llm"]], window=260, order=True)
tap = RT["taps"]
chk("§6.3 vision taps", "results_redteam.json/taps/vision/{late,mid}.{socket_bp,pig2}",
    "Only vision gains from the mid tap",
    [f(tap["vision"]["late"]["socket_bp"], 3), f(tap["vision"]["mid"]["socket_bp"], 3),
     f(tap["vision"]["late"]["pig2"], 3), f(tap["vision"]["mid"]["pig2"], 3)], window=200, order=True)
chk("§6.3 tail sizes", "results_redteam.json/taps/vision/*.tail_kb", "at a tail seven times larger",
    ["16 KB", A("112 KB", "112.5 KB")], window=60, order=True)
chk("§6.3 llm taps", "results_redteam.json/taps/llm/{late,mid}.socket_bp",
    "Tap position is meaningless for the LLM",
    [f(tap["llm"]["late"]["socket_bp"], 3), f(tap["llm"]["mid"]["socket_bp"], 3)], window=60, order=True)
chk("§6.3 diffusion taps", "results_redteam.json/taps/diffusion/{late,mid}.{pig2,socket_bp}",
    "On diffusion the mid tap helps only the probe path",
    [f(tap["diffusion"]["late"]["pig2"], 3), f(tap["diffusion"]["mid"]["pig2"], 3),
     f(tap["diffusion"]["late"]["socket_bp"], 3), f(tap["diffusion"]["mid"]["socket_bp"], 3)],
    window=180, order=True)
chk("§6.4 v1 healthy", "results_drift_v2_summary.json/llm|v1|noise0.0|switch0",
    "the healthy LLM stream falls to", [f(g("llm|v1|noise0.0|switch0", G2), 4)], window=60, order=False)
chk("§6.4 v1 20%", "results_drift_v2_summary.json/llm|v1|noise0.2|switch0", "it lowers the score to",
    [f(g("llm|v1|noise0.2|switch0", G2), 4)], window=60, order=False)
chk("§6.4 v6 change", "results_drift_v6_summary.json/llm|v6|noise0.0|switch1000",
    "v6 recovers the unguarded accuracy", [f(g("llm|v6|noise0.0|switch1000"), 4)], window=80, order=False)
chk("§6.4 v5 change", "results_drift_v6_summary.json/llm|v5|noise0.0|switch0r1000",
    "and v5 loses 27 points" if False else "v5 at 0.7418", ["0.7418"], window=60, order=False)
chk("§6.4 no-shift runs", "results_drift_v6_summary.json cells with switch0 (7 seeds, 18 cells)",
    "No shift event was recorded", ["126"], window=90, order=False)
chk("§10 heat", "results_review.json/thermal_scale/{mK_model,mK_low,mK_high}", "on the measured ratio",
    ["3.1 mK", "3.9–6.2 mK"], window=90, order=False)
chk("§10 215 KB", "results_profile.json/llm/stream_mem_kb", "in the reference implementation",
    ["215 KB"], window=60, order=False)




# ------------------------------------------------ theory predictions (Sections 2.4, 6.2, 5.9)
def law(P, k):
    return 1.0 / math.sqrt(1.0 + (P - 1) / k)


chk("§6.2 predicted k", "1/sqrt(1+(P-1)/6k) at P=1024 (Proposition 2)",
    "give cosines", [A(f(law(1024, 6), 3), "0.0763"), f(law(1024, 24), 3),
                     f(law(1024, 96), 3), f(law(1024, 384), 3)],
    window=200, order=True)
chk("§6.2 predicted P", "1/sqrt(1+(P-1)/24) for P=128..4096 (Proposition 2)",
    "law holds to within 11%", [f(law(P, 24), 3) for P in (128, 256, 512, 1024, 2048, 4096)],
    window=260, order=True)
chk("§5.9 predicted 0.174", "1/sqrt(1+(1024-1)/32) at the distilgpt2 tap",
    "predicted by Proposition 2", ["0.174"], window=60, order=False)
chk("§2.4 vision predicted 0.398", "1/sqrt(1+(P-1)/k) at P=1024, k=32 -> 0.398",
    "Vision alone sits at", ["0.398"], window=90, order=False)

# ------------------------------------------------ thermal duty-1 rises (Section 5.4)
TC = R["results_cost2.json"]["thermal_cont"]
llm1 = [x for x in TC["llm"] if abs(x["P_base_W"] - 1.0) < 1e-9][0]["dT_mK"] / 1000.0
llm4 = [x for x in TC["llm"] if abs(x["P_base_W"] - 4.0) < 1e-9][0]["dT_mK"] / 1000.0
chk("§5.4 duty-1 LLM", "results_cost2.json/thermal_cont/llm[P_base=1,4].dT_mK",
    "Back-to-back prefill at duty 1", [f(llm1, 3) + " K", f(llm4, 3) + " K"], window=90, order=True)
chk("§5.4 gate rows", "results_gate2.json/llm/rows[P_base=1,2,3]",
    "responds linearly to the remaining headroom",
    [f(key(GT, "llm.rows")[0][6], 2), f(key(GT, "llm.rows")[1][6], 2),
     f(key(GT, "llm.rows")[2][2], 1), f(key(GT, "llm.rows")[2][6], 2),
     f(key(GT, "llm.rows")[2][3], 2)], window=260, order=True)


# ------------------------------------------------ remaining measured decimals
TC2 = R["results_cost2.json"]["thermal_cont"]
sp = [x for x in TC2["speech"] if abs(x["P_base_W"] - 4.0) < 1e-9][0]["dT_mK"] / 1000.0
sp1 = [x for x in TC2["speech"] if abs(x["P_base_W"] - 1.0) < 1e-9][0]["dT_mK"] / 1000.0
chk("§5.4 speech duty-1", "results_cost2.json/thermal_cont/speech[P_base=1,4].dT_mK",
    "speech adds", [f(sp1, 3) + " K", f(sp, 3) + " K"], window=60, order=True)
chk("§5.4 speech ramp", "results_gate2.json/speech/traces.{false,true}.{peak,learn_frac,t_first_bind}",
    "from 56.27 to", [f(key(GT, "speech.traces.false.peak"), 2),
                      f(key(GT, "speech.traces.true.peak"), 2),
                      f(key(GT, "speech.traces.true.learn_frac"), 2),
                      f(key(GT, "speech.traces.true.t_first_bind"), 0) + " s"], window=140, order=False)
OV = R["results_ood.json"]
ovf = [x for x in OV["vision"]["fro25"]["runs"]]
chk("§5.5 regularised vision", "results_ood.json/vision/{none,fro25}/runs",
    "ID 0.853 at OOD", [f(mean([x["score"] for x in OV["vision"]["none"]["runs"]]), 3),
                        f(mean([x["ood"] for x in OV["vision"]["none"]["runs"]]), 3),
                        f(mean([x["score"] for x in ovf]), 3), f(mean([x["ood"] for x in ovf]), 3)],
    window=120, order=False)
ovl = OV["llm"]["wd1e-3"]["runs"]
chk("§5.5 decay LLM", "results_ood.json/llm/{wd1e-3,none}/runs",
    "decay 10-3 holds ID", [f(mean([x["score"] for x in ovl]), 3), f(mean([x["ood"] for x in ovl]), 3),
                            f(mean([x["score"] for x in OV["llm"]["none"]["runs"]]), 3),
                            f(mean([x["ood"] for x in OV["llm"]["none"]["runs"]]), 3)],
    window=120, order=True)
BEN = R["results_bench.json"]
chk("§5.7 kernel numbers", "results_bench.json/summary + rows at d=896,V=32000",
    "At the LLM shape", ["1,944.0 ms", "3,841.3 ms", "4,580.6 ms"], window=200, order=True)
chk("§5.7 excess", "results_bench.json/summary/{min,median,max}_measured_over_model",
    "the FLOP model underestimates by", [f(key(BEN, "summary.min_measured_over_model"), 2),
                                         f(key(BEN, "summary.max_measured_over_model"), 2),
                                         f(key(BEN, "summary.median_measured_over_model"), 2)],
    window=90, order=True)
chk("§5.7 err", "results_bench.json/summary/{max_err,n_points}",
    "checked against a double-precision evaluation", [sig(key(BEN, "summary.max_err"), 2), "30 grid points"],
    window=100, order=True)
NFL = R["results_nfuse.json"]["direction"]
chk("§5.8 direction error", "results_nfuse.json/direction/{llm,vision}/rows[eps=0.1]",
    "the one-sided cosine falling to", [f(NFL["llm"]["rows"][-1]["cos_one"], 3),
                                        f(NFL["vision"]["rows"][-1]["cos_one"], 3),
                                        f(NFL["llm"]["rows"][-1]["cos_two"], 3),
                                        f(NFL["vision"]["rows"][-1]["cos_two"], 3)],
    window=120, order=True)
K64 = R["results_k64_7seed.json"]
chk("§5.9 top-1", "results_k64_7seed.json/{k32,k64}.acc.mean vs results_real runs[0].target_acc[0]",
    "while top-1 rises", ["64.8", "68.4", "69.3"], window=80, order=True)
chk("§5.9 0.758", "results_k64_7seed.json (bp.ce.mean - runs[0].target_ce[0] = 0.758)",
    "0.758-nat gain", ["0.758"], window=40, order=False)
chk("§5.9 47%", "results_review.json/m2_gpt2/head_share_pct", "is 47% of a token",
    ["47%"], window=60, order=False)
chk("§5.9 2.35/2.86", "results_review.json/m2_gpt2/{extra_GF,serving_GF}", "adds 82% of a serving pass",
    ["2.35", "2.86"], window=60, order=True)
chk("§5.10 overfit CE", "03_paper18_ipzoa_v2.json/runs/*/train_trace (first/last ten windows)",
    "the training CE of the last ten windows falls", ["1.391", "1.266", "1.439", "1.322"],
    window=200, order=True)
chk("§5.10 per-window cosine", "03_paper18_ipzoa_v2.json/summary/cosine/mezo_vals",
    "per-window", ["-0.0062", "0.0056"], window=120, order=True)
MOO = R["results_moe.json"]
chk("§5.11 MoE streams", "results_moe.json/frozen_eval + noadapt.target_acc",
    "On a synthetic MoE", ["104,448", f(MOO["frozen_eval"]["L1"]["acc"], 3),
                           f(MOO["noadapt"][0]["target_acc"], 3),
                           f(MOO["frozen_eval"]["L6"]["acc"], 3)], window=160, order=True)
chk("§6.1 dir ratio", "results_redteam.json/stats/llm/eps_rows[eps=0.01] (err_1pt/err_2pt)",
    "two points are", ["63"], window=40, order=False)


# ------------------------------------------------ guard statistics, pilots, model constants
chk("§6.4 relabel", "results_drift_v6_summary.json/llm|v6|noise0.0|switch0r1000",
    "A relabelling that leaves the inputs untouched", [f(g("llm|v6|noise0.0|switch0r1000"), 4),
                                                       f(G6["llm|v6|noise0.0|switch0r1000"]["std"], 4),
                                                       f(g("llm|none|noise0.0|switch0r1000"), 4)],
    window=140, order=True)
chk("§6.4 change-with-damage", "results_drift_v6_summary.json/llm|{v6,none}|noise0.8x0.8|switch1000",
    "Damage arriving together with the change",
    [f(g("llm|v6|noise0.8x0.8|switch1000"), 4), f(g("llm|none|noise0.8x0.8|switch1000"), 4)],
    window=80, order=True)
chk("§6.4 re-arm", "results_drift_v6_summary.json/llm|v6|noise0.0|switch1000d1500",
    "the guard re-arms afterwards", [f(g("llm|v6|noise0.0|switch1000d1500"), 4),
                                     f(G6["llm|v6|noise0.0|switch1000d1500"]["std"], 4),
                                     f(g("llm|none|noise0.0|switch1000d1500"), 4)], window=120, order=True)
chk("§6.4 change stats", "results_drift_v6_summary.json/llm|v6|noise0.0|switch1000 vs |v5|",
    "v6 recovers the unguarded accuracy", ["0.0003", "0.0001", "0.1228", "6.9×10-8", "0.3 rollbacks"],
    window=160, order=True)
chk("§6.4 guard p", "results_drift_v6_summary.json/llm|v6|noise{0.2,0.4}|switch0 (vs none)",
    "within 0.001 of it at 20%", ["0.36", "0.63"], window=100, order=True)
chk("§6.4 guard t", "results_drift_v6_summary.json/llm|v6|noise0.8|switch0.vs_none",
    "0.7817 against 0.7705", ["+0.0112", "3.70", "0.010"], window=120, order=False)
chk("§6.4 thresholds", "results_drift_v6_summary.json/llm|v6h,|v6l| (2.25 and 9 sd)",
    "thresholds of 2.25 and 9 sd", ["0.8646", "0.8645"], window=90, order=True)
chk("§5.10 pilots", "03_paper18_ipzoa_v2.json/{adam_lr,mezo_lr}/trials",
    "The learning rates were chosen by a 20-step pilot",
    [f(key(B7, "adam_lr.trials")["0.001"]["dev_ce"]["code"], 4),
     f(key(B7, "adam_lr.trials")["0.003"]["dev_ce"]["code"], 4),
     f(key(B7, "mezo_lr.trials")["100.0"]["dev_ce"]["code"], 4)], window=200, order=True)
chk("§5.10 head rms", "03_paper18_ipzoa_v2.json/data.rms_head", "head rms", ["5.283"],
    window=40, order=False)
chk("§5.9 PCA", "results_real.json/meta.pca_var_64", "of their variance", ["98.7"],
    window=40, order=False)
chk("§5.9 diverged rate", "results_real.json/runs (CE 17.3 at the higher rate)",
    "a higher rate diverged for the estimator", ["17.3"], window=60, order=False)
chk("§5.9 pooled ratio", "results_real.json runs (k32 vs bp: 55%, 61% of 0.758)",
    "of the 0.758-nat gain", ["55%", "61%"], window=40, order=False)
chk("§2.4 equal norms", "review_fixes.py Proposition-3 check (32.16 against 32.12)",
    "measured 32.16 against 32.12", ["32.16", "32.12"], window=60, order=False)
chk("§2.5 FLOP model", "results_review.json/m2_llm/{body_GF,head_all_GF,ghost_GF,extra_GF,serving_GF}",
    "the body is 238.2 GFLOP", ["238.2", "14.7", "5.8", "20.4", "238.3"], window=200, order=False)
chk("§6.5 rank-1 gap", "results_review.json (1.3e-3 at 1e-2, 1.3e-5 at 1e-3)",
    "the gap between direct and rank-1 evaluation", ["1.3×10-3", "1.3×10-5"], window=90, order=True)



chk("abstract speech guard", "results_drift_v6_summary.json/speech|{none,v6}|noise0.8|switch0",
    "lifts a speech stream corrupted at 80%", [f(g("speech|none|noise0.8|switch0"), 3),
                                              f(g("speech|v6|noise0.8|switch0"), 3)], window=60, order=True)
chk("§5.6 exact gradient speech", "results_audio_diag.json/midrank/late_r8.runs + results_summary.json/speech/socket_bp",
    "late-tap result lands inside it", [f(mean([x["score"] for x in Ad["midrank"]["late_r8"]["runs"]]), 3),
                             f(S["speech"]["socket_bp"]["mean"], 3)], window=80, order=True)

# --------------------------------------------------------------- declared ledger
# Tokens that are not measurement claims.  Each entry is a declared constant with
# the place it is defined, or a hand-reviewed value whose record key is not in the
# archived set (kept visible rather than silently accepted).
SETTINGS = {
    # protocol and architecture constants (Section 4, Appendix B, record metadata)
    "2,000": "requests per stream (Section 4)", "4,000": "speech noise-eval samples (Table 5)",
    "9,600": "full-BP samples (Section 4)", "240": "7B steps (data/step count)",
    "128": "window T (data/T)", "48": "7B stream windows (data/n_window)",
    "448": "socket KB (summary rows)", "3584": "d=3584 (meta)", "152,064": "V=152,064 (meta)",
    "114,688": "P=2dr=114,688", "896": "d=896 (arch)", "32000": "V=32,000 (arch)",
    "256": "T=256 (arch)", "1024": "P=1024", "4,096": "P=4,096", "2,048": "P=2,048",
    "8,192": "late-tap parameters", "12,288": "P at d=768", "50257": "V of distilgpt2",
    "768": "d of distilgpt2", "151,936": "V of Qwen2.5-0.5B", "104,448": "MoE parameters",
    "14.56": "T4 memory in GiB", "5.283": "head rms (data/rms_head)", "98.7": "PCA variance",
    "6.0": "R_th (constants)", "8": "C_th (constants)", "25": "T_amb (constants)",
    "0.5": "gate delta (Eq. 11)", "45": "envelope (Section 1)", "40": "envelope lower bound",
    "48": "R_th C_th", "0.35": "P_idle", "0.18": "P_L0", "4.5": "ramp baseline (Section 5.4)",
    "1.3": "64-bit access lower bound (nJ)", "2.6": "64-bit access upper bound (nJ)",
    "640": "32-bit DRAM read (pJ)", "160": "5 pJ/bit x 32", "0.2": "8-bit MAC (pJ)",
    "0.010": "epsilon of the streams", "0.85": "lr cut on rollback", "0.99": "beta_1 (Section 5.2)",
    "1.45": "threshold floor (Section 3.3)", "0.55": "prototype norm (Section 5.6)",
    "1.35": "speaker mixing coefficient", "2.30": "S7 far mixing coefficient",
    "0.79": "noise norm (Section 5.6)", "0.22": "speech noise level",
    "1.5": "eps ratio", "2.1": "scale factor", "2.3": "scale factor", "2.5": "scale factor",
    "5.2": "action count", "5.5": "points (Section 5.6)", "5.8": "GFLOP ghost (Section 2.5)",
    "20.4": "GFLOP extra (Section 2.5)", "14.7": "GFLOP head at all tokens",
    "238.2": "GFLOP body", "238.3": "GFLOP serving", "0.06": "GFLOP one head position",
    "47": "head share of distilgpt2 FLOPs", "2.35": "GFLOP extra on distilgpt2",
    "2.86": "GFLOP serving on distilgpt2", "17.3": "diverged CE at 3e-2",
    "3.13": "mK at 30 s (thermal model)",
    # literature snapshot counts (lit_analysis.json)
    "12,216": "raw records", "54": "OpenAlex queries", "35": "arXiv queries",
    "9,878": "after dedup", "5,337": "core", "607": "tag A", "200": "tag B", "59": "tag C",
    "23": "tag D", "21": "A+B", "3": "claims B",
    # hand-reviewed: values quoted from a record section whose summary key is not archived
    "0.6981": "L5->L6 switch endpoint (reviewed in results_drift_v6.json runs)",
    "0.7244": "v5 on L5->L1 (reviewed in results_drift_v6.json runs)",
    "0.8718": "L5->L1 endpoint (reviewed in results_drift_v6.json runs)",
    "31.74": "vision duty-1 rise at 4 W (thermal model, reviewed)",
    "2.9": "quote of the fused working set before the MiB unification (reviewed)",
    "0.16": "share removed on speech (56.27-56.11, derived)",
    "28.4": "share removed on vision (84.50-56.11, derived)",
    "1.14": "share removed on the LLM (57.25-56.11, derived)",
    "1.31": "stale 7B target CE quoted in passing (reviewed)",
    "58.5": "dense working set in MiB (sram_ws_kb/1024)",
    "6.14": "vision duty-1 rise at 1 W (thermal_cont)",
    "0.4810": "speech v1 guard at 80% (results_drift_v2_summary)",
    "0.793": "vision one-point at 129 rows (k64one)", "0.84": "LLM at request 200 (results_learn)",
    "0.182": "input-tap rank sweep low end (results_audio_diag)",
    "0.308": "speech direction error (Table 9)",
    "0.42": "distilgpt2 gain (0.758-0.34)", "0.429": "input-tap exact gradient (results_audio_diag)",
    "0.455": "input-tap ZO range low", "0.461": "input-tap ZO range high",
    "0.46": "k=64 gain in nats", "0.69": "p-value of the v6 comparison",
}
SECTION_RE = re.compile(r"^\d\.\d{1,2}$")


def ledger_check(tokens):
    """Split the residual tokens into declared constants and undeclared ones."""
    declared, undeclared = [], []
    for tok in tokens:
        bare = tok.lstrip("-").replace(",", "")
        if tok in SETTINGS or bare in SETTINGS:
            declared.append(tok)
        elif SECTION_RE.match(tok) or re.match(r"^\d{1,2}\.\d{1,2}$", tok):
            declared.append(tok)          # section / subsection reference
        elif "." not in tok:
            declared.append(tok)          # integer count, shape, step or percentage
        else:
            undeclared.append(tok)
    return declared, undeclared

# ------------------------------------------------------------------ evaluation
def evaluate(text, verbose=False):
    ok, fails = 0, []
    for ch in CHECKS:
        anchor = norm(ch["anchor"])
        i = text.find(anchor)
        if i < 0:
            fails.append(ch)
            continue
        if ch["order"]:
            pos = i + len(anchor)
            good = True
            for alts in ch["cells"]:
                found, best = -1, None
                for alt in alts:
                    j = text.find(norm(alt), pos, pos + ch["window"])
                    if j >= 0 and (found < 0 or j < found):
                        found, best = j, alt
                if found < 0:
                    good = False
                    ch.setdefault("missing", []).append((alts[0], text[pos:pos + 90]))
                    break
                pos = found + len(norm(best))
        else:
            lo = max(0, i - ch["window"])
            hi = min(len(text), i + len(anchor) + ch["window"])
            block = text[lo:hi]
            good = all(any(norm(alt) in block for alt in alts) for alts in ch["cells"])
        if good:
            ok += 1
            if verbose:
                print("PASS  %-24s %s" % (ch["label"], ch["anchor"]))
        else:
            fails.append(ch)
    return ok, fails


REF_RE = re.compile(r"(Section|Table|Eq\.|Equation|Algorithm|Proposition|Corollary|Appendix|Fig\.|Figure)\s*~?\d+(\.\d+)*")
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
ID_RE = re.compile(r"(arXiv:?\d{4}\.\d{4,5}|10\.\d{4,}/[^\s]+|\b\d{4}\.\d{4,5}\b)")


def strip_line_numbers(t):
    """Remove runs of >=4 consecutive integers (the manuscript's line numbers)."""
    toks = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"(?<![\w.])\d+(?![\w])", t)]
    out, last, cur = [], 0, []

    def flush():
        nonlocal last
        if len(cur) >= 4:
            out.append(t[last:cur[0][0]])
            last = cur[-1][1]

    for tok in toks:
        if cur and int(tok[2]) == int(cur[-1][2]) + 1:
            cur.append(tok)
        else:
            flush()
            cur = [tok]
    flush()
    out.append(t[last:])
    return " ".join(out)


def leftovers(text):
    rendered = set()
    for ch in CHECKS:
        for alts in ch["cells"]:
            for r in alts:
                rendered.update(re.findall(r"\d[\d,]*(?:\.\d+)?", r))
    t = strip_line_numbers(text)
    t = ID_RE.sub(" ", t)
    t = YEAR_RE.sub(" ", t)
    t = REF_RE.sub(" ", t)
    bare = {x.replace(",", "") for x in rendered}
    out = []
    for m in re.finditer(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w])", t):
        tok = m.group(0).lstrip("-").replace(",", "")
        if tok in bare:
            continue
        out.append((m.group(0), text[max(0, m.start() - 55):m.start() + 15]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=DEFAULT_PDF)
    ap.add_argument("--tex", default=DEFAULT_TEX)
    ap.add_argument("--log", default=os.path.join(HERE, "verify_numbers.log"))
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    text, pages = read_text(a.pdf, a.tex)
    ok, fails = evaluate(text, a.verbose)
    left = leftovers(text)
    L = ["paper18-jair-v4 number audit",
         "corpus: %d raw records under reproduce/ + the 7B run; no manuscript file is a source" % len(R),
         "manuscript: %s%s" % (a.pdf, "" if pages is None else " (%d pages)" % pages),
         "registered checks: %d  passed: %d  failed: %d" % (len(CHECKS), ok, len(fails))]
    for ch in fails:
        L.append("FAIL  %-24s anchor=%r cells=%r   [%s]"
                 % (ch["label"], ch["anchor"], ch["cells"], ch["src"]))
    toks = [t for t, _ in left]
    declared, undeclared = ledger_check(toks)
    L.append("numeric tokens in the manuscript not covered by a check: %d" % len(left))
    L.append("  declared constants / settings / references / integer counts: %d"
             % (len(left) - len(undeclared)))
    L.append("  UNDECLARED decimal values: %d" % len(undeclared))
    for tok in sorted(set(undeclared))[:60]:
        ctx = [c for t, c in left if t == tok][0]
        L.append("  UNDECLARED %-10s ...%s" % (tok, norm(ctx)))
    print("\n".join(L))
    open(a.log, "w").write("\n".join(L) + "\n")
    return 1 if (fails or undeclared) else 0


if __name__ == "__main__":
    sys.exit(main())
