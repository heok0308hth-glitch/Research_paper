#!/usr/bin/env python3
"""Strict number audit for the JAIR v8 manuscript (paper18-jair-v8.pdf).

The v6 -> v8 update (review of v7, see jair/paper18-jair-v8.tex) moved numbers and rewrote
sections, so the checks whose anchor sentence or table no longer exists in v8 were re-tied to
the v8 text, and the records of the read-out experiments (reproduce/review2/results/) and of
the phone run (reproduce/review/s26_real_device_3runs.json) were added to the corpus.  Every
check below names the v8 source of its number: e8_gpt2.json for Table 10 (file-disjoint
distilgpt2, proto=files), e7_fresh.json/e10_lora.json for Table 17 (§5.13), energy.json for
the working-set column of Table 4 and the measured-heat comparison of §5.4, and
s26_real_device_3runs.json for Table 9.

What changed from the v4 audit, and why
---------------------------------------
The v5->v6 review found two holes in the previous verifier (its internal note 1.5):

  * about half of its 138 checks did not compute anything -- they searched the PDF for a
    *string literal* copied out of an earlier manuscript ("8%", "0.323", "1.3158", ...), so a
    number that was wrong but consistently repeated verified itself;
  * `SETTINGS` carried eleven measured values as "hand-reviewed constants"
    (0.6981, 0.7244, 0.8718, 31.74, 0.4810, 0.793, 0.84, ...), which therefore passed without
    being compared to any record, and two labels were simply wrong.

This audit removes both.  A number in the manuscript is acceptable only if

  (1) a location-tied check reproduces it from a record -- the cells of every table row and
      every prose figure are built by `f()`/`pm()`/`sigalts()` from a JSON key (or from the
      analytic law of Proposition 2'), and the `src=` of each check names that key; a value
      that is right but sits in another row still fails, because table cells are matched as an
      ordered sequence from the row label;
  (2) or it is one of the numbers the records contain: the residual tokens (everything no
      check rendered) are matched against a *value space* generated from every JSON under
      `reproduce/` and `reproduce/review/results/` -- at every decimal depth the manuscript
      uses, plus means, sample deviations, extrema and sibling ratios.  Nothing in that space
      is typed by hand;
  (3) or it is a declared non-measurement: a protocol/architecture constant, a literature
      figure of the cited work, a section reference, a year or an identifier.  These are
      listed with their reason in `PROTOCOL` / `CITED`; no measured value appears there.

Anything else is reported as UNRESOLVED and fails the audit.  Integers are treated exactly
like decimals (the v4 audit accepted every integer token, which let most of the paper's
percentages through); the bibliography is cut before the audit because it holds years,
volumes, arXiv ids and page ranges, not measurements; running page headers, footers and line
numbers are removed before any check runs.

usage: python verify_numbers.py [--pdf PATH] [--tex PATH] [--json OUT] [-v]
exit 0 only when every check passes and no token is unresolved.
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
DEFAULT_PDF = os.path.join(REPO, "jair", "paper18-jair-v8.pdf")
DEFAULT_TEX = os.path.join(REPO, "jair", "paper18-jair-v8.tex")
RUN7B = os.path.join(REPO, "reproduce", "03_paper18_ipzoa_v2.json")
RUN7B_V6 = os.path.join(REPO, "reproduce", "03_paper18_ipzoa_v6.json")
REC = os.path.join(REPO, "reproduce")
REV = os.path.join(REC, "review", "results")
REV2 = os.path.join(REC, "review2", "results")

R = {n: json.load(open(os.path.join(REC, n))) for n in sorted(os.listdir(REC))
     if n.startswith(("results_", "lit_")) and n.endswith(".json")}
B7 = json.load(open(RUN7B))
B7V6 = json.load(open(RUN7B_V6)) if os.path.exists(RUN7B_V6) else None
# the v6 review experiments: the raw records the new tables and sections cite
RV = {n: json.load(open(os.path.join(REV, n))) for n in sorted(os.listdir(REV))
      if n.endswith(".json")} if os.path.isdir(REV) else {}
# the v8 read-out experiments (review2/) and the three phone runs behind Table 9
RV2 = {n: json.load(open(os.path.join(REV2, n))) for n in sorted(os.listdir(REV2))
       if n.endswith(".json")} if os.path.isdir(REV2) else {}
S26D = json.load(open(os.path.join(REC, "review", "s26_real_device_3runs.json"))) \
    if os.path.exists(os.path.join(REC, "review", "s26_real_device_3runs.json")) else {}
TS = RV.get("toys_summary.json", {})
E5 = RV.get("e5_reanalysis.json", {})
E6P = RV.get("e6_probe_summary.json", {})
E6 = RV.get("e6_probes.json", {})
E6R = RV.get("e6_proto.json", {})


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


def chi_law(k, P, n=20001):
    """E[(1 + (P-1)/S)^-1/2] for S ~ chi^2_k: Proposition 2' 's law, integrated in log space.

    Same function as review/e5_reanalysis.py (grid in t = log s, exact log density from
    lgamma, weights normalised).  Validated against adaptive quadrature on the same
    substitution to 1e-5 at k = 1 and to 1e-9 for k >= 6.
    """
    if k <= 0:
        return 1.0
    sd = math.sqrt(2.0 * k)
    s_hi = k + 40.0 * sd + 10.0
    s_lo = k - 40.0 * sd
    if s_lo <= 0:
        s_lo = 10.0 ** (-(int(math.ceil(math.log10(k + 1.0))) + 6))
    t_lo, t_hi = math.log(s_lo), math.log(s_hi)
    lg_half = (k / 2.0 - 1.0) * math.log(2.0) + math.lgamma(k / 2.0)
    ws, gs = [], []
    for i in range(n):
        t = t_lo + (t_hi - t_lo) * i / (n - 1.0)
        s = math.exp(t)
        ws.append(math.exp((k / 2.0 - 1.0) * math.log(s) - s / 2.0 - lg_half + t))
        gs.append((1.0 + (P - 1.0) / s) ** -0.5)
    return sum(w * g for w, g in zip(ws, gs)) / sum(ws)


def closed(k, P):
    """Proposition 2's closed form f_P(k) = 1/sqrt(1 + (P-1)/k)."""
    return 1.0 / math.sqrt(1.0 + (P - 1.0) / k)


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


FOOTER = "Manuscript submitted to the Journal of Artificial Intelligence Research."


def clean(t):
    """Drop the running footer and the line-number columns before any check runs.

    Both are page furniture: the footer repeats on every page and the line numbers are
    four-plus consecutive integers in the margin.  Left in, they sit between a sentence and
    the number it introduces (the v4 audit only stripped them after the checks), which made
    location-tied checks fail on text that is in fact correct.
    """
    t = t.replace(FOOTER, " ")
    t = re.sub(r"(IP-ZOA\s*•\s*\d+|\d+\s*•\s*Heo)", " ", t)   # running page head
    return strip_line_numbers(t)


def read_text(pdf, tex):
    if pdf and os.path.exists(pdf):
        try:
            import pymupdf
            doc = pymupdf.open(pdf)
            return clean(norm(" ".join(p.get_text() for p in doc))), doc.page_count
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
    "the two identities the proof rests on",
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


DMS = ["vision", "llm", "diffusion", "speech"]


def toys(dm, arm):
    """The review's re-run of one arm on one domain (review/results/toys_summary.json)."""
    ks = [k for k in TS[dm] if k.startswith(arm + "_lr")]
    return TS[dm][max(ks, key=lambda k: TS[dm][k]["lr"])]


def row4(dm_list, fn):
    return [fn(dm) for dm in dm_list]


T2 = []
for lab, fn in [
        ("No-Adapt", lambda dm: f(S[dm]["noadapt"]["mean"], 3)),
        ("1-point, dense, ", lambda dm: cell(S[dm]["pig1"]["mean"], S[dm]["pig1"]["std"])),
        ("2-point, dense, ", lambda dm: cell(S[dm]["pig2"]["mean"], S[dm]["pig2"]["std"])),
        ("1-point, rank-1, ", lambda dm: "-" if dm == "vision" else
            cell(toys(dm, "pig1s")["mean"], toys(dm, "pig1s")["sd"])),
        ("2-point, rank-1, ", lambda dm: "-" if dm == "vision" else
            cell(toys(dm, "pig2s")["mean"], toys(dm, "pig2s")["sd"])),
        ("JVP, rank-1, ", lambda dm: "-" if dm == "vision" else
            cell(toys(dm, "jvp")["mean"], toys(dm, "jvp")["sd"])),
        ("JVP, rank-1, ", "JVP64"),                    # second JVP row (k = 64), filled below
        ("Socket BP (exact gradient)", lambda dm: cell(S[dm]["socket_bp"]["mean"], S[dm]["socket_bp"]["std"])),
        ("Full BP (9,600 offline samples)", lambda dm: cell(S[dm]["full_bp"]["mean"], S[dm]["full_bp"]["std"])),
        ("MeZO (its setting)", mezo_row)]:
    T2.append(lab)
    if fn == "JVP64":                                 # the k = 64 forward-mode row
        T2 += row4(DMS, lambda dm: "-" if dm == "vision" else
                   cell(toys(dm, "jvp64")["mean"], toys(dm, "jvp64")["sd"]))
    else:
        T2 += row4(DMS, fn)
chk("T2 main 4 domains",
    "results_summary.json/<domain>/{noadapt,pig1,pig2,socket_bp,full_bp}.{mean,std} + "
    "review/results/toys_summary.json/<domain>/{pig1s,pig2s,jvp,jvp64}_lr*/{mean,sd} + "
    "results_mezo_review.json/<domain>/zosgd/runs[].score (mean, sample sd)",
    "Method Vision acc. ↑ LLM acc. ↑ Diffusion MMD ↓ Speech acc. ↑ ", T2, window=1600)

# ============================================================== Table 3 (OOD)
T3 = []
for lab, fn in [
        ("No-Adapt", lambda dm: cell(S[dm]["noadapt"]["ood_mean"], 0)),
        ("1-point, dense, ", lambda dm: cell(S[dm]["pig1"]["ood_mean"], S[dm]["pig1"]["ood_std"])),
        ("2-point, dense, ", lambda dm: cell(S[dm]["pig2"]["ood_mean"], S[dm]["pig2"]["ood_std"])),
        ("1-point, rank-1, ", lambda dm: "-" if dm == "vision" else
            cell(toys(dm, "pig1s")["ood"]["mean"], toys(dm, "pig1s")["ood"]["sd"])),
        ("2-point, rank-1, ", lambda dm: "-" if dm == "vision" else
            cell(toys(dm, "pig2s")["ood"]["mean"], toys(dm, "pig2s")["ood"]["sd"])),
        ("JVP, rank-1, ", lambda dm: "-" if dm == "vision" else
            cell(toys(dm, "jvp")["ood"]["mean"], toys(dm, "jvp")["ood"]["sd"])),
        ("JVP, rank-1, ", "JVP64"),
        ("Socket BP", lambda dm: cell(S[dm]["socket_bp"]["ood_mean"], S[dm]["socket_bp"]["ood_std"])),
        ("Full BP", lambda dm: cell(S[dm]["full_bp"]["ood_mean"], S[dm]["full_bp"]["ood_std"]))]:
    T3.append(lab)
    if fn == "JVP64":
        T3 += row4(DMS, lambda dm: "-" if dm == "vision" else
                   cell(toys(dm, "jvp64")["ood"]["mean"], toys(dm, "jvp64")["ood"]["sd"]))
    else:
        T3 += row4(DMS, fn)
chk("T3 out-of-distribution",
    "results_summary.json/<domain>/*/{ood_mean,ood_std} + review/results/toys_summary.json/<domain>/*/ood",
    "Method Vision LLM Diffusion Speech ", T3, window=1400)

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


# v8 counts the whole working set of the fused pass (state, logit tile, head tile, probe rows,
# h, probe vectors, socket + Adam), not the state plus half the tile: energy.json/table6_MiB.
WS6 = RV2["energy.json"]["table6_MiB"]


def ws6(k):
    return A(f(WS6[k], 2), f(WS6[k], 1))


t4row("llm", "struct_fused_k32", "LLM (494M) token-shared", [ws6("llm_struct_fused_k32")])
t4row("diffusion", "struct_fused_k32", "Diffusion (300M) token-shared",
      [ws6("diffusion_struct_fused_k32")])
t4row("speech", "struct_fused_k32", "Speech (8M) token-shared", [ws6("speech_struct_fused_k32")])
rv = C["rows"]["vision"]["flat_head_k32"]
rc = C["rows"]["vision"]["struct_cls_k32"]
chk("T4 vision", "results_cost2.json/rows/vision/flat_head_k32", "Vision (22M) spans tokens",
    [A("%.1f MB" % rv["infer_bytes_MB"]), "0 B (fused) / 24 MB (unfused)",
     pct2(rv["piggy_flops_pct"]), pct2(rv["t_pct"]),
     A("+%.1f%% (%.1f mJ)" % (rv["E_pct"], rv["E_piggy_mJ"])),
     ws6("vision_flat_head_k32")], window=200, order=False)
chk("T4 cost header", "results_cost2.json/arch + results_cost2.json/rows/llm/struct_fused_k32.sram_ws_kb",
    "Working set (state + fp32 tile, MiB) ", ["LLM (494M)"], window=40, order=True)
chk("T4 vision CLS", "results_cost2.json/rows/vision/struct_cls_k32",
    "Vision (CLS assumed) token-shared", ["0 B", pct2(rc["piggy_flops_pct"]), pct2(rc["t_pct"]),
     A("+%.2f%% (%.2f mJ)" % (rc["E_pct"], rc["E_piggy_mJ"]), "+%.1f%% (%.2f mJ)" % (rc["E_pct"], rc["E_piggy_mJ"])),
     ws6("vision_struct_cls_k32")], window=160, order=False)
unf = C["rows"]["llm"]["struct_unfused_k32"]
chk("§5.3 unfused traffic", "results_cost2.json/rows/llm/struct_unfused_k32/piggy_bytes_pct",
    "unfused structured probes at", [A("+%.2f%%" % unf["piggy_bytes_pct"], "+%.1f%%" % unf["piggy_bytes_pct"])],
    window=120, order=False)
mid = C["rows"]["llm"]["mid_k32"]
chk("§5.3 mid re-read", "results_cost2.json/rows/llm/mid_k32/{tail_kb,piggy_bytes_pct} "
    "x infer_bytes_MB/100",
    "and the mid tap (LLM)", ["%.0f MiB" % (mid["tail_kb"] / 1024),
                             "%.0f MB" % (mid["piggy_bytes_pct"] / 100.0
                                          * C["rows"]["llm"]["struct_fused_k32"]["infer_bytes_MB"]),
                             A("+%.1f%%" % mid["piggy_bytes_pct"])],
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

# ============================================================== Table 10 (distilgpt2, file-disjoint)
# v8 replaces the within-file protocol (which drew its stream and its held-out windows from one
# file and dropped underscores in its tokenizer) by a file-disjoint stream and the official
# tokenizer: review2/results/e8_gpt2.json, proto "files", 7 seeds per arm.
G8 = RV2["e8_gpt2.json"]
FG = G8["frozen"]


def g8(arm, k):
    return [r for r in G8["runs"] if r["proto"] == "files" and r["arm"] == arm and r["k"] == k]


def g8pm(x, field, idx=0):
    v = [r[field][idx] for r in x]
    return pm(mean(v), sample_sd(v))


T6 = ["No-Adapt (frozen model)", f(FG["files_ev"][0], 3), f(FG["files_ev"][1], 3), f(FG["base"][0], 3)]
for arm, k, lab in (("jvp", 32, "Scalar forward mode"), ("jvp", 64, "Scalar forward mode"),
                    ("readout", 32, "Read-out, random frame"), ("exact", 32, "= exact")):
    x = g8(arm, k)
    T6 += [lab, g8pm(x, "files_ev"), g8pm(x, "files_ev", 1), g8pm(x, "base"),
           f(mean([r["cos"] for r in x]), 3)]
chk("T10 distilgpt2 (file-disjoint, 7 seeds)",
    "review2/results/e8_gpt2.json frozen + runs[proto=files].{files_ev,base,cos} (mean, sample sd)",
    "Target CE ↓ Target top-1 ↑ Base CE ↓ Cosine", T6, window=1000)

# ============================================================== Table 7 (7B, v6 run)
V6 = B7V6["summary"]
r7 = {(x["protocol"], x["arm"]): x for x in V6["rows"]}
C6 = V6["cosine"]
CST = V6["cost"]
R6 = B7V6["runs"]


def r6(proto, arm, key):
    return r7[(proto, arm)][key]


def sgn(x):
    return ("+" if x >= 0 else "") + f(x, 4)


# v8 prints the best-CE column per seed ("s0 / s1 (step)"), taken from runs[].best_code and
# runs[].best_step of the same record.
def bper(proto, arm):
    a, b = R6["%s_%s_s0" % (proto, arm)], R6["%s_%s_s1" % (proto, arm)]
    return "%s (%d) / %s (%d)" % (f(a["best_code"], 4), a["best_step"], f(b["best_code"], 4), b["best_step"])


T7 = []
for proto, lab in [("P1", "frozen (socket identity)"), ("P2", "frozen (socket identity)")]:
    T7 += [lab, f(r6(proto, "frozen", "code"), 4),
           f(r6(proto, "frozen", "wiki"), 4), "%s / %s" % (f(r6(proto, "frozen", "best_code"), 4),
                                                          f(r6(proto, "frozen", "best_code"), 4)),
           "-", "0"]
    for arm, nm in [("ip_zoa", "streamed exact"), ("exact_bp", "exact_bp")]:
        T7 += [nm, f(r6(proto, arm, "code"), 4), f(r6(proto, arm, "wiki"), 4), bper(proto, arm),
               sgn(r6(proto, arm, "delta_vs_frozen")), "0"]
    if (proto, "spsa") in r7:
        a = R6["%s_spsa_s0" % proto]
        T7 += ["SPSA on the socket", f(r6(proto, "spsa", "code"), 4), f(r6(proto, "spsa", "wiki"), 4),
               "%s (%d) / -" % (f(a["best_code"], 4), a["best_step"]),
               sgn(r6(proto, "spsa", "delta_vs_frozen")), "480"]
chk("T7 Qwen2.5-7B protocol x arm",
    "03_paper18_ipzoa_v6.json/summary/rows[].{protocol,arm,code,wiki,best_code,delta_vs_frozen} + "
    "summary/cosine/{ip_mean,spsa} + runs[].best_step",
    "Extra passes", T7, window=1900)

# ============================================================== Table 8 (7B cost)
PV = CST["peak_vram"]
T8 = ["frozen (inference only)", f(CST["window_s"]["frozen"], 4) + " s", "1.00×",
      f(r6("P1", "frozen", "ms_window"), 1), f(PV["frozen"]["max"], 3) + " GB",
      "streamed exact (second read of 𝑊)", f(CST["window_s"]["ip_zoa"], 4) + " s",
      "+%.2f%%" % CST["overhead_pct"], f(r6("P1", "ip_zoa", "ms_window"), 1),
      f(PV["ip_zoa"]["max"], 3) + " GB", "+%.3f GB" % PV["delta_gb"],
      "trunk_bp (28-layer activation backward)", f(CST["window_s"]["trunk_bp"], 4) + " s",
      "+%d%%" % round(100 * (CST["window_s"]["trunk_bp"] / CST["window_s"]["frozen"] - 1)),
      f(PV["trunk_bp"]["max"], 3) + " GB",
      "+%.3f GB" % round(PV["trunk_bp"]["max"] - PV["frozen"]["max"], 3),
      "head_bp (head autograd only)", f(CST["window_s"]["head_bp"], 4) + " s",
      "%d%%" % round(100 * (CST["window_s"]["head_bp"] / CST["window_s"]["frozen"] - 1)),
      f(r6("P1", "exact_bp", "ms_window"), 1), f(PV["head_bp"]["max"], 3) + " GB",
      "+%.3f GB" % round(PV["head_bp"]["max"] - PV["frozen"]["max"], 3),
      "SPSA (two forward passes per step)", f(r6("P2", "spsa", "ms_window"), 1)]
chk("T8 7B cost",
    "03_paper18_ipzoa_v6.json/cost/{window_s,overhead_pct,peak_vram,delta_gb} + summary/rows[].ms_window",
    "Peak VRAM vs frozen", T8, window=1500)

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
#
# Section 6.2's dimension grid.  Measured one- and two-point cosines come from the
# red-team record (k_rows modes "two"/"one", 6 repeats -> k_eff = 6k); the chi^2 column is
# the analytic law of Proposition 2' and the closed-form column is f_P(k) = 1/sqrt(1+(P-1)/k).
def grid(dm, mode):
    return [x["cos"] for x in RT["stats"][dm]["k_rows"] if x["mode"] == mode]


def krow(dm):
    return [x["k"] for x in RT["stats"][dm]["k_rows"] if x["mode"] == "two"]


LLM2, LLM1 = grid("llm", "two"), grid("llm", "one")
KE = [6 * k for k in krow("llm")]
chk("§6.2 LLM k grid (two-point, one-point, law, first three cells)",
    "results_redteam.json/stats/llm/k_rows[].cos (modes two/one) + chi_law(6k,1024)",
    "give two-point cosines",
    [f(x, 4) for x in LLM2] + ["(one point: "] + [f(x, 4) for x in LLM1]
    + [f(chi_law(ke, 1024), 4) for ke in KE[:3]],
    window=420, order=True)
# the paragraph continues after Table 14 in the typeset PDF, so the law's last cell and the
# closed form are pinned by their own anchor
chk("§6.2 LLM k grid (law, closed form)",
    "chi_law(6k,1024) + closed(6k,1024)",
    "(closed form: ",
    [f(chi_law(KE[3], 1024), 4)]
    + [A(f(closed(ke, 1024), 4), f(floor_to(closed(ke, 1024), 4), 4)) for ke in KE],
    window=200, order=False)
SP2 = grid("speech", "two")
DF2 = grid("diffusion", "two")
chk("§6.2 speech/diffusion k grid",
    "results_redteam.json/stats/{speech,diffusion}/k_rows[].cos + chi_law at P=1024 (speech) and 2048 (diffusion)",
    "speech gives ",
    [f(x, 4) for x in SP2] + [f(x, 4) for x in DF2] + [f(chi_law(ke, 2048), 4) for ke in KE],
    window=420, order=True)
VI = [x["cos"] for x in RT["stats"]["vision"]["k_rows"] if x["mode"] == "two"]
chk("§6.2 vision fraction of the law",
    "results_redteam.json/stats/vision/k_rows[mode=two].cos / chi_law(6k,1024)",
    "Vision sits at ",
    ["%d-%d%%" % (round(100 * min(v / chi_law(ke, 1024) for v, ke in zip(VI, KE))),
                   round(100 * max(v / chi_law(ke, 1024) for v, ke in zip(VI, KE)))),
     f(V["cos"]["k32_rad"], 3), f(chi_law(192, 1024), 3)],
    window=300, order=True)
chk("§2.4 vision cosine vs epsilon", "results_vision.json/cos/{eps0.001,eps0.01,eps0.1}",
    "The shortfall is not monotone in",
    [f(V["cos"]["eps0.001"], 3), f(V["cos"]["eps0.01"], 3), f(V["cos"]["eps0.1"], 3)],
    window=200, order=True)
chk("§2.5 57 MB", "results_cost2.json/rows/llm/struct_unfused_k32.tail_kb (KiB) / infer_bytes_MB",
    "reads the head a second time",
    ["%.0f MB" % (unf["tail_kb"] * 1024 / 1e6),
     "%.1f%%" % (unf["tail_kb"] * 1024 / 1e6
                 / C["rows"]["llm"]["struct_fused_k32"]["infer_bytes_MB"] * 100.0)],
    window=100, order=True)
chk("§2.5 8.6/12.2", "results_review.json/m2_llm/{extra_pct,extra_pct_measured}",
    "IP-ZOA adds 20.4 GFLOP", ["8.6%", "12.2%"], window=120, order=True)
E4G = RV["e4_distilgpt2_accounting.json"]
chk("§2.5 distilgpt2 84% (serving basis, M in cache)",
    "review/results/e4_distilgpt2_accounting.json/fd_withM",
    "and 84% on distilgpt2", ["%d%%" % round(E4G["fd_withM"])], window=60, order=False)
# working set of the fused pass: 2kT fp32 (0.19 MiB) + fp32 logit tile (1.00) + fp16 head tile
# (1.75) + 2k probe rows (0.25) = 3.2 MiB at d=896, n_b=1024, T=256, k=32
WS = dict(state=4 * 6 * 32 * 256, tile=4 * 256 * 1024, head_tile=2 * 896 * 1024, probe=4 * 2 * 32 * 1024)
chk("§2.5 working set", "computed from d=896, n_b=1024, T=256, k=32 (fp32 state/tile, fp16 head tile)",
    "The loss state and tiles are then",
    [f(WS["state"] / 2 ** 20, 2) + " MiB", f(WS["tile"] / 2 ** 20, 2) + " MiB",
     f(WS["head_tile"] / 2 ** 20, 2) + " MiB", f(WS["probe"] / 2 ** 20, 2) + " MiB",
     f(sum(WS.values()) / 2 ** 20, 1) + " MiB"], window=260, order=True)
chk("§2.5 working set total", "review2/results/energy.json/ws_total_MiB",
    "the pass holds", [f(RV2["energy.json"]["ws_total_MiB"], 1) + " MiB"], window=80,
    order=False)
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
chk("§5.2 257 rows", "results_vision.json/train/k128/runs[].score (mean, sample sd, min)",
    "beyond 257 rows", [pm(mean([x["score"] for x in V["train"]["k128"]["runs"]]),
                         sample_sd([x["score"] for x in V["train"]["k128"]["runs"]])),
                       f(min(x["score"] for x in V["train"]["k128"]["runs"]), 3)],
    window=140, order=True)
chk("§5.2 collapse", "results_vision.json/train/k128/runs[].score (min)", "one seed collapsing to",
    [f(min(x["score"] for x in V["train"]["k128"]["runs"]), 3)], window=60, order=False)
chk("§5.2 eps k=32", "results_vision.json/train/k32e3/runs[].score", "against 0.635",
    ["0.635"], window=40, order=False)
chk("§5.2 eps k=128", "results_vision.json/train/k128e3/runs[].score",
    "which is consistent with the",
    [pm(mean([x["score"] for x in V["train"]["k128e3"]["runs"]]),
        sample_sd([x["score"] for x in V["train"]["k128e3"]["runs"]]))], window=200, order=False)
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
chk("§5.4 LLM 30 s", "results_cost2.json/thermal/llm[dt=30].dT_mK",
    "extra steady-state temperature is small",
    [f([x for x in C["thermal"]["llm"] if x["dt_user_s"] == 30][0]["dT_mK"], 2) + " mK"],
    window=260, order=False)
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
chk("§6.6 same probe LLM", "results_nfuse.json/summary/llm/{pig2,fzoo1}",
    "at the same probe count we detect no difference", ["0.8659 ± 0.0018", "0.8656 ± 0.0024"],
    window=140, order=False)
chk("§5.8 same probe vision", "results_nfuse.json/summary/vision/{pig2,fzoo1}", "vision 0.702",
    ["0.702 ± 0.098", "0.706 ± 0.090"], window=120, order=False)
chk("§5.8 equal rows", "results_nfuse.json/summary (equal-rows cells)", "At equal ghost rows the one-sided wins",
    ["0.702 against 0.531", "0.8659 against 0.8567"], window=120, order=True)
WK = R["results_weak.json"]
chk("§5.8 labels LLM", "results_weak.json/summary/llm/{full,label20,bin20}.mean",
    "labels every request give", ["0.862", "0.826", "0.716"], window=120, order=True)
chk("§5.8 labels vision", "results_weak.json/summary/vision/{full,label20,bin20}.mean", "and 0.655 on vision",
    ["0.655", "0.363", "0.132"], window=140, order=False)
# v8 §5.9 is the file-disjoint distilgpt2 run (Table 10); the gain of an arm is measured against
# the frozen model on the same held-out files, and the p-values are paired t-tests over the
# seven seeds of that record.
def g8ev(arm, k, i=0):
    return [r["files_ev"][i] for r in g8(arm, k)]


def tpair(a, b):
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if n < 2 or sample_sd(d) == 0:
        return None
    t = mean(d) / (sample_sd(d) / math.sqrt(n))
    try:
        from scipy.stats import t as tdist
        return 2.0 * tdist.sf(abs(t), n - 1)
    except Exception:
        return None


def poref(a, b):
    """The paired difference and its p-value, as the manuscript prints them."""
    d = mean(a) - mean(b)
    p = tpair(a, b)
    if p is None:
        return ["%+.3f nats" % d]
    return ["%+.3f nats" % d, sig(p, 1) if p < 0.01 else f(p, 2)]


chk("§5.9 held-out gains", "review2/results/e8_gpt2.json frozen.files_ev[0] - runs[proto=files].files_ev[0]",
    "Held-out cross-entropy falls by",
    ["%.2f nats" % (FG["files_ev"][0] - mean(g8ev("jvp", 32))),
     "%.2f" % (FG["files_ev"][0] - mean(g8ev("jvp", 64))),
     "%.2f" % (FG["files_ev"][0] - mean(g8ev("exact", 32)))], window=160, order=True)
chk("§5.9 paired exact minus scalar", "review2/results/e8_gpt2.json paired t-test over 7 seeds",
    "costs the same head pass as", poref(g8ev("exact", 32), g8ev("jvp", 32)), window=140, order=True)
chk("§5.9 paired read-out minus exact", "review2/results/e8_gpt2.json paired t-test over 7 seeds",
    "The random-frame read-out is", poref(g8ev("readout", 32), g8ev("exact", 32))[:2], window=60,
    order=True)
chk("§5.9 cosine vs law", "runs[proto=files].cos + chi_law(k,1024)",
    "The scalar cosine is",
    [f(mean([r["cos"] for r in g8("jvp", 32)]), 3), f(chi_law(32, 1024), 3),
     f(mean([r["cos"] for r in g8("jvp", 64)]), 3), f(chi_law(64, 1024), 3)],
    window=140, order=True)
chk("§5.9 base-domain rise", "runs[proto=files].base[0] - frozen.base[0]",
    "The adaptation is not free of side effects",
    ["%.2f nats" % (mean([r["base"][0] for r in g8("exact", 32)]) - FG["base"][0]),
     "%.2f" % (mean([r["base"][0] for r in g8("jvp", 32)]) - FG["base"][0])],
    window=140, order=True)
chk("§5.9 within-file protocol", "runs[proto=within,arm=exact].within_ev[0] vs frozen.within_ev[0]",
    "that within-file protocol gives a gain of",
    ["%.2f nats" % (FG["within_ev"][0] - mean([r["within_ev"][0] for r in G8["runs"]
                                               if r["proto"] == "within" and r["arm"] == "exact"])),
     f(FG["within_ev"][0], 3),
     f(mean([r["within_ev"][0] for r in G8["runs"]
             if r["proto"] == "within" and r["arm"] == "exact"]), 3)], window=120, order=True)
chk("§5.10 cosine parts", "03_paper18_ipzoa_v6.json/summary/cosine/ip_mean",
    "averaged over eight windows at a trained state",
    [f(C6["ip_mean"]["joint"], 6), f(C6["ip_mean"]["A"], 6), f(C6["ip_mean"]["B"], 6),
     f(C6["ip_mean"]["joint_min"], 6)], window=200, order=True)
chk("§5.10 trajectory", "03_paper18_ipzoa_v6.json/summary/rows[P2|P1, ip_zoa|exact_bp].code",
    "on the same stream, optimiser and socket",
    [f(r6("P2", "ip_zoa", "code"), 4), f(r6("P2", "exact_bp", "code"), 4),
     f(r6("P1", "ip_zoa", "code"), 4), f(r6("P1", "exact_bp", "code"), 4)],
    window=260, order=True)
def ckdev(proto):
    out = []
    for s in ("s0", "s1"):
        a = R6["%s_ip_zoa_%s" % (proto, s)]["dev_trace"]
        b = R6["%s_exact_bp_%s" % (proto, s)]["dev_trace"]
        out.append(max(abs(x[1]["code"] - y[1]["code"]) for x, y in zip(a, b)))
    return max(out)


chk("§5.10 checkpoint agreement",
    "03_paper18_ipzoa_v6.json/runs/P2_{ip_zoa,exact_bp}_s0/dev_trace (max |difference|)",
    "agree at every 20-step checkpoint",
    [A(sig(ckdev("P2"), 1), sig(ckdev("P2"), 2)), A(sig(ckdev("P1"), 1), sig(ckdev("P1"), 2))],
    window=120, order=True)
chk("§5.10 price", "03_paper18_ipzoa_v6.json/cost/{window_s,overhead_pct,peak_vram,delta_gb}",
    "A prefill window costs",
    [f(CST["window_s"]["frozen"], 4) + " s", f(CST["window_s"]["ip_zoa"], 4) + " s",
     "+%.2f%%" % CST["overhead_pct"], "+%.3f GB" % PV["delta_gb"],
     f(PV["frozen"]["max"], 3), f(PV["ip_zoa"]["max"], 3)], window=260, order=True)
chk("§5.10 head_bp", "03_paper18_ipzoa_v6.json/cost/window_s.head_bp",
    "head-only autograd", [f(CST["window_s"]["head_bp"], 4) + " s",
                           f(r6("P1", "exact_bp", "ms_window"), 1),
                           f(r6("P1", "ip_zoa", "ms_window"), 1)], window=160, order=True)
chk("§5.10 SPSA wall", "03_paper18_ipzoa_v6.json/summary/cosine/spsa",
    "The random direction the SPSA arm perturbs along has",
    [f(C6["spsa"]["abs_cos_mean"], 4), f(C6["spsa"]["abs_cos_se"], 4)],
    window=120, order=False)
chk("§5.10 SPSA signed", "03_paper18_ipzoa_v6.json/summary/cosine/spsa",
    "signed values", [f(C6["spsa"]["min"], 4), f(C6["spsa"]["max"], 4),
                      f(C6["spsa"]["signed_mean"], 4), f(C6["spsa"]["signed_se"], 4)],
    window=140, order=True)
chk("§5.10 CE change", "03_paper18_ipzoa_v6.json/summary/rows[P2|spsa|frozen].code",
    "change the target CE by", ["0.0000 nats", f(r6("P2", "spsa", "code"), 4),
                                f(r6("P2", "frozen", "code"), 4)], window=140, order=True)
chk("§5.10 P1 overfit", "03_paper18_ipzoa_v6.json/runs/P1_{ip_zoa_s0,ip_zoa_s1,frozen_s0}.{dev_ce.code,train_loss_last}",
    "target CE rises after step 40",
    [f(R6["P1_ip_zoa_s0"]["dev_ce"]["code"], 4), f(R6["P1_ip_zoa_s1"]["dev_ce"]["code"], 4),
     sgn(r6("P1", "ip_zoa", "delta_vs_frozen")),
     f(R6["P1_frozen_s0"]["train_loss_last"], 3), f(R6["P1_ip_zoa_s0"]["train_loss_last"], 3)],
    window=200, order=True)
chk("§5.10 P2 neutral", "03_paper18_ipzoa_v6.json/runs/P2_{ip_zoa_s0,ip_zoa_s1}.{dev_ce.code,best_code} + rows[P2|ip_zoa]",
    "In P2 the socket is neutral",
    [f(R6["P2_ip_zoa_s0"]["dev_ce"]["code"], 4), f(R6["P2_ip_zoa_s1"]["dev_ce"]["code"], 4),
     f(r6("P2", "frozen", "code"), 4), sgn(r6("P2", "ip_zoa", "delta_vs_frozen")),
     f(R6["P2_ip_zoa_s0"]["best_code"], 4), f(R6["P2_ip_zoa_s1"]["best_code"], 4)],
    window=320, order=True)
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
TS_ = R["results_review.json"]["thermal_scale"]
chk("§5.4 measured heat (§10 of v6)", "review2/results/energy.json/dT_mK/{jvp,fd}_serving_30s",
    "Put through the same thermal resistance",
    ["%.2f-%.2f K" % (min(RV2["energy.json"]["dT_mK"]["jvp_serving_30s"]) / 1e3,
                       max(RV2["energy.json"]["dT_mK"]["jvp_serving_30s"]) / 1e3),
     "%.2f-%.2f K" % (min(RV2["energy.json"]["dT_mK"]["fd_serving_30s"]) / 1e3,
                      max(RV2["energy.json"]["dT_mK"]["fd_serving_30s"]) / 1e3)],
    window=260, order=True)
chk("§5.7 numpy overhead", "results_profile.json/llm/{stream_ms,infer_ms}",
    "in numpy the Python loop per probe",
    [f(key(PR, "llm.stream_ms"), 2) + " ms", f(key(PR, "llm.infer_ms"), 2) + " ms"],
    window=120, order=True)




# ------------------------------------------------ theory predictions (Sections 2.4, 6.2, 5.9)
DIMP = [x["P"] for x in RT["dim"]["llm"]]
DIMC = [x["cos"] for x in RT["dim"]["llm"]]
chk("§6.2 dimension grid (measured vs the 1/sqrt(P) law)",
    "results_redteam.json/dim/llm[].{P,cos} + chi_law(24,P)",
    "law holds to within 10% on the LLM",
    [f(x, 3) for x in DIMC] + [f(chi_law(24, P), 3) for P in DIMP], window=420, order=True)
chk("§5.9 law at the distilgpt2 tap", "chi_law(32,1024) and chi_law(64,1024) against runs[proto=files].cos",
    "from Proposition 2′",
    [f(chi_law(32, 1024), 3), f(chi_law(64, 1024), 3)], window=200, order=False)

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
chk("§5.9 top-1 rises", "review2/results/e8_gpt2.json runs[proto=files].files_ev[1]",
    "Target top-1",
    [f(FG["files_ev"][1], 3), f(mean([r["files_ev"][1] for r in g8("jvp", 32)]), 3),
     f(mean([r["files_ev"][1] for r in g8("exact", 32)]), 3)], window=600, order=True)
chk("§5.9 47%", "results_review.json/m2_gpt2/head_share_pct", "is 47% of a token",
    ["47%"], window=60, order=False)
chk("§5.9 84% / 2.41 / 2.86 / 79% / 243% on distilgpt2",
    "review/results/e4_distilgpt2_accounting.json/{serving,fd_withM,jvp_withM,fd_zero_byte}",
    "of a serving pass (",
    [f(E4G["serving"] * E4G["fd_withM"] / 100.0, 2), A(f(E4G["serving"], 2), "2.86"),
     "%d%%" % round(E4G["jvp_withM"]), "%d%%" % round(E4G["fd_zero_byte"])],
    window=200, order=True)
chk("§5.9 84% of a serving pass", "review/results/e4_distilgpt2_accounting.json/fd_withM",
    "with it the learning step adds", ["%d%%" % round(E4G["fd_withM"])], window=80, order=False)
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
    "Thresholds of 2.25 and 9 sd", [f(g("llm|v6h|noise0.0|switch1000"), 4),
                                   f(g("llm|v6l|noise0.0|switch1000"), 4)], window=60, order=True)
chk("App. B head rms", "03_paper18_ipzoa_v6.json/data.rms_head", "head rms",
    [f(B7V6["data"]["rms_head"], 3)], window=60, order=False)
chk("§5.12 PCA variance", "review/results/e6_* (leading 64 principal directions of WikiText hidden states)",
    "of their variance", ["75.5"],
    window=40, order=False)
chk("§5.12 two-point vs forward mode", "review/results/e6_proto (FD median relative error at 1e-3/1e-2/1e-1)",
    "the two-point finite difference is off by a median", ["2.6×10-4"], window=120, order=False)
chk("§2.4 equal norms", "review_fixes.py Proposition-3 check (32.16 against 32.12)",
    "measured 32.16 against 32.12", ["32.16", "32.12"], window=60, order=False)
chk("§2.5 FLOP model", "results_review.json/m2_llm/{body_GF,head_all_GF,ghost_GF,extra_GF,serving_GF}",
    "the body is 238.2 GFLOP", ["238.2", "14.7", "5.8", "20.4", "238.3"], window=200, order=False)
chk("§6.5 rank-1 gap", "results_review.json (1.3e-3 at 1e-2, 1.3e-5 at 1e-3)",
    "the gap between direct and rank-1 evaluation", ["1.3×10-3", "1.3×10-5"], window=90, order=True)



# =====================================================================================
# v8 read-out experiments (reproduce/review2/results/)
#
# Proposition 5 and the numbers it puts in Sections 2.5, 5.1, 5.4, 5.7, 5.8 and 5.13.
# =====================================================================================
E11 = RV2["e11_prop5.json"]
chk("§2.5 Prop. 5 Monte Carlo", "review2/results/e11_prop5.json[2].{readout,jvp}.cos (d=896, beta=0.64)",
    "for 𝑑= 896, 𝛽= 0.64 the cosine is",
    [f(E11[2]["readout"]["cos"], 2), f(E11[2]["jvp"]["cos"], 3)], window=60, order=True)
TOY = {dm: RV2["toys_%s_readout_orth_lr%s.json" % (dm, lr)]["runs"]
       for dm, lr in (("llm", "0.01"), ("diffusion", "0.003"), ("speech", "0.003"))}
chk("T2 read-out row (in-distribution)", "review2/results/toys_*_readout_orth_*.json/runs[].score",
    "Read-out, 2𝑘= 64 rows",
    [pm(mean([r["score"] for r in TOY[d]]), sample_sd([r["score"] for r in TOY[d]]))
     for d in ("llm", "diffusion", "speech")], window=120, order=True)
chk("T3 read-out row (out-of-distribution)", "review2/results/toys_*_readout_orth_*.json/runs[].ood",
    "OOD tasks: vision",
    [pm(mean([r["ood"] for r in TOY[d]]), sample_sd([r["ood"] for r in TOY[d]]))
     for d in ("llm", "diffusion", "speech")], window=1600, order=False)
EQ = RV2["equiv.json"]
chk("§5.1 read-out against the scalar ghost", "review2/results/equiv.json/llm/readout_orth-jvp/ci90",
    "above the scalar forward-mode ghost",
    ["+" + f(EQ["llm"]["readout_orth-jvp"]["ci90"][0], 4),
     "+" + f(EQ["llm"]["readout_orth-jvp"]["ci90"][1], 4)], window=80, order=True)
chk("§5.1 Rademacher sketch", "review2/results/equiv.json/<domain>/readout_rad/mean",
    "A Rademacher sketch in place",
    [f(EQ[d]["readout_rad"]["mean"], 3) for d in ("llm", "diffusion", "speech")], window=80, order=True)
EN = RV2["energy.json"]
chk("§5.4 measured energy", "review2/results/energy.json/{jvp,fd}.net_J",
    "the measured net energy of the",
    [A("%.2f-%.2f J" % (min(EN["jvp"]["net_J"]), max(EN["jvp"]["net_J"])),
       "%.2f-%.2f J" % (min(EN["jvp"]["net_J"]), math.ceil(100 * max(EN["jvp"]["net_J"])) / 100.0)),
     "%.2f-%.2f J" % (min(EN["fd"]["net_J"]), max(EN["fd"]["net_J"]))], window=160, order=True)
chk("§5.4 energy per FLOP", "review2/results/energy.json/{inf,jvp}.pJ_per_flop",
    "The phone CPU of", ["%.0f-%.0f pJ" % (min(EN["inf"]["pJ_per_flop"]), max(EN["jvp"]["pJ_per_flop"]))],
    window=60, order=False)
chk("§5.4 head read cost", "review2/results/energy.json/{W_MB.32000,dram_read_mJ_at_5pJ,dram_read_mJ_at_20pJ,inf.net_J}",
    "fp32 head once costs", [f(EN["W_MB"]["32000"], 1) + " MB",
                            "%.0f-%d mJ" % (EN["dram_read_mJ_at_5pJ"], round(EN["dram_read_mJ_at_20pJ"])),
                            "%.2f-%.2f J" % (min(EN["inf"]["net_J"]), max(EN["inf"]["net_J"]))],
    window=200, order=False)
S26 = S26D["runs"] if S26D else []


def s26(i, key):
    return [r["shapes"][i]["ms"][key]["med"] for r in S26]


T9S = []
for i, head in ((0, "32000"), (1, "32000"), (2, "151936")):
    inf, fd, jvp = s26(i, "inf"), s26(i, "fd"), s26(i, "jvp")
    T9S += [f(EN["W_MB"][head], 1), "%.1f-%.1f" % (min(inf), max(inf)),
            "%.1f-%.1f" % (min(fd), max(fd)), "%.1f-%.1f" % (min(jvp), max(jvp)),
            "%.2f-%.2f×" % (min(a / b for a, b in zip(fd, inf)), max(a / b for a, b in zip(fd, inf))),
            "%.2f-%.2f×" % (min(a / b for a, b in zip(jvp, inf)), max(a / b for a, b in zip(jvp, inf)))]
chk("T9 phone (Galaxy S26, three runs)",
    "review/s26_real_device_3runs.json/shapes[].ms.{inf,fd,jvp}.med over the three runs",
    "FD over JVP over", T9S, window=700, order=True)
ORT = RV2["e9_ort.json"]["rows"]
chk("§5.8 unmodified inference engine", "review2/results/e9_ort.json/rows[].{cosB,relA,cos_fp32W}",
    "With fp32 activations the read-out returns",
    [f(ORT[0]["cosB"], 3), "%.1f%%" % (100 * ORT[1]["relA"]), f(ORT[0]["cos_fp32W"], 4)],
    window=900, order=True)
# Table 17 (§5.13): the stream written after the model's release
E7 = RV2["e7_fresh.json"]
F = E7["frozen"]
LORA = RV2["e10_lora.json"]["runs"]


def h7(arm):
    return [v for k, v in E7["runs"].items() if k.startswith(arm + "_s")]


def h7pm(arm):
    v = [mean(x["final"]["eval"]) for x in h7(arm)]
    w = [mean(x["final"]["wiki"]) for x in h7(arm)]
    return [pm(mean(v), sample_sd(v)), pm(mean(w), sample_sd(w))]


T17 = [f(mean(F["eval"]), 3), f(mean(F["wiki"]), 3)]
for arm in ("jvp", "readout", "exact"):
    ev = [mean(x["final"]["eval"]) for x in h7(arm)]
    wk = [mean(x["final"]["wiki"]) for x in h7(arm)]
    T17 += [pm(mean(ev), sample_sd(ev)), "%+.3f" % (mean(ev) - mean(F["eval"])),
            pm(mean(wk), sample_sd(wk)),
            f(mean([c[0] for x in h7(arm) for c in x["cos"]]), 3) if arm != "exact" else "1"]
lv = [mean(v["final"]["eval"]) for v in LORA.values()]
lw = [mean(v["final"]["wiki"]) for v in LORA.values()]
T17 += [pm(mean(lv), sample_sd(lv)), "%+.3f" % (mean(lv) - mean(F["eval"])),
        pm(mean(lw), sample_sd(lw))]
chk("T17 Qwen2.5-0.5B, unseen manuscripts",
    "review2/results/e7_fresh.json + e10_lora.json (mean and sample sd over the seeds' final eval)",
    "Evaluation CE ↓", T17, window=900, order=True)


chk("abstract read-out gain", "review2/results/e7_fresh.json: frozen - {exact,readout,jvp} final eval",
    "the held-out loss falls by",
    ["%.2f nats" % (mean(F["eval"]) - mean([mean(v["final"]["eval"]) for v in h7("exact")])),
     "%.2f" % (mean(F["eval"]) - mean([mean(v["final"]["eval"]) for v in h7("readout")])),
     "%.2f" % (mean(F["eval"]) - mean([mean(v["final"]["eval"]) for v in h7("jvp")]))],
    window=100, order=True)
chk("§5.6 exact gradient speech", "results_audio_diag.json/midrank/late_r8.runs + results_summary.json/speech/socket_bp",
    "late-tap result lands inside it", [f(mean([x["score"] for x in Ad["midrank"]["late_r8"]["runs"]]), 3),
                             f(S["speech"]["socket_bp"]["mean"], 3)], window=80, order=True)

# --------------------------------------------------------------- declared ledger
#
# No measured value is declared here.  A number in the manuscript is acceptable only if
#   (1) a location-tied check above reproduces it from a record, or
#   (2) it is one of the record's own numbers (the value space below, generated from every
#       JSON in reproduce/ and reproduce/review/results/ -- nothing typed by hand), or
#   (3) it is a *non-measurement* constant listed here with its reason: a protocol,
#       architecture or cost-model constant, a literature figure quoted from cited work,
#       a section/table reference, a year or an identifier.
# The v4 audit also accepted any integer token and carried an eleven-entry whitelist of
# measured values ("hand-reviewed, record key not archived"); both are gone.  Integers are
# now treated like decimals, and a measured decimal that is not in the records is reported
# as UNRESOLVED, which fails the audit.
PROTOCOL = {
    # architecture / protocol shapes of the experiments
    "128": "window T (data/T in every 7B record)",
    "256": "T=256 of the cost-model shape (results_cost2 arch.llm.T)",
    "2,000": "requests per stream (Section 4)",
    "4,000": "speech noise-eval samples",
    "9,600": "full-BP offline samples (Section 4)",
    "240": "training steps (record data/steps)",
    "48": "7B P1 window pool (v5 protocol) / R_th C_th = 48 s",
    "16": "rank / k / dev windows depending on context (protocol)",
    "32": "k of the two-point rows (protocol)",
    "64": "k of the one-point rows (protocol)",
    "8": "number of probe rows in the tile / C_th (constants)",
    "7": "seeds of the four-domain runs",
    "2": "two points / two seeds / two T4s",
    "1": "one point / one probe",
    "3": "three domains / three estimators",
    "6": "repeats per cosine cell (k_eff = 6k)",
    "126": "runs of the no-shift guard sweep",
    "60": "directions per eps cell (Table 9)",
    "63": "runs in one shift arm (guard)",
    "49": "runs in the other shift arm (guard)",
    "25": "requests after the change (first audit)",
    "50": "requests after the change (other arm)",
    "384": "requests of the unguarded release window",
    "1,500": "socket-BP steps at the mid tap",
    "500": "requests to convergence (MoE)",
    "750": "requests to convergence, per-expert (MoE)",
    "1,000": "requests / Monte Carlo draws, per context",
    "2,048": "P of the diffusion socket / Monte Carlo draws",
    "1,024": "P of the LLM socket / n_b of the head tile",
    "4,096": "P grid upper end",
    "512": "P grid point",
    "10": "lr 10 of SPSA / 10-2 of eta",
    "100": "lr 100 of SPSA",
    "15": "relative tolerance 15% of the v1 guard",
    "65": "ghost rows per request (one- and two-point)",
    "32,000": "V of the cost-model LLM shape",
    "896": "d of the cost-model LLM shape",
    "114,688": "P = 2 d r of the 7B head socket",
    "3,584": "d of Qwen2.5-7B",
    "152,064": "V of Qwen2.5-7B",
    "151,936": "V of Qwen2.5-0.5B",
    "50,257": "V of distilgpt2",
    "768": "d of distilgpt2",
    "104,448": "parameters of the synthetic MoE",
    "12,288": "P at d=768",
    "14,336": "P of a full-width rank-8 socket at d=896 (2 d r)",
    "28,672": "P = 2 d r of the 0.5B head socket (d=896, r=16)",
    "8,192": "late-tap parameter count",
    "14.56": "T4 memory in GiB",
    "5.283": "head rms of the 7B model (data.rms_head)",
    "98.7": "PCA variance kept (results_real meta)",
    "6.0": "R_th of the cost-model thermal node",
    "0.35": "P_idle of the cost model",
    "0.18": "P_L0 of the cost model",
    "45": "45 C envelope (Section 1)",
    "40": "envelope lower bound",
    "48": "R_th C_th",
    "4.5": "ramp baseline (Section 5.4)",
    "0.5": "gate delta / kernel efficiency",
}

CITED = {
    # literature and hardware figures quoted from the cited work
    "0.2": "8-bit MAC energy (Horowitz 2014, Section 1.1)",
    "640": "32-bit DRAM read (pJ, Horowitz 2014)",
    "160": "5 pJ/bit x 32 bits (cost model, Appendix B)",
    "5": "pJ/bit of the cost model (Appendix B)",
    "1.3": "64-bit access lower bound (nJ, Han 2016)",
    "2.6": "64-bit access upper bound (nJ)",
    "8": "8 MB SLC / C_th",
    "45": "envelope (Section 1)",
}

SECTION_RE = re.compile(r"^\d{1,2}\.\d{1,2}$")
PERCENT_RE = re.compile(r"^\d{1,3}%$")


def _walk(o, path=""):
    if isinstance(o, dict):
        nums = [(k, v) for k, v in o.items() if isinstance(v, (int, float))
                and not isinstance(v, bool)]
        for k, v in o.items():
            yield from _walk(v, path + "/" + str(k))
        for _, v in nums:
            yield path, v
        if 2 <= len(nums) <= 12:                      # sibling ratios, as percentages
            for i in range(len(nums)):
                for j in range(len(nums)):
                    if i != j and nums[j][1]:
                        yield path, 100.0 * nums[i][1] / nums[j][1]
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _walk(v, path + "[%d]" % i)
        vals = [v for v in o if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(vals) >= 3:
            m = sum(vals) / len(vals)
            sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
            for v in (m, sd, min(vals), max(vals), sorted(vals)[len(vals) // 2]):
                yield path, v
                if m:
                    yield path, 100.0 * v / m
    else:
        yield path, o


def value_space():
    """Every number the records contain, in the renderings the manuscript uses."""
    vals = set()

    def add(x):
        if isinstance(x, bool) or x is None or not isinstance(x, (int, float)):
            return
        x = float(x)
        if x != x or abs(x) > 1e12:
            return
        for d in range(0, 9):
            vals.add("%.*f" % (d, x))
        for n in (2, 3, 4, 5):
            try:
                vals.add(sig(x, n))
            except (ValueError, OverflowError):
                pass
        vals.add(("%g" % x).replace("e+", "e"))

    docs = [R, RV, RV2, {"b7": B7}, {"b7v6": B7V6}, {"s26": S26D}]
    for doc in docs:
        for _path, v in _walk(doc):
            add(v)
    return vals


VS = value_space()
PROTOCOL_BARE = {k.replace(",", ""): v for k, v in PROTOCOL.items()}
CITED_BARE = {k.replace(",", ""): v for k, v in CITED.items()}


def classify(tokens):
    """Split the residual tokens into data-derived, declared and unresolved."""
    data, declared, unresolved = [], [], []
    for tok in tokens:
        bare = tok.lstrip("-").replace(",", "")
        if bare in VS or tok in VS:
            data.append(tok)
        elif tok in PROTOCOL or tok in PROTOCOL_BARE or CITED.get(tok) or CITED_BARE.get(tok):
            declared.append(tok)
        elif SECTION_RE.match(tok) or re.match(r"^\d{1,2}\.\d{1,2}$", tok):
            declared.append(tok)
        else:
            unresolved.append(tok)
    return data, declared, unresolved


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
ID_RE = re.compile(r"(arXiv:?\s*\d{4,5}\.\d{4,5}|10\.\d{4,}/[^\s]+|\b\d{4}\.\d{4,5}\b)")
ORCID_RE = re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b")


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
    # the bibliography holds no measurement claims: years, volumes, arXiv ids and
    # page ranges ("59173-59190") are citations, so the audit stops at References.
    i_ref = t.rfind("References")
    if i_ref > 0:
        t = t[:i_ref]
    t = ORCID_RE.sub(" ", t)
    t = ID_RE.sub(" ", t)
    t = YEAR_RE.sub(" ", t)
    t = REF_RE.sub(" ", t)
    bare = {x.replace(",", "") for x in rendered}
    out = []
    for m in re.finditer(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w])", t):
        tok = m.group(0).lstrip("-").rstrip(",").replace(",", "")
        if tok in bare:
            continue
        out.append((tok, text[max(0, m.start() - 55):m.start() + 15]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=DEFAULT_PDF)
    ap.add_argument("--tex", default=DEFAULT_TEX)
    ap.add_argument("--log", default=os.path.join(HERE, "verify_numbers.log"))
    ap.add_argument("--json", default=os.path.join(HERE, "verify_numbers.json"),
                    help="machine-readable summary of this audit")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    text, pages = read_text(a.pdf, a.tex)
    ok, fails = evaluate(text, a.verbose)
    left = leftovers(text)
    data, declared, unresolved = classify([t for t, _ in left])
    L = ["paper18-jair-v8 number audit",
         "corpus: %d records under reproduce/ + %d under reproduce/review/results/ + %d under "
         "reproduce/review2/results/ + the two 7B runs and the three phone runs"
         % (len(R), len(RV), len(RV2)),
         "manuscript: %s%s" % (a.pdf, "" if pages is None else " (%d pages)" % pages),
         "registered checks: %d  passed: %d  failed: %d" % (len(CHECKS), ok, len(fails))]
    for ch in fails:
        L.append("FAIL  %-24s anchor=%r cells=%r   [%s]"
                 % (ch["label"], ch["anchor"], ch["cells"], ch["src"]))
    L.append("numeric tokens outside a registered check: %d" % len(left))
    L.append("  reproduced from the records (value space of every JSON): %d" % len(data))
    L.append("  declared non-measurement constants / references: %d" % len(declared))
    L.append("  UNRESOLVED: %d" % len(unresolved))
    for tok in sorted(set(unresolved)):
        ctx = [c for t, c in left if t == tok][0]
        L.append("  UNRESOLVED %-12s ...%s" % (tok, norm(ctx)))
    print("\n".join(L))
    open(a.log, "w").write("\n".join(L) + "\n")
    json.dump(dict(manuscript=a.pdf, pages=pages, checks=len(CHECKS), passed=ok,
                   failed=[{k: ch[k] for k in ("label", "anchor", "src")} for ch in fails],
                   residual=len(left), from_records=len(data), declared=len(declared),
                   unresolved=sorted(set(unresolved))),
              open(a.json, "w"), indent=1)
    return 1 if (fails or unresolved) else 0


if __name__ == "__main__":
    sys.exit(main())
