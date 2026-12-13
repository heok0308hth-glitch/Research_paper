#!/usr/bin/env python3
"""Print, from data/gpu_e1_e1_summary.json, every number the round-15 text needs,
in the form it is quoted, plus a LaTeX table body for Appendix K.

Usage:  python3 summarize_e1.py [--tex]
"""
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.normpath(os.path.join(HERE, "..", "data", "gpu_e1_e1_summary.json"))
d = json.load(open(P, encoding="utf-8"))
bm = d["by_mode"]
rows = d["rows"]

ORDER = ["ns32", "bf16", "e4m3_k4", "e4m3_k4_clamp", "fp4_k4_clamp", "fp4_k4_noclamp"]
NAME = {"ns32": "E4M3".replace("E4M3", "fp32") + ", $K = 6$", "bf16": "bf16, $K = 6$",
        "e4m3_k4": "E4M3, $K = 4$, no clamp", "e4m3_k4_clamp": "E4M3, $K = 4$, clamp",
        "fp4_k4_clamp": "E2M1, $K = 4$, clamp", "fp4_k4_noclamp": "E2M1, $K = 4$, no clamp"}

print("runs:", d.get("n_runs"), "| steps:", d.get("steps"), "| params:", d.get("params"))
print()
print("%-18s %2s %2s %9s %8s %9s %8s %7s %7s" % ("mode", "n", "fin", "mean", "sd", "penalty", "rel%", "div", "wall"))
for m in ORDER:
    a = bm.get(m)
    if not a:
        continue
    print("%-18s %2d %2d %9.4f %8s %9s %8s %7d %7.1f" % (
        m, a["n"], a["n_finished"], a["mean"],
        "%.4f" % a["sd"] if a["sd"] is not None else "n/a",
        "%+.4f" % a["penalty_vs_ns32"] if "penalty_vs_ns32" in a else "-",
        "%+.3f" % (100 * a["relative"]) if "relative" in a else "-",
        a["n_diverged"], st.mean([w for w in a["wall"] if w])))
print()
for m in ORDER:
    a = bm.get(m)
    if not a:
        continue
    cc = [c for c in a.get("clamp_calls") or [] if c]
    bt = a.get("binds_total") or 0
    rate = (bt / sum(cc) * 100) if cc else None
    print("%-18s vals %s | per-seed binds %s | clamp calls %s | binds %d%s | wall %s" % (
        m, ["%.4f" % v for v in a["vals"]], a["binds"], cc, bt,
        (" (%.3f%% of calls)" % rate) if rate is not None else "", a["wall"]))
print()
# the 2x2 interaction
def mean(m):
    return bm[m]["mean"] if m in bm else None

e, ec = mean("e4m3_k4"), mean("e4m3_k4_clamp")
f, fc = mean("fp4_k4_clamp"), mean("fp4_k4_noclamp")
if e and ec:
    print("clamp effect within E4M3: %+.4f (%.3f%%)" % (ec - e, 100 * (ec / e - 1)))
if f and fc:
    print("clamp effect within E2M1: %+.4f  (from divergence to %.4f)" % (f - fc, f))
if e and fc:
    print("format difference at K=4 without clamp: %+.4f (E2M1 diverges, so not a loss difference)" % (-(fc - e)))
if ec and f:
    print("format difference at K=4 with clamp: E2M1 %+.4f vs E4M3 (%.3f%%)" % (f - ec, 100 * (f / ec - 1)))
print()
# wall-clock cost of the clamp
def wmean(m):
    return st.mean([w for w in bm[m]["wall"] if w]) if m in bm else None

for a_, b_ in (("e4m3_k4", "e4m3_k4_clamp"), ("bf16", "fp4_k4_clamp"), ("bf16", "e4m3_k4_clamp"),
               ("ns32", "bf16")):
    if wmean(a_) and wmean(b_):
        print("wall %-16s -> %-16s %6.1f s -> %6.1f s  (%+.1f%%)"
              % (a_, b_, wmean(a_), wmean(b_), 100 * (wmean(b_) / wmean(a_) - 1)))
print()
print("divergence steps:", {m: bm[m]["div_steps"] for m in ORDER if m in bm and bm[m]["div_steps"]})
print()

if "--tex" in sys.argv:
    print("% Appendix K table body")
    for m in ORDER:
        a = bm.get(m)
        if not a:
            continue
        vals = a["vals"]
        if a["n_diverged"]:
            loss = " / ".join("%.3f" % v for v in vals[:3])
            sd = "--"
            pen = "--"
            div = "%d of %d" % (a["n_diverged"], a["n"])
        else:
            loss = "%.4f" % a["mean"]
            sd = "%.4f" % a["sd"]
            pen = "$+%.4f$" % a["penalty_vs_ns32"]
            div = "0"
        print("%s & %d & %s & %s & %s & %s & %.0f\\,s \\\\" % (
            NAME[m], a["n"], loss, sd, pen, div, st.mean([w for w in a["wall"] if w])))
