"""Analysis of the drift-guard grid: mean/std/CI per cell, retention on the
clean stream, defence rate under corruption, and paired tests against no-guard.
Writes results_drift_v2_summary.json."""
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(HERE, "results_drift_v2.json")))
out = {}
for key, ent in res.items():
    runs = sorted(ent["runs"], key=lambda r: r["seed"])
    sc = np.array([r["score"] for r in runs], float)
    rb = np.array([r.get("rollbacks", 0) or 0 for r in runs], float)
    n = len(sc)
    if n < 2:
        continue
    t = stats.t.ppf(0.975, n - 1)
    out[key] = dict(n=n, mean=float(sc.mean()), std=float(sc.std(ddof=1)),
                    ci95=float(t * sc.std(ddof=1) / np.sqrt(n)),
                    rb_mean=float(rb.mean()), seeds=[r["seed"] for r in runs],
                    scores=[round(float(x), 4) for x in sc])
# retention and defence, paired on seeds
for key in list(out):
    dom, g, noise, sw = key.split("|")
    if sw != "switch0":
        continue
    base = f"{dom}|none|{noise}|{sw}"
    if base not in out or out[base]["seeds"] != out[key]["seeds"]:
        continue
    a = np.array(out[key]["scores"])
    b = np.array(out[base]["scores"])
    tt = stats.ttest_rel(a, b)
    out[key].update(vs_none_mean=float((a - b).mean()),
                    t=float(tt.statistic), p=float(tt.pvalue),
                    undamaged=float(np.mean([x["score"] for x in res[base]["runs"] if x["seed"] in out[key]["seeds"]])))
# clean-stream retention relative to no-guard
clean = {}
for key, rec in out.items():
    dom, g, noise, sw = key.split("|")
    if sw != "switch0":
        continue
    if noise == "noise0.0":
        ref = out.get(f"{dom}|none|{noise}|{sw}")
        if ref:
            clean.setdefault(dom, {})[g] = dict(
                mean=rec["mean"], rel=rec["mean"] / ref["mean"],
                rb=rec["rb_mean"], n=rec["n"])
out["_retention_clean"] = clean
json.dump(out, open(os.path.join(HERE, "results_drift_v2_summary.json"), "w"), indent=1)

rows = {}
for key, rec in sorted(out.items()):
    if key.startswith("_"):
        continue
    dom, g, noise, sw = key.split("|")
    rows.setdefault((dom, sw), {}).setdefault(g, {})[noise] = rec
for (dom, sw), gd in rows.items():
    print("==", dom, sw)
    for g, ns in gd.items():
        cells = "  ".join("%s %.4f(rb%.1f)" % (k.replace("noise", ""), v["mean"], v["rb_mean"])
                          for k, v in sorted(ns.items()))
        print("  %-7s %s" % (g, cells))
