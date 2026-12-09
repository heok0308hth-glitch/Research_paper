"""Summarise the distilgpt2 k=64 extension (7 seeds) into
work/piggyback-learning/results_k64_7seed.json, comparing with the published
k=32 (3 seeds) and socket-BP (3 seeds) numbers from results_real.json."""
import glob
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
base = json.load(open(os.path.join(HERE, "results_real.json")))
runs = [r for r in base["runs"]
        if r.get("method") == "zoa" and r.get("k") == 64 and r.get("tag") == "main"]
for f in sorted(glob.glob(os.path.join(HERE, "k64_parts", "seed*.json"))):
    d = json.load(open(f))
    for r in d.get("runs", []):
        if r.get("k") == 64 and r.get("method") == "zoa":
            runs.append(r)
runs.sort(key=lambda r: r["seed"])
k32 = [r for r in base["runs"] if r.get("method") == "zoa" and r.get("k") == 32 and r.get("tag") == "main"]
bp = [r for r in base["runs"] if r.get("method") == "bp" and r.get("tag") == "main"]


def st(v):
    v = np.array(v, float)
    n = len(v)
    t = stats.t.ppf(0.975, n - 1) if n > 1 else 0
    return dict(n=n, mean=float(v.mean()),
                std=float(v.std(ddof=1)) if n > 1 else 0.0,
                ci95=float(t * v.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                seeds=[round(float(x), 4) for x in v])


out = dict(meta=base["meta"],
           note=("distilgpt2 IP-ZOA k=64: identical driver and protocol to "
                 "exp12_real_gpt2.py (300 requests, lr 3e-3, eps 1e-2, two-point). "
                 "The paper reports k=64 with 2 seeds; this extends it to seeds 0-6."),
           k64=dict(ce=st([r["target_ce"][1] for r in runs]),
                    acc=st([r["target_acc"][1] for r in runs]),
                    base_ce=st([r["base_ce"][1] for r in runs]),
                    runs=[dict(seed=r["seed"], ce=r["target_ce"][1], acc=r["target_acc"][1],
                               base_ce=r["base_ce"][1], m_fro=r["m_fro"],
                               seconds=r.get("seconds")) for r in runs]),
           k32=dict(ce=st([r["target_ce"][1] for r in k32]),
                    acc=st([r["target_acc"][1] for r in k32]),
                    base_ce=st([r["base_ce"][1] for r in k32]),
                    runs=[dict(seed=r["seed"], ce=r["target_ce"][1], acc=r["target_acc"][1])
                          for r in k32]),
           bp=dict(ce=st([r["target_ce"][1] for r in bp]),
                   acc=st([r["target_acc"][1] for r in bp]),
                   runs=[dict(seed=r["seed"], ce=r["target_ce"][1]) for r in bp]))
sh = sorted(set(r["seed"] for r in runs) & set(r["seed"] for r in k32))
d64 = np.array([[r for r in runs if r["seed"] == s][0]["target_ce"][1] for s in sh])
d32 = np.array([[r for r in k32 if r["seed"] == s][0]["target_ce"][1] for s in sh])
tt = stats.ttest_rel(d64, d32)
out["paired_k64_vs_k32"] = dict(seeds=sh, k64=[round(float(x), 4) for x in d64],
                                k32=[round(float(x), 4) for x in d32],
                                delta=[round(float(a - b), 4) for a, b in zip(d64, d32)],
                                mean_delta=float((d64 - d32).mean()),
                                t=float(tt.statistic), p=float(tt.pvalue))
base_ce = runs[0]["target_ce"][0]
for tag in ["k64", "k32"]:
    out[tag]["recovery_vs_socket_bp"] = float(
        (base_ce - out[tag]["ce"]["mean"]) / (base_ce - out["bp"]["ce"]["mean"]))
json.dump(out, open(os.path.join(HERE, "..", "results_k64_7seed.json"), "w"), indent=1)
print("k64 ce %.3f +- %.3f (ci95 %.3f, n=%d)" % (out["k64"]["ce"]["mean"],
      out["k64"]["ce"]["std"], out["k64"]["ce"]["ci95"], out["k64"]["ce"]["n"]))
print("k32 ce %.3f +- %.3f (n=%d)   bp %.3f" % (out["k32"]["ce"]["mean"],
      out["k32"]["ce"]["std"], out["k32"]["ce"]["n"], out["bp"]["ce"]["mean"]))
print("paired", out["paired_k64_vs_k32"])
print("recovery k64 %.3f  k32 %.3f" % (out["k64"]["recovery_vs_socket_bp"],
                                       out["k32"]["recovery_vs_socket_bp"]))
