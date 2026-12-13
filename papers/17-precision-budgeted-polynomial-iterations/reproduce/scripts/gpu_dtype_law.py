#!/usr/bin/env python3
"""Table 42 of Appendix K: the GPU orbit in real CUDA dtypes against the two-term law.

The CUDA session stored the measured error of eleven representative cells (the
transcribed summary) but computed its `pred` column with the format's significand
count as the exponent of u (bf16 -> 2^-8, fp16 -> 2^-11, E2M1 -> 2^-2) and without
E_K.  This script recomputes the prediction the way the paper defines it,

    predicted = E_K + c u Sbar(K),   u = 2^-p,  p = index of Table 2,

with the design of pilot7 (greedy minimax quintic, cushion 0.02, safety 1.01) and
c = 0.142, and writes ``gpu_dtype_law.json`` beside this file.

Usage
    python3 gpu_dtype_law.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pilot7_pert_aware_design import pe_coeffs, stats  # noqa: E402

C = 0.142
# Table 2: hardware significand -> kernel index p (q_p keeps p-1 bits, u = 2^-p)
INDEX = {"fp32": 25, "bf16": 9, "fp16": 12, "e4m3": 5, "e5m2": 4, "fp4": 3}

def _locate(name):
    for cand in (name, os.path.join("..", "results", name), os.path.join("..", "data", name)):
        path = os.path.normpath(os.path.join(HERE, cand))
        if os.path.exists(path):
            return path
    raise FileNotFoundError(name)


rows = json.load(open(_locate("gpu_results_transcribed.json")))["e3"]["rows"]
cache = {}
out = {"rows": [], "c": C, "index": INDEX}

for r in rows:
    ell, K = r["ell"], r["K"]
    if (ell, K) not in cache:
        co, _win = pe_coeffs(ell, K, 0.02, 1.01)
        cache[(ell, K)] = stats(co, np.logspace(np.log10(ell), 0, 400), K)
    EK, S, _ = cache[(ell, K)]
    p = INDEX[r["fmt"]]
    u = 2.0 ** -p
    pred = EK + C * u * S
    out["rows"].append(dict(fmt=r["fmt"], p=p, K=K, ell=ell, u=u, EK=EK, Sbar=S,
                            measured=r["err"], predicted=pred,
                            predicted_over_measured=pred / r["err"],
                            diverged=bool(r.get("diverged", False))))

b = [r for r in out["rows"] if r["fmt"] in ("bf16", "fp16")]
f = [r for r in out["rows"] if r["fmt"] in ("e4m3", "e5m2", "fp4")
     and not r["diverged"] and r["measured"] < 1.5]
out["summary"] = dict(
    binary_min=min(r["predicted_over_measured"] for r in b),
    binary_max=max(r["predicted_over_measured"] for r in b),
    fp8_min=min(r["predicted_over_measured"] for r in f),
    fp8_max=max(r["predicted_over_measured"] for r in f),
    note="Table 42 of Appendix K; the ratio quoted in the text is predicted/measured",
)

OUT_DIR = HERE if os.path.exists(os.path.join(HERE, "gpu_results_transcribed.json")) \
    else os.path.normpath(os.path.join(HERE, "..", "results"))
path = os.path.join(OUT_DIR, "gpu_dtype_law.json")
with open(path, "w") as fh:
    json.dump(out, fh, indent=1, sort_keys=True)
for r in out["rows"]:
    print("%-6s p=%2d K=%d ell=%g  measured %.4g  predicted %.4g  pred/meas %.3f"
          % (r["fmt"], r["p"], r["K"], r["ell"], r["measured"], r["predicted"],
             r["predicted_over_measured"]))
print(json.dumps(out["summary"], indent=1))
print("wrote", path)
