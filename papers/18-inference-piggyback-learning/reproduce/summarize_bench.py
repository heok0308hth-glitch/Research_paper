"""Turn the raw C-benchmark dumps into the numbers the paper cites.

results_bench.json holds, for every grid point, the measured wall clock ratio of
each variant to the inference-only head pass, the FLOP-model ratio of the same
configuration, and the measured/model factor.  The paper reads only this file.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FAST = os.path.join(HERE, "results_bench_fast.json")
LIBM = os.path.join(HERE, "results_bench_libm.json")
OUT = os.path.join(HERE, "results_bench.json")


def model_ratio(r):
    k, T, d, V = r["k"], r["T"], r["d"], r["V"]
    base = 2.0 * T * d * V + 3.0 * T * V
    ghost = 4.0 * k * d * V + 8.0 * k * T * V
    return 1.0 + ghost / base


def model_dense(r):
    k, T, d, V = r["k"], r["T"], r["d"], r["V"]
    base = 2.0 * T * d * V + 3.0 * T * V
    ghost = 2.0 * k * T * d * V + 8.0 * k * T * V
    return 1.0 + ghost / base


fast = json.load(open(FAST))
libm = json.load(open(LIBM))
out = dict(rows=[])
for r in fast["energy"]:
    rec = dict(d=r["d"], V=r["V"], k=r["k"], T=r["T"],
               t_inf_ms=r["t_inf_ms"], t_fused_ms=r["t_fused_ms"],
               t_unfused_ms=r["t_unfused_ms"], t_dense_ms=r["t_dense_ms"],
               r_fused=r["r_fused"], r_unfused=r["r_unfused"], r_dense=r["r_dense"],
               model_fused=model_ratio(r), model_dense=model_dense(r),
               err=r["max_abs_err"])
    rec["measured_over_model"] = rec["r_fused"] / rec["model_fused"]
    out["rows"].append(rec)

# the libm-exp build is the same kernel with a correctly rounded exponential
libm_map = {(r["d"], r["V"], r["k"], r["T"]): r for r in libm["energy"]}
out["libm_vs_fast"] = []
for r in fast["energy"]:
    l = libm_map.get((r["d"], r["V"], r["k"], r["T"]))
    if l:
        out["libm_vs_fast"].append(dict(d=r["d"], V=r["V"], k=r["k"], T=r["T"],
                                        fast_ms=r["t_fused_ms"], libm_ms=l["t_fused_ms"],
                                        ratio=l["t_fused_ms"] / r["t_fused_ms"]))

m = np.array([r["measured_over_model"] for r in out["rows"]])
out["summary"] = dict(median_measured_over_model=float(np.median(m)),
                      min_measured_over_model=float(m.min()),
                      max_measured_over_model=float(m.max()),
                      max_err=float(max(r["err"] for r in out["rows"])),
                      n_points=len(out["rows"]))
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps(out["summary"], indent=1))
for r in out["rows"]:
    print("d=%3d V=%5d k=%2d T=%3d  inf %8.1f  fused %8.1f (%5.2fx, model %5.2fx)  err %.1e" %
          (r["d"], r["V"], r["k"], r["T"], r["t_inf_ms"], r["t_fused_ms"], r["r_fused"],
           r["model_fused"], r["err"]))
