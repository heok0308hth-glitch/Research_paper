"""Figure 4 of the paper: the C kernel benchmark.

Drawn from results_bench.json (libm expf build), the same run whose rows and
ratios appear in Table 17 and in the text of Section 5.9, so that the figure,
the table and the prose quote one data set.

Left  - wall-clock ratio to inference-only at d=512, V=32000 (T=32), with the
        FLOP-model prediction for the same configuration.
Right - measured fused ratio against the FLOP-model ratio for every grid point.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures", "c_bench.png")

D = json.load(open(os.path.join(HERE, "results_bench.json")))
rows = D["rows"]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)

sel = sorted([r for r in rows if r["d"] == 512 and r["V"] == 32000 and r["T"] == 32],
             key=lambda r: r["k"])
ks = [r["k"] for r in sel]
ax[0].plot(ks, [r["r_fused"] for r in sel], "o-", color="#1f4e79", label="fused (measured)")
ax[0].plot(ks, [r["model_fused"] for r in sel], "o--", color="#1f4e79", alpha=0.55,
           label="fused (FLOP model)")
ax[0].plot(ks, [r["r_unfused"] for r in sel], "s-", color="#c55a11", label="unfused 2-pass (measured)")
kdr = [r["k"] for r in sel if r["t_dense_ms"] > 0]
ax[0].plot(kdr, [r["r_dense"] for r in sel if r["t_dense_ms"] > 0], "^-", color="#7f7f7f",
           label="dense (measured)")
ax[0].set_yscale("log")
ax[0].set_ylim(0.9, 150)
ax[0].set_xticks(ks)
ax[0].set_xlabel("probes per request  k")
ax[0].set_ylabel("head-stage time / inference-only")
ax[0].set_title("d = 512, V = 32000, T = 32")
ax[0].grid(alpha=0.3, which="both")
ax[0].legend(fontsize=8, loc="lower right")

mm = [(r["model_fused"], r["r_fused"]) for r in rows]
ax[1].scatter([a for a, b in mm], [b for a, b in mm], s=26, color="#1f4e79")
lim = [0.9, max(max(a for a, b in mm), max(b for a, b in mm)) * 1.15]
ratio = np.median([b / a for a, b in mm])
ax[1].plot(lim, lim, "k--", lw=1, label="measured = model")
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel("FLOP model: (4kdV + 8kTV) / inference FLOPs + 1")
ax[1].set_ylabel("measured fused ratio")
ax[1].set_title("%d grid points: median measured/model = %.2fx" % (len(mm), ratio))
ax[1].grid(alpha=0.3, which="both")
ax[1].legend(fontsize=8, loc="upper left")

fig.tight_layout()
fig.savefig(OUT)
print("wrote", OUT, "median %.3f" % ratio)
