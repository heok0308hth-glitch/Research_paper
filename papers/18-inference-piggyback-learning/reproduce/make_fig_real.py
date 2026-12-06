"""Figure 5: the real-model run of Section 5.13 (distilgpt2 on source code)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
d = json.load(open(os.path.join(HERE, "results_real.json")))
runs = d["runs"]
base = [r for r in runs if r["method"] == "bp"][0]["target_ce"][0]

fig, ax = plt.subplots(1, 2, figsize=(11.0, 3.5), gridspec_kw={"width_ratios": [1.35, 1.0]})

colors = {"zoa": "#1f77b4", "bp": "#2ca02c"}
labels = {"zoa": "IP-ZOA $k=32$ (ours)", "bp": "socket BP (ceiling)"}
for method in ["bp", "zoa"]:
    rs = [r for r in runs if r["method"] == method and r["k"] == 32 and r.get("tag") == "main"]
    curves = []
    for r in rs:
        tr = r["trace"] + [[r["nreq"], r["target_ce"][1], r["target_acc"][1]]]
        curves.append([r["target_ce"][0]] + [c[1] for c in tr])
    xs = [0] + [c[0] for c in (rs[0]["trace"] + [[rs[0]["nreq"], 0, 0]])]
    m = np.mean(curves, 0)
    for c in curves:
        ax[0].plot(xs, c, color=colors[method], lw=0.8, alpha=0.45)
    ax[0].plot(xs, m, color=colors[method], lw=2.0,
               label=labels[method] if method == "zoa" else labels[method])
    ax[0].fill_between(xs, m - np.std(curves, 0), m + np.std(curves, 0), color=colors[method], alpha=0.12)
ax[0].axhline(base, color="k", ls=":", lw=1.2, label="no adaptation")
ax[0].set_xlabel("requests served (learning steps)")
ax[0].set_ylabel("held-out next-token CE (nats)")
ax[0].set_title("distilgpt2 on CPython source: the estimator on real hidden states", fontsize=9)
ax[0].legend(fontsize=7, frameon=False)
ax[0].grid(alpha=0.3)

cos = [r for r in runs if r["method"] == "cosine"][0]
per = cos["per_request"]
ax[1].axhline(cos["prediction"], color="crimson", ls="--", lw=1.4,
              label="Proposition 2: %.3f" % cos["prediction"])
ax[1].scatter(np.arange(1, len(per) + 1), per, s=26, color="#1f77b4", zorder=3)
ax[1].axhline(cos["cos_mean"], color="#1f77b4", lw=1.4,
              label="measured mean: %.3f" % cos["cos_mean"])
ax[1].set_xlabel("request")
ax[1].set_ylabel(r"$\cos(\hat g, \nabla\mathcal{L})$")
ax[1].set_ylim(0, 0.35)
ax[1].set_title(r"direction cosine at $P=1024$, $k=32$", fontsize=9)
ax[1].legend(fontsize=7, frameon=False)
ax[1].grid(alpha=0.3)

fig.tight_layout()
out = os.path.join(ROOT, "figures", "real_model.png")
fig.savefig(out, dpi=170)
print("wrote", out)
