"""make_fig.py -- the two figures of paper 0 v3, drawn from results/*.json.

fig_online.pdf : five streams per model, CE per 32-token chunk across a live stream
                 (healthy -> injected damage -> domain switch).  Thin lines are the
                 individual streams, thick lines the mean over streams.
fig_ledger.pdf : reachable fraction in_topk(k) vs measured recovery (pilot01/02/03),
                 with the pooled law.
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
V3 = os.path.join(RES, "v3")
FIG = os.path.join(HERE, "paper", "figures")
os.makedirs(FIG, exist_ok=True)
P1 = json.load(open(os.path.join(RES, "pilot01_bio.json")))
P2 = json.load(open(os.path.join(RES, "pilot02_bio.json")))
P3 = json.load(open(os.path.join(RES, "pilot03_bio.json")))

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
                     "figure.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})


def load_streams(prefix):
    out = []
    for fn in sorted(glob.glob(os.path.join(V3, prefix + "*.json"))):
        d = json.load(open(fn))
        out.append(d)
    return out


def online_panel(ax, streams, arms, title, log=False):
    """Mean CE per chunk over streams, plus thin lines for each stream."""
    colors = {"healthy": "0.55", "raw": "C3", "heal": "C0", "heal_flush": "C2",
              "cusum": "C1", "cusum_flush": "C4", "raw_nocache": "C7",
              "raw_flush": "C5"}
    labels = {"healthy": "healthy reference", "raw": "no healing",
              "heal": "setpoints + pain$\\wedge$benefit",
              "heal_flush": "setpoints + gate + cache flush",
              "cusum": "setpoints + CUSUM$\\wedge$benefit",
              "cusum_flush": "setpoints + CUSUM + flush",
              "raw_nocache": "no healing, no cache"}
    curves = {}
    inj = sw = None
    for s in streams:
        for arm in arms:
            runs = s["arms"].get(arm, [])
            for r in runs:
                rows = r["rows"]
                t = [x["t"] for x in rows]
                ce = [x["ce"] for x in rows]
                curves.setdefault(arm, []).append((t, ce))
        inj = s["cfg"]["pre"] // s["cfg"]["chunk"]
        sw = (s["cfg"]["pre"] + s["cfg"]["n_healthy"] + s["cfg"]["n_dam"]) // s["cfg"]["chunk"]
    for arm in arms:
        arrs = curves.get(arm, [])
        if not arrs:
            continue
        T = min(len(a[1]) for a in arrs)
        M = np.array([a[1][:T] for a in arrs])
        t = np.arange(T) - inj
        for i in range(M.shape[0]):
            ax.plot(t, M[i], color=colors.get(arm, "C0"), lw=0.4, alpha=0.35)
        ax.plot(t, M.mean(0), color=colors.get(arm, "C0"), lw=1.4, label=labels.get(arm, arm))
    ax.axvline(0, color="k", ls="--", lw=0.7)
    ax.axvline(sw - inj, color="0.45", ls=":", lw=0.7)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("chunk (32 tokens) relative to the injection")
    ax.set_ylabel("cross-entropy (nats/token)")
    ax.set_title(title, fontsize=8)
    ax.grid(alpha=0.25, lw=0.4)
    return inj, sw


def fig_online():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    d6 = load_streams("E21_distilgpt2_cat_s")
    online_panel(axes[0], [x for x in d6 if "arms" in x],
                 ["healthy", "raw", "heal", "heal_flush"],
                 "(a) distilgpt2, 6 layers (5 streams)")
    axes[0].set_ylim(2.6, 11.5)
    axes[0].legend(fontsize=5.6, frameon=False, loc="upper center",
                   bbox_to_anchor=(0.5, -0.28), ncol=2)

    d30 = load_streams("E21_smollm2_cat_s")
    # the smollm2 arms were run one per process: rebind the single-arm files
    by_stream = {}
    for x in d30:
        if "arms" not in x:
            continue
        si = x["streams"][0]["idx"] if x.get("streams") else None
        by_stream.setdefault(si, {"cfg": x["cfg"], "arms": {}})
        for k, v in x["arms"].items():
            by_stream[si]["arms"].setdefault(k, []).extend(v)
    online_panel(axes[1], list(by_stream.values()),
                 ["healthy", "raw", "heal_flush"],
                 "(b) SmolLM2-135M, 30 layers (log scale)", log=True)
    axes[1].legend(fontsize=5.6, frameon=False, loc="upper center",
                   bbox_to_anchor=(0.5, -0.28), ncol=2)
    fig.savefig(os.path.join(FIG, "fig_online.pdf"))
    fig.savefig(os.path.join(FIG, "fig_online.png"), dpi=300)
    print("wrote fig_online")


def fig_ledger():
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    pts = {"circle": [], "triangle": [], "square": []}
    for comp, rows in P1["E2"].items():
        for r in rows:
            it = {int(k): v for k, v in r["acct"]["in_topk"].items()}
            for K, hv in r["heals"]["subspace"].items():
                K = int(K)
                if K in it and hv["rec"] is not None:
                    pts["circle"].append((it[K], float(hv["rec"])))
    for r in P2["E10"]["rows"]:
        for it in r["items"]:
            if it["mode"] == "int8" and it.get("kind", "layer") == "layer":
                rec = it["rec"]
                if rec is not None:
                    pts["triangle"].append((np.nan, rec))
    for r in P3["E18"]["rows"]:
        for it in r["items"]:
            if it["rec"] is not None:
                pts["square"].append((r["in_topk"][str(it["K"])], it["rec"]))
    xs = [p[0] for p in pts["circle"]]
    ys = [p[1] for p in pts["circle"]]
    ax.scatter(xs, ys, s=7, facecolors="none", edgecolors="C0", lw=0.5, label="synthetic wounds")
    sq = [p for p in pts["square"] if p[0] > 1e-4]
    ax.scatter([p[0] for p in sq], [p[1] for p in sq], s=9, marker="s",
               facecolors="none", edgecolors="C2", lw=0.6, label="held-out wounds")
    tri = [p for p in pts["triangle"]]
    if tri:
        it256 = None
        for comp, rows in P1["E2"].items():
            for r in rows:
                it256 = r["acct"]["in_topk"].get("256", it256)
        ax.scatter([it256] * len(tri), [p[1] for p in tri], s=9, marker="^",
                   facecolors="none", edgecolors="C3", lw=0.6, label="int8 pipeline")
    g = np.linspace(1e-3, 1.0, 200)
    law = P2["E13"]["law"]
    ax.plot(g, np.clip(law["a"] * g ** law["b"], 0, 1.2), color="k", lw=0.8,
            label="pooled law")
    ax.set_xscale("log")
    ax.set_xlabel("reachable wound energy $\\mathrm{in\\_topk}(k)$")
    ax.set_ylabel("measured recovery")
    ax.set_xlim(1e-3, 1.2)
    ax.set_ylim(-0.25, 1.15)
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(fontsize=5.4, frameon=False, loc="lower right")
    fig.savefig(os.path.join(FIG, "fig_ledger.pdf"))
    fig.savefig(os.path.join(FIG, "fig_ledger.png"), dpi=300)
    print("wrote fig_ledger")


if __name__ == "__main__":
    fig_online()
    fig_ledger()
