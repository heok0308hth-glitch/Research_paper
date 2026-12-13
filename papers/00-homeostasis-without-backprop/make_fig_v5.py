"""make_fig_v5.py -- the two figures of paper 0 v5, drawn from the raw results.

The v3/v4 copy of this script plotted the chunk axis as ``arange(T) - pre//chunk``,
but the recorded chunk index ``t`` already counts from the start of the stream, so
the first recorded row sits at ``pre//chunk`` and every curve was shifted left by
that many chunks (6 on the 6-layer model, 24 on the 30-layer one); only the
injection line, computed from the same wrong offset, happened to land correctly.
Here the axis is ``t - inj_c`` with ``inj_c = (pre + n_healthy)//chunk`` from the
same raw rows, and the two marker positions are checked against the CE jump.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "paper", "figs")
os.makedirs(FIG, exist_ok=True)
P1 = json.load(open(os.path.join(RES, "pilot01_bio.json")))
P2 = json.load(open(os.path.join(RES, "pilot02_bio.json")))
P3 = json.load(open(os.path.join(RES, "pilot03_bio.json")))
P4 = json.load(open(os.path.join(RES, "pilot04_bio.json")))

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
                     "figure.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})

COL = {"healthy": "0.55", "raw": "C3", "heal": "C0", "heal_flush": "C2",
       "cusum": "C1", "cusum_flush": "C4", "raw_nocache": "C7", "raw_flush": "C5"}
LAB = {"healthy": "healthy reference", "raw": "no healing",
       "heal": "setpoints + pain$\\wedge$benefit",
       "heal_flush": "setpoints + gate + cache flush",
       "cusum": "setpoints + CUSUM$\\wedge$benefit",
       "cusum_flush": "setpoints + CUSUM + flush",
       "raw_nocache": "no healing, no cache"}


def panel(ax, key, arms, title, log=False, ylim=None):
    d = P4[key]
    cfg = d["cfg"]
    chunk = cfg["chunk"]
    pre_c = cfg["pre"] // chunk
    inj_c = (cfg["pre"] + cfg["n_healthy"]) // chunk
    sw_c = (cfg["pre"] + cfg["n_healthy"] + cfg["n_dam"]) // chunk
    curves = {}
    for arm in arms:
        for r in d["arms"].get(arm, []):
            rows = r["rows"]
            t = [x["t"] - inj_c for x in rows]
            ce = [x["ce"] for x in rows]
            curves.setdefault(arm, []).append((np.array(t), np.array(ce)))
    for arm in arms:
        arrs = curves.get(arm, [])
        if not arrs:
            continue
        T = min(len(a[1]) for a in arrs)
        M = np.vstack([a[1][:T] for a in arrs])
        t = arrs[0][0][:T]
        for i in range(M.shape[0]):
            ax.plot(t, M[i], color=COL[arm], lw=0.4, alpha=0.32)
        ax.plot(t, M.mean(0), color=COL[arm], lw=1.4, label=LAB[arm])
    ax.axvline(0, color="k", ls="--", lw=0.7)
    ax.axvline(sw_c - inj_c, color="0.45", ls=":", lw=0.7)
    if log:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("chunk (32 tokens), 0 = damage injected")
    ax.set_ylabel("cross-entropy (nats/token)")
    ax.set_title(title, fontsize=8)
    ax.grid(alpha=0.25, lw=0.4)
    # sanity: the largest jump of the unhealed mean should be at x = 0
    a = curves.get("raw", [])
    if a:
        T = min(len(x[1]) for x in a)
        m = np.vstack([x[1][:T] for x in a]).mean(0)
        j = pre_c + int(np.argmax(np.diff(m))) + 1 - inj_c
        print(f"{key}: largest raw jump at chunk {j} (0 = injection); "
              f"switch at {sw_c - inj_c}")
    return inj_c, sw_c


def fig_online():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95))
    panel(axes[0], "E21_distilgpt2_cat", ["healthy", "raw", "heal", "heal_flush"],
          "(a) distilgpt2, 6 layers, 5 streams")
    axes[0].set_ylim(2.8, 12.9)
    axes[0].text(0.6, 12.7, "damage\ninjected", fontsize=6.3, va="top")
    axes[0].text(12.6, 12.7, "text switches\nto Alice", fontsize=6.3, va="top", color="0.35")
    axes[0].legend(fontsize=5.6, frameon=False, loc="upper center",
                   bbox_to_anchor=(0.5, -0.27), ncol=2)
    panel(axes[1], "E21_smollm2_cat", ["healthy", "raw", "heal_flush"],
          "(b) SmolLM2-135M, 30 layers (log scale)", log=True, ylim=(2.3, 70))
    axes[1].text(1.0, 62, "damage\ninjected", fontsize=6.3, va="top")
    axes[1].text(34.0, 62, "text switches\nto Alice", fontsize=6.3, va="top", color="0.35")
    axes[1].legend(fontsize=5.6, frameon=False, loc="upper center",
                   bbox_to_anchor=(0.5, -0.27), ncol=2)
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_online.{ext}"))
    print("wrote fig_online")


def fig_ledger():
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    xs, ys = [], []
    for comp, rows in P1["E2"].items():
        for r in rows:
            it = {int(k): v for k, v in r["acct"]["in_topk"].items()}
            for K, hv in r["heals"]["subspace"].items():
                K = int(K)
                if K in it and hv["rec"] is not None:
                    xs.append(it[K])
                    ys.append(float(hv["rec"]))
    ax.scatter(xs, ys, s=7, facecolors="none", edgecolors="C0", lw=0.5,
               label="synthetic wounds")
    sx, sy = [], []
    for r in P3["E18"]["rows"]:
        for it in r["items"]:
            if it["rec"] is not None:
                sx.append(r["in_topk"][str(it["K"])])
                sy.append(it["rec"])
    keep = [i for i, x in enumerate(sx) if x > 1e-4]
    ax.scatter([sx[i] for i in keep], [sy[i] for i in keep], s=9, marker="s",
               facecolors="none", edgecolors="C2", lw=0.6, label="held-out wounds")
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
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_ledger.{ext}"))
    print("wrote fig_ledger")


if __name__ == "__main__":
    fig_online()
    fig_ledger()
