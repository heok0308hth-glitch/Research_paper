"""Figures for the paper: learning curves, the vision probe sweep, id-ood fronts."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "figures")

LEARN = json.load(open(os.path.join(HERE, "results_learn.json")))
SUM = json.load(open(os.path.join(HERE, "results_summary.json")))
VIS = json.load(open(os.path.join(HERE, "results_vision.json")))
OOD = json.load(open(os.path.join(HERE, "results_ood.json")))

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def curves():
    doms = [("vision", "Vision (accuracy, higher better)"),
            ("llm", "LLM (accuracy, higher better)"),
            ("diffusion", "Diffusion (MMD, lower better)"),
            ("speech", "Speech (accuracy, higher better)")]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 2.9))
    for ax, (dm, title) in zip(axes, doms):
        for m, lab, col in [("pig2", "ghost 2-point (ours)", "C0"),
                            ("pig1", "1-point + control variate", "C1"),
                            ("socket_bp", "socket backprop (ceiling)", "C2")]:
            runs = LEARN[dm][m]["runs"]
            st = np.array([e["step"] for e in runs[0]["hist"]], float)
            sc = np.array([[e["score"] for e in r["hist"]] for r in runs], float)
            mu = sc.mean(0)
            sd = sc.std(0, ddof=1) / np.sqrt(len(sc)) * 2.45
            ax.plot(st, mu, color=col, lw=1.5 if m == "pig2" else 1.1,
                    ls="-" if m == "pig2" else "--", label=lab)
            ax.fill_between(st, mu - sd, mu + sd, color=col, alpha=0.16, lw=0)
        base = SUM[dm]["noadapt"]["mean"]
        ax.axhline(base, color="0.45", lw=0.9, ls=":", label="no adaptation")
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("user requests (= learning steps)", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=0.22, lw=0.5)
        ax.set_xlim(0, 2000)
    axes[0].set_ylabel("score", fontsize=8)
    axes[0].legend(fontsize=6.6, frameon=False, loc="lower right")
    fig.tight_layout()
    p = os.path.join(OUT, "curves.png")
    fig.savefig(p, dpi=200)
    print("saved", p)


def vision_sweep():
    tr = VIS["train"]
    order = [("k32", "2-pt", 65), ("k64", "2-pt", 129), ("k128", "2-pt", 257),
             ("k256", "2-pt", 513)]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.9))
    ax = axes[0]
    xs, mu, sd = [], [], []
    for k, lab, rows in order:
        sc = [r["score"] for r in tr[k]["runs"]]
        xs.append(rows)
        mu.append(np.mean(sc))
        sd.append(np.std(sc, ddof=1) / np.sqrt(len(sc)) * 2.45)
    ax.errorbar(xs, mu, yerr=sd, marker="o", color="C0", lw=1.4, capsize=3,
                label="2-point ghost")
    one = [(tr["k64one"], 65), (tr["k128one"], 129)]
    ax.errorbar([o[1] for o in one], [np.mean([r["score"] for r in o[0]["runs"]]) for o in one],
                yerr=[np.std([r["score"] for r in o[0]["runs"]], ddof=1)
                      / np.sqrt(len(o[0]["runs"])) * 2.45 for o in one],
                marker="s", color="C1", lw=1.1, ls="--", capsize=3,
                label="1-point, same rows")
    ax.axhline(SUM["vision"]["socket_bp"]["mean"], color="C2", lw=1.1, ls="--",
               label="socket BP (ceiling)")
    ax.fill_between([50, 600], SUM["vision"]["socket_bp"]["mean"] -
                    SUM["vision"]["socket_bp"]["ci95"],
                    SUM["vision"]["socket_bp"]["mean"] +
                    SUM["vision"]["socket_bp"]["ci95"], color="C2", alpha=0.12, lw=0)
    ax.axhline(SUM["vision"]["noadapt"]["mean"], color="0.45", lw=0.9, ls=":",
               label="no adaptation")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([65, 129, 257, 513])
    ax.set_xticklabels(["65", "129", "257", "513"])
    ax.set_xlim(50, 620)
    ax.set_xlabel("ghost rows per request", fontsize=8)
    ax.set_ylabel("accuracy after 2000 requests", fontsize=8)
    ax.set_title("Vision: the gap to the ceiling is probe count", fontsize=8.5)
    ax.grid(alpha=0.22, lw=0.5)
    ax.legend(fontsize=6.0, frameon=False, loc="lower center", ncol=2,
              columnspacing=0.8, handlelength=1.4, borderaxespad=0.2)

    ax = axes[1]
    c = VIS["cos"]
    ks = [32, 64, 128, 256]
    ax.plot(ks, [c[f"k{k}_rad"] for k in ks], marker="o", color="C0", lw=1.3,
            label="independent Rademacher")
    ax.plot(ks, [c[f"k{k}_orth"] for k in ks], marker="^", color="C3", lw=1.1,
            ls="--", label="orthogonal frame")
    P = 1024
    ax.plot(ks, [1 / np.sqrt(1 + (P - 1) / (k * 6)) for k in ks], color="0.3",
            lw=0.9, ls=":", label=r"$1/\sqrt{1+(P-1)/(k\,n)}$, $P=1024$")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("probes per request $k$", fontsize=8)
    ax.set_ylabel(r"cos$(\hat g, g)$", fontsize=8)
    ax.set_title("Direction quality vs probe count", fontsize=8.5)
    ax.grid(alpha=0.22, lw=0.5)
    ax.legend(fontsize=6.4, frameon=False, loc="upper left")
    fig.tight_layout()
    p = os.path.join(OUT, "vision_sweep.png")
    fig.savefig(p, dpi=200)
    print("saved", p)


def pareto():
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0))
    for ax, dm, xl, yl, ttl in [
            (axes[0], "vision", "in-distribution accuracy", "OOD accuracy", "Vision (style shift)"),
            (axes[1], "llm", "in-distribution accuracy", "OOD accuracy", "LLM (unseen permutation)")]:
        base = SUM[dm]["noadapt"]
        ax.axhline(base["ood_mean"], color="0.5", lw=0.9, ls=":")
        ax.axvline(base["mean"], color="0.5", lw=0.9, ls=":")
        for var, ent in OOD[dm].items():
            sc = np.array([r["score"] for r in ent["runs"]])
            od = np.array([r["ood"] for r in ent["runs"]])
            ax.scatter(sc.mean(), od.mean(), s=16 if var != "none" else 42,
                       color="C3" if var == "none" else "C0",
                       marker="D" if var == "none" else "o", zorder=3)
            ax.annotate(var, (sc.mean(), od.mean()), textcoords="offset points",
                        xytext=(4, 3), fontsize=6)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.set_title(ttl, fontsize=8.5)
        ax.grid(alpha=0.22, lw=0.5)
    axes[0].text(0.97, 0.60, "dotted lines: no adaptation",
                 transform=axes[0].transAxes, fontsize=6.2, ha="right", color="0.4")
    fig.tight_layout()
    p = os.path.join(OUT, "pareto.png")
    fig.savefig(p, dpi=200)
    print("saved", p)


if __name__ == "__main__":
    curves()
    vision_sweep()
    pareto()
