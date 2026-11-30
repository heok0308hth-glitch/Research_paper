"""Figure 1 (independent re-implementation) and Figure 2 (manuscript Table 27 data)."""
import json, os, numpy as np, matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
FIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")
os.makedirs(FIGS, exist_ok=True)
from kernel import design, sensitivity, logspace_matrix, run_kernel, q

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "axes.formatter.use_mathtext": True,
                     "mathtext.fontset": "cm", "font.size": 8.5, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.edgecolor": "#555555", "xtick.color": "#333333", "ytick.color": "#333333"})
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GRID = "#e6e6e6"

ell, c = 1e-3, 0.142
d7 = design(ell, 7)
S7 = sensitivity(d7, ell)
Sbar7 = np.maximum.accumulate(S7)

def EK(des):
    x = np.geomspace(ell, 1, 20000)
    for (a, b, cc) in des: x = a * x + b * x ** 3 + cc * x ** 5
    return float(np.max(np.abs(x - 1)))

data = {"S": S7.tolist(), "Sbar": Sbar7.tolist(), "floor": {}, "law_ratchet": {}, "law_terminal": {}}
Ks = [5, 6, 7]
for p in [8, 11]:
    fl, lr, lt = [], [], []
    for K in Ks:
        des = design(ell, K)
        S = sensitivity(des, ell)
        errs = []
        for seed in range(6):
            M, P = logspace_matrix(64, ell, np.random.default_rng(200 + seed))
            X = run_kernel(M, des, lambda z: q(z, p))
            errs.append(np.linalg.norm(X - P, 2))
        fl.append([float(np.median(errs)), float(min(errs)), float(max(errs))])
        e = EK(des)
        lr.append(e + c * 2.0 ** -p * float(S.max()))
        lt.append(e + c * 2.0 ** -p * max(1.0, float(S[-1])))
    data["floor"][p], data["law_ratchet"][p], data["law_terminal"][p] = fl, lr, lt
json.dump(data, open("out_fig1.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.35), constrained_layout=True)
t = np.arange(1, 8)
a = ax[0]
a.semilogy(t, S7, "-o", color=C1, lw=1.3, ms=4.5, label=r"$S(t)$ (terminal)")
a.semilogy(t, Sbar7, "--s", color=C2, lw=1.3, ms=4, mfc="white", label=r"$\bar S(t)$ (prefix maximum)")
a.set_xlabel("prefix length $t$"); a.set_ylabel("orbit sensitivity")
a.set_title(r"(a) prefixes of the $K=7$ design, $\ell=10^{-3}$", fontsize=8.5, loc="left")
a.grid(True, which="major", color=GRID, lw=0.5); a.set_axisbelow(True)
a.set_xticks(t); a.legend(frameon=False, fontsize=7.5, loc="lower left")
b = ax[1]
for p, col, mk in [(8, C1, "o"), (11, C3, "^")]:
    fl = np.array(data["floor"][p])
    b.errorbar(Ks, fl[:, 0], yerr=[fl[:, 0] - fl[:, 1], fl[:, 2] - fl[:, 0]], fmt=mk, color=col,
               ms=4.5, lw=1.0, capsize=2, label=f"measured, $p={p}$")
    b.semilogy(Ks, data["law_ratchet"][p], "--", color=col, lw=1.2)
    b.semilogy(Ks, data["law_terminal"][p], ":", color=col, lw=1.2)
    b.annotate(f"$p={p}$", (7.05, data["law_ratchet"][p][-1]), fontsize=7.5, color="#333333", va="center")
b.set_yscale("log"); b.set_xticks(Ks); b.set_xlim(4.7, 7.5)
b.set_xlabel("step count $K$"); b.set_ylabel(r"$\|X_K-UV^\top\|_2$")
b.set_title(r"(b) floor vs. law, $d=64$", fontsize=8.5, loc="left")
b.grid(True, which="major", color=GRID, lw=0.5); b.set_axisbelow(True)
from matplotlib.lines import Line2D
h = [Line2D([], [], color="#555555", marker="o", ls="none", ms=4.5),
     Line2D([], [], color="#555555", ls="--", lw=1.2), Line2D([], [], color="#555555", ls=":", lw=1.2)]
b.legend(h, ["measured (median, range)", r"law with $\bar S(K)$", r"law with $\max\{1,S(K)\}$"], frameon=False, fontsize=7.5, loc="lower left")
fig.savefig(os.path.join(FIGS, "fig_ratchet.pdf"))

# ---- Figure 2: bit budget vs window error, Table 27 of the manuscript (median over 80 matrices)
T = {"E5M2 ($p=4$)": [(12, 7.35e-1), (16, 3.64e-1), (20, 2.49e-1), (24, 2.41e-1), (28, 2.38e-1)],
     "E4M3 ($p=5$)": [(20, 3.13e-1), (25, 1.29e-1), (30, 1.24e-1), (35, 1.25e-1)],
     "$p=8$": [(24, 7.17e-1), (32, 2.96e-1), (40, 2.43e-2), (48, 1.60e-2), (56, 1.62e-2)]}
Kstart = {"E5M2 ($p=4$)": 2, "E4M3 ($p=5$)": 3, "$p=8$": 2}
hyb = [(40, 1.45e-1, "hybrid, E5M2 body"), (44, 7.36e-2, "hybrid, E4M3 body")]
fig, a = plt.subplots(figsize=(4.4, 2.5), constrained_layout=True)
pts = []
for (name, rows), col, mk in zip(T.items(), [C2, C3, C1], ["v", "^", "o"]):
    x, y = zip(*rows); pts += rows
    a.semilogy(x, y, "-" + mk, color=col, lw=1.3, ms=4.5, label=name)
for x, y, lab in hyb:
    a.semilogy([x], [y], "D", color=C4, ms=5, mec="#7a5300", mew=0.6)
    pts.append((x, y))
a.annotate("hybrids, $K=6$", (45.5, 1.05e-1), fontsize=7, color="#333333")
pts = sorted(pts)
fx, fy, best = [], [], np.inf
for x, y in pts:
    if y < best: best = y; fx.append(x); fy.append(y)
a.step(fx, fy, where="post", color="#9a9a9a", lw=0.9, zorder=0, label="frontier of measured points")
a.annotate("E4M3, $K=4$", (25, 1.29e-1), xytext=(12.5, 1.55e-1), fontsize=7, color="#333333",
           arrowprops=dict(arrowstyle="-", lw=0.5, color="#777777"))
a.annotate("$p=8$, $K=4$", (40, 2.43e-2), xytext=(43.5, 4.0e-2), fontsize=7, color="#333333",
           arrowprops=dict(arrowstyle="-", lw=0.5, color="#777777"))
a.set_xlabel(r"budget $\sum_t p_t$ (input cast + one width per step)")
a.set_ylabel("window error (median)")
a.grid(True, which="major", color=GRID, lw=0.5); a.set_axisbelow(True)
a.legend(frameon=False, fontsize=7, loc="lower left")
import matplotlib.ticker as mt
a.yaxis.set_minor_formatter(mt.NullFormatter()); a.set_ylim(1e-2, 1.0)
fig.savefig(os.path.join(FIGS, "fig_budget.pdf"))
print(json.dumps({k: data[k] for k in ["floor", "law_ratchet", "law_terminal"]}, indent=1))
