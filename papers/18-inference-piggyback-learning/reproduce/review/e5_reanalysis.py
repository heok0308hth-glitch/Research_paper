"""Re-analysis of numbers already in the paper's raw records (no new runs).
(a) cosine law vs the chi-refined law on all four domains' k grids (6 repeats -> k_eff = 6k)
(b) 7B 'SPSA cosine': the record stores cos(z, g) of the raw random direction, whose mean
    is zero for any direction; the estimator's cosine is |cos| when the FD sign is right.
(c) Table 9: mean vs median relative error.
"""
import json, math, sys
import numpy as np
from scipy import integrate, stats
R = sys.argv[1]
red = json.load(open(R + "/results_redteam.json"))
b7 = json.load(open(R + "/03_paper18_ipzoa_v2.json"))

def closed(k, P): return 1 / math.sqrt(1 + (P - 1) / k)
def chi_law(k, P, n=6001):
    """E[(1 + (P-1)/S)^-1/2], S ~ chi^2_k -- evaluated in log space.

    The first version integrated `chi2.pdf(s, k)` over a linear grid with quad.  For
    k = 384 the pdf underflows at the nodes quad samples, the integral comes back as
    7e-26 instead of 0.522, so the fixed grid + log density (`lgamma`) below is the
    definition used everywhere: the grid weights are normalised to 1, which removes the
    pdf's own normalising constant and any residual underflow.
    """
    if k <= 0:
        return 1.0
    sd = math.sqrt(2.0 * k)
    lo = max(1e-9, k - 40.0 * sd)
    hi = k + 40.0 * sd + 10.0
    lg_half = (k / 2.0 - 1.0) * math.log(2.0) + math.lgamma(k / 2.0)
    ts, ws, gs = [], [], []
    for i in range(n):
        s = lo + (hi - lo) * i / (n - 1.0)
        if s <= 0:
            continue
        logf = (k / 2.0 - 1.0) * math.log(s) - s / 2.0 - lg_half     # log chi2 pdf
        ws.append(math.exp(logf))
        gs.append((1.0 + (P - 1.0) / s) ** -0.5)
    top = max(ws)
    if top <= 0 or top != top:
        raise ValueError("chi_law: empty grid at k=%s" % (k,))
    ws = [w / top for w in ws]                       # rescaled, still proportional to pdf
    tot = sum(ws)
    return sum(w * gg for w, gg in zip(ws, gs)) / tot

out = {"k_grid": {}, "dim_grid": {}}
Pd = {"vision": 1024, "llm": 1024, "diffusion": 2048, "speech": 1024}
for dm in ["vision", "llm", "diffusion", "speech"]:
    rows = []
    for x in red["stats"][dm]["k_rows"]:
        if x["mode"] != "two": continue
        ke = 6 * x["k"]; P = Pd[dm]
        rows.append(dict(k=x["k"], k_eff=ke, measured=x["cos"], closed=closed(ke, P), chi=chi_law(ke, P)))
    out["k_grid"][dm] = rows
    print(dm, " ".join("k=%d meas %.4f closed %.4f(%+.0f%%) chi %.4f(%+.0f%%)" % (
        r["k"], r["measured"], r["closed"], 100*(r["measured"]/r["closed"]-1), r["chi"], 100*(r["measured"]/r["chi"]-1)) for r in rows))
for dm, rows in red["dim"].items():
    o = []
    for x in rows:
        o.append(dict(P=x["P"], measured=x["cos"], closed=closed(24, x["P"]), chi=chi_law(24, x["P"])))
    out["dim_grid"][dm] = o
    print("dim", dm, " ".join("P=%d %.3f/%.3f/%.3f" % (r["P"], r["measured"], r["closed"], r["chi"]) for r in o))
# (b) 7B
v = np.array([x["joint"] for x in b7["summary"]["cosine"]["mezo_vals"]])
P7 = 114688
absv = np.abs(v)
out["7b"] = dict(raw_mean=float(v.mean()), raw_se=float(v.std(ddof=1)/math.sqrt(len(v))),
                 abs_mean=float(absv.mean()), abs_se=float(absv.std(ddof=1)/math.sqrt(len(v))),
                 pred_abs_halfnormal=math.sqrt(2/(math.pi*P7)), pred_closed_k1=closed(1, P7),
                 pred_closed_k32=closed(32, P7), pred_chi_k32=chi_law(32, P7),
                 sd_random_dir=1/math.sqrt(P7))
print("7B raw mean %.6f (se %.6f) | |cos| mean %.5f (se %.5f) vs sqrt(2/(pi P)) %.5f, 1/sqrt(P) %.5f; k=32 closed %.4f chi %.4f" % (
    out["7b"]["raw_mean"], out["7b"]["raw_se"], out["7b"]["abs_mean"], out["7b"]["abs_se"],
    out["7b"]["pred_abs_halfnormal"], out["7b"]["pred_closed_k1"], out["7b"]["pred_closed_k32"], out["7b"]["pred_chi_k32"]))
# (c) Table 9
out["table9"] = {dm: [dict(eps=r["eps"], mean1=r["err_1pt"], med1=r["med_1pt"], mean2=r["err_2pt"], med2=r["med_2pt"])
                      for r in red["stats"][dm]["eps_rows"]] for dm in Pd}
json.dump(out, open("results/e5_reanalysis.json", "w"), indent=1)
