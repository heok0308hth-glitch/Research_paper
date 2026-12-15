import json, glob, math, sys, os
import numpy as np
from scipy import stats
R = sys.argv[1]
pub = json.load(open(R + "/results_learn.json"))
rows = {}
for f in sorted(glob.glob("results/toys_*.json")):
    d = json.load(open(f)); m = d["meta"]
    rows[(m["domain"], m["method"], m["lr"])] = {r["seed"]: r for r in d["runs"]}
out = {}
def stat(v):
    v = np.array(v); n = len(v)
    return dict(n=n, mean=float(v.mean()), sd=float(v.std(ddof=1)) if n > 1 else 0.0,
                ci=float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0)
for dm in ["llm", "speech", "diffusion"]:
    lower = dm == "diffusion"
    out[dm] = {}
    pubm = {m: {r.get("_seed", i): r["score"] for i, r in enumerate(pub[dm][m]["runs"])} for m in ["pig1", "pig2", "socket_bp"]}
    ref = None
    for (d_, m, lr), runs in sorted(rows.items()):
        if d_ != dm: continue
        sc = [runs[s]["score"] for s in sorted(runs)]
        oo = [runs[s]["ood"] for s in sorted(runs)]
        e = dict(lr=lr, **stat(sc), ood=stat(oo))
        # paired vs published two-point (dense) runs, same seeds
        common = [s for s in sorted(runs) if s in pubm["pig2"]]
        a = np.array([runs[s]["score"] for s in common]); b = np.array([pubm["pig2"][s] for s in common])
        if len(common) > 2 and np.any(a != b):
            t, p = stats.ttest_rel(a, b); e["vs_pub_pig2"] = dict(delta=float((a - b).mean()), t=float(t), p=float(p))
        out[dm]["%s_lr%g" % (m, lr)] = e
        print("%-9s %-6s lr=%-6g %.4f ± %.4f (ci %.4f) ood %.4f ± %.4f %s" % (dm, m, lr, e["mean"], e["sd"], e["ci"], e["ood"]["mean"], e["ood"]["sd"],
              ("vs pub-2pt Δ=%+.4f p=%.3g" % (e["vs_pub_pig2"]["delta"], e["vs_pub_pig2"]["p"])) if "vs_pub_pig2" in e else ""))
    for m in ["pig1", "pig2", "socket_bp"]:
        v = [pubm[m][s] for s in sorted(pubm[m])]
        print("%-9s pub-%-6s          %.4f ± %.4f" % (dm, m, np.mean(v), np.std(v, ddof=1)))
    # JVP vs structured two-point, paired
    for a_, b_ in [("jvp", "pig2s"), ("jvp64", "jvp"), ("pig1s", "pig2s"), ("jvp64", "pig1s")]:
        ka = [k for k in rows if k[0] == dm and k[1] == a_]; kb = [k for k in rows if k[0] == dm and k[1] == b_]
        if not ka or not kb: continue
        A = rows[ka[0]]; B = rows[kb[0]]; com = sorted(set(A) & set(B))
        x = np.array([A[s]["score"] for s in com]); y = np.array([B[s]["score"] for s in com])
        t, p = stats.ttest_rel(x, y)
        out[dm]["%s_vs_%s" % (a_, b_)] = dict(delta=float((x - y).mean()), t=float(t), p=float(p), n=len(com))
        print("   paired %s - %s: Δ=%+.4f t=%.2f p=%.3g" % (a_, b_, (x - y).mean(), t, p))
json.dump(out, open("results/toys_summary.json", "w"), indent=1)
