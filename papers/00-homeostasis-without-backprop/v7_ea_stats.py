"""v7_ea_stats.py -- E-A analysis: the ledger refit in two coordinates and the
operator table.

Reads results/v7/ea_pairs9_*.json and ea_ledger84_distilgpt2.json; writes ea_stats.json.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V7 = os.path.join(HERE, "results", "v7")
OPS = ("topk", "proj", "white")


def jl(p):
    with open(p) as f:
        return json.load(f)


def spear(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def fit_law(x, y):
    """Rec = A * itop^B in log-log space on the paper's subset."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = (x > 1e-4) & (y > 1e-3) & (y < 0.999)
    if m.sum() < 4:
        return None
    b, a = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
    pred = np.exp(a + b * np.log(x[m]))
    return dict(A=float(np.exp(a)), B=float(b), n=int(m.sum()),
                r=float(np.corrcoef(pred, y[m])[0, 1]),
                rmse=float(np.sqrt(((pred - y[m]) ** 2).mean())))


def law_apply(f, it):
    return float(np.clip(f["A"] * max(it, 1e-12) ** f["B"], 0.0, 1.0))


def main():
    res = {}
    # ---------------- the 9 pairs
    pairs = []
    for model, key in (("6", "ea_pairs9_distilgpt2"), ("12", "ea_pairs9_gpt2"),
                       ("30", "ea_pairs9_smollm2")):
        p = os.path.join(V7, key + ".json")
        if not os.path.exists(p):
            continue
        d = jl(p)
        for dmg, r in d["rows"].items():
            row = dict(model=model, dmg=dmg, dCE=r["dCE"], in_topk=r["in_topk"],
                       in_topk_C=r["in_topk_C"], clean=d["clean"], ce_dmg=r["ce_dmg"])
            for op in OPS:
                a = r["arms"].get(op, {})
                row[op] = a.get("rec")
                row[op + "_dce"] = a.get("dCE")
                row[op + "_out"] = a.get("out_err_ratio")
            for op in OPS:
                a = r["arms"].get(op + "_fp32", {})
                row[op + "_fp32_dw"] = a.get("dw_mean")
            row["dw_topk"] = r["arms"].get("topk", {}).get("dw_mean")
            row["dw_proj"] = r["arms"].get("proj", {}).get("dw_mean")
            row["identity_maxrel"] = r["arms"].get("proj", {}).get("identity_maxrel")
            row["e_mean"] = r["arms"].get("topk", {}).get("e_mean")
            row["bytes"] = r["arms"].get("topk", {}).get("bytes")
            row["bytes_white"] = r["arms"].get("white", {}).get("bytes")
            pairs.append(row)
    res["pairs9"] = pairs
    if pairs:
        for op in OPS:
            rec = [r[op] for r in pairs if r[op] is not None]
            res.setdefault("cross", {})[op] = dict(
                rho_itop=spear([r["in_topk"] for r in pairs if r[op] is not None], rec),
                rho_itopC=spear([r["in_topk_C"] for r in pairs if r[op] is not None], rec),
                harmful=int(sum(1 for v in rec if v < 0)),
                harmful20=int(sum(1 for r in pairs if r[op] is not None
                                 and r[op + "_dce"] is not None and r[op + "_dce"] > 0.02)),
                mean=float(np.mean(rec)), n=len(rec))
        res["harm_by_model"] = {op: {m: dict(
            n=sum(1 for r in pairs if r["model"] == m),
            neg=sum(1 for r in pairs if r["model"] == m and r[op] is not None and r[op] < 0),
            min=min([r[op] for r in pairs if r["model"] == m and r[op] is not None],
                    default=None))
            for m in ("6", "12", "30")} for op in OPS}

    # ---------------- the 84-repair ledger
    led = os.path.join(V7, "ea_ledger84_distilgpt2.json")
    if os.path.exists(led):
        d = jl(led)
        recs = {op: [] for op in OPS}
        its, itsC, gains = [], [], []
        rows = []
        PAPER_SET = ("ablate", "gain50", "q4", "q4sat", "spec_dir", "spec_gain")
        for tag, r in d["rows"].items():
            if r["dmg"] not in PAPER_SET:
                continue
            for it in r["items"]:
                its.append(it["in_topk"])
                itsC.append(it["in_topk_C"])
                gains.append(it["gain"])
                for op in OPS:
                    recs[op].append(it[op]["rec"])
                rows.append(dict(tag=tag, K=it["K"], in_topk=it["in_topk"],
                                 in_topk_C=it["in_topk_C"], gain=it["gain"],
                                 ce_dmg=r["ce_dmg"],
                                 **{op: it[op]["rec"] for op in OPS}))
        res["ledger"] = dict(n_pairs=len(rows))
        for op in OPS:
            y = recs[op]
            m = [i for i, v in enumerate(y) if v is not None]
            x1 = [its[i] for i in m]
            x2 = [itsC[i] for i in m]
            yy = [y[i] for i in m]
            # the v6 correlation: plain Pearson over all pairs with a defined rec
            res["ledger"][op] = dict(
                n=len(m),
                r_pearson_itop=float(np.corrcoef(x1, yy)[0, 1]),
                r_spear_itop=spear(x1, yy),
                r_pearson_itopC=float(np.corrcoef(x2, yy)[0, 1]),
                r_spear_itopC=spear(x2, yy),
                law_itop=fit_law(x1, yy), law_itopC=fit_law(x2, yy),
                mean=float(np.mean(yy)))
        # the paper's headline: the correlation over all 84 single-matrix repairs
        res["ledger"]["rows"] = rows
        # cross-model scale error using each operator's own law
        if pairs:
            for op in OPS:
                f = res["ledger"][op].get("law_itop")
                fc = res["ledger"][op].get("law_itopC")
                if f:
                    pr = [law_apply(f, r["in_topk"]) for r in pairs if r[op] is not None]
                    ac = [r[op] for r in pairs if r[op] is not None]
                    res["ledger"][op]["scale_mae_itop"] = float(np.mean(np.abs(np.array(pr) - np.array(ac))))
                    res["ledger"][op]["scale_max_itop"] = float(np.max(np.abs(np.array(pr) - np.array(ac))))
                if fc:
                    pr = [law_apply(fc, r["in_topk_C"]) for r in pairs if r[op] is not None]
                    ac = [r[op] for r in pairs if r[op] is not None]
                    res["ledger"][op]["scale_mae_itopC"] = float(np.mean(np.abs(np.array(pr) - np.array(ac))))
                    res["ledger"][op]["scale_max_itopC"] = float(np.max(np.abs(np.array(pr) - np.array(ac))))
    with open(os.path.join(V7, "ea_stats.json"), "w") as f:
        json.dump(res, f, indent=1)

    # ---------------- print
    print("== 9 pairs (rec; int8 cert)")
    print("model dmg      dCE    itop   itopC  topk    proj    white   out(topk/proj/white)")
    for r in pairs:
        print("  %-3s %-7s %+.3f  %.3f  %.3f  %+.3f  %+.3f  %+.3f  %.2f/%.2f/%.2f" % (
            r["model"], r["dmg"], r["dCE"], r["in_topk"], r["in_topk_C"],
            r["topk"], r["proj"], r["white"],
            r["topk_out"] or 0, r["proj_out"] or 0, r["white_out"] or 0))
    print("\n== cross-model")
    print(json.dumps(res.get("cross"), indent=1))
    print("== harm by model", json.dumps(res.get("harm_by_model"), indent=1))
    if "ledger" in res:
        for op in OPS:
            l = res["ledger"][op]
            print("== ledger", op, {k: (round(v, 4) if isinstance(v, float) else v)
                                    for k, v in l.items() if k != "rows"})


if __name__ == "__main__":
    main()
