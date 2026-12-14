"""v7_ec_stats.py -- E-C analysis: the twenty-stream paired drift test, the ce_m
'setpoints only' column for the online table, and the healthy cache-free arm.

Reads results/v7/ec_cat20.json (20 streams, 6-layer) and results/pilot04_bio.json
(the v6 five-stream runs of 6/12/30 layers).
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V7 = os.path.join(HERE, "results", "v7")
P4 = json.load(open(os.path.join(HERE, "results", "pilot04_bio.json")))


def sign_test(diffs):
    pos = sum(1 for d in diffs if d > 0)
    n = len(diffs)
    k = min(pos, n - pos)
    p = 2 * sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return pos, n, min(1.0, p)


def drift(r):
    s = r["summary"]
    return s["last8"] - s["first4"]


def arms_by_stream(d):
    out = {}
    for arm, runs in d["arms"].items():
        for r in runs:
            out.setdefault(r["stream"], {})[arm] = r
    return out


def paired(d, name="raw", ctrl="raw_nocache"):
    st = arms_by_stream(d)
    diffs, raws, ncs, refs = [], [], [], []
    for si in sorted(st):
        a = st[si]
        if name not in a or ctrl not in a:
            continue
        dr, dn = drift(a[name]), drift(a[ctrl])
        diffs.append(dr - dn)
        raws.append(dr)
        ncs.append(dn)
        if "healthy" in a:
            refs.append(drift(a["healthy"]))
    pos, n, p = sign_test(diffs)
    return dict(n=n, raw_mean=float(np.mean(raws)), raw_sd=float(np.std(raws, ddof=1)),
                nocache_mean=float(np.mean(ncs)), nocache_sd=float(np.std(ncs, ddof=1)),
                paired_mean=float(np.mean(diffs)), paired_sd=float(np.std(diffs, ddof=1)),
                paired_min=float(np.min(diffs)), paired_max=float(np.max(diffs)),
                sign_pos=pos, sign_p=float(p),
                ref_mean=float(np.mean(refs)) if refs else None,
                ref_sd=float(np.std(refs, ddof=1)) if refs else None)


def last8(r, key="ce"):
    dm = [x for x in r["rows"] if x["phase"] == "damaged"]
    v = [x[key] for x in dm[-8:]]
    return float(np.mean(v)) if v else None


def patch_share(d, arm):
    """per-stream (applied, counterfactual ce_m, difference) on the last 8 damaged chunks."""
    rows = []
    for r in d["arms"][arm]:
        a, m = last8(r, "ce"), last8(r, "ce_m")
        rows.append(dict(stream=r["stream"], applied=a, ce_m=m, diff=a - m))
    dd = [x["diff"] for x in rows]
    return dict(arm=arm, n=len(rows), applied=float(np.mean([x["applied"] for x in rows])),
                applied_sd=float(np.std([x["applied"] for x in rows], ddof=1)),
                ce_m=float(np.mean([x["ce_m"] for x in rows])),
                ce_m_sd=float(np.std([x["ce_m"] for x in rows], ddof=1)),
                diff=float(np.mean(dd)), diff_sd=float(np.std(dd, ddof=1)),
                n_neg=sum(1 for x in dd if x < 0), rows=rows)


def uniq(d):
    """drop a duplicated (stream, arm) run (the 30-layer stream 0 was re-run once)."""
    out = {"arms": {}}
    for arm, runs in d["arms"].items():
        seen, keep = set(), []
        for r in runs:
            if r["stream"] in seen:
                continue
            seen.add(r["stream"])
            keep.append(r)
        out["arms"][arm] = keep
    return out


if __name__ == "__main__":
    ec = json.load(open(os.path.join(V7, "ec_cat20.json")))
    res = {}
    res["drift20"] = paired(ec)
    res["drift5"] = paired({k: v for k, v in ec.items() if k != "streams"} if False else
                           {"arms": {a: [r for r in runs if r["stream"] < 5]
                                     for a, runs in ec["arms"].items()}})
    # healthy cache-free arm (unreported in v6)
    st = arms_by_stream(ec)
    hn = [last8(a["healthy_nocache"]) for a in st.values() if "healthy_nocache" in a]
    h = [last8(a["healthy"]) for a in st.values() if "healthy" in a]
    res["healthy_nocache_last8"] = dict(mean=float(np.mean(hn)), sd=float(np.std(hn, ddof=1)),
                                        n=len(hn), healthy_cached=float(np.mean(h)))
    # damaged model: cache vs no cache on the last eight damaged chunks
    rn = [last8(a["raw"]) for a in st.values() if "raw" in a]
    rnc = [last8(a["raw_nocache"]) for a in st.values() if "raw_nocache" in a]
    res["damaged_cache_vs_nocache_last8"] = dict(
        cached=float(np.mean(rn)), nocache=float(np.mean(rnc)),
        cached_lt_nocache=sum(1 for x, y in zip(rn, rnc) if x < y), n=len(rn))
    first4 = [a["raw"]["summary"]["first4"] - a["raw_nocache"]["summary"]["first4"]
              for a in st.values() if "raw_nocache" in a]
    res["first4_cached_minus_nocache"] = dict(mean=float(np.mean(first4)),
                                              min=float(np.min(first4)),
                                              max=float(np.max(first4)), n=len(first4))
    res["flush_cost_damaged"] = dict(
        mean=float(np.mean([a["raw_flush"]["summary"]["damaged"] - a["raw"]["summary"]["damaged"]
                            for a in st.values() if "raw_flush" in a and "raw" in a])))

    # the ce_m 'setpoints only' column, three models, five streams (v6 data)
    tab = {}
    for key, name in (("6", "E21_distilgpt2_cat"), ("12", "E21_gpt2_cat"),
                      ("30", "E21_smollm2_cat")):
        d = uniq(P4[name])
        tab[key] = {a: patch_share(d, a) for a in ("heal", "heal_flush")
                    if a in d["arms"]}
        tab[key]["ref"] = dict(healthy_last8=float(np.mean([last8(r) for r in d["arms"]["healthy"]])),
                               raw_last8=float(np.mean([last8(r) for r in d["arms"]["raw"]])))
        tab[key]["n_streams"] = len(d["arms"]["raw"])
    res["online_table"] = tab
    # the 12-layer gate: was pain true on every chunk?
    d12 = uniq(P4["E21_gpt2_cat"])
    res["gpt2_pain_every_chunk"] = dict(
        per_stream=[dict(stream=r["stream"],
                         pain_all=bool(all(x["pain_pain"] for x in r["rows"])),
                         cusum_all=bool(all(x["pain_cusum"] for x in r["rows"])),
                         n=len(r["rows"])) for r in d12["arms"]["heal"]])
    d6 = uniq(P4["E21_distilgpt2_cat"])
    res["distil_pain_every_chunk"] = dict(
        per_stream=[dict(stream=r["stream"],
                         pain_all=bool(all(x["pain_pain"] for x in r["rows"])),
                         cusum_all=bool(all(x["pain_cusum"] for x in r["rows"])),
                         n=len(r["rows"])) for r in d6["arms"]["heal"]])

    with open(os.path.join(V7, "ec_stats.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "online_table"}, indent=1))
    print("online_table")
    for k, v in res["online_table"].items():
        print(" ", k, {a: {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                           for kk, vv in d.items() if kk != "rows"} for a, d in v.items()
                       if isinstance(d, dict)})
