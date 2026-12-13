"""v5_analyze.py -- numbers the v5 review round asks for, computed from data already on disk.

  * drift paired comparison: per-stream (raw drift - nocache drift), mean, SD, sign test
  * patch value per seed for the table-1 rows (to locate the 0.215 vs 0.004 cell)
  * domain-switch effect over the five streams of the online loop
"""
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
P4 = json.load(open(os.path.join(RES, "pilot04_bio.json")))


def streams(model, which):
    key = f"E21_{model}_{which}"
    d = P4.get(key)
    if not d:
        return {}
    out = {}
    for arm, runs in d["arms"].items():
        for r in runs:
            out.setdefault(r["stream"], {})[arm] = r
    return out


def drift(r):
    s = r["summary"]
    return s["last8"] - s["first4"]


def sign_test(diffs):
    """two-sided exact sign test for median != 0"""
    pos = sum(1 for d in diffs if d > 0)
    n = len(diffs)
    k = min(pos, n - pos)
    p = 2 * sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return pos, n, min(1.0, p)


def report_drift():
    st = streams("distilgpt2", "cat")
    diffs, raws, ncs, refs = [], [], [], []
    for si in sorted(st):
        a = st[si]
        if "raw" not in a or "raw_nocache" not in a:
            continue
        dr, dn = drift(a["raw"]), drift(a["raw_nocache"])
        diffs.append(dr - dn)
        raws.append(dr)
        ncs.append(dn)
        if "healthy" in a:
            refs.append(drift(a["healthy"]))
    pos, n, p = sign_test(diffs)
    out = dict(n=len(diffs), raw_mean=float(np.mean(raws)), raw_sd=float(np.std(raws, ddof=1)),
               nocache_mean=float(np.mean(ncs)), nocache_sd=float(np.std(ncs, ddof=1)),
               paired_mean=float(np.mean(diffs)), paired_sd=float(np.std(diffs, ddof=1)),
               paired=list(map(float, diffs)), sign_pos=pos, sign_p=float(p),
               ref_mean=float(np.mean(refs)) if refs else None,
               ref_sd=float(np.std(refs, ddof=1)) if refs else None,
               per_stream=[dict(stream=si, raw=float(dr), nocache=float(dn),
                                diff=float(dr - dn)) for si, dr, dn in
                           zip(sorted(st), raws, ncs)])
    return out


def report_patch_cells():
    out = {}
    for fn in sorted(glob.glob(os.path.join(RES, "v3", "E22s_distilgpt2_*_patch.json"))):
        d = json.load(open(fn))
        out.setdefault(d["dmg"], []).append((d["seed"], d["heals"]["patch"]["rec"],
                                             d["clean"], d["ce_dmg"]))
    for v in out.values():
        v.sort()
    return out


def report_switch():
    """switch-phase CE of each arm against the model CE, five streams."""
    out = {}
    for model in ("distilgpt2", "gpt2", "smollm2"):
        st = streams(model, "cat")
        rows = []
        for si in sorted(st):
            a = st[si]
            if "raw" not in a or "heal" not in a:
                continue
            rows.append(dict(stream=si,
                             model_raw=a["raw"]["summary"]["switch_model"],
                             raw=a["raw"]["summary"]["switch"],
                             heal=a["heal"]["summary"]["switch"],
                             heal_model=a["heal"]["summary"]["switch_model"],
                             flush=a.get("heal_flush", {}).get("summary", {}).get("switch")))
        if rows:
            d = [r["heal_model"] - r["raw"] for r in rows]
            out[model] = dict(rows=rows, mean=float(np.mean(d)),
                              sd=float(np.std(d, ddof=1)) if len(d) > 1 else 0.0, n=len(d))
    return out


if __name__ == "__main__":
    r = dict(drift=report_drift(), patch=report_patch_cells(), switch=report_switch())
    print(json.dumps(r, indent=1))
    json.dump(r, open(os.path.join(RES, "v5", "v5_analyze.json"), "w"), indent=1)
