#!/usr/bin/env python3
"""Merge the E1 run tables into the single summary the ledger points at.

Inputs (all under ../data):
  gpu_e1_e1_summary.json      the ten runs measured before round 15 (kept as-is)
  gpu_e1_e4m3_clamp.json      the runs measured in round 15 (E4M3 K=4 + clamp, plus
                              seeds 2 and 3 of the other conditions)
Output:
  gpu_e1_e1_summary.json      every run of both sessions, same schema as before
                              (by_mode.<mode>.{n,vals,mean,sd,delta,binds,div_steps,
                              penalty_vs_ns32,relative,delta_median,...}) so the
                              pointers in tmlr/numbers_ledger.json keep resolving.
  gpu_e1_e1_summary_preround15.json  a copy of the ten-run file, preserved.

Usage:  python3 assemble_e1_round15.py [--write]
Without --write it only prints the merged table.
"""
import json
import math
import os
import shutil
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data"))
OLD = os.path.join(DATA, "gpu_e1_e1_summary.json")
OLD_KEEP = os.path.join(DATA, "gpu_e1_e1_summary_preround15.json")
NEW = os.path.join(DATA, "gpu_e1_e4m3_clamp.json")

ORDER = ["ns32", "bf16", "e4m3_k4", "e4m3_k4_clamp", "fp4_k4_clamp", "fp4_k4_noclamp"]
INFO = {"ns32": "fp32, K=6", "bf16": "bf16, K=6", "e4m3_k4": "e4m3, K=4, no clamp",
        "e4m3_k4_clamp": "e4m3, K=4, clamp", "fp4_k4_clamp": "e2m1(fm4), K=4, clamp",
        "fp4_k4_noclamp": "e2m1(fm4), K=4, no clamp"}


def jf(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def rows_of(path, tag):
    d = json.load(open(path, encoding="utf-8"))
    out = []
    for r in d["rows"]:
        if r.get("val") is None:
            continue
        out.append(dict(run=r["run"], mode=r["mode"], seed=int(r["seed"]),
                        source=tag, arithmetic=INFO.get(r["mode"], r["mode"]),
                        val=r["val"], steps=r["steps"], delta=r.get("delta"),
                        delta_max=r.get("delta_max"), binds=r.get("binds"),
                        clamp_calls=r.get("clamp_calls"), wall_s=r.get("wall_s"),
                        tokens=r.get("tokens"), finished=r.get("finished"),
                        div_step=r.get("div_step"), val_curve=r.get("val_curve")))
    return d, out


def main():
    write = "--write" in sys.argv
    old, old_rows = (rows_of(OLD, "first sessions (2026-12-10, <=08:37)")
                    if os.path.exists(OLD) else (None, []))
    new, new_rows = (rows_of(NEW, "round 15 (2026-12-10, T4)")
                     if os.path.exists(NEW) else (None, []))

    merged = {}
    for r in old_rows + new_rows:
        merged[r["run"]] = r          # a later session wins on a name clash
    rows = sorted(merged.values(), key=lambda r: (ORDER.index(r["mode"]), r["seed"]))

    by_mode = {}
    for m in ORDER:
        rs = [r for r in rows if r["mode"] == m]
        if not rs:
            continue
        v = [r["val"] for r in rs]
        by_mode[m] = dict(
            arithmetic=INFO[m], n=len(v), n_finished=sum(1 for r in rs if r["finished"]),
            vals=v, seeds=[r["seed"] for r in rs],
            div_steps=[r["div_step"] for r in rs if r["div_step"] is not None],
            diverged=[r["run"] for r in rs if r["div_step"] is not None],
            delta=[r["delta"] for r in rs], binds=[r["binds"] for r in rs],
            clamp_calls=[r["clamp_calls"] for r in rs], wall=[r["wall_s"] for r in rs],
            mean=jf(st.mean(v)), sd=jf(st.stdev(v)) if len(v) > 1 else None,
            delta_median=jf(st.median([r["delta"] for r in rs
                                       if r["delta"] is not None])),
            binds_total=sum(r["binds"] or 0 for r in rs),
            n_diverged=sum(1 for r in rs if r["div_step"] is not None),
        )
    ref = by_mode.get("ns32", {}).get("mean")
    for m, a in by_mode.items():
        if ref:
            a["penalty_vs_ns32"] = jf(a["mean"] - ref)
            a["relative"] = jf(a["mean"] / ref - 1)

    out = dict(
        experiment="E1 — 14.36M-parameter causal LM trained with Muon, accuracy conditions x seeds",
        steps=(new or old or {}).get("steps"),
        params=(new or old or {}).get("params"),
        corpus=(new or old or {}).get("corpus") or (old or {}).get("corpus"),
        n_runs=len(rows),
        design="2x2 over grid (E4M3 / E2M1) x clamp at K=4, plus fp32 and bf16 references at K=6",
        rows=rows, by_mode=by_mode,
        note=("Runs from the earlier T4 sessions (seeds 0/1 of ns32, bf16, e4m3_k4, "
              "fp4_k4_clamp, fp4_k4_noclamp) and from the round-15 notebook "
              "(reproduce/colab_gpu_e1_e4m3_clamp.ipynb: e4m3_k4_clamp s0/s1, then seeds 2 "
              "and 3 of the other conditions). Same corpus, model, optimizer settings and "
              "step count in every row; the rows carry which session produced them."),
    )
    print("%-20s %-24s %8s %6s %8s %8s %6s" % ("run", "arithmetic", "val", "steps", "delta", "binds", "wall"))
    for r in rows:
        print("%-20s %-24s %8.4f %6s %8s %8s %6s" % (
            r["run"], r["arithmetic"], r["val"], r["steps"],
            "%.2e" % r["delta"] if r["delta"] is not None else "-",
            r["binds"], r["wall_s"]))
    print()
    print("%-16s %3s %8s %8s %10s %10s %5s" % ("mode", "n", "mean", "sd", "penalty", "relative", "div"))
    for m in ORDER:
        if m not in by_mode:
            continue
        a = by_mode[m]
        print("%-16s %3d %8.4f %8s %10s %10s %5d" % (
            m, a["n"], a["mean"],
            "%.4f" % a["sd"] if a["sd"] is not None else "n/a",
            "%+.4f" % a["penalty_vs_ns32"] if "penalty_vs_ns32" in a else "-",
            "%+.3f%%" % (100 * a["relative"]) if "relative" in a else "-", a["n_diverged"]))

    if write:
        if os.path.exists(OLD) and not os.path.exists(OLD_KEEP):
            shutil.copy2(OLD, OLD_KEEP)
            print("\nkept the ten-run file as", OLD_KEEP)
        with open(OLD, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        print("wrote", OLD, os.path.getsize(OLD), "bytes,", len(rows), "runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
