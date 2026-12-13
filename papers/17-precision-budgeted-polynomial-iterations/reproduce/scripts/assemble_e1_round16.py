#!/usr/bin/env python3
"""Merge the four round-16 E1 runs into the 19-run summary, giving the 23-run table.

Inputs (all under ../data):
  gpu_e1_e1_summary_r15.json   the nineteen runs of rounds 14-15, frozen
  gpu_e1_4runs.json            the four runs of round 16, downloaded from the T4 runtime
Output:
  gpu_e1_e1_summary.json       every run of all three sessions, same schema as before
                               (by_mode.<mode>.{n,vals,mean,sd,delta,binds,div_steps,
                               penalty_vs_ns32,relative,delta_median,...}) so the
                               pointers in tmlr/numbers_ledger.json keep resolving.

Usage:  python3 assemble_e1_round16.py [--write]
Without --write it only prints the merged table.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def locate(name):
    """The working tree (../../data), then either shipped layout (../data, ../results)."""
    for cand in (os.path.join(HERE, "..", "..", "data", name),
                 os.path.join(HERE, "..", "data", name),
                 os.path.join(HERE, "..", "results", name)):
        if os.path.exists(cand):
            return os.path.normpath(cand)
    raise SystemExit("cannot find %s beside this script" % name)


OLD = locate("gpu_e1_e1_summary_r15.json")
NEW = locate("gpu_e1_4runs.json")
OUT = os.path.join(os.path.dirname(OLD), "gpu_e1_e1_summary.json")

ORDER = ["ns32", "bf16", "e4m3_k4", "e4m3_k4_clamp", "fp4_k4_clamp", "fp4_k4_noclamp"]
TAG = "round 16 (2026-12-10, T4)"


def jf(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def main():
    old = json.load(open(OLD, encoding="utf-8"))
    new = json.load(open(NEW, encoding="utf-8"))
    if old["n_runs"] != 19:
        raise SystemExit("expected the frozen nineteen-run summary, got %r" % old["n_runs"])

    rows = {r["run"]: r for r in old["rows"]}
    for key, r in new["e1"]["runs"].items():
        if key in rows:
            raise SystemExit("run %s is already in the summary" % key)
        rows[key] = dict(run=key, mode=r["mode"], seed=r["seed"], source=TAG,
                         arithmetic=old["by_mode"][r["mode"]]["arithmetic"],
                         val=r["final_val"], steps=r["steps_run"],
                         delta=r.get("delta_mean"), delta_max=r.get("delta_max"),
                         binds=r.get("binds"), clamp_calls=r.get("clamp_calls"),
                         wall_s=round(r["wall_s"], 1), tokens=r.get("tokens"),
                         finished=r.get("finished"), div_step=r.get("div_step"),
                         val_curve=r.get("val_curve"))

    out_rows = sorted(rows.values(), key=lambda r: (ORDER.index(r["mode"]), r["seed"]))
    by_mode = {}
    for m in ORDER:
        rs = [r for r in out_rows if r["mode"] == m]
        vals = [r["val"] for r in rs]
        by_mode[m] = dict(
            arithmetic=rs[0]["arithmetic"], n=len(rs),
            n_finished=sum(1 for r in rs if r["finished"]),
            vals=vals, seeds=[r["seed"] for r in rs],
            div_steps=[r["div_step"] for r in rs if not r["finished"]],
            diverged=[r["run"] for r in rs if not r["finished"]],
            delta=[r["delta"] for r in rs], binds=[r["binds"] for r in rs],
            clamp_calls=[r["clamp_calls"] for r in rs],
            wall=[r["wall_s"] for r in rs],
            mean=jf(sum(vals) / len(vals)),
            sd=jf(math.sqrt(sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / (len(vals) - 1)))
            if len(vals) > 1 else None,
            delta_median=jf(sorted(r["delta"] for r in rs)[len(rs) // 2] if len(rs) % 2
                            else 0.5 * sum(sorted(r["delta"] for r in rs)[len(rs) // 2 - 1:len(rs) // 2 + 1])),
            binds_total=sum(r["binds"] or 0 for r in rs),
            n_diverged=sum(1 for r in rs if not r["finished"]))

    ns_ref = by_mode["ns32"]["mean"]
    for a in by_mode.values():
        a["penalty_vs_ns32"] = jf(a["mean"] - ns_ref)
        a["relative"] = jf(a["mean"] / ns_ref - 1)

    summary = dict(old)
    summary["rows"] = out_rows
    summary["by_mode"] = by_mode
    summary["n_runs"] = len(out_rows)
    summary["design"] = ("2x2 over grid (E4M3 / E2M1) x clamp at K=4, plus fp32 and bf16 references "
                         "at K=6; four seeds in every condition except E2M1 without the clamp (three)")
    summary["note"] = (
        "Runs from the earlier T4 sessions (seeds 0/1 of ns32, bf16, e4m3_k4, fp4_k4_clamp, "
        "fp4_k4_noclamp), from the round-15 notebook (reproduce/colab_gpu_e1_e4m3_clamp.ipynb: "
        "e4m3_k4_clamp s0/s1, then seeds 2 and 3 of the other conditions) and from the round-16 "
        "notebook (reproduce/colab_gpu_e1_4runs.ipynb: fp4_k4_clamp s3, bf16 s3, ns32 s3, "
        "fp4_k4_noclamp s2). Same corpus, model, optimizer settings and step count in every row; "
        "the rows carry which session produced them.")

    print("%-15s %-24s %s %9s %9s %11s %9s" % ("mode", "arithmetic", "n", "mean", "sd",
                                               "pen_vs_ns32", "rel%"))
    for m in ORDER:
        a = by_mode[m]
        print("%-15s %-24s %d %9.5f %9.5f %11.5f %8.3f%%"
              % (m, a["arithmetic"], a["n"], a["mean"], a["sd"] or 0.0,
                 a["penalty_vs_ns32"], 100 * a["relative"]))
    print("n_runs", summary["n_runs"])

    if "--write" in sys.argv:
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
        print("wrote", OUT)


if __name__ == "__main__":
    main()
