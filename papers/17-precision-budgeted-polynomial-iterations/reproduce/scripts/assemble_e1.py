#!/usr/bin/env python3
"""Assemble the E1 ten-run table from the Colab results file.

Input : downloads/gpu_e1_results.json  (cell output of
        reproduce/colab_gpu_e1_remaining7.ipynb, T4, 2026-12-10)
Output: $PAPER_WORK/data/gpu_e1_results.json        (raw copy)
        $PAPER_WORK/data/gpu_e1_e1_summary.json     (ten-run table)
        $PAPER_WORK/gpu/RESULTS_gpu_e1.md           (written report)

The notebook's own summary cell marked the two diverged fp4 runs as "NOT RUN";
they did run, and the divergence at step ~255 is the E1 result for the
no-clamp 4-bit condition.  This script counts a run as measured when the entry
exists in R["e1"]["runs"], and reports divergence separately.
"""
import json
import os
import statistics as st
from pathlib import Path

ROOT = Path(os.environ.get("PAPER_WORK", "."))     # the paper's working directory
SRC = Path(os.environ.get("E1_JSON", "downloads/gpu_e1_results.json"))
DATA = ROOT / "data"
GPU = ROOT / "gpu"

R = json.loads(SRC.read_text())
runs = R["e1"]["runs"]

PRIOR = {  # first session (runtime lost); transcribed from its cell output
    "ns32_s0": dict(final_val=2.4550, delta=0.0, binds=0, wall_s=179, steps=514, val_curve=None),
    "ns32_s1": dict(final_val=2.4556, delta=0.0, binds=0, wall_s=177, steps=514, val_curve=None),
    "bf16_s0": dict(final_val=2.4603, delta=0.0471, binds=0, wall_s=197, steps=514, val_curve=None),
}
ORDER = [("ns32", 0), ("ns32", 1), ("bf16", 0), ("bf16", 1),
         ("e4m3_k4", 0), ("e4m3_k4", 1),
         ("fp4_k4_clamp", 0), ("fp4_k4_clamp", 1),
         ("fp4_k4_noclamp", 0), ("fp4_k4_noclamp", 1)]
ARITH = {"ns32": "fp32, K=6", "bf16": "bf16, K=6", "e4m3_k4": "e4m3, K=4, no clamp",
         "fp4_k4_clamp": "e2m1(fm4), K=4, clamp", "fp4_k4_noclamp": "e2m1(fm4), K=4, no clamp"}

rows = []
for mode, seed in ORDER:
    key = "%s_s%d" % (mode, seed)
    r = runs.get(key)
    if r:
        rows.append(dict(run=key, mode=mode, seed=seed, arithmetic=ARITH[mode],
                         source="this session (T4, 2026-12-10)",
                         val=r.get("final_val"), steps=r.get("steps_run"),
                         finished=bool(r.get("finished")), div_step=r.get("div_step"),
                         delta=r.get("delta_mean"), delta_max=r.get("delta_max"),
                         binds=r.get("binds"), wall_s=round(r.get("wall_s", 0), 1),
                         tokens=r.get("tokens"), last_train=r.get("last_train_loss"),
                         val_curve=r.get("val_curve"), window=r.get("window")))
    elif key in PRIOR:
        p = PRIOR[key]
        rows.append(dict(run=key, mode=mode, seed=seed, arithmetic=ARITH[mode],
                         source="first session (transcribed)",
                         val=p["final_val"], steps=p["steps"], finished=True, div_step=None,
                         delta=p["delta"], delta_max=None, binds=p["binds"], wall_s=p["wall_s"],
                         tokens=p["steps"] * 32 * 256, last_train=None, val_curve=None, window=None))
    else:
        rows.append(dict(run=key, mode=mode, seed=seed, arithmetic=ARITH[mode],
                         source="NOT RUN", val=None, steps=None, finished=False, div_step=None,
                         delta=None, delta_max=None, binds=None, wall_s=None, tokens=None,
                         last_train=None, val_curve=None, window=None))

by_mode = {}
for r in rows:
    a = by_mode.setdefault(r["mode"], dict(arithmetic=ARITH[r["mode"]], n=0, vals=[], diverged=[],
                                           div_steps=[], delta=[], binds=[], wall=[]))
    if r["val"] is None:
        continue
    a["n"] += 1
    a["vals"].append(r["val"])
    a["delta"].append(r["delta"])
    a["binds"].append(r["binds"])
    a["wall"].append(r["wall_s"])
    if r["finished"]:
        pass
    else:
        a["diverged"].append(r["run"])
        a["div_steps"].append(r["div_step"])

ns_ref = st.mean([v for v in by_mode["ns32"]["vals"]])
for m, a in by_mode.items():
    a["mean"] = st.mean(a["vals"])
    a["sd"] = st.stdev(a["vals"]) if len(a["vals"]) > 1 else None
    a["penalty_vs_ns32"] = a["mean"] - ns_ref
    a["relative"] = a["mean"] / ns_ref - 1
    a["delta_median"] = st.median(a["delta"]) if a["delta"] else None
    a["binds_total"] = sum(a["binds"]) if all(b is not None for b in a["binds"]) else None
    a["n_diverged"] = len(a["diverged"])

win = {}
for r in rows:
    if r.get("window"):
        win[r["run"]] = r["window"]

out = dict(
    experiment="E1 — 14.36M-parameter causal LM trained with Muon in five arithmetic conditions, two seeds",
    steps=514, tokens_per_run=4_210_688, params=runs["bf16_s1"]["params"],
    corpus=R["e1"]["corpus"], device=R["meta"], rows=rows, by_mode=by_mode,
    window_escape=win,
    notes=[
        "All ten runs use the same code, data order, init seed (1000+seed) and 514 steps.",
        "ns32_s0/s1 and bf16_s0 were measured in the first T4 session; its per-run JSON was lost "
        "with the runtime and only the printed cell output survived, which is what the transcribed "
        "rows record (final val, delta, binds, wall).",
        "fp4_k4_noclamp diverges by design of the experiment: train_run stops when the loss is "
        "non-finite or > 50; finished=false and div_step records where.",
        "The notebook summary cell printed these two rows as 'NOT RUN' because it filtered on "
        "finished=True; they did run (steps 255 and 256) and are the collapse result.",
    ],
)

DATA.mkdir(parents=True, exist_ok=True)
GPU.mkdir(parents=True, exist_ok=True)
(DATA / "gpu_e1_results.json").write_text(SRC.read_text())
(DATA / "gpu_e1_e1_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

lines = []
lines.append("# E1 — 10런 전말 (Colab T4, 2026-12-10)\n")
lines.append("14.36M 파라미터 causal LM, Muon, wikitext-103-raw 바이트 15.68M/0.32M 토큰, "
             "514스텝·런당 4.21M 토큰, 런당 179~315초.\n")
lines.append("| run | arithmetic | val | steps | diverged | delta | binds | wall s | source |")
lines.append("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        r["run"], r["arithmetic"],
        "%.4f" % r["val"] if r["val"] is not None else "-",
        r["steps"], ("@%d" % r["div_step"]) if r["div_step"] is not None else "-",
        "%.3e" % r["delta"] if r["delta"] is not None else "-",
        r["binds"], r["wall_s"], r["source"]))
lines.append("")
lines.append("| condition | n | mean val | sd | penalty vs fp32 | diverged |")
lines.append("|---|---|---|---|---|---|")
for m, a in by_mode.items():
    lines.append("| %s | %d | %.4f | %s | %+.4f | %d |" % (
        a["arithmetic"], a["n"], a["mean"],
        "%.4f" % a["sd"] if a["sd"] is not None else "n/a",
        a["penalty_vs_ns32"], a["n_diverged"]))
lines.append("")
for k, v in win.items():
    lines.append("- window escape %s: %s" % (k, ", ".join(
        "r%s med %.3f max %.3f frac>1.01 %.2f" % (t, d["median"], d["max"], d["frac_gt_101"])
        for t, d in sorted(v.items()))))
(GPU / "RESULTS_gpu_e1.md").write_text("\n".join(lines) + "\n")

print("\n".join(lines[3:]))
print("\nwrote", DATA / "gpu_e1_e1_summary.json", DATA / "gpu_e1_results.json", GPU / "RESULTS_gpu_e1.md")
