#!/usr/bin/env python3
"""Turn the three Galaxy S26 benchmark reports into one record.

The phone app (``paper18-s26-bench``) prints one JSON document per run.  The three
runs arrived pasted into a chat message with a Korean header line before each
document ("1번 결과", "2번 결과", "3번 결과").  This script pulls the JSON objects
out of that text, checks the invariants the paper quotes, and writes

    review/s26_real_device_3runs.json

with the three raw runs, a per-shape table of medians and ratios over the runs,
and the sustained-load power section.

Units, because the field names mislead
--------------------------------------
``power.<kernel>.mj_step`` is computed by the app as ``mw * dur_ms / steps``, i.e.
microjoules per step despite the name: 732860.22 = 0.733 J per step, not 733 J.
``mj_step_net`` is the same quantity with the idle mean subtracted.
``mw`` is ``|i_ua| * v_mv / 1e6`` = milliwatts, so it is what it says.

usage: python s26_bench_parse.py INPUT.txt [-o OUT.json]
"""
import json
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "s26_real_device_3runs.json")


def documents(text):
    """Every top-level JSON object in the text, in order."""
    docs, i = [], 0
    dec = json.JSONDecoder()
    while True:
        j = text.find("{", i)
        if j < 0:
            return docs
        try:
            obj, end = dec.raw_decode(text[j:])
        except ValueError:
            i = j + 1
            continue
        docs.append(obj)
        i = j + end


def summarize(runs):
    """Per-shape medians and ratios across the runs.

    ``ms[k]`` is the span of the per-run medians (lowest to highest run), ``ratio[k]`` the
    span of the per-run fd/inf and jvp/inf ratios of those medians, ``ratio_min`` the same
    from each run's minimum time.
    """
    by_shape = {}
    for run in runs:
        for s in run["shapes"]:
            by_shape.setdefault((s["T"], s["V"]), []).append(s)
    rows = []
    for (T, V) in sorted(by_shape, key=lambda s: (s[0], s[1])):
        ss = by_shape[(T, V)]
        rec = {"T": T, "V": V, "runs": len(ss), "head_bytes_mb": ss[0]["bytes_mb"],
               "med_ms": {}, "min_ms": {}, "ratio_med": {}, "ratio_min": {},
               "rel_diff_jvp_vs_fd": [s["rel_diff_jvp_vs_fd"] for s in ss],
               "max_abs_D": [s["max_abs_D"] for s in ss],
               "loss_gap": [s["loss_gap"] for s in ss],
               "gflops_min_inf": [s["gflops_min"]["inf"] for s in ss]}
        for k in ("inf", "fd", "jvp"):
            med = [s["ms"][k]["med"] for s in ss]
            mn = [s["ms"][k]["min"] for s in ss]
            rec["med_ms"][k] = [round(min(med), 1), round(max(med), 1)]
            rec["min_ms"][k] = [round(min(mn), 1), round(max(mn), 1)]
        for k, key_med, key_min in (("fd", "fd_over_inf_med", "fd_over_inf_min"),
                                    ("jvp", "jvp_over_inf_med", "jvp_over_inf_min")):
            r_med = [s[key_med] for s in ss]
            r_min = [s[key_min] for s in ss]
            rec["ratio_med"][k] = [round(min(r_med), 3), round(max(r_med), 3)]
            rec["ratio_min"][k] = [round(min(r_min), 3), round(max(r_min), 3)]
        rows.append(rec)
    return rows


def main():
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else OUT
    text = open(src, encoding="utf-8").read()
    docs = documents(text)

    runs = []
    for n, d in enumerate(docs, 1):
        assert d.get("app") == "paper18-s26-bench", d.get("app")
        dev = d["device"]
        p = d["power"]
        rec = {
            "run": n,
            "utc": d["utc"],
            "tz": d["tz"],
            "eps": d["eps"],
            "protocol": d["protocol"],
            "kernel": d["kernel"],
            "device": {k: dev[k] for k in ("mfr", "brand", "model", "device", "android", "sdk",
                                           "soc", "cores", "abi", "battery_pct", "cpu_max_khz",
                                           "mem_total_mb", "mem_avail_mb", "charging")},
            "shapes": d["shapes"],
            "power": p,
            "thermal": d["thermal"],
            "t_total_s": d["t_total_s"],
        }
        # the app's misnamed field: µJ per step, not mJ per step
        net = {e["k"]: e["mj_step_net"] for e in p["net"]}
        rec["uj_per_step"] = {k: round(p[k]["mj_step"], 1) for k in ("inf", "fd", "jvp")}
        rec["uj_per_step_net"] = {k: round(net[k], 1) for k in ("inf", "fd", "jvp")}
        rec["j_per_step"] = {k: round(p[k]["mj_step"] / 1e6, 3) for k in ("inf", "fd", "jvp")}
        rec["j_per_step_net"] = {k: round(net[k] / 1e6, 3) for k in ("inf", "fd", "jvp")}
        runs.append(rec)

    dev = runs[0]["device"]
    doc = {
        "what": "Galaxy S26 (SM-S942N) single-thread ARM64 benchmark of the paper's three head-stage "
                "kernels, three runs of the same APK",
        "app": "paper18-s26-bench ver 2",
        "kernel": runs[0]["kernel"],
        "protocol": runs[0]["protocol"],
        "device": dev,
        "units_note": "power.<kernel>.mj_step is mw*dur_ms/steps, i.e. microjoules per step "
                      "(732860.22 = 0.733 J); mw is |i_ua|*v_mv/1e6, i.e. milliwatts",
        "runs": runs,
        "summary_by_shape": summarize(runs),
        "thermal_all_runs": {
            "batt_c_start": min(r["power"]["idle"]["batt_c"] for r in runs),
            "batt_c_max": max(r["thermal"]["batt_max_c"] for r in runs),
            "throttle_ratio": [round(min(r["power"][k]["throttle_ratio"] for k in ("inf", "fd", "jvp")), 3)
                               + 0 for r in runs],
            "thermal_status": sorted({r["power"][k]["thermal_status"] for r in runs
                                      for k in ("idle", "inf", "fd", "jvp")}),
        },
        "power_mw_abs": {k: [round(r["power"][k]["mw"], 1) for r in runs] for k in ("inf", "fd", "jvp")},
        "power_net_mw": {k: [round(next(e["net_mw"] for e in r["power"]["net"] if e["k"] == k), 1)
                              for r in runs] for k in ("inf", "fd", "jvp")},
        "j_per_step_by_run": {k: [r["j_per_step"][k] for r in runs] for k in ("inf", "fd", "jvp")},
    }
    doc["thermal_all_runs"]["throttle_ratio"] = [
        round(min(r["power"][k]["throttle_ratio"] for k in ("inf", "fd", "jvp")), 3) for r in runs]
    doc["thermal_all_runs"]["throttle_ratio_max"] = round(
        max(r["power"][k]["throttle_ratio"] for r in runs for k in ("inf", "fd", "jvp")), 3)

    # a few invariants worth failing on rather than quoting a broken record
    for r in runs:
        for s in r["shapes"]:
            assert s["status"] == "ok"
            assert s["loss_gap"] == 0, "served loss must be identical in the inference and JVP paths"
            assert s["ms"]["inf"]["min"] <= s["ms"]["inf"]["med"] <= s["ms"]["inf"]["max"]
    json.dump(doc, open(out, "w"), indent=1, ensure_ascii=False)
    print("wrote", out)
    for row in doc["summary_by_shape"]:
        print("T=%d V=%d  inf %s  fd %s (%s x)  jvp %s (%s x)" % (
            row["T"], row["V"], row["med_ms"]["inf"], row["med_ms"]["fd"], row["ratio_med"]["fd"],
            row["med_ms"]["jvp"], row["ratio_med"]["jvp"]))
    print("J/step", doc["j_per_step_by_run"])
    print("thermal", doc["thermal_all_runs"])


if __name__ == "__main__":
    main()
