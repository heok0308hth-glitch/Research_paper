"""Checks on two real models' matrices, summarized for the text and for Tables 43-44.

Inputs (recorded measurement files, in this directory)
    llm_7b_muon84.json    storage-emulated K=4 polar iteration on 84 weight matrices of a
                          7B pretrained model (28 square q_proj 3584x3584, 56 rectangular
                          MLP 3584x18944 and its transpose); five runs per matrix:
                          bf16, E4M3, E4M3+clamp, E2M1, E2M1+clamp
    recompute_7b_v2.json  the law of the paper (c = 0.142, lambda = 0.91, u = 2^-p,
                          p from the precision-index table, bound rescaled by 2^(9-p))
                          applied to that file; this script recomputes it and asserts
                          that the two agree, so the table and the check file cannot drift
    kernel_qwen05b.json   the same kernel (K = 4, ell0 = 1e-2) on 15 EMA momenta of a
                          0.5B pretrained model, bf16 and E4M3
    theory_checks.json    the Remark 1 constants of the manuscript

Output
    llm_checks_summary.json   every number the text and Tables 43-44 quote

    python3 llm_checks.py [file-dir]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else HERE
C, LAM = 0.142, 0.91
P = {"bf16": 9, "e4m3": 5, "e4m3+clamp": 5, "e2m1": 3, "e2m1+clamp": 3}
ORDER = [("L0", "down", "mlp.down_proj"), ("L0", "up", "mlp.up_proj"), ("L0", "$q$", "self_attn.q_proj"),
         ("L6", "down", "mlp.down_proj"), ("L6", "up", "mlp.up_proj"), ("L6", "$q$", "self_attn.q_proj"),
         ("L12", "down", "mlp.down_proj"), ("L12", "up", "mlp.up_proj"), ("L12", "$q$", "self_attn.q_proj"),
         ("L18", "down", "mlp.down_proj"), ("L18", "up", "mlp.up_proj"), ("L18", "$q$", "self_attn.q_proj"),
         ("L23", "down", "mlp.down_proj"), ("L23", "up", "mlp.up_proj"), ("L23", "$q$", "self_attn.q_proj")]


def load(name):
    for cand in (os.path.join(SRC, name), os.path.join(HERE, name),
                 os.path.join(HERE, "..", "results", name)):
        if os.path.exists(cand):
            return json.load(open(cand, encoding="utf-8"))
    raise SystemExit("missing " + name)


def grp_of(name):
    return "attn" if "q_proj" in name else "mlp"


def law_groups(cells):
    """The paper's law on every cell, exactly as the shipped check file computes it."""
    out = {}
    for fmt, p in P.items():
        u = 2.0 ** -p
        for grp in ("mlp", "attn", "all"):
            rat, sb, bad, sat = [], [], 0, 0
            for name, cell in cells.items():
                if grp != "all" and grp_of(name) != grp:
                    continue
                r = [x for x in cell["runs"] if x["fmt"] == fmt][0]
                err = r["err"]
                if err is None or not np.isfinite(err) or err > 1e3:
                    bad += 1
                    continue
                if err > 1.9:
                    sat += 1
                    continue
                m, n = cell["shape"]
                rect = max(m, n) > min(m, n)
                pred = cell["EK"] + C * u * cell["Sbar"] * (1 + LAM * rect)
                rat.append(pred / err)
                if r["suberr"] is not None and np.isfinite(r["suberr"]):
                    sb.append(r["suberr"] / (cell["bound"] * 2.0 ** (9 - p)))
            rat, sb = np.array(rat), np.array(sb)
            row = dict(n_finite=len(rat), blowup=bad, saturated=sat)
            if len(rat):
                row.update(median=round(float(np.median(rat)), 3),
                           within_1_6=round(float(np.mean((rat <= 1.6) & (rat >= 1 / 1.6))), 3),
                           lo=round(float(rat.min()), 3), hi=round(float(rat.max()), 3),
                           suberr_over_scaled_bound_median=round(float(np.median(sb)), 3) if len(sb) else None,
                           suberr_bound_median_exact=float(np.median(sb)) if len(sb) else None,
                           bound_over_err_median=float(1.0 / np.median(sb)) if len(sb) else None,
                           bound_over_err_max=float(1.0 / np.min(sb)) if len(sb) else None,
                           within_scaled_bound=round(float(np.mean(sb <= 1)), 3) if len(sb) else None)
            out["%s|%s" % (fmt, grp)] = row
    return out


def seven_b():
    d = load("llm_7b_muon84.json")
    cells = d["cells"]
    mine = law_groups(cells)
    shipped = load("recompute_7b_v2.json")
    for k, v in shipped.items():
        for kk, vv in v.items():
            got = mine[k].get(kk)
            if isinstance(vv, (int, float)) and isinstance(got, (int, float)):
                if abs(got - vv) > 1e-9:
                    raise SystemExit("recompute drift on %s.%s: %r vs %r" % (k, kk, got, vv))
    tbl = []
    for fmt in ("bf16", "e4m3", "e4m3+clamp", "e2m1", "e2m1+clamp"):
        for grp in ("mlp", "attn"):
            r = dict(fmt=fmt, p=P[fmt], group=grp, **mine["%s|%s" % (fmt, grp)])
            errs = np.array([[x for x in c["runs"] if x["fmt"] == fmt][0]["err"]
                             for n, c in cells.items() if grp_of(n) == grp], float)
            fin = np.isfinite(errs) & (errs <= 1e3)
            if fin.any():
                r["err_lo"] = float(errs[fin].min())
                r["err_hi"] = float(errs[fin].max())
                r["err_median"] = float(np.median(errs[fin]))
            tbl.append(r)
    agg = {}
    for grp in ("mlp", "attn"):
        sel = [(n, c) for n, c in cells.items() if grp_of(n) == grp]
        ek = np.array([c["EK"] for _, c in sel])
        ell = np.array([c["ell"] for _, c in sel])
        rat = np.array([[x for x in c["runs"] if x["fmt"] == "bf16"][0]["err"] / c["EK"] for _, c in sel])
        agg[grp] = dict(n=len(sel), ell_lo=float(ell.min()), ell_hi=float(ell.max()),
                        ek_lo=float(ek.min()), ek_hi=float(ek.max()),
                        bf16_err_over_ek_lo=float(rat.min()), bf16_err_over_ek_hi=float(rat.max()))
    shapes = {}
    for n, c in cells.items():
        key = "%s %dx%d" % (grp_of(n), c["shape"][0], c["shape"][1])
        shapes[key] = shapes.get(key, 0) + 1
    return dict(model=d.get("meta", {}).get("model"), n_cells=len(cells), shapes=shapes,
                groups=agg, all=dict(zip(("n", "median", "within_1_6", "lo", "hi",
                                          "suberr_median", "inside"),
                                         (mine["bf16|all"]["n_finite"], mine["bf16|all"]["median"],
                                          mine["bf16|all"]["within_1_6"], mine["bf16|all"]["lo"],
                                          mine["bf16|all"]["hi"],
                                          mine["bf16|all"]["suberr_over_scaled_bound_median"],
                                          mine["bf16|all"]["within_scaled_bound"]))),
                table=tbl)


def momentum():
    d = load("kernel_qwen05b.json")
    rows = d["rows"]

    def col(k):
        return np.array([r[k] for r in rows], float)

    ex = col("exact_win002")
    store_bf16 = np.sqrt(np.maximum(col("bf16_win002") ** 2 - ex ** 2, 0.0))
    store_e4m3 = np.sqrt(np.maximum(col("e4m3_win002") ** 2 - ex ** 2, 0.0))
    sbar = d["design"]["Sbar"]
    law9, law5 = C * 2.0 ** -9 * sbar * (1 + LAM), C * 2.0 ** -5 * sbar * (1 + LAM)
    by = {r["name"]: r for r in rows}
    tbl = []
    for L, lab, mat in ORDER:
        r = by["model.layers.%d.%s.weight" % (int(L[1:]), mat)]
        tbl.append(dict(layer=L, mat=lab, shape=r["shape"], ell=r["ell"],
                        below_ell0=r["frac_below_ell0"], window=r["frac_window"],
                        exact_full=r["exact_full"], exact_win=r["exact_win002"],
                        bf16_win=r["bf16_win002"], e4m3_win=r["e4m3_win002"],
                        pred_meas=r["bf16_win002_pred_over_meas"]))
    return dict(
        n=len(rows), K=d["design"]["K"], ell0=d["design"]["ell0"], Sbar=sbar,
        ell_lo=float(col("ell").min()), ell_hi=float(col("ell").max()),
        below_ell0_lo=float(col("frac_below_ell0").min()), below_ell0_hi=float(col("frac_below_ell0").max()),
        in_window_lo=float(col("frac_window").min()), in_window_hi=float(col("frac_window").max()),
        exact_full_lo=float(col("exact_full").min()), exact_full_hi=float(col("exact_full").max()),
        exact_full_median=float(np.median(col("exact_full"))),
        n_exact_full_at_cap=int(np.sum(col("exact_full") > 0.995)),
        exact_win_lo=float(ex.min()), exact_win_hi=float(ex.max()),
        bf16_win_lo=float(col("bf16_win002").min()), bf16_win_hi=float(col("bf16_win002").max()),
        bf16_win_median=float(np.median(col("bf16_win002"))),
        e4m3_win_lo=float(col("e4m3_win002").min()), e4m3_win_hi=float(col("e4m3_win002").max()),
        store_bf16_lo=float(store_bf16.min()), store_bf16_hi=float(store_bf16.max()),
        store_e4m3_lo=float(store_e4m3.min()), store_e4m3_hi=float(store_e4m3.max()),
        law_floor_bf16=float(law9), law_floor_e4m3=float(law5),
        law_floor_over_store_bf16_lo=float(law9 / store_bf16.max()),
        law_floor_over_store_bf16_hi=float(law9 / store_bf16.min()),
        implied_c_bf16_lo=float(store_bf16.min() / (2.0 ** -9 * sbar * (1 + LAM))),
        implied_c_bf16_hi=float(store_bf16.max() / (2.0 ** -9 * sbar * (1 + LAM))),
        implied_c_e4m3_lo=float(store_e4m3.min() / (2.0 ** -5 * sbar * (1 + LAM))),
        implied_c_e4m3_hi=float(store_e4m3.max() / (2.0 ** -5 * sbar * (1 + LAM))),
        pred_over_meas_bf16_lo=float(col("bf16_win002_pred_over_meas").min()),
        pred_over_meas_bf16_hi=float(col("bf16_win002_pred_over_meas").max()),
        pred_over_meas_bf16_median=float(np.median(col("bf16_win002_pred_over_meas"))),
        pred_over_meas_e4m3_lo=float(col("e4m3_win002_pred_over_meas").min()),
        pred_over_meas_e4m3_hi=float(col("e4m3_win002_pred_over_meas").max()),
        pred_over_meas_e4m3_median=float(np.median(col("e4m3_win002_pred_over_meas"))),
        n_bf16_outside_1_6=int(np.sum((col("bf16_win002_pred_over_meas") > 1.6)
                                      | (col("bf16_win002_pred_over_meas") < 1 / 1.6))),
        table=tbl)


def theory():
    d = load("theory_checks.json")
    return dict(
        ratio_t_01=d["p17_remark1_t=0.1"]["ratio_to_Li"],
        ratio_t_001=d["p17_remark1_t=0.01"]["ratio_to_Li"],
        ratio_t_0001=d["p17_remark1_t=0.001"]["ratio_to_Li"],
        first_order_limit=d["p17_remark1_t=0.001"]["first_order"],
        sup_4x2=d["p17_sup_first_order_4x2"], sup_6x3=d["p17_sup_first_order_6x3"],
        sup_4x4=d["p17_sup_first_order_4x4"], two_over_sqrt3=d["p17_2_over_sqrt3"],
        sqrt5_over_2=float(np.sqrt(5.0) / 2.0),
        sup_4x2_gap_to_2sqrt3=float(abs(d["p17_sup_first_order_4x2"] / d["p17_2_over_sqrt3"] - 1)),
        sup_6x3_gap_to_2sqrt3=float(abs(d["p17_sup_first_order_6x3"] / d["p17_2_over_sqrt3"] - 1)),
    )


def main():
    out = dict(note="summary of the real-model checks; generated by llm_checks.py",
               seven_b=seven_b(), momentum=momentum(), remark1=theory())
    path = os.path.join(SRC if len(sys.argv) > 1 else HERE, "llm_checks_summary.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out["momentum"], indent=1))
    print(json.dumps(out["seven_b"]["groups"], indent=1))
    print(json.dumps(out["seven_b"]["all"], indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
