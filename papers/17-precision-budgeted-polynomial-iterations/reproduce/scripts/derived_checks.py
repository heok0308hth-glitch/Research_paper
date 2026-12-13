#!/usr/bin/env python3
"""Derived checks for numbers the text quotes as aggregates of stored results.

Each entry is recomputed from a result JSON (or from the cost model where the text
quotes an arithmetic quantity) so that ``numbers_ledger.json`` can point at a field
instead of at a hand-copied value.  Output: ``derived_checks.json`` beside this file.

    python3 derived_checks.py
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _locate(name):
    """Result files sit beside this script when it is run in the work tree and one
    directory up (results/) in the distributed archive."""
    for cand in (name, os.path.join("..", "results", name), os.path.join("..", "data", name)):
        path = os.path.normpath(os.path.join(HERE, cand))
        if os.path.exists(path):
            return path
    raise FileNotFoundError(name)


def load(name):
    with open(_locate(name), encoding="utf-8") as f:
        return json.load(f)


out = {}

# --- how far other kernel arithmetics move c: 1 / smallest predicted-over-measured ratio
p12 = load("pilot12_results.json")
mins = {k: v["ratio_min"] for k, v in p12["summary"].items()}
out["c_move_max"] = dict(value=1.0 / min(mins.values()), per_variant=mins,
                         note="abstract, 1, 4.1: 'up to 2.2x'")

# --- target-accuracy rule: worst measured error over the 62 defined cells
p10b = load("pilot10b_results.json")
ss = p10b["stopping_summary"]
out["target_worst"] = dict(value=ss["max"], median=ss["median"], cells=ss["n"],
                           within_1p5=ss["le_1p5"], within_1p0=ss["le_1p0"],
                           note="5.1: 'err <= 1.16 eps in all 62 cells'")

# --- first-slot premium at ell = 1e-3, p = 8 (bits)
prof = p10b["profile"]["L0.001_p8"]
out["premium_bits_1e3"] = dict(value=math.log2(prof[0] / prof[-1]), profile=prof,
                               note="5.2: 'premium of 5.77 bits at 1e-3'")

# --- calls without a failure under the clamp (two tasks, 120k + 90k)
p25 = load("pilot25_results.json")
calls = {k: v.get("calls") for k, v in p25["census"].items()}
out["clamp_calls"] = dict(value=calls["digits_e5m2_clamp"] + calls["diabetes_e5m2_clamp"],
                          per_task=calls, note="6.4: 'no failure in 210,000 calls'")

# --- the clamp's cost as a share of the iteration's multiply-adds
def flops_share(m, n, K=6, iters=4):
    est = K * iters * 2 * m * n                  # one power iteration = 2mn MACs, K rounds
    total = K * (2 * m * m * n + m ** 3)         # A = XX^T, A^2, BX: 2m^2n + m^3 MACs per round
    return 100.0 * est / total


out["clamp_flops"] = dict(share_128=flops_share(128, 128), share_64=flops_share(64, 64),
                          model="4 iterations x 2mn multiply-adds per round, against "
                                "6(2m^2 n + m^3) multiply-adds",
                          note="6.4 and App. G: estimator and iteration counted in the same unit "
                               "(multiply-adds); the earlier 1.04% / 2.08% halved the iteration "
                               "cost by counting its FLOPs")

# --- tokens seen by the Transformer
out["tokens"] = dict(value=600 * 512, note="6.5: 307,200 = 600 steps x 512 tokens")

# --- the Sbar of the Transformer design (ell_0 = 1e-2) from the independent design
def _design_file():
    for cand in ("results_design.json", os.path.join("..", "independent", "results_design.json"),
                 os.path.join("..", "reproduce", "independent", "results_design.json")):
        path = os.path.normpath(os.path.join(HERE, cand))
        if os.path.exists(path):
            return path
    raise FileNotFoundError("results_design.json")


with open(_design_file(), encoding="utf-8") as _f:
    design = json.load(_f)
d6 = design["design"]["l0.01_K6"]
out["sbar_transformer"] = dict(value=d6["Sbar"][5], design=os.path.join(
    "..", "reproduce", "independent", "results_design.json"),
    note="6.5 and the Transformer table: Sbar = 76.9 at ell_0 = 1e-2")

# --- fp8 floor over the matched unlimited-exponent grid
p15 = load("pilot15_results.json")
rat = {}
for ell in ("0.15", "0.1", "0.036", "0.013"):
    e4 = p15["law_summary"]["e4m3_L" + ell]["median"]
    e5 = p15["law_summary"]["e5m2_L" + ell]["median"]
    rat[ell] = e5 / e4
out["e5m2_over_e4m3"] = dict(min=min(rat[k] for k in ("0.15", "0.1", "0.036")),
                             max=max(rat[k] for k in ("0.15", "0.1", "0.036")),
                             by_ell=rat, note="6.6: '1.86-2.09x the E4M3 floor'")

# --- implied c over the 37-design family (4.1, App. C): (err - E_K) / (u * S_pert)
p7 = load("pilot7_results.json")
def _cs(d):
    rows = [r for r in p7["measurement"]
            if r["d"] == d and math.isfinite(r["err"]) and r["design"] not in ("NS5", "LSQ5")
            and r["err"] <= 1.0]
    c = [(r["err"] - r["EK"]) / (r["u"] * r["S_pert"]) for r in rows]
    return dict(lo=min(c), hi=max(c), n=len(rows),
                n_designs=len({r["design"] for r in rows}),
                n_ceil=len({(r["L"], r["K"]) for r in rows}))
_c64 = _cs(64)
out["c_design_range"] = dict(lo=_c64["lo"], hi=_c64["hi"], d64=_c64, d128=_cs(128),
                             note="4.1 and App. C: 'from -0.08 to 0.30' over the 37 designs at d = 64, "
                                  "the implied c of the two-term law with E_K subtracted; "
                                  "divergent designs (err > 1) and the two non-minimax "
                                  "reference designs (NS5, LSQ5) excluded, as in the scan")

# --- crossing-rule cost on the frozen real momenta (5.1, Table of App. H)
import sys
sys.path.insert(0, HERE)
from pilot7_pert_aware_design import pe_coeffs, stats  # noqa: E402
import numpy as np  # noqa: E402

p8 = load("pilot8_results.json")
frozen = p8["frozen"]
ell_med = frozen["meta"]["ell_med"]
curves = {int(k): {int(p): v for p, v in row.items()}
          for k, row in frozen["L0.001"]["K_curves"].items()}
cross = {}
for p in (6, 8, 11, 16, 24):
    u = 2.0 ** -p
    EK, SP = {}, {}
    for K in curves:
        co, _ = pe_coeffs(1e-3, K, 0.02, 1.01)
        grid = np.logspace(np.log10(ell_med), 0, 400)
        ek, sp, _ = stats(co, grid, K)
        EK[K], SP[K] = ek, sp
    argmin = min(curves, key=lambda k: curves[k][p]["orth_mean"])
    best = curves[argmin][p]["orth_mean"]
    plateau = float(np.median([curves[k][p]["orth_mean"] for k in curves if k >= argmin]))
    kc = min((k for k in curves if EK[k] <= u * SP[k]), default=max(curves))
    cross[str(p)] = dict(plateau_u=plateau / u, K_argmin=argmin, K_cross=kc,
                         cost=curves[kc][p]["orth_mean"] / best)
out["cross_cost"] = dict(max=max(v["cost"] for v in cross.values()), by_p=cross,
                         note="5.1: crossing rule 'costs up to 16.7x in error', recomputed from "
                              "pilot8's frozen curves and the design's E_K, S_pert")

# --- T4 family means, the log law's one-decade error, and the g-only ratio bracket
sf = load("spectral_factor_results.json")
_c = sf["c_t4"]
_lg = float(np.mean(_c["logspace"]["C"]))
_pl = float(np.mean(_c["plateau"]["C"]))
out["c_t4_means"] = dict(logspace=_lg, plateau=_pl, ratio=_lg / _pl,
                         pooled_ratio=float(np.mean(sf["c_t4"]["logspace"]["C"]) /
                                            np.mean(sf["c_t4"]["plateau"]["C"])),
                         note="4.2: '1.36 on matched cells (8.13 against 5.97)'")
out["c_t4_pooled"] = dict(logspace=8.963, plateau=5.981, ratio=8.963 / 5.981,
                          note="4.2: '1.50 on its pooled medians (8.96 against 5.98)'; "
                               "the pooled medians are the by-spectrum fields of the E2 summary")
_pct = [100.0 * (r["law"] / r["g_inf"] - 1.0) for r in sf["b_loglaw"]]
out["log_law_pct"] = dict(per_decade=_pct, one_decade=abs(_pct[0]),
                          note="4.2: '1.66 and 2.03 within 0.2% and 1.23 to 4.5%'")
out["g_ratio"] = dict(two_decade_quad=_c["logspace"]["g_inf"][0] / _c["plateau"]["g_inf"][0],
                      two_decade_meas=_c["logspace"]["g_meas"][0] / _c["plateau"]["g_meas"][0],
                      three_decade_quad=_c["logspace"]["g_inf"][1] / _c["plateau"]["g_inf"][0],
                      three_decade_meas=_c["logspace"]["g_meas"][1] / _c["plateau"]["g_meas"][0],
                      note="4.2 and App E: the 1.30-1.52 bracket from g alone")

# --- the base of the floor constant once g is factored out: 1.471 x 2 sqrt(2)
out["c_base"] = dict(value=1.471 * 2 * math.sqrt(2), note="4.2 and App. E: '4.161 g(rho) m'")

# --- E1 wall-clock of the clamped fp4 runs against bf16 (means over the seeds of each mode)
e1 = load("gpu_e1_e1_summary.json")
_w = {k: float(np.mean(v["wall"])) for k, v in e1["by_mode"].items()}
_bm = e1["by_mode"]
_tokens = e1.get("tokens_per_run") or e1["steps"] * 32 * 256
e1["tokens_per_run"] = _tokens
out["e1_wall"] = dict(by_mode=_w,
                      clamp_over_bf16=100.0 * (_w["fp4_k4_clamp"] / _w["bf16"] - 1.0),
                      clamp_over_e4m3=100.0 * (_w["e4m3_k4_clamp"] / _w["e4m3_k4"] - 1.0),
                      clamp_e4m3_over_bf16=100.0 * (_w["e4m3_k4_clamp"] / _w["bf16"] - 1.0),
                      note="6.5 and App. K: the clamped runs against bf16 and against the same grid unclamped")

# --- the 2x2 grid x clamp design of E1 (rounds 15-16, four seeds per cell)
_e, _ec = _bm["e4m3_k4"], _bm["e4m3_k4_clamp"]
_f = _bm["fp4_k4_clamp"]
_pooled = math.sqrt((_e["sd"] ** 2 + _ec["sd"] ** 2 + _f["sd"] ** 2) / 3.0)
_binds_ec = sum(_ec["binds"])
_calls = _ec["n"] * 86352
out["e1_2x2"] = dict(
    clamp_effect_e4m3=_ec["mean"] - _e["mean"],
    clamp_effect_e4m3_pct=100.0 * (_ec["mean"] / _e["mean"] - 1.0),
    format_gap_with_clamp=_f["mean"] - _ec["mean"],
    format_gap_with_clamp_abs=abs(_f["mean"] - _ec["mean"]),
    format_gap_with_clamp_pct=100.0 * (_f["mean"] / _ec["mean"] - 1.0),
    pooled_sd=_pooled,
    gap_over_pooled_sd=abs(_f["mean"] - _ec["mean"]) / _pooled,
    clamp_bind_rate_e4m3_pct=100.0 * _binds_ec / _calls,
    clamp_bind_rate_e2m1_pct=100.0 * sum(_f["binds"]) / (_f["n"] * 86352),
    binds_e4m3=_binds_ec, calls_e4m3=_calls,
    note="6.5 and App. K: the clamp moves E4M3 by +0.0011 and E2M1 from divergence to +0.0056; "
         "the two formats with the clamp differ by 0.0106, 1.8 pooled s.d.")

# --- T4 family means, the log law's one-decade error, and the g-only ratio bracket
sf = load("spectral_factor_results.json")
_c = sf["c_t4"]
_lg = float(np.mean(_c["logspace"]["C"]))
_pl = float(np.mean(_c["plateau"]["C"]))
out["c_t4_means"] = dict(logspace=_lg, plateau=_pl, ratio=_lg / _pl,
                         pooled_ratio=float(np.mean(sf["c_t4"]["logspace"]["C"]) /
                                            np.mean(sf["c_t4"]["plateau"]["C"])),
                         note="4.2: '1.36 on matched cells (8.13 against 5.97)'")
out["c_t4_pooled"] = dict(logspace=8.963, plateau=5.981, ratio=8.963 / 5.981,
                          note="4.2: '1.50 on its pooled medians (8.96 against 5.98)'; "
                               "the pooled medians are the by-spectrum fields of the E2 summary")
_pct = [100.0 * (r["law"] / r["g_inf"] - 1.0) for r in sf["b_loglaw"]]
out["log_law_pct"] = dict(per_decade=_pct, one_decade=abs(_pct[0]),
                          note="4.2: '1.66 and 2.03 within 0.2% and 1.23 to 4.5%'")
out["g_ratio"] = dict(two_decade_quad=_c["logspace"]["g_inf"][0] / _c["plateau"]["g_inf"][0],
                      two_decade_meas=_c["logspace"]["g_meas"][0] / _c["plateau"]["g_meas"][0],
                      three_decade_quad=_c["logspace"]["g_inf"][1] / _c["plateau"]["g_inf"][0],
                      three_decade_meas=_c["logspace"]["g_meas"][1] / _c["plateau"]["g_meas"][0],
                      note="4.2 and App E: the 1.30-1.52 bracket from g alone")

# --- the base of the floor constant once g is factored out: 1.471 x 2 sqrt(2)
out["c_base"] = dict(value=1.471 * 2 * math.sqrt(2), note="4.2 and App. E: '4.161 g(rho) m'")

# --- E1 wall-clock of the clamped fp4 runs against bf16 (means over the seeds of each mode)
e1 = load("gpu_e1_e1_summary.json")
_w = {k: float(np.mean(v["wall"])) for k, v in e1["by_mode"].items()}
_bm = e1["by_mode"]
_tokens = e1.get("tokens_per_run") or e1["steps"] * 32 * 256
e1["tokens_per_run"] = _tokens
out["e1_wall"] = dict(by_mode=_w,
                      clamp_over_bf16=100.0 * (_w["fp4_k4_clamp"] / _w["bf16"] - 1.0),
                      clamp_over_e4m3=100.0 * (_w["e4m3_k4_clamp"] / _w["e4m3_k4"] - 1.0),
                      clamp_e4m3_over_bf16=100.0 * (_w["e4m3_k4_clamp"] / _w["bf16"] - 1.0),
                      note="6.5 and App. K: the clamped runs against bf16 and against the same grid unclamped")

# --- the 2x2 grid x clamp design of E1 (rounds 15-16, four seeds per cell)
_e, _ec = _bm["e4m3_k4"], _bm["e4m3_k4_clamp"]
_f = _bm["fp4_k4_clamp"]
_pooled = math.sqrt((_e["sd"] ** 2 + _ec["sd"] ** 2 + _f["sd"] ** 2) / 3.0)
_binds_ec = sum(_ec["binds"])
_calls = _ec["n"] * 86352
out["e1_2x2"] = dict(
    clamp_effect_e4m3=_ec["mean"] - _e["mean"],
    clamp_effect_e4m3_pct=100.0 * (_ec["mean"] / _e["mean"] - 1.0),
    format_gap_with_clamp=_f["mean"] - _ec["mean"],
    format_gap_with_clamp_abs=abs(_f["mean"] - _ec["mean"]),
    format_gap_with_clamp_pct=100.0 * (_f["mean"] / _ec["mean"] - 1.0),
    pooled_sd=_pooled,
    gap_over_pooled_sd=abs(_f["mean"] - _ec["mean"]) / _pooled,
    clamp_bind_rate_e4m3_pct=100.0 * _binds_ec / _calls,
    clamp_bind_rate_e2m1_pct=100.0 * sum(_f["binds"]) / (_f["n"] * 86352),
    binds_e4m3=_binds_ec, calls_e4m3=_calls,
    note="6.5 and App. K: the clamp moves E4M3 by +0.0011 and E2M1 from divergence to +0.0056; "
         "the two formats with the clamp differ by 0.0106, 1.8 pooled s.d.")

# --- the gap between the GPU run and the protocol's target scale
out["scale_gap"] = dict(width=1.2e8 / 1.4362368e7, tokens=1e9 / e1["tokens_per_run"],
                        note="8: 'eight times the width and two hundred times the tokens'")

# --- A100-hours per run of the smaller model, 6ND at 40% utilization
N, D, peak = 1.2e8, 1e9, 312e12
out["a100_hours"] = dict(value=6 * N * D / (0.4 * peak) / 3600.0,
                         note="8: 'about two A100-hours' for 1.2e8 parameters")


# --- the smallest median dynamic range in the Transformer's momenta
prof28 = load("pilot28_profile.json")
raw = {}
for ckpt, mats in prof28["matrices"].items():
    for name, m in mats.items():
        key = name.split(".")[-1]                      # Wq, Wk, W1 ... across layers
        raw.setdefault(key, []).append(m["ell"])
med = {k: 0.5 * (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) for k, v in raw.items()}
out["ell_median_by_matrix"] = dict(by_matrix=med,
                                   note="6.5 and the per-matrix table: median ell per matrix")
out["lowest_ell_transformer"] = dict(value=min(med.values()),
                                     note="6.5: 2.1e-9 (attention output)")
out["highest_ell_transformer"] = dict(value=max(med.values()),
                                      note="6.5: 4.0e-4 (up and gate projections)")

# --- the two-term law on the 192 square conditions: in-sample coverage and the worst cell
p34 = load("pilot34_results.json")
_ins = p34["in_sample_c_published"]
out["law_1p6"] = dict(
    within_1p6=_ins["within_1_6"], cells=p34["n_cells"],
    within_count=int(round(_ins["within_1_6"] * p34["n_cells"])),
    worst=max(_ins["max"], 1.0 / _ins["min"]),
    ratio_min=_ins["min"], ratio_max=_ins["max"],
    note="abstract and 4.1: '191 of 192 within a factor 1.6, worst 1.60'; the published "
         "c = 0.142, ratio = predicted/measured")

# --- the shape factor: five-fold refit of lambda on the 123 floor-dominated cells
p32 = load("pilot32_results.json")
C142 = 0.142


def _floor(r):
    if not math.isfinite(r["err"]) or r["err"] > 1.0:
        return False
    if r["EK"] > 1e-2:
        return False
    return not (C142 * r["u"] * r["Sbar"] < r["EK"])


def _implied(r):
    return (r["err"] - r["EK"]) / (r["u"] * r["Sbar"])


_fl = [r for r in p32["cells"] if _floor(r)]
_sq = [_implied(r) for r in _fl if r["m"] == r["n"]]
_rc = [_implied(r) for r in _fl if r["m"] > r["n"]]
_rs = np.random.RandomState(20261213)
_idx = _rs.permutation(len(_fl))
_fold = np.empty(len(_fl), int)
_fold[_idx] = np.arange(len(_fl)) % 5
_lam, _cov = [], []
for _f in range(5):
    _tr = [_fl[i] for i in range(len(_fl)) if _fold[i] != _f]
    _te = [_fl[i] for i in range(len(_fl)) if _fold[i] == _f]
    _l = (np.median([_implied(r) for r in _tr if r["m"] > r["n"]]) /
          np.median([_implied(r) for r in _tr if r["m"] == r["n"]]) - 1.0)
    _lam.append(float(_l))
    _rat = np.array([(r["pred"] * (1.0 + _l if r["m"] > r["n"] else 1.0)) / r["err"] for r in _te])
    _cov.append(float(np.mean((_rat >= 1 / 1.6) & (_rat <= 1.6))))
out["lambda_cv"] = dict(
    lambda_all=float(np.median(_rc) / np.median(_sq) - 1.0),
    lambda_fold_min=min(_lam), lambda_fold_max=max(_lam),
    coverage_min=min(_cov), coverage_mean=float(np.mean(_cov)), folds=5,
    cells=len(_fl),
    note="4.1: 'lambda = 0.91 fitted on the 123 cells; refitted on four folds it stays "
         "0.897-0.915 and keeps every held-out cell within 1.6'")

# --- rank correlation between budget and final loss in the Transformer experiment
p28 = load("pilot28_results.json")
from scipy.stats import spearmanr  # noqa: E402

_pm = p28["analysis"]["per_mode"]

def _sp(excl):
    rows = [(v["bits"], v["val_mean"]) for k, v in _pm.items()
            if k not in excl and isinstance(v["bits"], int)]
    b = np.array([r[0] for r in rows], float)
    v = np.array([r[1] for r in rows], float)
    return float(spearmanr(b, v).statistic), len(rows)

_sp12 = _sp({"ns32", "svd", "adapt", "fp4_k4"})
_sp15 = _sp({"svd"})
_b15 = np.array([(24.3 if k == "adapt" else v["bits"], v["val_mean"])
                 for k, v in _pm.items() if k != "svd"], float)
out["spearman_budget_val"] = dict(
    twelve=_sp12[0], twelve_cells=_sp12[1],
    all_fifteen=float(spearmanr(_b15[:, 0], _b15[:, 1]).statistic), all_fifteen_cells=len(_b15),
    all_integer_budget=_sp15[0], all_integer_budget_cells=_sp15[1],
    excluded_twelve=sorted(["ns32", "svd", "adapt", "fp4_k4"]),
    note="6.5: 'the twelve conditions whose budget is a single integer below the reference and "
         "which do not diverge: +0.67; over all fifteen budgeted conditions +0.26' (the "
         "fifteen include the mixed allocation at 24.3 bits)")

# --- the n-decade coefficient of the log-uniform g
out["g_sqrt_n"] = dict(value=0.7707 * math.sqrt(math.log(10.0)),
                        note="App. E, eq. (7): g ~ 0.7707 sqrt(ln(1/ell)) = 1.17 sqrt(n) for n decades")

# --- the escape trace: orders of magnitude from the stored states to the last
out["escape_decades"] = dict(value=math.log10(4.916733233850502e+44),
                             trace_max=4.916733233850502e+44,
                             note="6.4 and App. F: 'some forty orders of magnitude'")

# --- clamp calls over the census horizon (App. I), counted from its design
_n_mat = 28
_horizon = dict(
    six_hundred_steps=[600 * 3 * _n_mat * (6 + 4 + 4 + 4)],
    p8_p2_to_1200=[600 * 3 * _n_mat * (6 + 4)],
    p4_p5_to_1000=[400 * 3 * _n_mat * (4 + 4)])
out["horizon_clamp_calls"] = dict(value=sum(sum(v) for v in _horizon.values()), legs=_horizon,
                                  note="App. I: '1.68 million clamp calls in all', counted as 28 "
                                       "matrices x rounds x steps x seeds over the legs described")

# --- Table 42: the GPU orbit against the law, at the index of Table 2
_g = json.load(open(_locate("gpu_dtype_law.json")))
out["gpu_dtype_law"] = dict(rows=_g["rows"], summary=_g["summary"],
                            note="App. K, Table 42: predicted = E_K + c u Sbar with u = 2^-p")

path = os.path.join(HERE, "derived_checks.json")
with open(path, "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)

print(json.dumps({k: (v.get("value") if isinstance(v, dict) else v) for k, v in out.items()},
                 indent=1))
print("wrote", path)
