#!/usr/bin/env python3
"""Build `reproduce/colab_gpu_e1_e4m3_clamp.ipynb` from `reproduce/colab_gpu_scaleup.ipynb`.

Why: round-14 mock review A7 — E1 had `E2M1 K=4 + clamp` but no `E4M3 K=4 + clamp`
arm, so the table confounded grid (E4M3 vs E2M1) with the clamp.  This notebook adds
exactly that arm, two seeds, and nothing else:

  * definition / smoke / corpus / model cells are taken verbatim from the original
    notebook (same 14.36M model, Muon, ell0=1e-2, K=4, wikitext-103-raw shard 00000),
  * `MODES` gains one entry: `e4m3_k4_clamp = dict(K=4, cast="e4m3", clamp=True)`,
  * `STEPS` is fixed at 514 (the value every completed E1 run used),
  * the corpus is asserted to be the wikitext shard (no fallback),
  * two runs, saved after each, downloaded as /content/gpu_e1_e4m3_clamp.json.

The two-run JSON is merged with the existing ten-run table by
`gpu/assemble_e1_12.py` in the workspace, so this notebook never transcribes
numbers — it only measures.
"""
import json
import os
import py_compile
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get("PAPER_WORK", "."))   # holds reproduce/ and the notebook
NB_IN = ROOT / "reproduce" / "colab_gpu_scaleup.ipynb"
NB_OUT = ROOT / "reproduce" / "colab_gpu_e1_e4m3_clamp.ipynb"

nb = json.loads(NB_IN.read_text())


def src(i):
    return "".join(nb["cells"][i]["source"])


env = src(2)
defs = src(4)
smoke = src(6)
corpus_src = src(12)
model = src(13)

# ---------------------------------------------------------------- 1. env cell
old = 'RES = "/content/gpu_scaleup_results.json"'
assert old in env
env = env.replace(old, 'RES = "/content/gpu_e1_e4m3_clamp.json"')

# ---------------------------------------------------------------- 2. corpus cell
# same shard, same byte budget, same 15,680,000 / 320,000 split as every E1 run;
# the fallback corpus is removed so a fetch failure stops the cell instead of
# silently changing the experiment.
corpus = '''CORPUS_CHARS = 16_000_000
PARQUET = "/content/wt103-00000.parquet"
URLS = [
    ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
     "wikitext-103-raw-v1/train-00000-of-00002.parquet"),
]


def get_text():
    """wikitext-103-raw shard 00000, joined; NO fallback corpus."""
    import urllib.request
    try:
        import pyarrow.parquet as pq
    except Exception:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyarrow"], check=False)
        import pyarrow.parquet as pq
    if not os.path.exists(PARQUET):
        last = None
        for u in URLS:
            try:
                t = time.time()
                urllib.request.urlretrieve(u, PARQUET)
                print("downloaded %.0f MB in %.0f s from %s"
                      % (os.path.getsize(PARQUET) / 2 ** 20, time.time() - t, u))
                last = None
                break
            except Exception as e:
                last = e
                print("fetch failed:", u, repr(e)[:200])
        if not os.path.exists(PARQUET):
            raise RuntimeError("wikitext-103 shard unavailable (%r): refusing to "
                               "fall back to another corpus" % (last,))
    tb = pq.read_table(PARQUET)
    col = "text" if "text" in tb.column_names else tb.column_names[0]
    return "\\n".join(tb.column(col).to_pylist())


txt = get_text()
raw = np.frombuffer(txt.encode("utf-8", errors="ignore"), dtype=np.uint8)[:CORPUS_CHARS]
assert len(raw) == CORPUS_CHARS, "corpus shorter than %d bytes: %d" % (CORPUS_CHARS, len(raw))
nva = int(0.02 * len(raw))
tr = torch.from_numpy(raw[:-nva].astype(np.int64))
va = torch.from_numpy(raw[-nva:].astype(np.int64))
print("corpus: wikitext-103-raw (byte-level) | train tokens", len(tr), "| val tokens", len(va))
assert len(tr) == 15_680_000 and len(va) == 320_000, "token split differs from the other E1 runs"
R.setdefault("e1", {}).setdefault("runs", {})
R["e1"]["corpus"] = {"source": URLS[0], "name": "wikitext-103-raw (byte-level)",
                     "train_tokens": int(len(tr)), "val_tokens": int(len(va)),
                     "encoding": "utf-8 bytes, vocab 256",
                     "sha_check": "first %d bytes of shard 00000-of-00002" % CORPUS_CHARS}
save()'''

# ---------------------------------------------------------------- 3. model cell
old_modes = '''    "e4m3_k4":        dict(K=4, cast="e4m3", clamp=False),'''
assert old_modes in model
model = model.replace(
    old_modes,
    '''    "e4m3_k4":        dict(K=4, cast="e4m3", clamp=False),
    "e4m3_k4_clamp":  dict(K=4, cast="e4m3", clamp=True),   # added for round 15 (A7)''')

old_probe = '''r0 = train_run("ns32", 0, steps=25, eval_every=25)
STEPS = int(max(500, min(1200, 2200.0 / (10 * max(r0["s_per_step"], 1e-3)))))
print("timing probe: %.3f s/step -> STEPS = %d for ten runs in ~2400 s"
      % (r0["s_per_step"], STEPS))'''
assert old_probe in model
new_probe = '''r0 = train_run("ns32", 0, steps=25, eval_every=25)
_probe = int(max(500, min(1200, 2200.0 / (10 * max(r0["s_per_step"], 1e-3)))))
STEPS = 514                     # the value every completed E1 run used
print("timing probe: %.3f s/step (a re-probe would pick %d); STEPS fixed at %d so the "
      "two runs stay comparable with the other ten" % (r0["s_per_step"], _probe, STEPS))'''
model = model.replace(old_probe, new_probe)

# ---------------------------------------------------------------- 4. run cell
run_cell = '''t0_run = time.time()
# Priority order.  (1) the A7 arm itself, (2) seed 2 of every condition,
# (3) seed 3 of every condition plus the fp4-no-clamp seed 2.
RUN_LIST = [
    # 1. the arm round 14 asked for
    ("e4m3_k4_clamp_s0", "e4m3_k4_clamp", 0),
    ("e4m3_k4_clamp_s1", "e4m3_k4_clamp", 1),
    # 2. third seed for every condition
    ("e4m3_k4_s2", "e4m3_k4", 2),
    ("e4m3_k4_clamp_s2", "e4m3_k4_clamp", 2),
    ("fp4_k4_clamp_s2", "fp4_k4_clamp", 2),
    ("bf16_s2", "bf16", 2),
    ("ns32_s2", "ns32", 2),
    # 3. fourth seed, plus the fp4-no-clamp third seed
    ("e4m3_k4_s3", "e4m3_k4", 3),
    ("e4m3_k4_clamp_s3", "e4m3_k4_clamp", 3),
    ("fp4_k4_clamp_s3", "fp4_k4_clamp", 3),
    ("bf16_s3", "bf16", 3),
    ("ns32_s3", "ns32", 3),
    ("fp4_k4_noclamp_s2", "fp4_k4_noclamp", 2),
]
BUDGET_S = 7200
for key, mode, seed in RUN_LIST:
    done = R["e1"]["runs"].get(key, {})
    if done.get("finished") and done.get("steps_run", 0) >= STEPS:
        print("skip", key, "(already finished at %s steps)" % done.get("steps_run"))
        continue
    left = BUDGET_S - (time.time() - t0_run)
    print("run", key, "steps", STEPS, "budget %.0f s" % left, flush=True)
    r = train_run(mode, seed, steps=STEPS, max_s=max(300.0, left - 150.0))
    R["e1"]["runs"][key] = r
    save()
    print("  -> %s val %s steps %d %.1f s delta %s binds %d finished %s"
          % (key, r["final_val"], r["steps_run"], r["wall_s"], r["delta_mean"],
             r["binds"], r["finished"]), flush=True)
    print("RUNJSON " + json.dumps({k: r.get(k) for k in
          ("mode", "seed", "K", "cast", "clamp", "bits", "steps_run", "finished",
           "budget_stopped", "div_step", "final_val", "last_train_loss", "tokens",
           "wall_s", "s_per_step", "params", "binds", "clamp_calls", "delta_mean",
           "delta_max", "delta_n", "val_curve", "window")}), flush=True)
R["e1"]["steps"] = STEPS
R["e1"]["planned"] = [k for k, m, s in RUN_LIST]
save()
print("block done; runs in this notebook:",
      sorted(R["e1"]["runs"]))
print("not run:", [k for k, m, s in RUN_LIST if k not in R["e1"]["runs"]])'''

# ---------------------------------------------------------------- 5. summary cell
summary = '''import statistics as st

INFO = {"ns32": "fp32, K=6", "bf16": "bf16, K=6", "e4m3_k4": "e4m3, K=4, no clamp",
        "e4m3_k4_clamp": "e4m3, K=4, clamp", "fp4_k4_clamp": "e2m1(fm4), K=4, clamp",
        "fp4_k4_noclamp": "e2m1(fm4), K=4, no clamp"}

rows = []
for key in sorted(R["e1"]["runs"]):
    r = R["e1"]["runs"][key]
    if r.get("steps_run", 0) <= 0:
        continue
    rows.append(dict(run=key, mode=r["mode"], seed=r["seed"], source="this session",
                     arithmetic=INFO.get(r["mode"], r["mode"]),
                     val=r["final_val"], steps=r["steps_run"], delta=r.get("delta_mean"),
                     delta_max=r.get("delta_max"), binds=r.get("binds"),
                     clamp_calls=r.get("clamp_calls"),
                     wall_s=round(r.get("wall_s", 0), 1),
                     tokens=r.get("tokens"), finished=r.get("finished"),
                     div_step=r.get("div_step"),
                     last_train=r.get("last_train_loss"),
                     val_curve=r.get("val_curve"), window=r.get("window")))

by_mode = {}
for r in rows:
    by_mode.setdefault(r["mode"], []).append(r)
agg = {}
for m, rs in by_mode.items():
    v = [r["val"] for r in rs]
    fin = [r for r in rs if r["finished"]]
    agg[m] = dict(arithmetic=INFO.get(m, m), n=len(v), n_finished=len(fin), vals=v,
                  mean=jf(st.mean(v)), sd=jf(st.stdev(v)) if len(v) > 1 else None,
                  delta=[r["delta"] for r in rs], binds=[r["binds"] for r in rs],
                  clamp_calls=[r["clamp_calls"] for r in rs],
                  wall=[r["wall_s"] for r in rs],
                  binds_total=sum(r["binds"] or 0 for r in rs),
                  window=[r["window"] for r in rs])
ns_ref = agg.get("ns32", {}).get("mean")
if ns_ref:
    for m, a in agg.items():
        a["penalty_vs_ns32"] = jf(a["mean"] - ns_ref)
        a["relative"] = jf(a["mean"] / ns_ref - 1)

out = dict(experiment=("E1 seeds added in round 15: E4M3 K=4 + clamp (2x2 grid x clamp, "
                       "four cells) plus seeds 2 and 3 of the other conditions"),
           steps=STEPS, params=R["e1"]["config"]["params"], corpus=R["e1"]["corpus"],
           device=R.get("meta", {}), planned=R["e1"].get("planned"), rows=rows,
           by_mode=agg,
           note=("Measured in this notebook on a fresh T4 runtime. Same corpus, model, "
                 "optimiser hyper-parameters and K as the other ten E1 runs; within "
                 "e4m3 K=4 the only difference between the two arms is clamp=True."))
R["e1"]["new_runs"] = out
R["summary"] = {"E1_new_runs": out}
save()

print("%-20s %-24s %8s %8s %8s %6s %6s %6s" % ("run", "arithmetic", "val", "steps",
                                               "delta", "binds", "calls", "wall"))
for r in rows:
    print("%-20s %-24s %8s %8s %8s %6s %6s %6s" % (
        r["run"], r["arithmetic"],
        "%.4f" % r["val"] if r["val"] is not None else "-",
        r["steps"], "%.3e" % r["delta"] if r["delta"] is not None else "-",
        r["binds"], r["clamp_calls"], r["wall_s"]))
print()
for m, a in agg.items():
    print("%-16s n=%d mean %.4f sd %s" % (
        m, a["n"], a["mean"],
        "%.4f" % a["sd"] if a["sd"] is not None else "n/a"))
    for w in a["window"]:
        if w:
            print("   window escape (sigma_est/ub) per round:",
                  {k: (round(v["median"], 3), round(v["max"], 3), round(v["frac_gt_101"], 3))
                   for k, v in w.items()})
print()
print("RESULTS FILE:", RES, os.path.getsize(RES), "bytes")
try:
    from google.colab import files
    files.download(RES)
    print("download started:", RES)
except Exception as e:
    print("download failed:", e)
print("E4M3CLAMPJSON " + json.dumps(out))'''

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
code = lambda s: {"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": s.splitlines(True)}

cells = [
    md("""# E1 — fourth arm and extra seeds (paper 17)

Round 14 (A7) left one hole in E1: the table had `E2M1 K=4 + clamp` but no
`E4M3 K=4 + clamp`, so grid width and the clamp were confounded. This notebook adds
that arm — **two seeds, nothing else** — completing the 2x2 design
(E4M3 / E2M1) x (clamp / no clamp) at `K = 4`.

Everything is taken verbatim from `colab_gpu_scaleup.ipynb`: the same ~14.36M-parameter
pre-norm causal LM, Muon (momentum 0.95 Nesterov, `lr = 0.02*0.2*sqrt(max shape)`),
Adam 6e-3, `K = 4` (or 6 for fp32/bf16), `ell0 = 1e-2`, wikitext-103-raw shard 00000
byte level (train 15,680,000 / val 320,000 tokens, both asserted), `STEPS = 514`.
Three changes, all visible below: `MODES` gains `e4m3_k4_clamp`, `STEPS` is fixed at 514
instead of being re-derived by the timing probe, and the corpus refuses any fallback text.

Run order (each run is saved to `/content/gpu_e1_e4m3_clamp.json` and echoed as one
`RUNJSON` line, so a quota cut costs at most the run in flight):

1. `e4m3_k4_clamp` s0, s1 — the arm itself (~11 min)
2. seed 2 of `e4m3_k4`, `e4m3_k4_clamp`, `fp4_k4_clamp`, `bf16`, `ns32` (~21 min)
3. seed 3 of those five plus `fp4_k4_noclamp` s2 (~27 min)

About an hour if the free T4 quota allows it; the summary cell can be run at any point."""),
    md("## 0. Environment\n\nStops loudly if no CUDA device is present."),
    code(env),
    md("## 1. Shared definitions (verbatim from the CPU pilots)"),
    code(defs),
    md("## 2. Smoke test — the torch port must reproduce the numpy definitions"),
    code(smoke),
    md("## 3. Corpus — wikitext-103-raw, byte level, no fallback"),
    code(corpus),
    md("## 4. Model, optimiser, training loop (verbatim) — `MODES` + `e4m3_k4_clamp`, `STEPS = 514`"),
    code(model),
    md("## 5. The runs — priority order, per-run save + `RUNJSON` echo"),
    code(run_cell),
    md("## 6. Every run in this notebook: table, per-condition statistics, JSON download"),
    code(summary),
]

for i, c in enumerate(cells):
    if c["cell_type"] == "code":
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write("".join(c["source"]))
            name = f.name
        try:
            py_compile.compile(name, doraise=True)
        except py_compile.PyCompileError as e:
            print("SYNTAX ERROR in cell", i, e)
            sys.exit(1)
        print("cell %d: py_compile ok (%d lines)" % (i, len(c["source"])))

out_nb = {"cells": cells, "metadata": nb.get("metadata", {}), "nbformat": 4,
          "nbformat_minor": nb.get("nbformat_minor", 0)}
NB_OUT.write_text(json.dumps(out_nb, indent=1, ensure_ascii=False))
print("wrote", NB_OUT, NB_OUT.stat().st_size, "bytes")
