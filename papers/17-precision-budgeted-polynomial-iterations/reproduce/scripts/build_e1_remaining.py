#!/usr/bin/env python3
"""Build `reproduce/colab_gpu_e1_remaining7.ipynb` from `reproduce/colab_gpu_scaleup.ipynb`.

Why a separate notebook: the first T4 session finished 3 of E1's 10 runs
(ns32 s0/s1, bf16 s0) before the runtime was reassigned.  E2 and E3 are done.
This notebook reuses the *verbatim* definition / smoke / model cells of the
original so the remaining seven runs are the same experiment, and
  * fixes STEPS at 514 (the value the first three runs used),
  * refuses any corpus other than the wikitext-103 shard (hard assert),
  * runs only the seven missing (mode, seed) pairs, saving after every run,
  * writes /content/gpu_e1_results.json and downloads it,
  * merges the three transcribed runs into one 10-run table.
"""
import json
import os
import py_compile
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get("PAPER_WORK", "."))   # holds reproduce/ and the notebook
NB_IN = ROOT / "reproduce" / "colab_gpu_scaleup.ipynb"
NB_OUT = ROOT / "reproduce" / "colab_gpu_e1_remaining7.ipynb"

nb = json.loads(NB_IN.read_text())


def src(i):
    return "".join(nb["cells"][i]["source"])


env = src(2)
defs = src(4)
smoke = src(6)
model = src(13)

# ---------------------------------------------------------------- 1. env cell
old = 'RES = "/content/gpu_scaleup_results.json"'
assert old in env
env = env.replace(old, 'RES = "/content/gpu_e1_results.json"')

# ---------------------------------------------------------------- 2. corpus cell
corpus = '''CORPUS_CHARS = 16_000_000
PARQUET = "/content/wt103-00000.parquet"
URLS = [
    ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
     "wikitext-103-raw-v1/train-00000-of-00002.parquet"),
    ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
     "wikitext-103-raw-v1/train-00000-of-00002.parquet?download=true"),
]


def get_text():
    """wikitext-103-raw shard 00000, joined; NO fallback corpus.

    The three completed runs were trained on this exact text, so a fallback
    (e.g. tinyshakespeare) would silently make the seven new runs a different
    experiment.  If the shard cannot be fetched the cell stops here.
    """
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
assert len(tr) == 15_680_000 and len(va) == 320_000, "token split differs from the first session"
R.setdefault("e1", {}).setdefault("runs", {})
R["e1"]["corpus"] = {"source": URLS[0], "name": "wikitext-103-raw (byte-level)",
                     "train_tokens": int(len(tr)), "val_tokens": int(len(va)),
                     "encoding": "utf-8 bytes, vocab 256",
                     "sha_check": "first %d bytes of shard 00000-of-00002" % CORPUS_CHARS}
save()'''

# ---------------------------------------------------------------- 3. model cell
old_probe = '''r0 = train_run("ns32", 0, steps=25, eval_every=25)
STEPS = int(max(500, min(1200, 2200.0 / (10 * max(r0["s_per_step"], 1e-3)))))
print("timing probe: %.3f s/step -> STEPS = %d for ten runs in ~2400 s"
      % (r0["s_per_step"], STEPS))'''
assert old_probe in model
new_probe = '''r0 = train_run("ns32", 0, steps=25, eval_every=25)
_probe = int(max(500, min(1200, 2200.0 / (10 * max(r0["s_per_step"], 1e-3)))))
STEPS = 514                     # the value the first three completed runs used
print("timing probe: %.3f s/step (a re-probe would pick %d); STEPS fixed at %d "
      "so the seven runs stay comparable with ns32 s0/s1 and bf16 s0"
      % (r0["s_per_step"], _probe, STEPS))'''
model = model.replace(old_probe, new_probe)


def loop_cell(runs, title):
    body = ",\n".join("    (%r, %r, %d)" % r for r in runs)
    return '''# __TITLE__
RUN_LIST = [
__BODY__,
]
BUDGET_S = 3600
for key, mode, seed in RUN_LIST:
    done = R["e1"]["runs"].get(key, {})
    if done.get("finished") and done.get("steps_run", 0) >= STEPS:
        print("skip", key, "(already finished at %s steps)" % done.get("steps_run"))
        continue
    left = BUDGET_S - (time.time() - t0_run)
    print("run", key, "steps", STEPS, "budget %.0f s" % left, flush=True)
    r = train_run(mode, seed, steps=STEPS, max_s=max(300.0, left - 120.0))
    R["e1"]["runs"][key] = r
    save()
    print("  -> %s val %s steps %d %.1f s delta %s binds %d finished %s"
          % (key, r["final_val"], r["steps_run"], r["wall_s"], r["delta_mean"],
             r["binds"], r["finished"]), flush=True)
    print("RUNJSON " + json.dumps({k: r.get(k) for k in
          ("mode", "seed", "K", "cast", "clamp", "bits", "steps_run", "finished",
           "budget_stopped", "div_step", "final_val", "last_train_loss", "tokens",
           "wall_s", "s_per_step", "params", "binds", "delta_mean", "delta_max",
           "delta_n", "val_curve", "window")}), flush=True)
R["e1"]["skipped"] = sorted(k for k in set(R["e1"].get("skipped", []))
                            | {k for k, m, s in RUN_LIST}
                            if not R["e1"]["runs"].get(k, {}).get("finished"))
R["e1"]["steps"] = STEPS
save()
print("block done; finished in this notebook:",
      sorted(k for k in R["e1"]["runs"] if R["e1"]["runs"][k].get("finished")))'''.replace(
        "__TITLE__", title).replace("__BODY__", body)


part1 = '''t0_run = time.time()
''' + loop_cell([("bf16_s1", "bf16", 1),
                 ("e4m3_k4_s0", "e4m3_k4", 0),
                 ("e4m3_k4_s1", "e4m3_k4", 1)],
                "remaining runs, block 1 of 2  (bf16 s1, e4m3_k4 s0/s1)")

part2 = '''t0_run = time.time()
''' + loop_cell([("fp4_k4_clamp_s0", "fp4_k4_clamp", 0),
                 ("fp4_k4_clamp_s1", "fp4_k4_clamp", 1),
                 ("fp4_k4_noclamp_s0", "fp4_k4_noclamp", 0),
                 ("fp4_k4_noclamp_s1", "fp4_k4_noclamp", 1)],
                "remaining runs, block 2 of 2  (fp4 clamp / no-clamp)")

summary = '''import statistics as st

PRIOR = {   # cell output of the first session (2026-12-10, before the runtime was reassigned)
    "ns32_s0": dict(final_val=2.4550, delta=0.0,    binds=0, wall_s=179),
    "ns32_s1": dict(final_val=2.4556, delta=0.0,    binds=0, wall_s=177),
    "bf16_s0": dict(final_val=2.4603, delta=0.0471, binds=0, wall_s=197),
}
ORDER = [("ns32", 0), ("ns32", 1), ("bf16", 0), ("bf16", 1),
         ("e4m3_k4", 0), ("e4m3_k4", 1),
         ("fp4_k4_clamp", 0), ("fp4_k4_clamp", 1),
         ("fp4_k4_noclamp", 0), ("fp4_k4_noclamp", 1)]
MODES_INFO = {"ns32": "fp32, K=6", "bf16": "bf16, K=6", "e4m3_k4": "e4m3, K=4, no clamp",
              "fp4_k4_clamp": "e2m1(fm4), K=4, clamp", "fp4_k4_noclamp": "e2m1(fm4), K=4, no clamp"}

rows = []
for mode, seed in ORDER:
    key = "%s_s%d" % (mode, seed)
    r = R["e1"]["runs"].get(key)
    if r and r.get("steps_run", 0) > 0:
        rows.append(dict(run=key, mode=mode, seed=seed, source="this session",
                         val=r["final_val"], steps=r["steps_run"], delta=r.get("delta_mean"),
                         binds=r.get("binds"), wall_s=round(r.get("wall_s", 0), 1),
                         tokens=r.get("tokens"), last_train=r.get("last_train_loss"),
                         window=r.get("window")))
    elif key in PRIOR:
        p = PRIOR[key]
        rows.append(dict(run=key, mode=mode, seed=seed, source="first session (transcribed)",
                         val=p["final_val"], steps=514, delta=p["delta"], binds=p["binds"],
                         wall_s=p["wall_s"], tokens=514 * 32 * 256, last_train=None,
                         window=None))
    else:
        rows.append(dict(run=key, mode=mode, seed=seed, source="NOT RUN",
                         val=None, steps=None, delta=None, binds=None, wall_s=None,
                         tokens=None, last_train=None, window=None))

by_mode = {}
for r in rows:
    if r["val"] is not None:
        by_mode.setdefault(r["mode"], []).append(r["val"])
agg = {}
for m, v in by_mode.items():
    agg[m] = dict(n=len(v), mean=jf(st.mean(v)), sd=jf(st.stdev(v)) if len(v) > 1 else None,
                  vals=v, arithmetic=MODES_INFO[m])
ns_ref = agg.get("ns32", {}).get("mean")
if ns_ref:
    for m, a in agg.items():
        a["penalty_vs_ns32"] = jf(a["mean"] - ns_ref)
        a["relative"] = jf(a["mean"] / ns_ref - 1)

out = dict(steps=STEPS, n_runs=len([r for r in rows if r["val"] is not None]),
           params=R["e1"]["config"]["params"], corpus=R["e1"]["corpus"],
           rows=rows, by_mode=agg,
           note=("3 of the 10 runs (ns32 s0/s1, bf16 s0) were measured in the first T4 "
                 "session; their per-run JSON was lost with the runtime and only the "
                 "printed cell output survives, which is what PRIOR transcribes. "
                 "The other seven rows were measured here."))
R["e1"]["combined"] = out
R["summary"] = {"E1": out}
save()

print("%-20s %-22s %8s %8s %8s %6s %6s" % ("run", "arithmetic", "val", "steps", "delta", "binds", "wall"))
for r in rows:
    print("%-20s %-22s %8s %8s %8s %6s %6s" % (
        r["run"], MODES_INFO[r["mode"]],
        "%.4f" % r["val"] if r["val"] is not None else "-",
        r["steps"], "%.3e" % r["delta"] if r["delta"] is not None else "-",
        r["binds"], r["wall_s"]))
print()
for m, a in agg.items():
    print("%-16s n=%d mean %.4f sd %s  penalty %s" % (
        m, a["n"], a["mean"],
        "%.4f" % a["sd"] if a["sd"] is not None else "n/a",
        "%+.4f" % a["penalty_vs_ns32"] if "penalty_vs_ns32" in a else "-"))
print()
print("RESULTS FILE:", RES, os.path.getsize(RES), "bytes")
try:
    from google.colab import files
    files.download(RES)
    print("download started:", RES)
except Exception as e:
    print("download failed:", e)
print("E1JSON " + json.dumps(out))'''

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
code = lambda s: {"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": s.splitlines(True)}

cells = [
    md("""# E1 — the seven remaining runs (paper 17, *Precision-Budgeted Polynomial Iterations*)

Free Colab **T4**. E2 and E3 are finished and are not re-run here. Of E1's ten
`(arithmetic mode, seed)` runs — a ~14.36M-parameter pre-norm causal LM trained with
Muon, 514 steps, 4.21M byte tokens per run, wikitext-103-raw — the first session
completed `ns32_s0`, `ns32_s1`, `bf16_s0` and lost its runtime. This notebook runs the
other seven:

`bf16_s1`, `e4m3_k4_s0`, `e4m3_k4_s1`, `fp4_k4_clamp_s0`, `fp4_k4_clamp_s1`,
`fp4_k4_noclamp_s0`, `fp4_k4_noclamp_s1`.

Definitions, model, optimiser and corpus code are copied verbatim from
`colab_gpu_scaleup.ipynb`; three things differ, all recorded below: `STEPS` is fixed at
514 instead of being re-derived by the timing probe, the corpus must be the wikitext
shard (any other text stops the cell), and results are saved after every run to
`/content/gpu_e1_results.json` and echoed as `RUNJSON` lines so a lost runtime costs at
most one run.

Expected wall time: about 3.5 min per run, ~25 min for the seven."""),
    md("## 0. Environment\n\nStops loudly if no CUDA device is present."),
    code(env),
    md("## 1. Shared definitions (verbatim from the CPU pilots)"),
    code(defs),
    md("## 2. Smoke test — the torch port must reproduce the numpy definitions"),
    code(smoke),
    md("## 3. Corpus — wikitext-103-raw, byte level, no fallback"),
    code(corpus),
    md("## 4. Model, optimiser, training loop (verbatim) — STEPS fixed at 514"),
    code(model),
    md("## 5. The seven remaining runs — per-run save + `RUNJSON` echo"),
    code(part1),
    code(part2),
    md("## 6. Ten-run table, per-condition statistics, JSON download"),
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
