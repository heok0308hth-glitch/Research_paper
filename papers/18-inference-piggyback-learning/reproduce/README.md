# Reproduction archive — Inference-Piggybacked Adaptation with Fused Head Streaming

Experiment scripts, raw JSON, the literature scan and the typesetting pipeline of the paper
*Inference-Piggybacked Adaptation with Fused Head Streaming: One ordinary inference pass as one learning step:
zeroth-order probes, forward-mode ghosts and the exact gradient* (single author).  The framework keeps the
name IP-ZOA (Inference-Piggybacked Zeroth-Order Adaptation) from the version in which the finite-difference
probe was its only estimator.

Every number in `paper.md` and `paper.tex` is a field of one of the JSON files here, and
`verify_numbers.py` checks that in both files (795 checks, including the derived
values in `results_review.json`).

## Contents

| path | what it is |
|---|---|
| `moe_retention.py` | base-domain retention of the MoE sockets (Table 5, §5.11): re-runs the recorded L6-target arm (lr 3e-3, seeds 0-4) and evaluates the base task L1 through the adapted socket → `results_moe_retention.json` |
| `core_models.py`, `methods.py`, `nn.py` | the shared task/backbone definitions the drivers import (also used by the earlier paper in the same line of work) |
| `03_paper18_ipzoa_v2.json` | the 7B run record (Qwen2.5-7B on two T4s, 2026-12-13), the raw data behind Tables 7 and 8 |
| `exp5_vision.py` | the bias check of §2.3 (`python exp5_vision.py bias`): all $2^{16}$ Rademacher sign patterns on a $P=16$ socket, both estimators against one prediction, and the two identities of the proof → `results_vision.json`; the same file also holds the vision grid and the cosine estimates (§4.2, Table 3, Figure 2) |
| `exp9_nfuse_ablation.py` | one-sided FZOO against the symmetric two-point estimate at equal probe count and at equal ghost rows (§5.10, Table 13 and the direction cosines) → `results_nfuse.json` |
| `exp10_weak_feedback.py` | labels, sparse labels and one-bit feedback (§5.11, Table 14) → `results_weak.json` |
| `exp11_echo_probe.py` | the direction-echo probe, the EMA alignment and the task switch (§5.12, Table 15) → `results_echo.json` |
| `exp12_real_gpt2.py` | a real pretrained model, distilgpt2 through onnxruntime, on real text (§5.13, Table 16, Figure 5): `prep` builds the corpus, the ONNX graph with the hidden state exposed and the PCA tap; `lrgrid`, `run`, `cos`, `cost` → `results_real.json`, `data_real/`, `cache_real/` |
| `make_fig_real.py` | Figure 5 (`figures/real_model.png`) from `results_real.json` |
| `pig_extra.py` | the estimator both of the above share: arbitrary losses and prescribed probe sets |
| `pb_core.py`, `piggyback.py`, `prep_models.py`, `exp1_learn.py` | the framework the experiments import: backbones and taps, the socket, the probe families, Adam, the anchor guard, the learning-rate grid |
| `fused_bench.c` | the C kernel benchmark of §5.9, Table 12: inference-only, head-fused, unfused two-pass and dense paths, with a libm and a polynomial exponential → `results_bench*.json` |
| `summarize_bench.py` | turns the raw C benchmark into `results_bench.json` (ratios against the FLOP model, the measured/model spread) |
| `make_fig_bench.py` | Figure 4 (`figures/c_bench.png`) from `results_bench.json`; the same run whose rows appear in Table 12 |
| `lit_survey.py`, `lit_analyze.py` | the OpenAlex/arXiv collection and the condition tagging behind §7.3 → `lit_analysis.json` (9,878 unique, 5,337 relevance-vetted, the intersection table) |
| `run_k64_seq.py`, `run_k_seq.py`, `summarize_k64.py` | the seven-seed extension of §5.13 (`results_k64_7seed.json`, parts in `k64_parts/`): the same driver, hidden-state cache and protocol as `exp12_real_gpt2.py`, for seeds 2–6 at $k=64$ and $k=32$, plus the paired test |
| `exp13_drift_v2.py`, `exp13_grid.py`, `analyze_drift.py` | §6.4 and Table 24: nine drift-guard variants over corruption levels and a task-switch stream → `results_drift_v2.json`, `results_drift_v2_summary.json` |
| `exp16_drift_v6.py` | §6.4 and Table 24b: drift guard v6, a label-free monitor of the input distribution (bigram total variation for token inputs, mean-shift Hotelling $T^2$ for continuous features) that separates damaged feedback from a genuine change of task, with the release/re-anchoring state machine and the ablation variants → `results_drift_v6.json`, `results_drift_v6_summary.json` |
| `exp14_audio_diag.py` | §5.7 and Table 11: the speaker warp's geometry ($\|S^{-1}\|_2=5.29$), the MMSE ceiling, rank and capacity sweeps, the overfitting check → `results_audio_diag.json` |
| `exp15_moe_prefetch.py`, `exp15_driver.py` | §5.14 and Tables 18–19: the synthetic top-2 MoE, per-expert sockets, prefetch coverage and routing invariance (Proposition 5) → `results_moe.json`, `moe_model.npz` |
| `verify_numbers.py` | the v7 number audit: 140 location-tied checks built from record keys, plus a value space generated from every JSON here (and in `review/`) that every remaining numeric token must belong to, plus declared non-measurement constants.  No measured value and no string literal is accepted as a constant (see the module docstring) |
| `exp2_cost.py` | the original cost model of Section 5.3 (v1, kept for the record and for the constants `exp2b_cost.py` imports: `ARCH`, `E_BIT`, `E_FLOP`, `BW`, `TFLOPS`, `SLC`, `INEFF`, `THERM`) → `results_cost.json`.  Its two accounting errors are superseded by `exp2b_cost.py`; re-running it reproduces every modelled field exactly and only the wall-clock `measured.*` entries differ by host |
| `03_paper18_7b_ipzoa_v6.py` | the v6 7B rerun (Kaggle kernel `taehyeokheo/q7b-paper18-ipzoa-v6`, two T4 GPUs): 240 **distinct** windows taken once (P2) against the v5 48-window resample (P1), every learning rate chosen on a development split of separate files, plus the SPSA `|cos|` diagnostic → `03_paper18_ipzoa_v6.json` |
| `review/` | the v6 review experiments (JVP ghost, toy re-runs with rank-1/JVP arms, the cosine law Monte Carlo, the serving-basis overhead, the 7B re-analysis and the Qwen2.5-0.5B protocol study): scripts, `results/` and a README with the exact commands |
| `review/paper18-s26-bench.apk` | the Android build of the two kernels (`fused_bench.c`, `jvp_bench.c`) behind JNI, with a NEON 4x4 dot product, libm `expf`, C-side timing and battery power sampling; the app that produced Table 8 (§5.7) on a Galaxy S26 |
| `review/s26_bench_parse.py` | turns the three phone reports into `review/s26_real_device_3runs.json`: the per-run raw records, the per-shape medians and ratios over the runs, the sustained-load energy, and the note that the app's `mj_step` field is microjoules per step (732860.22 = 0.733 J), not millijoules |
| `review/s26_real_device_3runs.json` | the Galaxy S26 record of §5.7 and Table 8: `SM-S942N`, Exynos `s5e9965`, Android 17, arm64-v8a, one thread, three runs of the same APK, 5-7 interleaved rounds and 9 s of power sampling per kernel and shape |
| `exp2b_cost.py`, `exp2c_gate.py` | the corrected cost accounting of §2.5 and the sampling gate of §2.6 (Tables 6–7) → `results_cost2.json`, `results_gate2.json` |
| `exp3_redteam.py` | the red-team census of §6: bias/variance against the exact gradient over $\epsilon$, $k$ and dimension, bit-identity of the served answer, late vs mid tap, guard and gate → `results_redteam.json`, `results_earlytap.json`, `results_eps_train.json` |
| `exp4_multiseed.py` | the seven-seed summary of the main table (Tables 1–2): mean, sample sd and the 95% $t$ interval → `results_summary.json` |
| `exp7_ood.py` | the in-distribution vs out-of-distribution frontier under weight decay and a norm cap (§5.5) → `results_ood.json` |
| `exp8_profile.py` | measured wall time and memory of one piggybacked step (§5.7): `tracemalloc` peak, `perf_counter` per request, marginal cost of one extra tail row → `results_profile.json` |
| `make_figs2.py` | Figures 1–3 (`figures/curves.png`, `vision_sweep.png`, `pareto.png`) |
| `03_paper18_7b_ipzoa.py` | the Kaggle script of the 7B run (§5.10, Tables 7–8), run as kernel `taehyeokheo/q7b-paper18-ipzoa` v3 on two T4 GPUs → `03_paper18_ipzoa_v2.json` |
| `make_paper_tex.py` | typesets `paper.tex` from `paper.md`; it also asserts that the display equations are numbered 1–13 in order |
| `preamble.tex`, `references.tex`, `algorithm.txt` | the pieces `make_paper_tex.py` splices into `paper.tex` (the ASCII listing of Algorithm 1 is `algorithm.txt`) |
| `exp17_mezo_review.py` | MeZO at its own setting for Table 1 (ZO-SGD with the perturbation restored, learning-rate grid containing 0, development seeds) and through the shared Adam grid -> `results_mezo_review.json` |
| `exp18_drift_heldout.py` | Table 24c: the v6 guard on two drifts it was not designed on ($L5\to L1$, $L5\to L6$) -> `results_drift_v6_heldout.json` |
| `review_fixes.py` | the derived numbers of Sections 2.5, 2.6, 5.9 and 5.15: the streaming exact gradient against autodiff, the serving-pass arithmetic, the sample-complexity and echo values, probe FLOPs, the working set -> `results_review.json` |
| `algorithm.tex` | Algorithm 1 typeset with `algorithmic` (make_paper_tex.py splices it in place of the plain-text listing) |
| `results_*.json` | the raw results behind Tables 1–25 and 24b (`results_real.json` and `results_k64_7seed.json` for §5.13) |

## Building the paper

`paper.tex` is self-contained: from the paper folder,

```bash
tectonic paper.tex
```

rebuilds `paper.pdf` (42 pages). The only external inputs are `figures/*.png`.

To regenerate the LaTeX source from the Markdown original and then check the numbers:

```bash
python3 reproduce/make_paper_tex.py
python3 reproduce/verify_numbers.py
```

## The full experiment set

Every script the paper names is in this folder: `exp2b_cost.py` / `exp2c_gate.py` (the corrected cost
model and the gate, §2.5–2.6, Tables 6–7), `exp3_redteam.py` (the red-team census, §6.1–6.3, Table 9),
`exp4_multiseed.py` (the seven-seed summary of Tables 1–2), `exp7_ood.py` (the out-of-distribution
frontier, §5.5), `exp8_profile.py` (measured wall time and memory, §5.7), `make_figs2.py` (Figures 1–3)
and `03_paper18_7b_ipzoa.py`, the Kaggle script of the 7B run (§5.10) that writes
`03_paper18_ipzoa_v2.json`. The four backbones that `exp1`–`exp4`, `exp9`–`exp11` and `exp17` load are
rebuildable by `prep_models.py` rather than shipped as weight files; everything those experiments
produced is in the `results_*.json` files, and the numbers quoted in the paper are checked against
them. `exp5_vision.py bias` trains its own $P=16$ speech socket and needs no cache;
its other two modes, like `exp9`–`exp11`, need the four backbones that `prep_models.py` rebuilds,
the one input this archive does not carry.

## The real-model run (§5.13)

`exp12_real_gpt2.py` is self-contained apart from two downloads that `prep` performs: the fp32
ONNX export of distilgpt2 (`Xenova/distilgpt2`, 328 MB, placed in `models/distilgpt2/` or the
directory named by `$DISTILGPT2_DIR`) and the text streams (Project Gutenberg 1342 and five
CPython standard-library modules, into `data_real/`). `prep` then exposes the LM-head input as a
graph output, tokenises the streams with a GPT-2 byte-level BPE written in the script, caches the
hidden states of 300 training and 54 evaluation windows (`cache_real/`) and saves the 64
dimensional PCA tap. The runs afterwards need no network:

```bash
python exp12_real_gpt2.py prep
python exp12_real_gpt2.py lrgrid bp 0.003 180 99      # learning-rate grid, dev seed
python exp12_real_gpt2.py run bp 0.003 0 300          # socket BP, seeds 0-2
python exp12_real_gpt2.py run zoa 0.003 0 300         # IP-ZOA, k=32 by default
python exp12_real_gpt2.py run zoa 0.003 0 300 64      # k=64
python exp12_real_gpt2.py cos 12 32                   # direction cosine against the exact gradient
python make_fig_real.py
```

On the two cores used here a socket-BP run of 300 requests takes about 30 s and an IP-ZOA run at
$k=32$ about 75 s (the forward passes are cached; one 32-token forward costs 0.035 s).
