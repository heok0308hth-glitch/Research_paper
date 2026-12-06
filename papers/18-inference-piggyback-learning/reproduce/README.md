# Reproduction archive — Inference-Piggybacked Zeroth-Order Adaptation with Fused Head Streaming

Experiment scripts, raw JSON, the literature scan and the typesetting pipeline of the paper
*Inference-Piggybacked Zeroth-Order Adaptation with Fused Head Streaming: One ordinary inference pass as one learning step*
(single author).

Every number in `paper.md` and `paper.tex` is a field of one of the JSON files here, and
`verify_numbers.py` checks that in both files (474 checks).

## Contents

| path | what it is |
|---|---|
| `exp5_vision.py` | the bias check of §2.3 (`python exp5_vision.py bias`): all $2^{16}$ Rademacher sign patterns on a $P=16$ socket, both estimators against one prediction, and the two identities of the proof → `results_vision.json`; the same file also holds the vision grid and the cosine estimates (§4.2, Table 3, Figure 2) |
| `exp9_nfuse_ablation.py` | one-sided FZOO against the symmetric two-point estimate at equal probe count and at equal ghost rows (§5.10, Table 18 and the direction cosines) → `results_nfuse.json` |
| `exp10_weak_feedback.py` | labels, sparse labels and one-bit feedback (§5.11, Table 19) → `results_weak.json` |
| `exp11_echo_probe.py` | the direction-echo probe, the EMA alignment and the task switch (§5.12, Table 20) → `results_echo.json` |
| `pig_extra.py` | the estimator both of the above share: arbitrary losses and prescribed probe sets |
| `pb_core.py`, `piggyback.py`, `prep_models.py`, `exp1_learn.py` | the framework the experiments import: backbones and taps, the socket, the probe families, Adam, the anchor guard, the learning-rate grid |
| `fused_bench.c` | the C kernel benchmark of §5.9, Table 17: inference-only, head-fused, unfused two-pass and dense paths, with a libm and a polynomial exponential → `results_bench*.json` |
| `summarize_bench.py` | turns the raw C benchmark into `results_bench.json` (ratios against the FLOP model, the measured/model spread) |
| `make_fig_bench.py` | Figure 4 (`figures/c_bench.png`) from `results_bench.json`; the same run whose rows appear in Table 17 |
| `lit_survey.py`, `lit_analyze.py` | the OpenAlex/arXiv collection and the condition tagging behind §7.3 → `lit_analysis.json` (9,878 unique, 5,337 relevance-vetted, the intersection table) |
| `verify_numbers.py` | cross-checks every number in the manuscript against the JSON above |
| `make_paper_tex.py` | typesets `paper.tex` from `paper.md`; it also asserts that the display equations are numbered 1–12 in order |
| `preamble.tex`, `references.tex`, `algorithm.txt` | the pieces `make_paper_tex.py` splices into `paper.tex` (the ASCII listing of Algorithm 1 is `algorithm.txt`) |
| `results_*.json` | the raw results of the experiments that Tables 1–16 come from |

## Building the paper

`paper.tex` is self-contained: from the paper folder,

```bash
tectonic paper.tex
```

rebuilds `paper.pdf` (27 pages). The only external inputs are `figures/*.png`.

To regenerate the LaTeX source from the Markdown original and then check the numbers:

```bash
python3 reproduce/make_paper_tex.py
python3 reproduce/verify_numbers.py
```

## The full experiment set

The scripts of the remaining earlier experiments (the four-domain training runs beyond
`exp1_learn.py`, the tap and OOD sweeps, the cost and gate arithmetic, the profiler and the
red-team census) are listed in Appendix A of the paper. They are not in this archive; everything
they produced is, in the `results_*.json` files, and the numbers quoted in the paper are checked
against those files. `exp5_vision.py bias` trains its own $P=16$ speech socket and needs no cache;
its other two modes, like `exp9`–`exp11`, need the four backbones that `prep_models.py` rebuilds,
the one input this archive does not carry.
