# Supplementary material

Scripts, results and the paper's sources for *Low-Precision Polar Iterations for Muon: A
Proven Subspace Floor and a Calibrated Sensitivity Law* (double-blind submission).

Every experiment is one script that writes one JSON file, and the text of the paper quotes the
JSON. The whole CPU sequence takes about five hours on one core: two for the Transformer, one
more for its window census over the full run, twenty minutes for the momentum ablation, and the
rest for the sweeps.

## Contents

| path | what it is |
|---|---|
| `scripts/pilot*.py` | one script per experiment; each writes one `*_results.json`. Names record the order the experiments were run in, not the order of the paper's sections |
| `results/*_results.json` | what those scripts wrote. Every number in the paper is a field of one of these files, or a value derived from one by `scripts/derived_checks.py` |
| `logs/*_run.log` | the printed report of the scripts that print one |
| `pilot11_momentum.npz`, `pilot21_momenta.npz` | the measured momentum matrices: 500 from the Muon loop of §6.3, 80 from the five-layer digits run of §6.6 |
| `paper/` | the manuscript's sources (TMLR style, sections, appendix A–L, figures, bibliography) with the number ledger and `verify_numbers.py`, `build.sh` — see `paper/README.md` |
| `independent/` | the re-implementation of Appendix J: three scripts, the library they share, and their JSON. Reuses no code from `scripts/` — see `independent/README.md` |
| `colab_gpu_scaleup.ipynb` | the GPU replication of Appendix K: the storage model at $d = 1024$–4096, the orbit in real CUDA dtypes, and a 14.36M-parameter training loop. Written for a free Colab T4 runtime |
| `colab_gpu_e1_remaining7.ipynb` | the seven training runs of that stage the first session did not reach, built from the original notebook's cells by `scripts/build_e1_remaining.py`; `colab_gpu_e1_remaining7.executed.ipynb` is the executed copy, its output included |
| `colab_gpu_e1_e4m3_clamp.ipynb` | the fourth cell of the grid $\times$ clamp design (E4M3 at $K = 4$ with the clamp) and seeds 2--3 of the other conditions, built by `scripts/build_e1_e4m3_clamp.py`; `.executed.ipynb` is the executed copy, the RUNJSON lines of its nine finished runs included |
| `colab_gpu_e1_4runs.ipynb` | the four runs that completed the seed count (E2M1+clamp s3, bf16 s3, fp32 s3, E2M1 s2), the round-15 notebook's cells with its `RUN_LIST` cut to those four; `.executed.ipynb` is the saved copy, whose cell-output RUNJSON lines cover three of the four |
| `results/gpu_results_transcribed.json` | the values the first session produced on a T4, transcribed from the cell output (the runtime's own JSON was lost when the session was reassigned) |
| `results/gpu_e1_results_full10.json`, `results/gpu_e1_e1_summary.json` | every training run and the per-condition summary (mean, sd, penalty, clamp binds, bind rate, wall-clock) over twenty-three runs, assembled by `scripts/assemble_e1_round15.py` and then `scripts/assemble_e1_round16.py`; `gpu_e1_e1_summary_preround15.json` is the ten-run state and `gpu_e1_e1_summary_r15.json` the nineteen-run state they were merged from. Appendix K and §6.5 quote the twenty-three-run file |
| `results/gpu_e1_e4m3_clamp.json` | the nine round-15 runs as transcribed from the executed notebook's cell output, which is what `assemble_e1_round15.py` merges |
| `results/gpu_e1_4runs.json` | the four round-16 runs as the T4 runtime wrote them (per-run validation curves and the window histograms included), downloaded from `/content/gpu_e1_4runs.json`; this is what `assemble_e1_round16.py` merges |
| `scripts/pilot35_grid_convergence.py`, `results/pilot35_grid_convergence.json` | $\Sbar(K)$ against 100--64,000 grid points, both implementations, and where the maximum sits. Appendix E quotes this file |
| `scripts/spectral_factor_check.py`, `results/spectral_factor_results.json` | $g(\rho)$ as a functional of the spectrum: the operator form, the two closed limits, the quadrature and the error's own profile. Appendix E quotes this file |
| `scripts/derived_checks.py` | recomputes the aggregates the text quotes as arithmetic or as a function of several stored cells (the constant's movement across kernels, the target rule's worst cell, the first-slot premium, the clamp's call count and FLOP share, the Transformer's $\Sbar$ and its $\ell$ range) and writes `results/derived_checks.json` |
| `scripts/gpu_dtype_law.py`, `results/gpu_dtype_law.json` | Appendix K, Table 42: the GPU orbit in real CUDA dtypes against $E_K + c\,u\Sbar$ at each format's kernel index ($u = 2^{-p}$), which is what the table and the text quote |
| `scripts/recompute_7b_v2.py`, `results/recompute_7b_v2.json` | Appendix L, Table 44: the law of §4.1 with $c = 0.142$, $\lambda = 0.91$ and the kernel index of Table 2 applied to 84 weight matrices of a 7B model, with the subspace bound rescaled by $2^{9-p}$ | 
| `results/llm_7b_muon84.json` | the recorded cells of that check: per matrix, the five formats' error and subspace error, $E_K$, $\Sbar$, $\ell$ and the bf16 cast's bound. `recompute_7b_v2.py` reads it |
| `scripts/grab_momenta.py`, `scripts/design.py`, `scripts/run_kernel.py`, `results/kernel_qwen05b.json` | Appendix L, Table 45: the EMA (0.95) of twelve minibatch gradients of a 0.5B model, and the $K = 4$ design at $\ell_0 = 10^{-2}$ replayed on fifteen of those momenta. Needs torch and transformers for the first script, numpy for the other two |
| `scripts/llm_checks.py`, `results/llm_checks_summary.json` | every aggregate of Appendix L: the two tables' cells, the ranges quoted in the text, and the implied constants. It recomputes the shipped `recompute_7b_v2.json` and refuses to run if the two disagree |
| `scripts/theory_checks.py`, `results/theory_checks.json` | the Remark 1 constants of §3: the finite-$t$ ratios, the first-order limit $\sqrt5/2$ and the numerical search against $2/\sqrt3$ |
| `MANIFEST.sha256` | the checksum of every file above (scripts, results, logs, independent, notebook) |
| `MANIFEST-paper.sha256` | the checksum of the manuscript's sources |
| `run_all.sh` | runs every script in the order the tables were produced, then the checks |
| `requirements.txt` | the versions the packaged results were produced with |

## The experiments added after the first submission

| script | what it measures | table |
|---|---|---|
| `pilot32_law_rectangular.py` | the law on 360 rectangular and square cells (six shapes × three dynamic ranges × five precisions × two step counts × two seeds) | §4.1, Table 8 |
| `pilot32b_analyze.py` | the same cells stratified into diverged, unconverged, exact-dominated and floor-dominated, per shape | Table 8 |
| `pilot32c_inrange_outrange.py` | Theorem 1's two terms on the 123 floor-dominated cells: the out-of-range term carries 3.7 times the in-range term on the rectangular ones | §4.2, Table 8 |
| `pilot32d_shape_factor.py` | the shape factor $(1+\lambda\mathbf{1}[m>n])$, $\lambda = 0.91$, fitted on the ratio of the implied constants | §4.1 |
| `pilot33_horizon_seeds.py` | the 601–1,000-step window census of E4M3 and E5M2 on seeds 1 and 2 (100,800 calls each) | App. I |
| `pilot33b_analyze.py` | the three-seed summary of that census, with the prefix check against the stored single-seed run | App. I |
| `pilot34_split_validation.py` | five-fold split of the 192 design-family conditions: $c$ fitted on four folds predicts the fifth within a factor 1.6 in 97–100% of cells | §4.1 |
| `pilot35_grid_convergence.py` | $\Sbar(K)$ on 100 to 64,000 grid points: identical to 0.0000% because the maximum sits on a window end; a grid without the ends loses up to 19.6% | App. E |

## Running

```sh
./run_all.sh          # every experiment, then the static checks  (about five CPU hours)
python3 paper/verify_numbers.py   # the number ledger against the result JSONs
cd paper && ./build.sh            # compile and check the manuscript
./independent/run_all.sh          # the independent checks of Appendix J
```

`run_all.sh` accepts a subset of stages as arguments, so a single table can be reproduced
without the five-hour sequence (`./run_all.sh llm` runs the Appendix L checks, which need only the
recorded JSON and numpy); `python3 scripts/pilot30_long_horizon_census.py --resummarize`
rebuilds a summary from the stored per-call ratios without retraining.

## Determinism

The momentum sequence of §6.3 is reproduced bit for bit by rerunning the exact-arithmetic
trajectory with the same seed. The 1,200-step census writes no wall-clock field, so its JSON is
a function of the seeds; wall-clock measurements are written to separate files
(`results/pilot27_timing.json`), because they are a property of the machine rather than of the
algorithm.

## Anonymity

The archive contains no author name, affiliation, personal address, handle, absolute path or
venue name: not in the scripts, not in the results, not in the manuscript's sources. The one
place where the official style files named the templates they derive from was reworded (see
`paper/README.md`).
