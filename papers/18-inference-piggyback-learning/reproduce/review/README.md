# reproduce/review — experiments added in v6 of Paper 18 (IP-ZOA)

Every script reads the paper's own framework (`reproduce/pb_core.py`, `piggyback.py`, `prep_models.py`) and writes a JSON record under `results/`. Place this folder at `papers/18-inference-piggyback-learning/reproduce/review/` and pass `..` (the `reproduce/` folder) where a script asks for it.

| script | what it produces | manuscript |
|---|---|---|
| `jvp_ghost.py` | forward-mode (JVP) ghost branch for token-shared heads | Prop. 4, §2.5 |
| `check_jvp.py ..` | JVP vs exact gradient vs two-point FD on LLM / speech / diffusion | §2.5 (8e-16, 0.7–2.4e-4) |
| `run_toys.py .. <domain> <method> <seeds> [lr]` | 2,000-request streams; methods `pig2d` (published dense two-point), `pig2s`, `pig1s`, `jvp`, `jvp64`, `sbp` | Tables 4–5 (main, OOD) |
| `summarize_toys.py ..` | means, sample sd, 95% CI, paired t tests | §5.1 |
| `e1_cosine_law.py out.json` | Monte Carlo of the k-probe cosine, dense vs rank-1 | Prop. 2′, Table coslaw |
| `e4_overhead.py configs out.json` | serving-basis overhead from public model configs (`configs/`) | Table overhead |
| `e5_reanalysis.py ..` | 4-domain cosine grids vs the χ² law, 7B |cos|, Table 9 medians | §5.10, §6.1–6.2 |
| `e6_qwen.py extract|proto|probes` | Qwen2.5-0.5B: protocol P1 vs P2, bottleneck exact / JVP / FD | §5.12 |
| `jvp_bench.c` | the paper's `fused_bench.c` harness plus a JVP path | §5.7 |

Build the kernel benchmark (bench_base.c is `fused_bench.c` with `main` renamed):

    sed 's/^int main(int argc, char \*\*argv)/int base_main(int argc, char **argv)/' ../fused_bench.c > bench_base.c
    gcc -O3 -march=native jvp_bench.c -o jvp_bench -lm && ./jvp_bench 3 results/bench_jvp_libm.json
    gcc -O3 -march=native -DFASTEXP jvp_bench.c -o jvp_bench_fast -lm && ./jvp_bench_fast 3 results/bench_jvp_fast.json

Toy batch used for the tables (one thread, about 15 minutes on one core):

    export OMP_NUM_THREADS=1
    for dm in llm speech diffusion; do for m in pig2d pig2s pig1s jvp jvp64; do python3 run_toys.py .. $dm $m 0,1,2,3,4,5,6; done; done
    python3 run_toys.py .. diffusion sbp 0,1,2,3,4,5,6 0.003
    python3 run_toys.py .. diffusion sbp 0,1,2,3,4,5,6 0.01
    python3 run_toys.py .. speech sbp 0,1,2,3,4,5,6 0.003
    python3 summarize_toys.py ..

Qwen2.5-0.5B (CPU, 2 threads, about 45 minutes in all): place the Hugging Face files of `Qwen/Qwen2.5-0.5B` under `models/qwen2.5-0.5b/` and the WikiText-2 raw parquet files (test, validation) under `data/`; the code windows are read from the local Python standard library (`PY_STDLIB`, default: the running interpreter's; the runs used Python 3.13.18, whose file contents fix the token streams).

    NT=2 python3 e6_qwen.py extract && NT=2 python3 e6_qwen.py proto && NT=2 python3 e6_qwen.py probes

Host of the recorded runs: Intel Xeon @ 2.30 GHz, 2 vCPUs, Ubuntu 24.04, Python 3.13.18, numpy 2.5.3, scipy 1.18.1, torch 2.15.0+cpu, transformers 5.27.1, gcc 13.3.

## Record fixes after the v6 build

* `e5_reanalysis.py`, `chi_law()`: the first version integrated `scipy.stats.chi2.pdf` over a
  linear grid, and at `k_eff = 384` the pdf underflows at the nodes `quad` samples, so
  `results/e5_reanalysis.json` stored `7.23e-26` where the expectation is `0.5220`.  The
  function now builds the same expectation on a fixed grid from `lgamma` (log-space
  weights, normalised) and reproduces the values at `k <= 96` to `1e-15` while giving
  `0.52197` at `k = 384` (the number the manuscript quotes as 0.5220).  Rerun:
  `python3 e5_reanalysis.py ..` from this folder.
* `results/e5_reanalysis.json` in this folder is the record produced by the fixed script.
