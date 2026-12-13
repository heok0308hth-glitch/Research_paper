# Independent re-implementation (Appendix J)

Three scripts written from the descriptions in the paper, reusing none of the measurement
scripts in `../scripts`. Each writes one JSON file beside itself, and Appendix J quotes those
files.

| script | what it checks | output |
|---|---|---|
| `check_formats.py` | `q_p` of equation (2) against the hardware grids (ml_dtypes for E2M1, E5M2, E4M3, bf16; NumPy for fp16, fp32) on 2×10^5 log-uniform samples inside each format's normal range, and the cast rms against `u/sqrt(3)` | `results_formats.json` |
| `check_perturbation.py` | the two-term formula of Theorem 1 against central finite differences; the Hadamard/Cauchy bound of Proposition 1 over 2000 random spectra; the first-order constant of the rectangular case by hill climbing and Nelder–Mead; the finite-*t* ratios of the Remark 1 example; a symmetric perturbation | `results_perturbation.json` |
| `check_design_floor.py` | the reference design from an independent Remez exchange (cushion 0.02, safety 1.01 on all steps but the last), its window, `E_K` and the prefix sensitivities `S(t)`; the kernel error at `d = 64`, `ell = 1e-3` in the paper's grids and in two hardware grids; the law evaluated with its own `E_K` and `Sbar` | `results_design.json` |

`indep_polar.py` is the library the three scripts share: `qbits`, the hardware casts, the
minimax quintic and the design, the orbit and its sensitivities, the kernel, the polar factor,
and the first-order formula.

Run them with NumPy, SciPy and `ml_dtypes`:

```sh
python3 indep_polar.py            # a self-test of the design and one kernel call
./run_all.sh                      # the three checks, in order
```

What the re-implementation reproduces: `S(t)` for the `K = 7` design at `ell = 1e-3`
(22.2, 55.5, 173, 418, 610, 69, 2.5×10^-3), `E_K = 1.02×10^-8`, `Sbar(6) = 609.6`, the peak
76.9 at `t = 3` for `ell = 1e-2`, the hardware bf16 cast bit for bit against `q_9`, and the
terminal-value law's collapse at `K = 7` to 5.5×10^-4. The kernel medians differ from the
original in the third digit because the matrices are its own random draws.

What it does not do: it does not read the original JSON files, and it does not re-run the
training experiments, the census, or the Transformer.
