# 수치 대장 — 본문 수치 대 원자료 (자동 생성: verify_numbers.py)

| id | 위치 | 주장 | 인쇄값 | 원자료 | 확인 |
|---|---|---|---|---|---|
| 1.3.06 | 1, 5.2 | median allocation gain | `3.06` | `pilot16_results.json`:3.06 | 확인(문자열) token found (1x in pilot16_results.json) |
| 1.3.7 | 1 | per-call failure rate cut on one task | `3.7` | `pilot25_results.json`:3.7 | 확인(문자열) token found (1x in pilot25_results.json) |
| 1.500 | 1, 4.2, 6.3 | momentum matrices replayed | `500` | `pilot11_results.json`:500 | 확인(문자열) token found (433x in pilot11_results.json) |
| 1.52of54 | 1, 4.2 | square cells within 10% | `52` | `pilot10_results.json`:52 | 확인(문자열) token found (140x in pilot10_results.json) |
| 1.62of62 | 1, 5.1 | defined cells of the stopping rule | `62` | `pilot10b_results.json`:62 | 확인(문자열) token found (97x in pilot10b_results.json) |
| 1.86-100 | 1, 2 | subspace share of the error over 12 cells | `86` | `pilot10_results.json`:86 | 확인(문자열) token found (116x in pilot10_results.json) |
| 2.4 | 2 | grid points of the sensitivity indicator | `400` | `pilot24_results.json`:400 | 확인(문자열) token found (148x in pilot24_results.json) |
| 2.S5 | 2 | prefix sensitivity S(5) | `609` | `pilot24_results.json`:c_design.L0.001_K7.prefix_curve.4 | 확인(값) 609.615 (tol 1) |
| 2.S7 | 2, 6.2 | prefix sensitivity S(7) | `2.5e-3` | `pilot24_results.json`:c_design.L0.001_K7.prefix_curve.6 | 확인(값) 0.00248899 (tol 0.0005) |
| 3.0.258 | 3 | floor at K=7, d=64, p=8, ell=1e-3 | `0.258` | `pilot5c_results.json`:grid_K7.shipped.err8 | 확인(값) 0.257591 (tol 0.001) |
| 3.0.263 | 3, 4.1, 6.7 | floor at K=6, d=64, p=8, ell=1e-3 | `0.263` | `pilot5c_results.json`:grid_K6.shipped.err8 | 확인(값) 0.263191 (tol 0.001) |
| 3.0.394 | 3, 5.2 (fig 1) | floor at K=5, d=64, p=8, ell=1e-3 | `0.394` | `pilot5c_results.json`:grid_K5.shipped.err8 | 확인(값) 0.393675 (tol 0.001) |
| 3.0.49-1.06 | 3 (Rem 2) | predicted/measured over four decades | `0.49` | `pilot19_results.json`:0.49 | 확인(문자열) token found (18x in pilot19_results.json) |
| 3.1.115 | 3 (Rem 1) | finite-t ratio at t=1e-2 | `1.115` | `../reproduce/independent/results_perturbation.json`:remark1.t0.01.ratio | 확인(값) 1.11527 (tol 0.002) |
| 3.16-1048 | 3, Table 1 | envelope looseness | `1048` | `pilot19_results.json`:1048 | 확인(문자열) token found (22x in pilot19_results.json) |
| 3.2.1-14 | 3, Table 1 | Li bound looseness | `2.1` | `pilot10_results.json`:2.1 | 확인(문자열) token found (8x in pilot10_results.json) |
| 3.2.77 | 3, 6.3 | out-of-range over in-range term on real momenta | `2.77` | `pilot11_results.json`:2.77 | 확인(문자열) token found (53x in pilot11_results.json) |
| 3.84-86 | 3 | cast share of the 13 first-order responses | `84` | `pilot17_results.json`:84 | 확인(문자열) token found (277x in pilot17_results.json) |
| 4.0.08 | 4.1 | c across a 37-design family | `-0.08` | `derived_checks.json`:c_design_range.lo | 확인(값) -0.0771482 (tol 0.005) |
| 4.0.58-1.19 | 4.1, 8 | eight-run refit on a held-out grid | `0.58` | `pilot12_results.json`:0.58 | 확인(문자열) token found (1x in pilot12_results.json) |
| 4.0.82-1.34 | 4.1 | ratio over p=6..24 on the reference cell | `0.82` | `pilot7c_results.json`:0.82 | 확인(문자열) token found (5x in pilot7c_results.json) |
| 4.1.58 | 4.1 | argmin worse than the reference design | `1.58` | `pilot7_results.json`:cells.L0.001_K8_p8_d64.objective_over_shipped | 확인(값) 1.58421 (tol 0.005) |
| 4.89pct | 4.2 | cells within +-25% of the proxy | `89` | `pilot18b_results.json`:fit.share_25 | 확인(값) 89.1667 (tol 0.2) |
| 4.E6 | 4.1 | exact error at the reference cell | `1.623e-3` | `pilot7c_results.json`:0.0016226854396080848 | 확인(문자열) token found (34x in pilot7c_results.json) |
| 4.S6 | 4.1, 6.7 | Sbar(6) at ell=1e-3 | `609.6` | `pilot24_results.json`:c_design.L0.001_K6.S_pert | 확인(값) 609.615 (tol 0.5) |
| 4.amend.cov | 4.1, Table 1 | amended law within 1.6 | `100` | `pilot32d_analysis.json`:amended.all.within_1_6 | 확인(값) 100 (tol 1e-09) |
| 4.amend.med | 4.1 | amended law, all floor cells, median | `0.821` | `pilot32d_analysis.json`:amended.all.median | 확인(값) 0.820682 (tol 0.001) |
| 4.amend.range2 | 4.1 | amended law, range upper | `1.29` | `pilot32d_analysis.json`:amended.all.max | 확인(값) 1.29093 (tol 0.005) |
| 4.c.rc | 4.1 | implied c, rectangular | `0.331` | `pilot32b_analysis.json`:transfer.implied_c_rectangular | 확인(값) 0.330755 (tol 0.002) |
| 4.c.sq | 4.1 | implied c, square | `0.173` | `pilot32b_analysis.json`:transfer.implied_c_square | 확인(값) 0.173048 (tol 0.002) |
| 4.cv | 4.1 | five-fold fitted constant | `0.1572` | `pilot34_results.json`:cv.c_fit_mean | 확인(값) 0.157227 (tol 0.001) |
| 4.cv.cov | 4.1 | worst held-out coverage within 1.6 | `97.4` | `pilot34_results.json`:cv.coverage_min | 확인(값) 97.3684 (tol 0.05) |
| 4.cv.covmean | 4.1 | mean held-out coverage | `97.9` | `pilot34_results.json`:cv.coverage_mean | 확인(값) 97.9217 (tol 0.05) |
| 4.cv.hi | 4.1 | largest fold fit | `0.1585` | `pilot34_results.json`:cv.c_fit_max | 확인(값) 0.158493 (tol 0.001) |
| 4.cv.lo | 4.1 | smallest fold fit | `0.1565` | `pilot34_results.json`:cv.c_fit_min | 확인(값) 0.156537 (tol 0.001) |
| 4.cv.sd | 4.1 | five-fold standard deviation | `0.0008` | `pilot34_results.json`:cv.c_fit_sd | 확인(값) 0.000804203 (tol 0.0001) |
| 4.dstar | 4.3 | largest excess at s=1.01, p=4 | `0.0075` | `pilot23_results.json`:0.0075 | 확인(문자열) token found (49x in pilot23_results.json) |
| 4.dstar2 | 4.3 | largest excess at s=1.035, p=4 | `0.048` | `pilot23_results.json`:0.048 | 확인(문자열) token found (4x in pilot23_results.json) |
| 4.fits.log | 4.1 | log-space least-squares c | `0.1572` | `pilot34_results.json`:fits.log_least_squares | 확인(값) 0.157218 (tol 0.0005) |
| 4.fits.rel | 4.1 | relative least-squares c | `0.1426` | `pilot34_results.json`:fits.relative_least_squares | 확인(값) 0.142576 (tol 0.0005) |
| 4.g | 4.2 | profile factor g | `1.31` | `pilot22_results.json`:1.31 | 확인(문자열) token found (26x in pilot22_results.json) |
| 4.held | 4.1 | held-out median predicted/measured | `1.02` | `pilot34_results.json`:folds_detail.0.test_pred_over_meas.median | 확인(값) 1.02741 (tol 0.02) |
| 4.implied | 4.1 | median cell-wise implied c | `0.113` | `pilot34_results.json`:implied_c_spread.median | 확인(값) 0.112985 (tol 0.001) |
| 4.in.cov | 4.1, Table 1 | in-sample coverage within 1.6 | `99.5` | `pilot34_results.json`:in_sample_c_published.within_1_6 | 확인(값) 99.4792 (tol 0.05) |
| 4.in.median | 4.1 | in-sample median with published c | `1.01` | `pilot34_results.json`:in_sample_c_published.median | 확인(값) 1.00989 (tol 0.02) |
| 4.m | 4.2 | residual multiplicity | `1.11` | `pilot22_results.json`:1.11 | 확인(문자열) token found (2x in pilot22_results.json) |
| 4.mant | 4.2 | mantissa factor | `1.471` | `pilot19_results.json`:b1_mantissa.closed_form | 확인(값) 1.47107 (tol 0.001) |
| 4.obs.0.93 | 4.2, 1 (Contributions) | two-term formula on the 123 cells | `0.93` | `pilot32c_results.json`:summary.all.first_median | 확인(값) 0.926229 (tol 0.01) |
| 4.obs.rc | 4.2 | two-term formula, rectangular cells | `0.94` | `pilot32c_results.json`:summary.rectangular.first_median | 확인(값) 0.936896 (tol 0.01) |
| 4.obs.sq | 4.2 | two-term formula, square cells | `0.89` | `pilot32c_results.json`:summary.square.first_median | 확인(값) 0.892992 (tol 0.01) |
| 4.obs.t21 | 4.1, 4.2 | out-of-range over in-range term (synthetic) | `3.74` | `pilot32c_results.json`:summary.rectangular.term2_over_term1_median | 확인(값) 3.74331 (tol 0.01) |
| 4.proxy.604 | 4.2 | held-out median floor over the proxy | `6.04` | `pilot18_results.json`:6.04 | 확인(문자열) token found (12x in pilot18_results.json) |
| 4.proxy.607 | 4.2 | median floor over the proxy | `6.07` | `pilot19_results.json`:config.C18 | 확인(값) 6.073 (tol 0.005) |
| 4.ratio | 4.1 | ratio of implied constants | `1.91` | `pilot32b_analysis.json`:transfer.ratio_rect_over_square | 확인(값) 1.91135 (tol 0.01) |
| 4.rc.med | 4.1 | rectangular floor cells, published law | `0.43` | `pilot32b_analysis.json`:transfer.pred_over_meas_rectangular | 확인(값) 0.42966 (tol 0.01) |
| 4.rc_shapes | 4.1 | implied constants of the four rectangular shapes | `0.319` | `pilot32b_analysis.json`:by_shape.256x128.floor.implied_c.median | 확인(값) 0.319405 (tol 0.005) |
| 4.sq.med | 4.1 | square floor cells, published law | `0.82` | `pilot32b_analysis.json`:transfer.pred_over_meas_square | 확인(값) 0.820682 (tol 0.01) |
| 5.0.0845 | 5.1 | predicted floor at ell=1e-3, p=10 | `0.0845` | `pilot10b_results.json`:0.0845 | 확인(문자열) token found (2x in pilot10b_results.json) |
| 5.0.90 | 5.2 | premium on real momenta, bits | `0.90` | `pilot14_results.json`:0.90 | 확인(문자열) token found (8x in pilot14_results.json) |
| 5.1.16 | 5.1 | worst error over the 62 cells | `1.16` | `derived_checks.json`:target_worst.value | 확인(값) 1.15259 (tol 0.02) |
| 5.1275 | 5.1 | low prediction at alpha=10 | `1275` | `pilot13_results.json`:1275 | 확인(문자열) token found (7x in pilot13_results.json) |
| 5.16.7 | 5.1 | crossing rule cost | `16.7` | `derived_checks.json`:cross_cost.max | 확인(값) 16.6851 (tol 0.05) |
| 5.2.2 | 5.2 | per-slot fall | `2.2` | `pilot10b_results.json`:2.2 | 확인(문자열) token found (4x in pilot10b_results.json) |
| 5.2.24-4.76 | 5.2 | bootstrap interval of the gain | `2.24` | `pilot16_results.json`:2.24 | 확인(문자열) token found (1x in pilot16_results.json) |
| 5.244 | 5.1 | missed target at alpha=10 | `244` | `pilot13_results.json`:244 | 확인(문자열) token found (28x in pilot13_results.json) |
| 5.2627 | 5.2 | share of the format gain recovered | `26` | `pilot21_results.json`:0.26 | 확인(문자열) token found (34x in pilot21_results.json) |
| 5.26of44 | 5.1 | monotone target pairs | `26` | `pilot10b_results.json`:26 | 확인(문자열) token found (139x in pilot10b_results.json) |
| 5.3.35 | 5.2 | first-slot premium at ell=1e-2 | `3.35` | `pilot10b_results.json`:3.35 | 확인(문자열) token found (1x in pilot10b_results.json) |
| 5.44of48 | 5.2 | integer rounding optimality | `44` | `pilot16_results.json`:44 | 확인(문자열) token found (83x in pilot16_results.json) |
| 5.5.77 | 5.2 | first-slot premium at ell=1e-3 | `5.77` | `derived_checks.json`:premium_bits_1e3.value | 확인(값) 5.76522 (tol 0.01) |
| 5.60of62 | 5.1 | cells meeting the target exactly | `60` | `pilot10b_results.json`:60 | 확인(문자열) token found (96x in pilot10b_results.json) |
| 5.real | 5.2 | per-slot responses on real momenta | `2.36` | `pilot14_results.json`:2.36 | 확인(문자열) token found (3x in pilot14_results.json) |
| 5.wait | 5.2 | err/max vs err/sum | `1.21` | `pilot10b_results.json`:1.21 | 확인(문자열) token found (3x in pilot10b_results.json) |
| 6.0.0243 | 6.6 | p=8 at four steps | `0.0243` | `pilot21_results.json`:D.ksweep.bf16@K4.err_med | 확인(값) 0.0243381 (tol 0.0005) |
| 6.0.145 | 6.6 | hybrid error at budget 40 | `0.145` | `pilot21_results.json`:0.145 | 확인(문자열) token found (10x in pilot21_results.json) |
| 6.0.146 | 6.6 | floor with two leading high-precision slots | `0.146` | `pilot23_results.json`:0.146 | 확인(문자열) token found (7x in pilot23_results.json) |
| 6.0.150 | 6.3 | median dynamic range of the 500 momenta | `0.150` | `pilot11_results.json`:0.150 | 확인(문자열) token found (38x in pilot11_results.json) |
| 6.0.178 | 6.7, App J | re-implemented error, q9 | `0.150` | `../reproduce/independent/results_design.json`:floors.5.median | 확인(값) 0.150275 (tol 0.002) |
| 6.0.198 | 6.7 | original p=9 floor | `0.198` | `pilot5c_results.json`:0.198 | 확인(문자열) token found (1x in pilot5c_results.json) |
| 6.0.243 | 6.6 | floor after the repair | `0.243` | `pilot23_results.json`:0.243 | 확인(문자열) token found (66x in pilot23_results.json) |
| 6.0.29 | 6.7, App J | re-implemented error, q8 K=6 | `0.316` | `../reproduce/independent/results_design.json`:floors.1.median | 확인(값) 0.316439 (tol 0.002) |
| 6.0.3-3.2 | 6.6 | E4M3 floor against q5 | `0.3` | `pilot15_results.json`:0.3 | 확인(문자열) token found (164x in pilot15_results.json) |
| 6.0.411 | 6.6 | floor for p=5 throughout | `0.411` | `pilot23_results.json`:0.411 | 확인(문자열) token found (41x in pilot23_results.json) |
| 6.0.67 | 6.5 | rank correlation over the twelve conditions | `0.67` | `derived_checks.json`:spearman_budget_val.twelve | 확인(값) 0.671416 (tol 0.01) |
| 6.0.83-7.3 | 6.4 | loop-gain estimates | `0.83` | `pilot23_results.json`:0.83 | 확인(문자열) token found (110x in pilot23_results.json) |
| 6.0.877 | 6.6 | floor before the repair | `0.877` | `pilot23_results.json`:0.877 | 확인(문자열) token found (9x in pilot23_results.json) |
| 6.0.977 | 6.4 | accuracy span | `0.977` | `pilot21_results.json`:0.977 | 확인(문자열) token found (96x in pilot21_results.json) |
| 6.0.99 | 6.4 | one-iteration clamp cost | `0.99` | `pilot27_results.json`:0.99 | 확인(문자열) token found (10x in pilot27_results.json) |
| 6.1.00008 | 6.5 | ties at the converged edge, median | `1.00008` | `pilot28_results.json`:window_census.bf16_clamp.rounds.5.median | 확인(값) 1.00008 (tol 5e-06) |
| 6.1.0041 | 6.5 | maximum ratio, E4M3 | `1.0041` | `pilot33b_analysis.json`:summary.e4m3_k4_clamp.0.per_seed.0.max | 확인(값) 1.0041 (tol 5e-05) |
| 6.1.0313 | 6.6 | smallest safety that prevents the blow-up | `1.0313` | `pilot23_results.json`:1.0313 | 확인(문자열) token found (30x in pilot23_results.json) |
| 6.1.2416 | 6.5 | maximum ratio, E5M2 | `1.2416` | `pilot33b_analysis.json`:summary.e5m2_k4_clamp.2.per_seed.2.max | 확인(값) 1.24159 (tol 5e-05) |
| 6.1.86-2.09 | 6.6 | E5M2 floor over E4M3, lower | `1.86` | `derived_checks.json`:e5m2_over_e4m3.min | 확인(값) 1.86308 (tol 0.01) |
| 6.10-4 | 6.5 | lowest median ell of the momentum spectrum | `2.1e-9` | `derived_checks.json`:lowest_ell_transformer.value | 확인(값) 2.14493e-09 (tol 1e-10) |
| 6.109 | 6.4 | per-call failure rate on diabetes | `1 in 109` | `pilot25_results.json`:109 | 확인(문자열) token found (8x in pilot25_results.json) |
| 6.1600 | 6.4 | per-call failure rate on digits | `1 in 1,600` | `pilot25_results.json`:1600 | 확인(문자열) token found (1x in pilot25_results.json) |
| 6.17 | 6.5 | median excess of the third round at p=2 | `17` | `pilot29_results.json`:summary.fp4_k4_clamp.rounds.2.excess_pooled | 확인(값) 16.9832 (tol 0.5) |
| 6.2.04 | 6.3 | residual exponent | `2.04` | `pilot11_results.json`:2.04 | 확인(문자열) token found (53x in pilot11_results.json) |
| 6.2.1994 | 6.5, Table 3 | loss at p=2 with the clamp | `2.199` | `pilot28_results.json`:summary.fp4_k4_clamp.val_mean | 확인(값) 2.19938 (tol 0.0005) |
| 6.2.2197 | 6.5, Table 3 | p=24 validation loss | `2.2197` | `pilot28_results.json`:summary.ns32.val_mean | 확인(값) 2.2197 (tol 5e-05) |
| 6.2.2x9.3x | 6.4 | gain beyond the edge | `9.3` | `pilot23_results.json`:9.3 | 확인(문자열) token found (148x in pilot23_results.json) |
| 6.20orders | 6.4 | growth inside one call | `20` | `pilot23_results.json`:20 | 확인(문자열) token found (10702x in pilot23_results.json) |
| 6.210k | 6.4 | calls without a failure under the clamp | `210000` | `derived_checks.json`:clamp_calls.value | 확인(값) 210000 (tol 0) |
| 6.3.414 | 6.5 | loss without the clamp | `3.414` | `pilot28_results.json`:summary.fp4_k4.val_mean | 확인(값) 3.41364 (tol 0.0005) |
| 6.3.98 | 6.4, App G | clamp cost in FLOPs at 128x128 | `2.1` | `derived_checks.json`:clamp_flops.share_128 | 확인(값) 2.08333 (tol 0.05) |
| 6.307200 | 6.5 | tokens seen by the Transformer | `307200` | `derived_checks.json`:tokens.value | 확인(값) 307200 (tol 0) |
| 6.4.51 | 6.5 | first seed share | `4.51` | `pilot33b_analysis.json`:summary.e5m2_k4_clamp.2.per_seed.0.frac_gt | 확인(값) 4.50893 (tol 0.006) |
| 6.4.96 | 6.5 | third seed share | `4.96` | `pilot33b_analysis.json`:summary.e5m2_k4_clamp.2.per_seed.2.frac_gt | 확인(값) 4.95536 (tol 0.006) |
| 6.4000 | 6.6 | window points checked against the fp8 grids | `4000` | `pilot15_results.json`:4000 | 확인(문자열) token found (8x in pilot15_results.json) |
| 6.46-60 | 6.5 | share of p=2 calls above 1.01, early and late | `46` | `pilot29_results.json`:46 | 확인(문자열) token found (94x in pilot29_results.json) |
| 6.5.01 | 6.5, Table 1 | E5M2 third round above 1.01 on three seeds | `5.01` | `pilot33b_analysis.json`:summary.e5m2_k4_clamp.2.frac_mean | 확인(값) 5.0119 (tol 0.006) |
| 6.5.01.sd | 6.5 | spread over the three seeds | `0.53` | `pilot33b_analysis.json`:summary.e5m2_k4_clamp.2.frac_sd | 확인(값) 0.533502 (tol 0.006) |
| 6.5.57 | 6.5 | second seed share | `5.57` | `pilot33b_analysis.json`:summary.e5m2_k4_clamp.2.per_seed.1.frac_gt | 확인(값) 5.57143 (tol 0.006) |
| 6.5.6e-4 | 6.7, App J | terminal-value law at K=7 | `5.5e-4` | `../reproduce/independent/results_design.json`:law.rows.2.terminal_predicted | 확인(값) 0.000554698 (tol 1e-05) |
| 6.5.77e-5 | 6.4 | digits final training loss span | `5.77` | `pilot21_results.json`:5.77 | 확인(문자열) token found (37x in pilot21_results.json) |
| 6.5872 | 6.4 | per-call failure rate at s=1.035 on digits | `1 in 5,872` | `pilot25_results.json`:census.digits_e5m2_s1035.calls_per_divergence | 확인(값) 5871.88 (tol 1) |
| 6.6.0 | 6.4 | clamp cost in step time | `6.0` | `pilot27_results.json`:6.0 | 확인(문자열) token found (5x in pilot27_results.json) |
| 6.604 | 6.7, App J | re-implemented Sbar(6) | `609.6` | `../reproduce/independent/results_design.json`:design.l0.001_K6.Sbar.5 | 확인(값) 609.615 (tol 0.6) |
| 6.69of80 | 6.6 | matrices whose smallest step count is K=5 | `69` | `pilot21_results.json`:69 | 확인(문자열) token found (1291x in pilot21_results.json) |
| 6.6of11 | 6.4 | p=4 runs that blew up within 400 steps | `6` | `pilot21_results.json`:6 | 확인(문자열) token found (17222x in pilot21_results.json) |
| 6.7.39e-5 | 6.4 | digits final training loss span, upper | `7.39` | `pilot21_results.json`:7.39 | 확인(문자열) token found (2x in pilot21_results.json) |
| 6.7.3e-3 | 6.5 | delta at p=11 | `7.3e-3` | `pilot28_results.json`:0.0073 | 확인(문자열) token found (1x in pilot28_results.json) |
| 6.76.3 | 6.7, App J | re-implemented peak at ell=1e-2 | `76.9` | `../reproduce/independent/results_design.json`:design.l0.01_K6.peak | 확인(값) 76.9339 (tol 0.2) |
| 6.76.9 | 6.5, Table 3 | Sbar of the Transformer design | `76.9` | `derived_checks.json`:sbar_transformer.value | 확인(값) 76.9339 (tol 0.1) |
| 6.99.74 | 6.5 | share of calls with the third round outside | `99.74` | `pilot29_results.json`:summary.fp4_k4_clamp.rounds.2.frac_mean | 확인(값) 99.744 (tol 0.01) |
| 6.E4E5 | 6.5 | truncation of the fourth and fifth steps | `1.5e-2` | `pilot28_results.json`:0.015 | 확인(문자열) token found (1x in pilot28_results.json) |
| 6.d168 | Table 3 | budget of the p=24 reference | `168` | `pilot28_results.json`:summary.ns32.bits | 확인(값) 168 (tol 0) |
| 6.fisher1 | 6.4 | Fisher p on digits | `4.0e-3` | `pilot25b_seedlevel_results.json`:pairs.digits:e5m2_vs_e5m2_s1035.fisher_p | 확인(값) 0.00402912 (tol 0.0002) |
| 6.fisher2 | 6.4 | Fisher p on diabetes | `1.6e-14` | `pilot25b_seedlevel_results.json`:pairs.diabetes:e5m2_vs_e5m2_s1035.fisher_p | 확인(값) 1.58215e-14 (tol 5e-16) |
| 6.prefix0 | 6.5 | prefix check, largest difference | `0.0` | `pilot33b_analysis.json`:prefix_check.e5m2_k4_clamp_s1_r0.max_abs_diff | 확인(값) 0 (tol 1e-12) |
| 6.sd | Table 3 | seed sd at p=2 with the clamp | `0.037` | `pilot28_results.json`:summary.fp4_k4_clamp.val_sd | 확인(값) 0.0367639 (tol 0.0005) |
| 8.0.43-0.97 | 8 | law coverage on logspace spectra | `0.43` | `pilot16_results.json`:0.43 | 확인(문자열) token found (1x in pilot16_results.json) |
| 8.0.45-1.70 | 8 | spread of the emulated kernel variants | `0.45` | `pilot12_results.json`:0.45 | 확인(문자열) token found (1x in pilot12_results.json) |
| 8.2e-10 | 8 | median dynamic range of the frontier momenta | `2e-10` | `pilot21_results.json`:2e-10 | 확인(문자열) token found (22x in pilot21_results.json) |
| 8.4-5 | 8 | optimism on a two-plateau family | `4` | `pilot16_results.json`:4 | 확인(문자열) token found (1109x in pilot16_results.json) |
| A.0.02 | abstract, 6.5 | seed spread of the Transformer loss | `0.02` | `pilot28_results.json`:0.02 | 확인(문자열) token found (19x in pilot28_results.json) |
| A.123 | abstract, 4.1, 4.2 | floor-dominated cells | `123` | `pilot32b_analysis.json`:strata.floor.cells | 확인(값) 123 (tol 0) |
| A.192 | abstract, 4.1 | design-family conditions | `192` | `pilot34_results.json`:n_cells | 확인(값) 192 (tol 0) |
| A.2.2 | abstract, 1, 4.1 | kernel arithmetics move c by up to | `2.2` | `derived_checks.json`:c_move_max.value | 확인(값) 2.22291 (tol 0.03) |
| A.2.20 | abstract, 6.5 | final loss with clamp at p=2 | `2.1994` | `pilot28_results.json`:2.1994 | 확인(문자열) token found (1x in pilot28_results.json) |
| A.3.41 | abstract, 6.5 | final loss without clamp at p=2 | `3.4136` | `pilot28_results.json`:3.4136 | 확인(문자열) token found (3x in pilot28_results.json) |
| A.c | abstract, (1), Table 1 | fitted constant c | `0.142` | `pilot32b_analysis.json`:c | 확인(값) 0.142 (tol 0) |
| A.lam | abstract, (1), 4.1 | shape factor lambda | `0.91` | `pilot32d_analysis.json`:lam | 확인(값) 0.911349 (tol 0.01) |
| J.bf16 | App J | hardware bf16 vs q9, max difference | `0.0` | `../reproduce/independent/results_design.json`:bf16_equals_q9.max_abs_diff | 확인(값) 0 (tol 1e-12) |
| J.cast11 | App J | cast rms over u/sqrt3, p=11 | `1.471` | `../reproduce/independent/results_formats.json`:cast_rms.p11.rms_over_u_root3 | 확인(값) 1.47071 (tol 0.002) |
| J.cast4 | App J | cast rms over u/sqrt3, p=4 | `1.462` | `../reproduce/independent/results_formats.json`:cast_rms.p4.rms_over_u_root3 | 확인(값) 1.46187 (tol 0.002) |
| J.cast5 | App J | cast rms over u/sqrt3, p=5 | `1.469` | `../reproduce/independent/results_formats.json`:cast_rms.p5.rms_over_u_root3 | 확인(값) 1.4686 (tol 0.002) |
| J.cast8 | App J | cast rms over u/sqrt3, p=8 | `1.472` | `../reproduce/independent/results_formats.json`:cast_rms.p8.rms_over_u_root3 | 확인(값) 1.47239 (tol 0.002) |
| J.cauchy | App J | Cauchy bound, max ratio over 2000 trials | `0.877` | `../reproduce/independent/results_perturbation.json`:cauchy_bound.max_ratio | 확인(값) 0.876757 (tol 0.002) |
| J.e2m1minus | App J | next-lower index vs E2M1, exact fraction | `52.9` | `../reproduce/independent/results_formats.json`:e2m1_minus_one_index | 확인(값) 52.922 (tol 0.05) |
| J.e4m3 | App J | re-implemented error, hardware E4M3 | `1.88` | `../reproduce/independent/results_design.json`:floors.8.median | 확인(값) 1.88321 (tol 0.02) |
| J.ek7 | App J | E_K at ell=1e-3, K=7 | `1.02e-8` | `../reproduce/independent/results_design.json`:design.l0.001_K7.E_K | 확인(값) 1.01688e-08 (tol 1e-09) |
| J.fd | App J | finite-difference residual, smallest | `1.2e-10` | `../reproduce/independent/results_perturbation.json`:finite_differences.32x32_l0.1.min | 확인(값) 1.33786e-10 (tol 5e-11) |
| J.fdmax | App J | finite-difference residual, largest | `4.1e-10` | `../reproduce/independent/results_perturbation.json`:finite_differences.128x32_l0.01.max | 확인(값) 4.09292e-10 (tol 1e-10) |
| J.law5 | App J | law prediction at K=5 | `0.47` | `../reproduce/independent/results_design.json`:law.rows.0.predicted | 확인(값) 0.468835 (tol 0.005) |
| J.law6 | App J | law prediction at K=6 | `0.34` | `../reproduce/independent/results_design.json`:law.rows.1.predicted | 확인(값) 0.339769 (tol 0.005) |
| J.law7 | App J | law prediction at K=7 | `0.34` | `../reproduce/independent/results_design.json`:law.rows.2.predicted | 확인(값) 0.338146 (tol 0.005) |
| J.q11 | App J | re-implemented error, q11 | `0.0355` | `../reproduce/independent/results_design.json`:floors.4.median | 확인(값) 0.035512 (tol 0.0005) |
| J.q5 | App J | re-implemented error, q5 | `1.96` | `../reproduce/independent/results_design.json`:floors.7.median | 확인(값) 1.96177 (tol 0.02) |
| J.s4 | App J | prefix sensitivity S(4) | `418` | `../reproduce/independent/results_design.json`:design.l0.001_K7.S.3 | 확인(값) 417.772 (tol 2) |
| J.s6 | App J | prefix sensitivity S(6) | `60.4` | `../reproduce/independent/results_design.json`:design.l0.001_K6.S.5 | 확인(값) 60.4279 (tol 0.5) |
| J.s7 | App J | prefix sensitivity S(7) | `2.5e-3` | `../reproduce/independent/results_design.json`:design.l0.001_K7.S.6 | 확인(값) 0.00248899 (tol 0.0001) |
| J.sq5 | App J | re-implemented error, q8 K=5 | `0.392` | `../reproduce/independent/results_design.json`:floors.0.median | 확인(값) 0.391922 (tol 0.002) |
| J.sq7 | App J | re-implemented error, q8 K=7 | `0.311` | `../reproduce/independent/results_design.json`:floors.3.median | 확인(값) 0.3108 (tol 0.002) |
| J.sup42 | App J | first-order constant, 4x2 Nelder-Mead | `1.155` | `../reproduce/independent/results_perturbation.json`:first_order_constant.4x2_neldermead | 확인(값) 1.1547 (tol 0.002) |
| J.sup44 | App J | first-order constant, 4x4 hill climb | `0.999` | `../reproduce/independent/results_perturbation.json`:first_order_constant.4x4_hill | 확인(값) 0.999403 (tol 0.002) |
| J.sup63 | App J | first-order constant, 6x3 hill climb | `1.154` | `../reproduce/independent/results_perturbation.json`:first_order_constant.6x3_hill | 확인(값) 1.15436 (tol 0.002) |
| J.sym | App J | symmetric perturbation, change of polar | `2.1e-15` | `../reproduce/independent/results_perturbation.json`:symmetric_perturbation.change | 확인(값) 2.10041e-15 (tol 1e-15) |
| K.e1.r0 | App K | E1 ns32 seed 0 validation loss | `2.4550` | `gpu_results_transcribed.json`:e1.runs.0.val | 확인(값) 2.455 (tol 0.0001) |
| K.e2.esc | App K | E2 largest escape ratio | `1.0004` | `gpu_results_transcribed.json`:e2.escape_max | 확인(값) 1.0004 (tol 1e-06) |
| K.e2.log1024 | App K | E2 square logspace at d=1024 | `8.103` | `gpu_results_transcribed.json`:e2.square_logspace.1024 | 확인(값) 8.103 (tol 0.002) |
| K.e2.logspace | App K | E2 median, logspace family | `8.963` | `gpu_results_transcribed.json`:e2.by_spectrum.logspace | 확인(값) 8.963 (tol 0.002) |
| K.e2.med | App K | E2 ratio median over 64 cells | `8.199` | `gpu_results_transcribed.json`:e2.ratio_median | 확인(값) 8.199 (tol 0.002) |
| K.e2.plateau | App K | E2 median, two-plateau family | `5.981` | `gpu_results_transcribed.json`:e2.by_spectrum.plateau | 확인(값) 5.981 (tol 0.002) |
| K.e3.bf16 | App K | E3 bf16 error, ell=1e-2 | `3.763e-2` | `gpu_results_transcribed.json`:e3.rows.1.err | 확인(값) 0.03763 (tol 1e-05) |
| K.e3.bf16ratio | App K | bf16/fp16 error ratio | `7.96` | `gpu_results_transcribed.json`:e3.err_ratio_bf16_over_fp16 | 확인(값) 7.9556 (tol 0.01) |
| K.e3.fp16 | App K | E3 fp16 error, ell=1e-2 | `4.730e-3` | `gpu_results_transcribed.json`:e3.rows.3.err | 확인(값) 0.00473 (tol 1e-06) |
| S.128.med | Table 8 | median pred/meas, 128x128 | `0.817` | `pilot32b_analysis.json`:by_shape.128x128.floor.pred_over_meas.median | 확인(값) 0.81733 (tol 0.002) |
| S.128x32.c | Table 8 | implied c, 128x32 | `0.367` | `pilot32b_analysis.json`:by_shape.128x32.floor.implied_c.median | 확인(값) 0.36656 (tol 0.002) |
| S.128x32.med | Table 8 | median pred/meas, 128x32 | `0.392` | `pilot32b_analysis.json`:by_shape.128x32.floor.pred_over_meas.median | 확인(값) 0.392472 (tol 0.002) |
| S.128x64.med | Table 8 | median pred/meas, 128x64 | `0.443` | `pilot32b_analysis.json`:by_shape.128x64.floor.pred_over_meas.median | 확인(값) 0.443347 (tol 0.002) |
| S.256x128.c | Table 8 | implied c, 256x128 | `0.319` | `pilot32b_analysis.json`:by_shape.256x128.floor.implied_c.median | 확인(값) 0.319405 (tol 0.002) |
| S.256x128.med | Table 8 | median pred/meas, 256x128 | `0.449` | `pilot32b_analysis.json`:by_shape.256x128.floor.pred_over_meas.median | 확인(값) 0.449401 (tol 0.002) |
| S.256x64.med | Table 8 | median pred/meas, 256x64 | `0.417` | `pilot32b_analysis.json`:by_shape.256x64.floor.pred_over_meas.median | 확인(값) 0.417276 (tol 0.002) |
| S.64.cells | Table 8 | cells, 64x64 | `21` | `pilot32b_analysis.json`:by_shape.64x64.floor.cells | 확인(값) 21 (tol 0) |
| S.64.med | Table 8 | median pred/meas, 64x64 | `0.836` | `pilot32b_analysis.json`:by_shape.64x64.floor.pred_over_meas.median | 확인(값) 0.836265 (tol 0.002) |
| 4.0.30 | 4.1, App C | c across a 37-design family, upper | `0.30` | `derived_checks.json`:c_design_range.hi | 확인(값) 0.304416 (tol 0.005) |
| 4.g123 | 4.2 | g(rho) of the one-decade logspace spectrum | `1.23` | `spectral_factor_results.json`:b_loglaw.0.g_inf | 확인(값) 1.22514 (tol 0.005) |
| 4.g166 | 4.2 | g(rho) two decades | `1.66` | `spectral_factor_results.json`:b_loglaw.1.g_inf | 확인(값) 1.65601 (tol 0.005) |
| 4.g203 | 4.2 | g(rho) three decades | `2.03` | `spectral_factor_results.json`:b_loglaw.2.g_inf | 확인(값) 2.02617 (tol 0.005) |
| 4.g0771 | 4.2, App E | coefficient of the log-uniform law | `0.771` | `spectral_factor_results.json`:b_kernel.sqrt_coef | 확인(값) 0.770716 (tol 0.001) |
| 4.m100 | 4.2, App E | m, lower end | `1.00` | `spectral_factor_results.json`:f_profile.0.ratio | 확인(값) 1.00232 (tol 0.005) |
| 4.m137 | 4.2, App E | m, power family | `1.37` | `spectral_factor_results.json`:f_profile.2.ratio | 확인(값) 1.36474 (tol 0.01) |
| 4.c4161 | 4.2, App E | C = 4.161 g m | `4.161` | `derived_checks.json`:c_base.value | 확인(값) 4.16062 (tol 0.001) |
| 4.130 | 4.2, App E, 8 | ratio of the two families at two decades, quadrature g | `1.17` | `derived_checks.json`:g_ratio.two_decade_quad | 확인(값) 1.17149 (tol 0.005) |
| 4.139 | 4.2, App E, 8 | ratio at two decades, realized norm | `1.26` | `derived_checks.json`:g_ratio.two_decade_meas | 확인(값) 1.26124 (tol 0.005) |
| 4.136 | 4.2, App E | T4 measured ratio of the two spectra | `1.36` | `spectral_factor_results.json`:c_t4.ratio_meas | 확인(값) 1.36173 (tol 0.005) |
| 4.8.96 | 8, App K | T4 logspace constant | `8.96` | `gpu_results_transcribed.json`:e2.by_spectrum.logspace | 확인(값) 8.963 (tol 0.005) |
| 4.5.98 | 8, App K | T4 two-plateau constant | `5.98` | `gpu_results_transcribed.json`:e2.by_spectrum.plateau | 확인(값) 5.981 (tol 0.005) |
| 6.2.4553 | 6.5, App K | E1 exact-arithmetic mean validation loss (four seeds) | `2.4575` | `gpu_e1_e1_summary.json`:by_mode.ns32.mean | 확인(값) 2.45753 (tol 5e-05) |
| 6.0.0004 | 6.5, App K | E1 exact-arithmetic seed sd (four seeds) | `0.0027` | `gpu_e1_e1_summary.json`:by_mode.ns32.sd | 확인(값) 0.00272708 (tol 5e-05) |
| 6.0.0035 | 6.5, App K | E1 bf16 offset from the exact-arithmetic mean | `-0.0053` | `gpu_e1_e1_summary.json`:by_mode.bf16.penalty_vs_ns32 | 확인(값) -0.00530896 (tol 5e-05) |
| 6.0.0155 | 6.5, App K | E1 E4M3 K=4 penalty | `0.0150` | `gpu_e1_e1_summary.json`:by_mode.e4m3_k4.penalty_vs_ns32 | 확인(값) 0.0150145 (tol 5e-05) |
| 6.0.0033 | 6.5, App K | E1 E2M1 K=4 clamped penalty | `0.0056` | `gpu_e1_e1_summary.json`:by_mode.fp4_k4_clamp.penalty_vs_ns32 | 확인(값) 0.00557861 (tol 5e-05) |
| 6.29221 | 6.5, App K | E1 clamp binds, seed 0 | `29221` | `gpu_e1_e1_summary.json`:by_mode.fp4_k4_clamp.binds.0 | 확인(값) 29221 (tol 0) |
| 6.27089 | 6.5, App K | E1 clamp binds, seed 1 | `27089` | `gpu_e1_e1_summary.json`:by_mode.fp4_k4_clamp.binds.1 | 확인(값) 27089 (tol 0) |
| 6.56 | 6.5, App K | E1 clamped fp4 wall-clock over bf16, percent | `53.4` | `derived_checks.json`:e1_wall.clamp_over_bf16 | 확인(값) 53.4108 (tol 0.1) |
| 6.1.23 | 6.5, App K | E1 clamped E2M1 update error (median, four seeds) | `1.24` | `gpu_e1_e1_summary.json`:by_mode.fp4_k4_clamp.delta_median | 확인(값) 1.23546 (tol 0.005) |
| 6.0.37 | 6.5, App K | E1 E4M3 update error | `0.35` | `gpu_e1_e1_summary.json`:by_mode.e4m3_k4.delta_median | 확인(값) 0.346466 (tol 0.005) |
| 6.255 | 6.5, App K | E1 unclamped fp4 divergence step, seed 0 | `255` | `gpu_e1_e1_summary.json`:by_mode.fp4_k4_noclamp.div_steps.0 | 확인(값) 255 (tol 0) |
| 6.256 | 6.5, App K | E1 unclamped fp4 divergence step, seed 1 | `256` | `gpu_e1_e1_summary.json`:by_mode.fp4_k4_noclamp.div_steps.1 | 확인(값) 256 (tol 0) |
| 8.0.13 | 8, App K | E1 clamped fp4 penalty, percent | `0.23` | `gpu_e1_e1_summary.json`:by_mode.fp4_k4_clamp.relative | 확인(값) 0.227001 (tol 0.005) |
| 8.8 | 8 | protocol width over the GPU run | `8` | `derived_checks.json`:scale_gap.width | 확인(값) 8.35517 (tol 0.5) |
| 8.200 | 8 | protocol tokens over the GPU run | `237` | `derived_checks.json`:scale_gap.tokens | 확인(값) 237.491 (tol 0.5) |
| 4.1.43 | 4.2, App E | ratio at three decades, quadrature | `1.43` | `derived_checks.json`:g_ratio.three_decade_quad | 확인(값) 1.43335 (tol 0.005) |
| 4.1.52 | 4.2, App E, 8 | ratio at three decades, realized norm | `1.52` | `derived_checks.json`:g_ratio.three_decade_meas | 확인(값) 1.52328 (tol 0.005) |
| 4.1.50 | 4.2, App E, App K | T4 pooled median ratio | `1.50` | `derived_checks.json`:c_t4_pooled.ratio | 확인(값) 1.49858 (tol 0.005) |
| 4.8.13 | App E | T4 matched-cell logspace constant | `8.13` | `derived_checks.json`:c_t4_means.logspace | 확인(값) 8.13133 (tol 0.005) |
| 4.5.97 | App E | T4 matched-cell plateau constant | `5.97` | `derived_checks.json`:c_t4_means.plateau | 확인(값) 5.97133 (tol 0.005) |
| 4.4.5 | 4.2 | log law low by, percent, at one decade | `4.5` | `derived_checks.json`:log_law_pct.one_decade | 확인(값) 4.54129 (tol 0.05) |
| 4.1.11 | 4.2, App E | median residual multiplicity | `1.11` | `spectral_factor_results.json`:d_m.median | 확인(값) 1.10901 (tol 0.005) |
| 6.2.4737 | 6.5, App K | E1 E4M3 K=4 clamped mean | `2.4737` | `gpu_e1_e1_summary.json`:by_mode.e4m3_k4_clamp.mean | 확인(값) 2.47368 (tol 5e-05) |
| 6.0.0050 | 6.5, App K | E1 E4M3 K=4 clamped seed sd | `0.0050` | `gpu_e1_e1_summary.json`:by_mode.e4m3_k4_clamp.sd | 확인(값) 0.0050094 (tol 5e-05) |
| 6.0.0165 | 6.5, App K | E1 E4M3 K=4 clamped penalty | `0.0161` | `gpu_e1_e1_summary.json`:by_mode.e4m3_k4_clamp.penalty_vs_ns32 | 확인(값) 0.0161493 (tol 5e-05) |
| 6.226 | 6.5, App K | E1 E4M3 clamp binds, four seeds | `226` | `derived_checks.json`:e1_2x2.binds_e4m3 | 확인(값) 226 (tol 0) |
| 6.0.07 | 6.5, App K | E1 E4M3 clamp bind rate, percent | `0.07` | `derived_checks.json`:e1_2x2.clamp_bind_rate_e4m3_pct | 확인(값) 0.0654299 (tol 0.005) |
| 6.32 | 6.5, App K | E1 E2M1 clamp bind rate, percent | `32` | `derived_checks.json`:e1_2x2.clamp_bind_rate_e2m1_pct | 확인(값) 32.111 (tol 0.5) |
| 6.0.0011 | 6.5, App K | loss the clamp moves E4M3 by | `0.0011` | `derived_checks.json`:e1_2x2.clamp_effect_e4m3 | 확인(값) 0.00113481 (tol 5e-05) |
| 6.0.0098 | 6.5, App K | format gap with the clamp held fixed (four seeds) | `0.0106` | `derived_checks.json`:e1_2x2.format_gap_with_clamp_abs | 확인(값) 0.0105707 (tol 5e-05) |
| 6.1.5sd | 6.5, App K | that gap in pooled seed s.d. | `1.8` | `derived_checks.json`:e1_2x2.gap_over_pooled_sd | 확인(값) 1.80157 (tol 0.05) |
| 6.21 | 6.5, App K | clamped E4M3 wall-clock over unclamped, percent | `21.6` | `derived_checks.json`:e1_wall.clamp_over_e4m3 | 확인(값) 21.6524 (tol 0.2) |
| 6.45 | 6.5, App K | clamped E4M3 wall-clock over bf16, percent | `46` | `derived_checks.json`:e1_wall.clamp_e4m3_over_bf16 | 확인(값) 45.8661 (tol 0.5) |
| K.54 | App K | clamped E2M1 wall-clock over bf16, percent | `53.4` | `derived_checks.json`:e1_wall.clamp_over_bf16 | 확인(값) 53.4108 (tol 0.1) |
| K.19 | 6.5, App K, 8 | E1 runs | `23` | `gpu_e1_e1_summary.json`:n_runs | 확인(값) 23 (tol 0) |
| 2.0.0000 | App E | Sbar change from refining the 400-point grid | `0.0000` | `pilot35_grid_convergence.json`:summary.max_abs_rel_400 | 확인(값) 0 (tol 5e-06) |
| 2.19.6 | App E | Sbar lost by a grid without the window ends, percent | `19.6` | `pilot35_grid_convergence.json`:summary.drop_if_endpoint_excluded | 확인(값) 19.6389 (tol 0.05) |
| 2.endpoint | App E | Sbar maximum sits on an end of the window | `1` | `pilot35_grid_convergence.json`:summary.argmax_is_an_endpoint | 확인(값) 1 (tol 0) |
| K.3.144 | App K | E1 unclamped E2M1 loss, seed 2 | `3.144` | `gpu_e1_e1_summary.json`:by_mode.fp4_k4_noclamp.vals.2 | 확인(값) 3.14372 (tol 0.0005) |
| K.177 | App K | E1 unclamped E2M1 divergence step, seed 2 | `177` | `gpu_e1_e1_summary.json`:by_mode.fp4_k4_noclamp.div_steps.2 | 확인(값) 177 (tol 0) |
| K.27870 | App K | E1 clamped E2M1 clamp binds, seed 3 | `27870` | `gpu_e1_e1_summary.json`:by_mode.fp4_k4_clamp.binds.3 | 확인(값) 27870 (tol 0) |
| K.2.4587 | App K | E1 fp32 validation loss, seed 3 | `2.4587` | `gpu_e1_e1_summary.json`:by_mode.ns32.vals.3 | 확인(값) 2.45869 (tol 5e-05) |
| 3.1.093 | 3 (Rem 1) | finite-t ratio at t=1e-1 | `1.093` | `../reproduce/independent/results_perturbation.json`:remark1.t0.1.ratio | 확인(값) 1.0934 (tol 0.002) |
| 3.1.118 | 3 (Rem 1) | finite-t ratio at t=1e-3 | `1.118` | `../reproduce/independent/results_perturbation.json`:remark1.t0.001.ratio | 확인(값) 1.11775 (tol 0.002) |
| 4.191 | abstract, 4.1 | square conditions within 1.6 | `191` | `derived_checks.json`:law_1p6.within_count | 확인(값) 191 (tol 0.5) |
| 4.1.60 | abstract, 4.1 | worst cell, predicted/measured | `1.60` | `derived_checks.json`:law_1p6.worst | 확인(값) 1.60082 (tol 0.01) |
| 4.lam.cv.lo | 4.1 | lambda refitted on four folds, low | `0.897` | `derived_checks.json`:lambda_cv.lambda_fold_min | 확인(값) 0.897372 (tol 0.002) |
| 4.lam.cv.hi | 4.1 | lambda refitted on four folds, high | `0.915` | `derived_checks.json`:lambda_cv.lambda_fold_max | 확인(값) 0.914563 (tol 0.002) |
| 6.0.26 | 6.5 | rank correlation over all fifteen budgeted conditions | `0.26` | `derived_checks.json`:spearman_budget_val.all_fifteen | 확인(값) 0.255171 (tol 0.01) |
| 6.4.17 | 6.4, App G | clamp cost in FLOPs at 64x64 | `4.2` | `derived_checks.json`:clamp_flops.share_64 | 확인(값) 4.16667 (tol 0.05) |
| 6.1.17 | App E eq. (7) | g coefficient for n decades | `1.17` | `derived_checks.json`:g_sqrt_n.value | 확인(값) 1.16948 (tol 0.005) |
| 6.44 | 6.4, App F | orders of magnitude in the escape trace | `44.7` | `derived_checks.json`:escape_decades.value | 확인(값) 44.6917 (tol 0.2) |
| K.t42.0 | App K, Table 42 | predicted = E_K + c u Sbar, fp32 p25 K6 ell 0.01 | `3.3e-7` | `gpu_dtype_law.json`:rows.0.predicted | 확인(값) 3.25579e-07 (tol 1e-06) |
| K.t42.1 | App K, Table 42 | predicted = E_K + c u Sbar, bf16 p9 K6 ell 0.01 | `2.134e-2` | `gpu_dtype_law.json`:rows.1.predicted | 확인(값) 0.0213371 (tol 1e-06) |
| K.t42.2 | App K, Table 42 | predicted = E_K + c u Sbar, bf16 p9 K6 ell 0.001 | `1.707e-1` | `gpu_dtype_law.json`:rows.2.predicted | 확인(값) 0.170696 (tol 1e-06) |
| K.t42.3 | App K, Table 42 | predicted = E_K + c u Sbar, fp16 p12 K6 ell 0.01 | `2.667e-3` | `gpu_dtype_law.json`:rows.3.predicted | 확인(값) 0.00266714 (tol 1e-06) |
| K.t42.4 | App K, Table 42 | predicted = E_K + c u Sbar, fp16 p12 K6 ell 0.001 | `2.276e-2` | `gpu_dtype_law.json`:rows.4.predicted | 확인(값) 0.0227568 (tol 1e-06) |
| K.t42.5 | App K, Table 42 | predicted = E_K + c u Sbar, e4m3 p5 K6 ell 0.01 | `3.414e-1` | `gpu_dtype_law.json`:rows.5.predicted | 확인(값) 0.341394 (tol 1e-06) |
| K.t42.6 | App K, Table 42 | predicted = E_K + c u Sbar, e4m3 p5 K6 ell 0.001 | `2.707` | `gpu_dtype_law.json`:rows.6.predicted | 확인(값) 2.70679 (tol 2.70679e-06) |
| K.t42.7 | App K, Table 42 | predicted = E_K + c u Sbar, e5m2 p4 K4 ell 0.01 | `6.978e-1` | `gpu_dtype_law.json`:rows.7.predicted | 확인(값) 0.697785 (tol 1e-06) |
| K.t42.8 | App K, Table 42 | predicted = E_K + c u Sbar, e5m2 p4 K6 ell 0.01 | `6.828e-1` | `gpu_dtype_law.json`:rows.8.predicted | 확인(값) 0.682789 (tol 1e-06) |
| K.t42.9 | App K, Table 42 | predicted = E_K + c u Sbar, fp4 p3 K4 ell 0.01 | `1.381` | `gpu_dtype_law.json`:rows.9.predicted | 확인(값) 1.38057 (tol 1.38057e-06) |
| K.t42.10 | App K, Table 42 | predicted = E_K + c u Sbar, fp4 p3 K4 ell 0.001 | `8.05` | `gpu_dtype_law.json`:rows.10.predicted | 확인(값) 8.04994 (tol 8.04994e-06) |
| L.pm.bf16mlp | 4.1, App L T43 | law pred./meas., bf16, rectangular MLP, median | `1.010` | `recompute_7b_v2.json`:bf16|mlp.median | 확인(값) 1.01 (tol 0.001) |
| L.w16.bf16mlp | 4.1, App L T43 | matrices within 1.6x, bf16, MLP | `53` | `recompute_7b_v2.json`:bf16|mlp.within_1_6 | 확인(값) 52.976 (tol 0.1) |
| L.hi.bf16mlp | 4.1, App L T43 | worst pred./meas. of that group | `2.20` | `recompute_7b_v2.json`:bf16|mlp.hi | 확인(값) 2.204 (tol 0.005) |
| L.sb.bf16mlp | App L T43 | subspace error over the rescaled bound, median, bf16 MLP | `0.35` | `recompute_7b_v2.json`:bf16|mlp.suberr_over_scaled_bound_median | 확인(값) 0.352 (tol 0.005) |
| L.in.bf16mlp | App L T43 | matrices inside the rescaled bound, bf16 MLP | `56` | `recompute_7b_v2.json`:bf16|mlp.within_scaled_bound | 확인(값) 56 (tol 0.1) |
| L.pm.bf16attn | App L T43 | law pred./meas., bf16, square attention, median | `1.166` | `recompute_7b_v2.json`:bf16|attn.median | 확인(값) 1.166 (tol 0.001) |
| L.w16.bf16attn | App L T43 | matrices within 1.6x, bf16, attention | `28` | `recompute_7b_v2.json`:bf16|attn.within_1_6 | 확인(값) 28 (tol 0.1) |
| L.sb.bf16attn | App L T43 | subspace error over the bound, median, bf16 attention | `0.003` | `recompute_7b_v2.json`:bf16|attn.suberr_over_scaled_bound_median | 확인(값) 0.003 (tol 0.0006) |
| L.pm.bf16all | 4.1, App L T43 | law pred./meas., bf16, all 84, median | `1.148` | `recompute_7b_v2.json`:bf16|all.median | 확인(값) 1.148 (tol 0.001) |
| L.w16.bf16all | 4.1, App L T43 | all-84 count within 1.6x | `81` | `recompute_7b_v2.json`:bf16|all.within_1_6 | 확인(값) 80.976 (tol 0.1) |
| L.pm.e4m3mlp | App L T43 | law pred./meas., E4M3, MLP, median | `0.985` | `recompute_7b_v2.json`:e4m3|mlp.median | 확인(값) 0.985 (tol 0.001) |
| L.w16.e4m3mlp | App L T43 | matrices within 1.6x, E4M3 MLP | `53` | `recompute_7b_v2.json`:e4m3|mlp.within_1_6 | 확인(값) 52.976 (tol 0.1) |
| L.pm.e4c.mlp | 4.1, App L T43 | law pred./meas., E4M3+clamp, MLP, median | `1.000` | `recompute_7b_v2.json`:e4m3+clamp|mlp.median | 확인(값) 1 (tol 0.0006) |
| L.w16.e4c.mlp | 4.1, App L T43 | matrices within 1.6x, E4M3+clamp MLP | `54` | `recompute_7b_v2.json`:e4m3+clamp|mlp.within_1_6 | 확인(값) 53.984 (tol 0.1) |
| L.pm.e4c.attn | App L T43 | law pred./meas., E4M3+clamp, attention, median | `3.045` | `recompute_7b_v2.json`:e4m3+clamp|attn.median | 확인(값) 3.045 (tol 0.001) |
| L.lo.e4c.attn | App L T43 | range of that ratio, low | `2.72` | `recompute_7b_v2.json`:e4m3+clamp|attn.lo | 확인(값) 2.722 (tol 0.005) |
| L.hi.e4c.attn | App L T43 | range of that ratio, high | `3.38` | `recompute_7b_v2.json`:e4m3+clamp|attn.hi | 확인(값) 3.382 (tol 0.005) |
| L.sb.e4c.attn | App L T43 | subspace error over bound, E4M3+clamp attention | `0.002` | `llm_checks_summary.json`:seven_b.table.5.suberr_bound_median_exact | 확인(값) 0.00162992 (tol 0.001) |
| L.sat.e4m3attn | 4.1, App L T43 | attention matrices whose polar factor reverses, E4M3 | `27` | `recompute_7b_v2.json`:e4m3|attn.saturated | 확인(값) 27 (tol 0.1) |
| L.blow.e2m1mlp | App L T43 | MLP matrices divergent, E2M1, no clamp | `40` | `recompute_7b_v2.json`:e2m1|mlp.blowup | 확인(값) 40 (tol 0.1) |
| L.sat.e2m1mlp | App L T43 | MLP matrices finite but above 1.9, E2M1 | `16` | `recompute_7b_v2.json`:e2m1|mlp.saturated | 확인(값) 16 (tol 0.1) |
| L.blow.e2m1attn | App L T43 | attention matrices divergent, E2M1 | `28` | `recompute_7b_v2.json`:e2m1|attn.blowup | 확인(값) 28 (tol 0.1) |
| L.pm.e2c.mlp | App L T43 | law pred./meas., E2M1+clamp, MLP, median | `0.366` | `recompute_7b_v2.json`:e2m1+clamp|mlp.median | 확인(값) 0.366 (tol 0.001) |
| L.w16.e2c.mlp | App L T43 | MLP matrices within 1.6x, E2M1+clamp | `4` | `recompute_7b_v2.json`:e2m1+clamp|mlp.within_1_6 | 확인(값) 3.976 (tol 0.1) |
| L.in.e2c.mlp | App L T43 | MLP matrices inside the rescaled bound, E2M1+clamp | `7` | `recompute_7b_v2.json`:e2m1+clamp|mlp.within_scaled_bound | 확인(값) 7 (tol 0.1) |
| L.sb.e2c.mlp | App L T43 | subspace error over bound, median, E2M1+clamp MLP | `3e8` | `llm_checks_summary.json`:seven_b.table.8.suberr_bound_median_exact | 확인(값) 3.29043e+08 (tol 3.5e+07) |
| L.pm.e2c.attn | App L T43 | law pred./meas., E2M1+clamp, attention, median | `8.996` | `recompute_7b_v2.json`:e2m1+clamp|attn.median | 확인(값) 8.996 (tol 0.001) |
| L.sb.e2c.attn | App L T43 | subspace error over bound, E2M1+clamp attention | `0.0005` | `llm_checks_summary.json`:seven_b.table.9.suberr_bound_median_exact | 확인(값) 0.000480116 (tol 0.0001) |
| L.ell.mlp.lo | 4.1, App L | normalized sigma_min of the rectangular MLP, lowest | `1.1e-2` | `llm_checks_summary.json`:seven_b.groups.mlp.ell_lo | 확인(값) 0.0108678 (tol 0.0002) |
| L.ell.mlp.hi | App L | normalized sigma_min of the MLP group, highest | `0.145` | `llm_checks_summary.json`:seven_b.groups.mlp.ell_hi | 확인(값) 0.145011 (tol 0.001) |
| L.ek.mlp.hi | App L | E_4 of the MLP group, largest | `1.1e-2` | `llm_checks_summary.json`:seven_b.groups.mlp.ek_hi | 확인(값) 0.011236 (tol 0.001) |
| L.ell.attn.lo | 4.1, App L | normalized sigma_min of the attention group, lowest | `7.5e-8` | `llm_checks_summary.json`:seven_b.groups.attn.ell_lo | 확인(값) 7.50152e-08 (tol 1e-09) |
| L.ell.attn.hi | 4.1, App L | normalized sigma_min of the attention group, highest | `6.8e-5` | `llm_checks_summary.json`:seven_b.groups.attn.ell_hi | 확인(값) 6.79654e-05 (tol 1e-06) |
| L.ek.attn.lo | 4.1, App L | E_4 of the attention group, smallest | `0.96` | `llm_checks_summary.json`:seven_b.groups.attn.ek_lo | 확인(값) 0.96062 (tol 0.005) |
| L.ek.attn.hi | 4.1, App L | E_4 of the attention group, largest | `1.00` | `llm_checks_summary.json`:seven_b.groups.attn.ek_hi | 확인(값) 0.99995 (tol 0.001) |
| L.r.attn.lo | App L | err/E_K of the attention group, smallest | `0.998` | `llm_checks_summary.json`:seven_b.groups.attn.bf16_err_over_ek_lo | 확인(값) 0.99811 (tol 0.001) |
| L.r.attn.hi | App L | err/E_K of the attention group, largest | `1.001` | `llm_checks_summary.json`:seven_b.groups.attn.bf16_err_over_ek_hi | 확인(값) 1.0008 (tol 0.001) |
| L.bnd.attn | App L T43 caption | rescaled bound over the error, median, bf16 attention | `380` | `llm_checks_summary.json`:seven_b.table.1.bound_over_err_median | 확인(값) 380.653 (tol 1) |
| L.bnd.attn.max | App L T43 caption | rescaled bound over the error, largest | `7e4` | `llm_checks_summary.json`:seven_b.table.1.bound_over_err_max | 확인(값) 71793.9 (tol 2000) |
| L.err.0.lo | App L T43 | measured error, low, bf16 MLP | `5.6e-3` | `llm_checks_summary.json`:seven_b.table.0.err_lo | 확인(값) 0.00560292 (tol 0.0001) |
| L.err.0.hi | App L T43 | measured error, high, bf16 MLP | `3.4e-2` | `llm_checks_summary.json`:seven_b.table.0.err_hi | 확인(값) 0.0339963 (tol 0.001) |
| L.err.1.lo | App L T43 | measured error, low, bf16 attention | `0.96` | `llm_checks_summary.json`:seven_b.table.1.err_lo | 확인(값) 0.959916 (tol 0.005) |
| L.err.1.hi | App L T43 | measured error, high, bf16 attention | `1.00` | `llm_checks_summary.json`:seven_b.table.1.err_hi | 확인(값) 0.999684 (tol 0.01) |
| L.err.2.lo | App L T43 | measured error, low, E4M3 MLP | `0.092` | `llm_checks_summary.json`:seven_b.table.2.err_lo | 확인(값) 0.091544 (tol 0.0005) |
| L.err.2.hi | App L T43 | measured error, high, E4M3 MLP | `1.01` | `llm_checks_summary.json`:seven_b.table.2.err_hi | 확인(값) 1.00699 (tol 0.01) |
| L.err.3.lo | App L T43 | measured error, low, E4M3 attention | `1.4` | `llm_checks_summary.json`:seven_b.table.3.err_lo | 확인(값) 1.44887 (tol 0.05) |
| L.err.3.hi | App L T43 | measured error, high, E4M3 attention | `19` | `llm_checks_summary.json`:seven_b.table.3.err_hi | 확인(값) 19.2672 (tol 0.3) |
| L.err.4.lo | App L T43 | measured error, low, E4M3+clamp MLP | `0.090` | `llm_checks_summary.json`:seven_b.table.4.err_lo | 확인(값) 0.0902179 (tol 0.0005) |
| L.err.4.hi | App L T43 | measured error, high, E4M3+clamp MLP | `0.42` | `llm_checks_summary.json`:seven_b.table.4.err_hi | 확인(값) 0.419215 (tol 0.001) |
| L.err.5.lo | App L T43 | measured error, low, E4M3+clamp attention | `1.07` | `llm_checks_summary.json`:seven_b.table.5.err_lo | 확인(값) 1.06634 (tol 0.005) |
| L.err.5.hi | App L T43 | measured error, high, E4M3+clamp attention | `1.33` | `llm_checks_summary.json`:seven_b.table.5.err_hi | 확인(값) 1.33081 (tol 0.01) |
| L.err.8.lo | App L T43 | measured error, low, E2M1+clamp MLP | `1.02` | `llm_checks_summary.json`:seven_b.table.8.err_lo | 확인(값) 1.0182 (tol 0.005) |
| L.err.8.hi | App L T43 | measured error, high, E2M1+clamp MLP | `1.37` | `llm_checks_summary.json`:seven_b.table.8.err_hi | 확인(값) 1.36889 (tol 0.01) |
| L.err.9.lo | App L T43 | measured error, low, E2M1+clamp attention | `1.08` | `llm_checks_summary.json`:seven_b.table.9.err_lo | 확인(값) 1.08157 (tol 0.005) |
| L.err.9.hi | App L T43 | measured error, high, E2M1+clamp attention | `1.76` | `llm_checks_summary.json`:seven_b.table.9.err_hi | 확인(값) 1.76261 (tol 0.01) |
| M.Sbar | App L T44 caption | prefix-maximal sensitivity of the K=4 design at ell0 = 1e-2 | `77.3` | `kernel_qwen05b.json`:design.Sbar | 확인(값) 77.3478 (tol 0.05) |
| M.ell.lo | 6.5, App L | lowest normalized sigma_min of the momenta | `4.4e-10` | `llm_checks_summary.json`:momentum.ell_lo | 확인(값) 4.44834e-10 (tol 1e-11) |
| M.ell.hi | 6.5, App L | highest normalized sigma_min | `5.8e-3` | `llm_checks_summary.json`:momentum.ell_hi | 확인(값) 0.00582565 (tol 3e-05) |
| M.below.lo | 6.5, App L | directions below ell_0, low end (%) | `11` | `llm_checks_summary.json`:momentum.below_ell0_lo | 확인(값) 11.3839 (tol 0.5) |
| M.below.hi | 6.5, App L | directions below ell_0, high end (%) | `93` | `llm_checks_summary.json`:momentum.below_ell0_hi | 확인(값) 92.5223 (tol 0.5) |
| M.win.lo | 6.5, App L | share inside the window (%) | `1.7` | `llm_checks_summary.json`:momentum.in_window_lo | 확인(값) 1.67411 (tol 0.05) |
| M.win.hi | 6.5, App L | share inside the window, high (%) | `6.6` | `llm_checks_summary.json`:momentum.in_window_hi | 확인(값) 6.58482 (tol 0.05) |
| M.exact.lo | 6.5, App L | exact full-spectrum error, low | `0.25` | `llm_checks_summary.json`:momentum.exact_full_lo | 확인(값) 0.248613 (tol 0.005) |
| M.exact.hi | 6.5, App L | exact full-spectrum error, high | `1.00` | `llm_checks_summary.json`:momentum.exact_full_hi | 확인(값) 1 (tol 0.005) |
| M.cap | 6.5, App L | matrices whose exact full-spectrum error is at the cap | `7` | `llm_checks_summary.json`:momentum.n_exact_full_at_cap | 확인(값) 7 (tol 0.1) |
| M.exwin | App L | exact window error, largest | `0.0145` | `llm_checks_summary.json`:momentum.exact_win_hi | 확인(값) 0.014532 (tol 0.0001) |
| M.store.lo | 6.5, App L | storage part of the bf16 window error, low | `0.006` | `llm_checks_summary.json`:momentum.store_bf16_lo | 확인(값) 0.00563205 (tol 0.0005) |
| M.store.hi | 6.5, App L | storage part of the bf16 window error, high | `0.014` | `llm_checks_summary.json`:momentum.store_bf16_hi | 확인(값) 0.0135538 (tol 0.0005) |
| M.law | 6.5, App L | law floor term c u Sbar (1+lambda) at p = 9 | `0.041` | `llm_checks_summary.json`:momentum.law_floor_bf16 | 확인(값) 0.0409732 (tol 0.0005) |
| M.law.over.lo | 6.5, App L | law floor over the realized storage part, low | `3.0` | `llm_checks_summary.json`:momentum.law_floor_over_store_bf16_lo | 확인(값) 3.02301 (tol 0.05) |
| M.law.over.hi | 6.5, App L | law floor over the realized storage part, high | `7.3` | `llm_checks_summary.json`:momentum.law_floor_over_store_bf16_hi | 확인(값) 7.27501 (tol 0.05) |
| M.pm.lo | 6.5, App L | law pred./meas. on the window error, bf16, low | `1.8` | `llm_checks_summary.json`:momentum.pred_over_meas_bf16_lo | 확인(값) 1.81082 (tol 0.05) |
| M.pm.hi | 6.5, App L | law pred./meas. on the window error, bf16, high | `3.6` | `llm_checks_summary.json`:momentum.pred_over_meas_bf16_hi | 확인(값) 3.56441 (tol 0.05) |
| M.pm.med | App L | law pred./meas. on the window error, bf16, median | `3.2` | `llm_checks_summary.json`:momentum.pred_over_meas_bf16_median | 확인(값) 3.19761 (tol 0.05) |
| M.c.lo | 6.5, App L | implied constant at bf16, low | `0.02` | `llm_checks_summary.json`:momentum.implied_c_bf16_lo | 확인(값) 0.0195189 (tol 0.002) |
| M.c.hi | 6.5, App L | implied constant at bf16, high | `0.05` | `llm_checks_summary.json`:momentum.implied_c_bf16_hi | 확인(값) 0.0469731 (tol 0.004) |
| M.c.e4.lo | App L | implied constant at E4M3, low | `0.03` | `llm_checks_summary.json`:momentum.implied_c_e4m3_lo | 확인(값) 0.0263127 (tol 0.004) |
| M.c.e4.hi | App L | implied constant at E4M3, high | `0.05` | `llm_checks_summary.json`:momentum.implied_c_e4m3_hi | 확인(값) 0.0457653 (tol 0.006) |
| M.outside | 6.5, App L | matrices outside the factor-1.6 band, bf16 | `15` | `llm_checks_summary.json`:momentum.n_bf16_outside_1_6 | 확인(값) 15 (tol 0.1) |
| M.t44.0.pm | App L T44 | pred./meas., row 0 | `3.22` | `llm_checks_summary.json`:momentum.table.0.pred_meas | 확인(값) 3.22239 (tol 0.006) |
| M.t44.0.bf | App L T44 | bf16 window error, row 0 | `0.0172` | `llm_checks_summary.json`:momentum.table.0.bf16_win | 확인(값) 0.0172249 (tol 5e-05) |
| M.t44.0.ex | App L T44 | exact full-spectrum error, row 0 | `0.401` | `llm_checks_summary.json`:momentum.table.0.exact_full | 확인(값) 0.400802 (tol 0.0005) |
| M.t44.1.pm | App L T44 | pred./meas., row 1 | `3.12` | `llm_checks_summary.json`:momentum.table.1.pred_meas | 확인(값) 3.11747 (tol 0.006) |
| M.t44.1.bf | App L T44 | bf16 window error, row 1 | `0.0178` | `llm_checks_summary.json`:momentum.table.1.bf16_win | 확인(값) 0.0178043 (tol 5e-05) |
| M.t44.1.ex | App L T44 | exact full-spectrum error, row 1 | `0.833` | `llm_checks_summary.json`:momentum.table.1.exact_full | 확인(값) 0.832631 (tol 0.0005) |
| M.t44.2.pm | App L T44 | pred./meas., row 2 | `2.19` | `llm_checks_summary.json`:momentum.table.2.pred_meas | 확인(값) 2.18597 (tol 0.006) |
| M.t44.2.bf | App L T44 | bf16 window error, row 2 | `0.0164` | `llm_checks_summary.json`:momentum.table.2.bf16_win | 확인(값) 0.0164226 (tol 5e-05) |
| M.t44.2.ex | App L T44 | exact full-spectrum error, row 2 | `1.000` | `llm_checks_summary.json`:momentum.table.2.exact_full | 확인(값) 1 (tol 0.0005) |
| M.t44.3.pm | App L T44 | pred./meas., row 3 | `3.29` | `llm_checks_summary.json`:momentum.table.3.pred_meas | 확인(값) 3.2904 (tol 0.006) |
| M.t44.3.bf | App L T44 | bf16 window error, row 3 | `0.0169` | `llm_checks_summary.json`:momentum.table.3.bf16_win | 확인(값) 0.0168687 (tol 5e-05) |
| M.t44.3.ex | App L T44 | exact full-spectrum error, row 3 | `0.249` | `llm_checks_summary.json`:momentum.table.3.exact_full | 확인(값) 0.248613 (tol 0.0005) |
| M.t44.4.pm | App L T44 | pred./meas., row 4 | `3.11` | `llm_checks_summary.json`:momentum.table.4.pred_meas | 확인(값) 3.10778 (tol 0.006) |
| M.t44.4.bf | App L T44 | bf16 window error, row 4 | `0.0179` | `llm_checks_summary.json`:momentum.table.4.bf16_win | 확인(값) 0.0178594 (tol 5e-05) |
| M.t44.4.ex | App L T44 | exact full-spectrum error, row 4 | `1.000` | `llm_checks_summary.json`:momentum.table.4.exact_full | 확인(값) 0.999972 (tol 0.0005) |
| M.t44.5.pm | App L T44 | pred./meas., row 5 | `2.03` | `llm_checks_summary.json`:momentum.table.5.pred_meas | 확인(값) 2.0295 (tol 0.006) |
| M.t44.5.bf | App L T44 | bf16 window error, row 5 | `0.0177` | `llm_checks_summary.json`:momentum.table.5.bf16_win | 확인(값) 0.0177304 (tol 5e-05) |
| M.t44.5.ex | App L T44 | exact full-spectrum error, row 5 | `1.000` | `llm_checks_summary.json`:momentum.table.5.exact_full | 확인(값) 0.999829 (tol 0.0005) |
| M.t44.6.pm | App L T44 | pred./meas., row 6 | `3.40` | `llm_checks_summary.json`:momentum.table.6.pred_meas | 확인(값) 3.39657 (tol 0.006) |
| M.t44.6.bf | App L T44 | bf16 window error, row 6 | `0.0163` | `llm_checks_summary.json`:momentum.table.6.bf16_win | 확인(값) 0.0163416 (tol 5e-05) |
| M.t44.6.ex | App L T44 | exact full-spectrum error, row 6 | `0.446` | `llm_checks_summary.json`:momentum.table.6.exact_full | 확인(값) 0.445627 (tol 0.0005) |
| M.t44.7.pm | App L T44 | pred./meas., row 7 | `3.31` | `llm_checks_summary.json`:momentum.table.7.pred_meas | 확인(값) 3.30955 (tol 0.006) |
| M.t44.7.bf | App L T44 | bf16 window error, row 7 | `0.0168` | `llm_checks_summary.json`:momentum.table.7.bf16_win | 확인(값) 0.0167712 (tol 5e-05) |
| M.t44.7.ex | App L T44 | exact full-spectrum error, row 7 | `0.750` | `llm_checks_summary.json`:momentum.table.7.exact_full | 확인(값) 0.749562 (tol 0.0005) |
| M.t44.8.pm | App L T44 | pred./meas., row 8 | `2.19` | `llm_checks_summary.json`:momentum.table.8.pred_meas | 확인(값) 2.19193 (tol 0.006) |
| M.t44.8.bf | App L T44 | bf16 window error, row 8 | `0.0164` | `llm_checks_summary.json`:momentum.table.8.bf16_win | 확인(값) 0.0164165 (tol 5e-05) |
| M.t44.8.ex | App L T44 | exact full-spectrum error, row 8 | `1.000` | `llm_checks_summary.json`:momentum.table.8.exact_full | 확인(값) 0.999965 (tol 0.0005) |
| M.t44.9.pm | App L T44 | pred./meas., row 9 | `3.27` | `llm_checks_summary.json`:momentum.table.9.pred_meas | 확인(값) 3.27276 (tol 0.006) |
| M.t44.9.bf | App L T44 | bf16 window error, row 9 | `0.0170` | `llm_checks_summary.json`:momentum.table.9.bf16_win | 확인(값) 0.0169597 (tol 5e-05) |
| M.t44.9.ex | App L T44 | exact full-spectrum error, row 9 | `0.361` | `llm_checks_summary.json`:momentum.table.9.exact_full | 확인(값) 0.361218 (tol 0.0005) |
| M.t44.10.pm | App L T44 | pred./meas., row 10 | `3.34` | `llm_checks_summary.json`:momentum.table.10.pred_meas | 확인(값) 3.33597 (tol 0.006) |
| M.t44.10.bf | App L T44 | bf16 window error, row 10 | `0.0166` | `llm_checks_summary.json`:momentum.table.10.bf16_win | 확인(값) 0.0166379 (tol 5e-05) |
| M.t44.10.ex | App L T44 | exact full-spectrum error, row 10 | `0.810` | `llm_checks_summary.json`:momentum.table.10.exact_full | 확인(값) 0.809928 (tol 0.0005) |
| M.t44.11.pm | App L T44 | pred./meas., row 11 | `2.07` | `llm_checks_summary.json`:momentum.table.11.pred_meas | 확인(값) 2.06971 (tol 0.006) |
| M.t44.11.bf | App L T44 | bf16 window error, row 11 | `0.0174` | `llm_checks_summary.json`:momentum.table.11.bf16_win | 확인(값) 0.0173821 (tol 5e-05) |
| M.t44.11.ex | App L T44 | exact full-spectrum error, row 11 | `1.000` | `llm_checks_summary.json`:momentum.table.11.exact_full | 확인(값) 0.999592 (tol 0.0005) |
| M.t44.12.pm | App L T44 | pred./meas., row 12 | `3.56` | `llm_checks_summary.json`:momentum.table.12.pred_meas | 확인(값) 3.56441 (tol 0.006) |
| M.t44.12.bf | App L T44 | bf16 window error, row 12 | `0.0156` | `llm_checks_summary.json`:momentum.table.12.bf16_win | 확인(값) 0.0155664 (tol 5e-05) |
| M.t44.12.ex | App L T44 | exact full-spectrum error, row 12 | `0.961` | `llm_checks_summary.json`:momentum.table.12.exact_full | 확인(값) 0.960615 (tol 0.0005) |
| M.t44.13.pm | App L T44 | pred./meas., row 13 | `3.20` | `llm_checks_summary.json`:momentum.table.13.pred_meas | 확인(값) 3.19761 (tol 0.006) |
| M.t44.13.bf | App L T44 | bf16 window error, row 13 | `0.0174` | `llm_checks_summary.json`:momentum.table.13.bf16_win | 확인(값) 0.0173508 (tol 5e-05) |
| M.t44.13.ex | App L T44 | exact full-spectrum error, row 13 | `1.000` | `llm_checks_summary.json`:momentum.table.13.exact_full | 확인(값) 0.999996 (tol 0.0005) |
| M.t44.14.pm | App L T44 | pred./meas., row 14 | `1.81` | `llm_checks_summary.json`:momentum.table.14.pred_meas | 확인(값) 1.81082 (tol 0.006) |
| M.t44.14.bf | App L T44 | bf16 window error, row 14 | `0.0199` | `llm_checks_summary.json`:momentum.table.14.bf16_win | 확인(값) 0.0198714 (tol 5e-05) |
| M.t44.14.ex | App L T44 | exact full-spectrum error, row 14 | `1.000` | `llm_checks_summary.json`:momentum.table.14.exact_full | 확인(값) 0.999971 (tol 0.0005) |

총 386항목: 386 확인, 0 실패, 0 보류(원자료 미특정·산출물 부재), 0 건너뜀.
