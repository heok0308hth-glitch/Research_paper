#!/bin/sh
# Run every measurement script in the order the paper's tables were produced.
# Each script writes its JSON (and, for the scripts that print a report, a log)
# next to itself; the copies in results/ and logs/ are the outputs quoted in the paper.
# Total runtime is about four hours on one CPU core (pilot25 is about 40 minutes and
# pilot28 about two hours; both accept --workers).  pilot11 writes
# pilot11_momentum.npz, which pilot14, pilot17 and pilot20 read; pilot20 also
# extends pilot19's grid and reads its JSON (../results/ in this layout).
set -e
cd "$(dirname "$0")/scripts"
for s in pilot1_polar_precision pilot1b_pareto pilot1c_precision_scaling \
         pilot2_bon_frontier pilot2b_frontier pilot3_bits_floor pilot3b_stability \
         pilot3c_rounding_schemes pilot4_precision_placement pilot4b_k1_separation \
         pilot4c_k1_highdeg pilot5_lower_bound pilot5b_scaling pilot5c_composition_design \
         pilot6_s_pert pilot6b_floor_constant pilot7_pert_aware_design pilot7b_c_derivation \
         pilot7c_table1 pilot8_muon_mlp pilot8b_equilibrium pilot9_candidate2_check \
         pilot10_subspace_theory pilot10b_first_step_schedule pilot11_momentum_subspace \
         pilot11b_application_order pilot12_arithmetic_variants pilot13_ell_sensitivity \
         pilot14_real_allocation pilot15_fp8_kernel pilot16_stats_and_lp \
         pilot17_theory_refinement pilot18_c_scaling_and_e5m2_fix pilot18b_bootstrap \
         pilot19_large_d_and_decomp pilot20_analytic_and_d1024 ; do
    echo "== $s"
    python3 "$s.py" > "$s_run.log" 2>&1 || { echo "   failed"; tail -5 "$s_run.log"; exit 1; }
done

# pilot21 is stage-driven, and the sequence below is the one that produced
# results/pilot21_results.json (the JSON keeps insertion order, so the stages
# appear in this order in the file).  Each stage resumes from the file, so a
# fresh directory is required to reproduce it.
echo "== pilot21_loss_phase_and_scheduler (stages b1, a x3, b2, c, d, b3)"
p21=pilot21_loss_phase_and_scheduler.py
rm -f pilot21_results.json pilot21_momenta.npz pilot21_kmin.json
python3 $p21 --stage b1 >> pilot21_run.log 2>&1
for task in diabetes resmlp digits; do
    case $task in
        diabetes) steps=1200; seeds=0,1,2 ;;
        resmlp)   steps=2000; seeds=0,1,2 ;;
        digits)   steps=1600; seeds=0,1,2,3,4 ;;
    esac
    python3 $p21 --stage a --task $task --steps $steps --seeds $seeds \
        --cond fp32,bf16,e4m3,e5m2,e5m2_s1035,ours,ours4 >> pilot21_run.log 2>&1
done
python3 $p21 --stage b2 > pilot21_run_b2.log 2>&1
python3 $p21 --stage c --task diabetes --steps 1200 --seeds 0,1,2 \
    --cond bf16,e4m3,e5m2_s1035 >> pilot21_run.log 2>&1
python3 $p21 --stage d > pilot21_run_d.log 2>&1
python3 $p21 --stage b3 --task diabetes --steps 1200 --seeds 0,1,2 \
    --cond psapA,psapB,psapC >> pilot21_run.log 2>&1
echo "== pilot21b_kmin (per-matrix step counts)"
python3 pilot21b_kmin.py

# pilot22 and pilot23 are also stage-driven; these are the invocations that
# produced results/pilot22_results.json and results/pilot23_results.json.
echo "== pilot22_participation_factor (the profile factor and its closure)"
python3 pilot22_participation_factor.py > pilot22_run.log 2>&1
echo "== pilot23_divergence_mechanism (window, census, counterfactuals, loop gain)"
p23=pilot23_divergence_mechanism.py
rm -f pilot23_results.json
python3 $p23 W > pilot23_run.log 2>&1
python3 $p23 E >> pilot23_run.log 2>&1
for c in e5m2 e5m2_s1035 e5m2_clamp e5m2_lr09; do
    python3 $p23 $c >> pilot23_run.log 2>&1
done
python3 $p23 B >> pilot23_run.log 2>&1
python3 $p23 D >> pilot23_run.log 2>&1

# pilot24 reads pilot22_results.json (../results/ in this layout) for the quartiles of
# Appendix E and writes the figure coordinates together with make_figure_data.py, which
# reads only JSON files; the figures in paper/figures/*.tex read nothing else.
echo "== pilot24_large_d_multiplicity (multiplicity to d = 512, quartiles, the ratchet bound)"
python3 pilot24_large_d_multiplicity.py > pilot24_run.log 2>&1
# pilot25 is the long census of §6.6: 1,200 steps x 25 seeds x 3 conditions x 2 tasks.
# It is resumable and parallel; the packaged log is the report of the second call.
echo "== pilot25_long_census (the hazard of a Muon call over 1,200 steps)"
rm -f pilot25_results.json
python3 pilot25_long_census.py --workers 2 > pilot25_run.log 2>&1
python3 pilot25_long_census.py --analyse >> pilot25_run.log 2>&1
# pilot25b reads pilot25's runs and has no experiment of its own: it is the same
# census at the level of the seed (run rates, seed bootstrap, seed-level tests).
echo "== pilot25b_seed_level (the same runs read per seed)"
python3 pilot25b_seed_level.py > pilot25b_run.log 2>&1
# pilot26 closes the profile factor as an integral of the spectrum (Appendix E) and
# pilot27 prices the window clamp (Appendix G).  Both are deterministic: neither writes a
# wall-clock field to its results JSON.  pilot27 keeps its timings in a separate file,
# pilot27_timing.json, which is a property of the machine and is not expected to reproduce;
# the census takes about 20 minutes with --workers 2 on a two-core machine (set
# OMP_NUM_THREADS=1 so the two workers do not oversubscribe the BLAS threads).
echo "== pilot26_participation_factor (the factor as a pair-kernel integral)"
python3 pilot26_participation_factor.py > pilot26_run.log 2>&1
echo "== pilot27_clamp_cost (accuracy, census, cost)"
OMP_NUM_THREADS=1 python3 pilot27_clamp_cost.py --stage accuracy >> pilot27_run.log 2>&1
OMP_NUM_THREADS=1 python3 pilot27_clamp_cost.py --stage census --workers 2 >> pilot27_run.log 2>&1
OMP_NUM_THREADS=1 python3 pilot27_clamp_cost.py --stage cost >> pilot27_run.log 2>&1
# pilot28 is the Transformer experiment of §6.5 and Appendix L: a numpy causal Transformer
# trained character-level on scripts/pilot28_corpus.txt.  The profile stage (per-matrix ell,
# S_pert and window errors) must run before the training stage, because the adaptive
# condition reads its JSON to choose which matrix class gets the extra step; the stats and
# window stages then summarise.  Sixteen conditions x five seeds is 80 runs of 600 steps,
# about two hours on one core (set OMP_NUM_THREADS=1 and --workers 2 on a two-core machine
# to halve that).  The corpus ships with the package, so nothing is downloaded.
echo "== pilot28_transformer_train (profile, train, stats, window)"
OMP_NUM_THREADS=1 python3 pilot28_transformer_train.py --stage profile --steps 300 >> pilot28_run.log 2>&1
OMP_NUM_THREADS=1 python3 pilot28_transformer_train.py --stage train --workers 2 --steps 600 >> pilot28_run.log 2>&1
OMP_NUM_THREADS=1 python3 pilot28_transformer_train.py --stage stats >> pilot28_run.log 2>&1
OMP_NUM_THREADS=1 python3 pilot28_transformer_train.py --stage window --steps 120 >> pilot28_run.log 2>&1
OMP_NUM_THREADS=1 python3 pilot28_transformer_train.py --stage analyse >> pilot28_run.log 2>&1
# The window census of Appendix L on five training seeds (120 steps each).  It imports
# pilot28 for the model and the kernel, so this step is four minutes on two workers and
# writes results/pilot29_results.json and pilot29_ratios.npz.
echo "== pilot29_census_multiseed (the census on five seeds)"
OMP_NUM_THREADS=1 python3 pilot29_census_multiseed.py --workers 2 > pilot29_run.log 2>&1
# The same census over the whole training run and past it (Appendix L, Table 35):
# 600 steps on three seeds, 1,000 on one for all four conditions, and 1,200 on the two end
# formats of the same three seeds, about an hour on two workers.  Both legs are resumable;
# --resummarize rebuilds the summary from the per-call ratios in pilot30_ratios.npz without
# retraining.
echo "== pilot30_long_horizon_census (the census past 120 steps)"
OMP_NUM_THREADS=1 python3 pilot30_long_horizon_census.py --steps 600 --seeds 0-2 --workers 2 > pilot30_run.log 2>&1
OMP_NUM_THREADS=1 python3 pilot30_long_horizon_census.py --steps 1000 --seeds 0 --workers 2 >> pilot30_run.log 2>&1
OMP_NUM_THREADS=1 python3 pilot30_long_horizon_census.py --steps 1200 --seeds 0-2 --conds bf16_clamp,fp4_k4_clamp --workers 2 >> pilot30_run.log 2>&1
OMP_NUM_THREADS=1 python3 pilot30_long_horizon_census.py --resummarize >> pilot30_run.log 2>&1
# The ablation behind "the loss is blind and the window is not" (Appendix L, Table 36): one
# hyperparameter moved, momentum 0.90, four clamped conditions plus E2M1 without its clamp,
# three seeds, about twenty minutes on two workers; resumable per condition and seed.
echo "== pilot31_momentum_ablation (the same run at another momentum)"
OMP_NUM_THREADS=1 python3 pilot31_momentum_ablation.py --seeds 0-2 --workers 2 > pilot31_run.log 2>&1
OMP_NUM_THREADS=1 python3 pilot31_momentum_ablation.py --resummarize >> pilot31_run.log 2>&1
# The manuscript's two figures are drawn by the independent re-implementation in
# ../paper/checks (Figure 1) and from the step-budget table quoted from pilot21b (Figure 2);
# the same folder holds the checks of Appendix J (format grids, perturbation formula,
# rectangular counterexample, re-implemented design and floor). A few minutes on one core.
echo "== independent checks and figures (Appendix J)"
cd ../paper/checks
python3 check_formats.py > /dev/null
python3 check_theory.py > /dev/null
python3 check_design.py > /dev/null
python3 check_extra.py > /dev/null
python3 make_figures.py > /dev/null
echo "== done; build the manuscript with ../paper/build.sh"
