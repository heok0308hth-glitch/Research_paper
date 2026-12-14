#!/bin/sh
# Run every measurement script in the order the paper's tables were produced, then the checks.
# Each script writes its JSON (and, for the scripts that print a report, a log) next to itself;
# the copies in results/ and logs/ are the outputs the paper quotes.
#
# Total runtime is about five hours on one CPU core: pilot25 is about 40 minutes, pilot28 about
# two hours, pilot30 about an hour, and the sweeps the rest.  pilot11 writes
# pilot11_momentum.npz, which pilot14, pilot17 and pilot20 read; pilot20 also reads pilot19's
# JSON (../results/ in this layout).
#
# Usage:  ./run_all.sh            everything (about five hours)
#         ./run_all.sh core       the sweeps before the training experiments (about one hour)
#         ./run_all.sh gpu-addendum  the four scripts added after the first submission
set -e
cd "$(dirname "$0")/scripts"
HERE=$(pwd)

run() {
    echo "== $1"
    shift
    python3 "$@" > "$(echo "$@" | cut -d' ' -f1 | sed 's/\.py//')_run.log" 2>&1 || {
        echo "   failed"; tail -5 "$(echo "$@" | cut -d' ' -f1 | sed 's/\.py//')_run.log"; exit 1; }
}

llm() {
    # The real-model checks of Appendix L.  recompute_7b_v2 and llm_checks need only the recorded
    # JSON (results/llm_7b_muon84.json, results/kernel_qwen05b.json); theory_checks recomputes the
    # Remark 1 constants.  Collecting the momenta themselves (grab_momenta) and replaying them
    # (run_kernel) need torch and transformers and a pretrained model, so they are not in this run.
    run theory_checks theory_checks.py
    python3 recompute_7b_v2.py ../results/llm_7b_muon84.json ../results/recompute_7b_v2.json
    run llm_checks llm_checks.py ../results
}

addendum() {
    run pilot32_law_rectangular pilot32_law_rectangular.py
    run pilot32b_analyze pilot32b_analyze.py
    run pilot32c_inrange_outrange pilot32c_inrange_outrange.py
    run pilot32d_shape_factor pilot32d_shape_factor.py
    run pilot33_horizon_seeds pilot33_horizon_seeds.py
    run pilot33b_analyze pilot33b_analyze.py
    run pilot34_split_validation pilot34_split_validation.py
    run derived_checks derived_checks.py
}

core() {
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
        run "$s" "$s.py"
    done
}

training() {
    # pilot21 is stage-driven; this is the sequence that produced results/pilot21_results.json.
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
    run pilot21b_kmin pilot21b_kmin.py
    run pilot22_participation_factor pilot22_participation_factor.py

    echo "== pilot23_divergence_mechanism (window, census, counterfactuals, loop gain)"
    p23=pilot23_divergence_mechanism.py
    rm -f pilot23_results.json
    python3 $p23 W > pilot23_run.log 2>&1
    python3 $p23 E >> pilot23_run.log 2>&1
    for c in e5m2 e5m2_s1035 e5m2_clamp e5m2_lr09; do python3 $p23 $c >> pilot23_run.log 2>&1; done
    python3 $p23 B >> pilot23_run.log 2>&1
    python3 $p23 D >> pilot23_run.log 2>&1

    run pilot24_large_d_multiplicity pilot24_large_d_multiplicity.py

    echo "== pilot25_long_census (the hazard of a Muon call over 1,200 steps)"
    rm -f pilot25_results.json
    python3 pilot25_long_census.py --workers 2 > pilot25_run.log 2>&1
    python3 pilot25_long_census.py --analyse >> pilot25_run.log 2>&1
    run pilot25b_seed_level pilot25b_seed_level.py

    run pilot26_participation_factor pilot26_participation_factor.py

    echo "== pilot27_clamp_cost (accuracy, census, cost)"
    OMP_NUM_THREADS=1 python3 pilot27_clamp_cost.py --stage accuracy >> pilot27_run.log 2>&1
    OMP_NUM_THREADS=1 python3 pilot27_clamp_cost.py --stage census --workers 2 >> pilot27_run.log 2>&1
    OMP_NUM_THREADS=1 python3 pilot27_clamp_cost.py --stage cost >> pilot27_run.log 2>&1

    echo "== pilot28_transformer_train (profile, train, stats, window)"
    OMP_NUM_THREADS=1 python3 pilot28_transformer_train.py --stage profile --steps 300 >> pilot28_run.log 2>&1
    OMP_NUM_THREADS=1 python3 pilot28_transformer_train.py --stage train --workers 2 --steps 600 >> pilot28_run.log 2>&1
    OMP_NUM_THREADS=1 python3 pilot28_transformer_train.py --stage stats >> pilot28_run.log 2>&1
    OMP_NUM_THREADS=1 python3 pilot28_transformer_train.py --stage window --steps 120 >> pilot28_run.log 2>&1
    OMP_NUM_THREADS=1 python3 pilot28_transformer_train.py --stage analyse >> pilot28_run.log 2>&1

    echo "== pilot29_census_multiseed (the census on five seeds)"
    OMP_NUM_THREADS=1 python3 pilot29_census_multiseed.py --workers 2 > pilot29_run.log 2>&1

    echo "== pilot30_long_horizon_census (the census past 120 steps)"
    OMP_NUM_THREADS=1 python3 pilot30_long_horizon_census.py --steps 600 --seeds 0-2 --workers 2 > pilot30_run.log 2>&1
    OMP_NUM_THREADS=1 python3 pilot30_long_horizon_census.py --steps 1000 --seeds 0 --workers 2 >> pilot30_run.log 2>&1
    OMP_NUM_THREADS=1 python3 pilot30_long_horizon_census.py --steps 1200 --seeds 0-2 --conds bf16_clamp,fp4_k4_clamp --workers 2 >> pilot30_run.log 2>&1
    OMP_NUM_THREADS=1 python3 pilot30_long_horizon_census.py --resummarize >> pilot30_run.log 2>&1

    echo "== pilot31_momentum_ablation (the same run at another momentum)"
    OMP_NUM_THREADS=1 python3 pilot31_momentum_ablation.py --seeds 0-2 --workers 2 > pilot31_run.log 2>&1
    OMP_NUM_THREADS=1 python3 pilot31_momentum_ablation.py --resummarize >> pilot31_run.log 2>&1
}

case "${1:-all}" in
    gpu-addendum) addendum ;;
    llm)          llm ;;
    core)         core ;;
    all)          core; training; addendum ;;
    *)            echo "usage: $0 [all|core|gpu-addendum|llm]"; exit 2 ;;
esac

run make_figure_data make_figure_data.py

echo "== the number ledger against the result JSONs"
(cd ../paper && python3 verify_numbers.py --quiet)

echo "== the independent checks of Appendix J"
(cd ../independent && ./run_all.sh)

echo "== the manuscript"
(cd ../paper && ./build.sh)
