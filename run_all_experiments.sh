#!/bin/bash
# run_all_experiments.sh
# Runs all 29 experiments across 7 groups:
#   A. Ablation Study         (4 runs,  5 days)  — signal contributions
#   B. Engine Comparison      (3 runs, 30 days)  — incremental-only engine behavior
#   C. Threshold Sensitivity  (8 runs, 30 days)  — threshold × engine interaction
#   D. Algorithm Isolation    (4 runs, 30 days)  — algorithm vs engine effects
#   E. Rebuild Impact         (4 runs, 30 days)  — pure rebuild contribution
#   F. Rebuild Frequency      (5 runs, 30 days)  — cost-benefit curve
#   G. Recommended Config     (1 run,  30 days)  — adaptive + free algo + 1 rebuild
#
# Naming convention:
#   {GroupLetter}{Number}_{description}
#   e.g. A1_ablation_no_signals, E1_rebuild26_louvain, G1_recommended_config
#
# Usage:
#   bash run_all_experiments.sh                               # all groups
#   bash run_all_experiments.sh A B C                         # specific groups
#   PASSWORD=mypass DATABASE=mydb bash run_all_experiments.sh  # custom Neo4j
#
# Prerequisites:
#   - Neo4j running with GDS + APOC plugins
#   - Synthetic data generated in DATA_DIR
#   - Python environment with all dependencies installed
#
# Expected runtime: ~45 minutes (all groups)

set -e

PASSWORD="${PASSWORD:-password}"
DATABASE="${DATABASE:-synthetic}"
DATA_DIR="mlops_evaluation/data/synthetic"
RESULTS="mlops_evaluation/results/full_evaluation"

# ── Parse group selection ─────────────────────────────────────────────

SELECTED_GROUPS=("$@")
if [ ${#SELECTED_GROUPS[@]} -eq 0 ]; then
    SELECTED_GROUPS=(A B C D E F G)
fi

run_group() {
    local group="$1"
    for g in "${SELECTED_GROUPS[@]}"; do
        if [ "$g" = "$group" ]; then
            return 0
        fi
    done
    return 1
}

# Count planned runs
TOTAL_RUNS=0
for g in "${SELECTED_GROUPS[@]}"; do
    case "$g" in
        A) TOTAL_RUNS=$((TOTAL_RUNS + 4)) ;;
        B) TOTAL_RUNS=$((TOTAL_RUNS + 3)) ;;
        C) TOTAL_RUNS=$((TOTAL_RUNS + 8)) ;;
        D) TOTAL_RUNS=$((TOTAL_RUNS + 4)) ;;
        E) TOTAL_RUNS=$((TOTAL_RUNS + 4)) ;;
        F) TOTAL_RUNS=$((TOTAL_RUNS + 5)) ;;
        G) TOTAL_RUNS=$((TOTAL_RUNS + 1)) ;;
    esac
done

# ── Preflight checks ──────────────────────────────────────────────────

echo "============================================================"
echo "  KG Entity Resolution — Full Evaluation Suite"
echo "============================================================"
echo ""
echo "  Neo4j database: ${DATABASE}"
echo "  Data directory:  ${DATA_DIR}"
echo "  Results output:  ${RESULTS}"
echo "  Groups:          ${SELECTED_GROUPS[*]}"
echo "  Total runs:      ${TOTAL_RUNS}"
echo ""

# Check synthetic data exists
REQUIRED_FILES=(
    "${DATA_DIR}/synthetic_person_records.csv"
    "${DATA_DIR}/synthetic_org_records.csv"
    "${DATA_DIR}/person_ground_truth.json"
    "${DATA_DIR}/org_ground_truth.json"
    "${DATA_DIR}/synthetic_departments.csv"
    "${DATA_DIR}/synthetic_contracts.csv"
    "${DATA_DIR}/synthetic_contract_records.csv"
    "${DATA_DIR}/person_department_assignments.csv"
)

MISSING=0
for f in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$f" ]; then
        echo "  ❌ Missing: $f"
        MISSING=1
    fi
done

if [ "$MISSING" -eq 1 ]; then
    echo ""
    echo "  Generate synthetic data first:"
    echo "    python -m mlops_evaluation.integrated_synthetic_generator \\"
    echo "      --num-people 5000 --num-orgs 200 --num-days 30 \\"
    echo "      --output-dir ${DATA_DIR}"
    exit 1
fi

echo "  ✅ All data files present"
echo ""

# Create results directory
mkdir -p "${RESULTS}"

# Start timer
START_TIME=$(date +%s)
RUN=0

# ── Common arguments ──────────────────────────────────────────────────

COMMON="--person-data ${DATA_DIR}/synthetic_person_records.csv \
    --org-data ${DATA_DIR}/synthetic_org_records.csv \
    --person-ground-truth ${DATA_DIR}/person_ground_truth.json \
    --org-ground-truth ${DATA_DIR}/org_ground_truth.json \
    --department-data ${DATA_DIR}/synthetic_departments.csv \
    --contract-data ${DATA_DIR}/synthetic_contracts.csv \
    --contract-records-data ${DATA_DIR}/synthetic_contract_records.csv \
    --person-dept-data ${DATA_DIR}/person_department_assignments.csv \
    --password ${PASSWORD} --database ${DATABASE} --clear"

# ── GROUP A: ABLATION (4 runs) ────────────────────────────────────────

if run_group A; then
echo "=== GROUP A: ABLATION (4 runs, ~2 min) ==="
echo ""

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] A1_ablation_no_signals ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/A1_ablation_no_signals \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading --no-contract-signal \
    --experiment-name "A1_ablation_no_signals"

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] A2_ablation_cascading_only ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/A2_ablation_cascading_only \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-contract-signal \
    --experiment-name "A2_ablation_cascading_only"

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] A3_ablation_all_signals ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/A3_ablation_all_signals \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --experiment-name "A3_ablation_all_signals"

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] A4_ablation_contract_only ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/A4_ablation_contract_only \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading \
    --experiment-name "A4_ablation_contract_only"

echo ""
echo "  ✅ Group A complete"
echo ""
fi

# ── GROUP B: ENGINE COMPARISON (3 runs) ───────────────────────────────

if run_group B; then
echo "=== GROUP B: ENGINE COMPARISON (3 runs, ~5 min) ==="
echo "  (incremental-only: engine rebuild requests suppressed)"
echo ""

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] B1_engine_rule_incremental ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/B1_engine_rule_incremental \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --no-rebuilds \
    --experiment-name "B1_engine_rule_incremental"

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] B2_engine_gim_incremental ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/B2_engine_gim_incremental \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine gim --clustering louvain \
    --no-rebuilds \
    --experiment-name "B2_engine_gim_incremental"

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] B3_engine_adaptive_incremental ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/B3_engine_adaptive_incremental \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --no-rebuilds \
    --experiment-name "B3_engine_adaptive_incremental"

echo ""
echo "  ✅ Group B complete"
echo ""
fi

# ── GROUP C: THRESHOLD SENSITIVITY (8 runs) ───────────────────────────

if run_group C; then
echo "=== GROUP C: THRESHOLD SENSITIVITY (8 runs, ~15 min) ==="
echo "  (incremental-only: engine rebuild requests suppressed)"
echo ""

C_NUM=0
for THRESHOLD in 0.80 0.85 0.90 0.95; do
    LABEL=$(echo "$THRESHOLD" | tr -d '.')
    for ENGINE in adaptive rule; do
        if [ "$ENGINE" = "adaptive" ]; then
            CLUSTERING="adaptive"
        else
            CLUSTERING="louvain"
        fi
        C_NUM=$((C_NUM + 1))
        RUN=$((RUN + 1))
        echo "--- [${RUN}/${TOTAL_RUNS}] C${C_NUM}_thresh${LABEL}_${ENGINE} ---"
        eval python -m mlops_evaluation.experiment_runner_integrated \
            ${COMMON} --output-dir ${RESULTS}/C${C_NUM}_thresh${LABEL}_${ENGINE} \
            --num-days 30 --person-threshold ${THRESHOLD} \
            --decision-engine ${ENGINE} --clustering ${CLUSTERING} \
            --no-rebuilds \
            --experiment-name "C${C_NUM}_thresh${LABEL}_${ENGINE}"
    done
done

echo ""
echo "  ✅ Group C complete"
echo ""
fi

# ── GROUP D: ALGORITHM ISOLATION (4 runs) ─────────────────────────────

if run_group D; then
echo "=== GROUP D: ALGORITHM ISOLATION (4 runs, ~8 min) ==="
echo "  (incremental-only: engine rebuild requests suppressed)"
echo ""

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] D1_algo_rule_louvain ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/D1_algo_rule_louvain \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm louvain --no-rebuilds \
    --experiment-name "D1_algo_rule_louvain"

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] D2_algo_rule_wcc ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/D2_algo_rule_wcc \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm wcc --no-rebuilds \
    --experiment-name "D2_algo_rule_wcc"

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] D3_algo_adaptive_louvain ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/D3_algo_adaptive_louvain \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --no-rebuilds \
    --experiment-name "D3_algo_adaptive_louvain"

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] D4_algo_adaptive_wcc ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/D4_algo_adaptive_wcc \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm wcc --no-rebuilds \
    --experiment-name "D4_algo_adaptive_wcc"

echo ""
echo "  ✅ Group D complete"
echo ""
fi

# ── GROUP E: REBUILD IMPACT (4 runs) ──────────────────────────────────

if run_group E; then
echo "=== GROUP E: REBUILD IMPACT (4 runs, ~10 min) ==="
echo ""

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] E1_rebuild26_louvain ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/E1_rebuild26_louvain \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm louvain \
    --experiment-name "E1_rebuild26_louvain"

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] E2_rebuild26_wcc ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/E2_rebuild26_wcc \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm wcc \
    --experiment-name "E2_rebuild26_wcc"

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] E3_rebuild26_natural_algo ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/E3_rebuild26_natural_algo \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --experiment-name "E3_rebuild26_natural_algo"

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] E4_incremental_louvain_baseline ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/E4_incremental_louvain_baseline \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --no-rebuilds \
    --experiment-name "E4_incremental_louvain_baseline"

echo ""
echo "  ✅ Group E complete"
echo ""
fi

# ── GROUP F: REBUILD FREQUENCY (5 runs) ───────────────────────────────

if run_group F; then
echo "=== GROUP F: REBUILD FREQUENCY (5 runs, ~8 min) ==="
echo ""

F_NUM=0
for FREQ in 3 5 10 15 29; do
    F_NUM=$((F_NUM + 1))
    PADDED=$(printf "%02d" $FREQ)
    RUN=$((RUN + 1))
    echo "--- [${RUN}/${TOTAL_RUNS}] F${F_NUM}_rebuild_every${PADDED}d ---"
    eval python -m mlops_evaluation.experiment_runner_integrated \
        ${COMMON} --output-dir ${RESULTS}/F${F_NUM}_rebuild_every${PADDED}d \
        --num-days 30 --person-threshold 0.90 \
        --decision-engine adaptive --clustering adaptive \
        --force-algorithm louvain \
        --rebuild-every ${FREQ} \
        --experiment-name "F${F_NUM}_rebuild_every${PADDED}d"
done

echo ""
echo "  ✅ Group F complete"
echo ""
fi

# ── GROUP G: RECOMMENDED CONFIG (1 run) ──────────────────────────────

if run_group G; then
echo "=== GROUP G: RECOMMENDED CONFIG (1 run, ~3 min) ==="
echo "  (adaptive engine, free algorithm selection, 1 rebuild at day 29)"
echo ""

RUN=$((RUN + 1))
echo "--- [${RUN}/${TOTAL_RUNS}] G1_recommended_config ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/G1_recommended_config \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --rebuild-every 29 \
    --experiment-name "G1_recommended_config"

echo ""
echo "  ✅ Group G complete"
echo ""
fi

# ── TIMING ────────────────────────────────────────────────────────────

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
MINUTES=$((ELAPSED / 60))
SECONDS=$((ELAPSED % 60))

echo "============================================================"
echo "  ALL ${RUN} EXPERIMENTS COMPLETE (29 planned)"
echo "  Total time: ${MINUTES}m ${SECONDS}s"
echo "  Results in: ${RESULTS}/"
echo "============================================================"
echo ""

# ── VALIDATION ────────────────────────────────────────────────────────

echo "=== VALIDATING RESULTS ==="
echo ""

if [ -f "validate_experiments.py" ]; then
    python validate_experiments.py "${RESULTS}/"
    VALIDATION_EXIT=$?
    echo ""
    if [ $VALIDATION_EXIT -ne 0 ]; then
        echo "  ⚠️  VALIDATION FOUND ISSUES — review output above before analyzing results"
    else
        echo "  ✅ All checks passed"
    fi
else
    echo "  ⚠️  validate_experiments.py not found — skipping validation"
    echo "  Run manually: python validate_experiments.py ${RESULTS}/"
fi

echo ""
echo "=== NEXT STEPS ==="
echo "  1. python analyze_threshold_sensitivity.py --results-dir ${RESULTS} --output-csv threshold_results.csv"
echo "  2. python paper_figures.py --results-dir ${RESULTS} --output-dir figures --format pdf"
echo "  3. python build_dashboard.py --results-dir ${RESULTS} --output evaluation_dashboard.html"
echo "  4. open evaluation_dashboard.html"