#!/bin/bash
# run_experiments.sh
# Runs the full evaluation suite for KG Entity Resolution.
#
# Experiment groups (44 experiments):
#   A. Ablation Study           (6 runs,  5 days)  — signal contributions (incl. A5 dept-only)
#   B. Engine Comparison        (3 runs, 30 days)  — incremental-only engine behavior
#   C. Threshold Sensitivity    (8 runs, 30 days)  — threshold × engine interaction
#   D. Algorithm Isolation      (4 runs, 30 days)  — algorithm vs engine effects
#   E. Rebuild Impact           (4 runs, 30 days)  — pure rebuild contribution
#   F. Rebuild Frequency        (5 runs, 30 days)  — cost-benefit curve
#   G. Recommended Config       (1 run,  30 days)  — adaptive + free algo + 1 rebuild
#   H. Rebuild Latency          (5 runs, 30 days)  — parallel rebuild, varying K
#   I. Rebuild Timing           (8 runs, 30 days)  — trigger day × K boundary
#
# Multi-seed mode (--multi-seed): regenerates synthetic data for seeds 43 and 44,
# then runs 8 key experiments per seed (A1-A4, E1, E4, F5, G1) for confidence intervals.
#
# Usage:
#   bash scripts/run_experiments.sh                     # all groups, seed 42
#   bash scripts/run_experiments.sh A B E               # specific groups
#   bash scripts/run_experiments.sh H I                 # only parallel rebuild groups
#   bash scripts/run_experiments.sh --multi-seed        # all groups + seeds 43,44
#   bash scripts/run_experiments.sh --multi-seed A E G  # specific groups + multi-seed
#
#   SEED=42 PASSWORD=mypass DATABASE=mydb bash scripts/run_experiments.sh
#
# Prerequisites:
#   - Neo4j running with GDS + APOC plugins
#   - Synthetic data generated in DATA_DIR (see generate step below)
#   - Python environment with all dependencies installed
#
# Expected runtime: ~75 min (all groups), ~20 min extra for multi-seed

set -e

# ── Configuration (override via environment) ─────────────────────────
SEED="${SEED:-42}"
PASSWORD="${PASSWORD:-password}"
DATABASE="${DATABASE:-synthetic}"
DATA_DIR="${DATA_DIR:-data/synthetic}"
OUTPUT_DIR="${OUTPUT_DIR:-results/experiments}"
DIAGNOSTICS="${DIAGNOSTICS:-diagnostics/graph_diagnostics.json}"

# ── Parse arguments ──────────────────────────────────────────────────
MULTI_SEED=0
SELECTED_GROUPS=()

for arg in "$@"; do
    if [ "$arg" = "--multi-seed" ]; then
        MULTI_SEED=1
    else
        SELECTED_GROUPS+=("$arg")
    fi
done

if [ ${#SELECTED_GROUPS[@]} -eq 0 ]; then
    SELECTED_GROUPS=(A B C D E F G H I)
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
        A) TOTAL_RUNS=$((TOTAL_RUNS + 6)) ;;
        B) TOTAL_RUNS=$((TOTAL_RUNS + 3)) ;;
        C) TOTAL_RUNS=$((TOTAL_RUNS + 8)) ;;
        D) TOTAL_RUNS=$((TOTAL_RUNS + 4)) ;;
        E) TOTAL_RUNS=$((TOTAL_RUNS + 4)) ;;
        F) TOTAL_RUNS=$((TOTAL_RUNS + 5)) ;;
        G) TOTAL_RUNS=$((TOTAL_RUNS + 1)) ;;
        H) TOTAL_RUNS=$((TOTAL_RUNS + 5)) ;;
        I) TOTAL_RUNS=$((TOTAL_RUNS + 8)) ;;
    esac
done

if [ "$MULTI_SEED" -eq 1 ]; then
    MULTI_SEED_RUNS=16  # 8 experiments × 2 seeds
    TOTAL_RUNS=$((TOTAL_RUNS + MULTI_SEED_RUNS))
fi

# ── Preflight checks ────────────────────────────────────────────────
echo "============================================================"
echo "  KG Entity Resolution — Full Evaluation Suite"
echo "============================================================"
echo ""
echo "  Neo4j database:  ${DATABASE}"
echo "  Data directory:   ${DATA_DIR}"
echo "  Results output:   ${OUTPUT_DIR}"
echo "  Seed:             ${SEED}"
echo "  Groups:           ${SELECTED_GROUPS[*]}"
echo "  Multi-seed:       $([ $MULTI_SEED -eq 1 ] && echo 'yes (43, 44)' || echo 'no')"
echo "  Total runs:       ${TOTAL_RUNS}"
echo ""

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
        echo "  Missing: $f"
        MISSING=1
    fi
done

if [ "$MISSING" -eq 1 ]; then
    echo ""
    echo "  Generate synthetic data first:"
    echo "    python3 -m mlops_evaluation.integrated_synthetic_generator \\"
    echo "      --diagnostics ${DIAGNOSTICS} \\"
    echo "      --num-people 5000 --num-orgs 1000 \\"
    echo "      --num-departments 20 --num-contracts 500 --person-dept-rate 0.3 \\"
    echo "      --num-days 30 --seed ${SEED} --output-dir ${DATA_DIR}"
    exit 1
fi

echo "  All data files present"
echo ""

mkdir -p "${OUTPUT_DIR}"

START_TIME=$(date +%s)
RUN=0

# ── Common arguments ─────────────────────────────────────────────────

COMMON="--person-data ${DATA_DIR}/synthetic_person_records.csv \
    --org-data ${DATA_DIR}/synthetic_org_records.csv \
    --person-ground-truth ${DATA_DIR}/person_ground_truth.json \
    --org-ground-truth ${DATA_DIR}/org_ground_truth.json \
    --department-data ${DATA_DIR}/synthetic_departments.csv \
    --contract-data ${DATA_DIR}/synthetic_contracts.csv \
    --contract-records-data ${DATA_DIR}/synthetic_contract_records.csv \
    --person-dept-data ${DATA_DIR}/person_department_assignments.csv \
    --password ${PASSWORD} --database ${DATABASE} --clear --seed ${SEED}"

DEPT_ONLY="--person-data ${DATA_DIR}/synthetic_person_records.csv \
    --org-data ${DATA_DIR}/synthetic_org_records.csv \
    --person-ground-truth ${DATA_DIR}/person_ground_truth.json \
    --org-ground-truth ${DATA_DIR}/org_ground_truth.json \
    --department-data ${DATA_DIR}/synthetic_departments.csv \
    --person-dept-data ${DATA_DIR}/person_department_assignments.csv \
    --password ${PASSWORD} --database ${DATABASE} --clear --seed ${SEED}"

run_experiment() {
    local name=$1
    shift
    RUN=$((RUN + 1))
    echo ""
    echo "--- [${RUN}/${TOTAL_RUNS}] ${name} ---"
    eval python3 -m mlops_evaluation.experiment_runner_integrated "$@" 2>&1 | tail -30
    echo "DONE: ${name}"
}

# ── GROUP A: ABLATION (6 runs) ──────────────────────────────────────

if run_group A; then
echo "=== GROUP A: ABLATION (6 runs, ~3 min) ==="

run_experiment "A1_ablation_no_signals" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading --no-contract-signal \
    --experiment-name "A1_ablation_no_signals"

run_experiment "A2_ablation_cascading_only" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-contract-signal \
    --experiment-name "A2_ablation_cascading_only"

run_experiment "A3_ablation_all_signals" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --experiment-name "A3_ablation_all_signals"

run_experiment "A4_ablation_contract_only" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading \
    --experiment-name "A4_ablation_contract_only"

# A5: Department-only ablation (uses DEPT_ONLY — no contract data files)
run_experiment "A5a_dept_cascading_no_contract" \
    ${DEPT_ONLY} --output-dir "${OUTPUT_DIR}" \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-contract-signal \
    --experiment-name "A5a_dept_cascading_no_contract"

run_experiment "A5b_dept_only_no_cascading" \
    ${DEPT_ONLY} --output-dir "${OUTPUT_DIR}" \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading --no-contract-signal \
    --experiment-name "A5b_dept_only_no_cascading"

echo ""
echo "  Group A complete"
echo ""
fi

# ── GROUP B: ENGINE COMPARISON (3 runs) ──────────────────────────────

if run_group B; then
echo "=== GROUP B: ENGINE COMPARISON (3 runs, ~5 min) ==="
echo "  (incremental-only: engine rebuild requests suppressed)"

run_experiment "B1_engine_rule_incremental" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --no-rebuilds \
    --experiment-name "B1_engine_rule_incremental"

run_experiment "B2_engine_gim_incremental" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine gim --clustering louvain \
    --no-rebuilds \
    --experiment-name "B2_engine_gim_incremental"

run_experiment "B3_engine_adaptive_incremental" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --no-rebuilds \
    --experiment-name "B3_engine_adaptive_incremental"

echo ""
echo "  Group B complete"
echo ""
fi

# ── GROUP C: THRESHOLD SENSITIVITY (8 runs) ──────────────────────────

if run_group C; then
echo "=== GROUP C: THRESHOLD SENSITIVITY (8 runs, ~15 min) ==="
echo "  (incremental-only: engine rebuild requests suppressed)"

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
        run_experiment "C${C_NUM}_thresh${LABEL}_${ENGINE}" \
            ${COMMON} --output-dir "${OUTPUT_DIR}" \
            --num-days 30 --person-threshold ${THRESHOLD} \
            --decision-engine ${ENGINE} --clustering ${CLUSTERING} \
            --no-rebuilds \
            --experiment-name "C${C_NUM}_thresh${LABEL}_${ENGINE}"
    done
done

echo ""
echo "  Group C complete"
echo ""
fi

# ── GROUP D: ALGORITHM ISOLATION (4 runs) ────────────────────────────

if run_group D; then
echo "=== GROUP D: ALGORITHM ISOLATION (4 runs, ~8 min) ==="
echo "  (incremental-only: engine rebuild requests suppressed)"

run_experiment "D1_algo_rule_louvain" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm louvain --no-rebuilds \
    --experiment-name "D1_algo_rule_louvain"

run_experiment "D2_algo_rule_wcc" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm wcc --no-rebuilds \
    --experiment-name "D2_algo_rule_wcc"

run_experiment "D3_algo_adaptive_louvain" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --no-rebuilds \
    --experiment-name "D3_algo_adaptive_louvain"

run_experiment "D4_algo_adaptive_wcc" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm wcc --no-rebuilds \
    --experiment-name "D4_algo_adaptive_wcc"

echo ""
echo "  Group D complete"
echo ""
fi

# ── GROUP E: REBUILD IMPACT (4 runs) ────────────────────────────────

if run_group E; then
echo "=== GROUP E: REBUILD IMPACT (4 runs, ~10 min) ==="

run_experiment "E1_rebuild26_louvain" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm louvain \
    --experiment-name "E1_rebuild26_louvain"

run_experiment "E2_rebuild26_wcc" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm wcc \
    --experiment-name "E2_rebuild26_wcc"

run_experiment "E3_rebuild26_natural_algo" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --experiment-name "E3_rebuild26_natural_algo"

run_experiment "E4_incremental_louvain_baseline" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --no-rebuilds \
    --experiment-name "E4_incremental_louvain_baseline"

echo ""
echo "  Group E complete"
echo ""
fi

# ── GROUP F: REBUILD FREQUENCY (5 runs) ──────────────────────────────

if run_group F; then
echo "=== GROUP F: REBUILD FREQUENCY (5 runs, ~8 min) ==="

F_NUM=0
for FREQ in 3 5 10 15 29; do
    F_NUM=$((F_NUM + 1))
    PADDED=$(printf "%02d" $FREQ)
    run_experiment "F${F_NUM}_rebuild_every${PADDED}d" \
        ${COMMON} --output-dir "${OUTPUT_DIR}" \
        --num-days 30 --person-threshold 0.90 \
        --decision-engine adaptive --clustering adaptive \
        --force-algorithm louvain \
        --rebuild-every ${FREQ} \
        --experiment-name "F${F_NUM}_rebuild_every${PADDED}d"
done

echo ""
echo "  Group F complete"
echo ""
fi

# ── GROUP G: RECOMMENDED CONFIG (1 run) ──────────────────────────────

if run_group G; then
echo "=== GROUP G: RECOMMENDED CONFIG (1 run, ~3 min) ==="
echo "  (adaptive engine, free algorithm selection, 1 rebuild at day 29)"

run_experiment "G1_recommended_config" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --rebuild-every 29 \
    --experiment-name "G1_recommended_config"

echo ""
echo "  Group G complete"
echo ""
fi

# ── GROUP H: REBUILD LATENCY (5 runs) ────────────────────────────────

if run_group H; then
echo "=== GROUP H: REBUILD LATENCY (5 runs, ~10 min) ==="
echo "  (parallel rebuild with varying K; baselines are F1/F2 at K=0)"

# H1-H3: rebuild every 3d, K=1,2,3
H_NUM=0
for K in 1 2 3; do
    H_NUM=$((H_NUM + 1))
    run_experiment "H${H_NUM}_rebuild3d_K${K}" \
        ${COMMON} --output-dir "${OUTPUT_DIR}" \
        --num-days 30 --person-threshold 0.90 \
        --decision-engine adaptive --force-algorithm louvain \
        --rebuild-every 3 \
        --parallel-rebuild --rebuild-duration ${K} \
        --experiment-name "H${H_NUM}_rebuild3d_K${K}"
done

# H4-H5: rebuild every 5d, K=2,3
for K in 2 3; do
    H_NUM=$((H_NUM + 1))
    run_experiment "H${H_NUM}_rebuild5d_K${K}" \
        ${COMMON} --output-dir "${OUTPUT_DIR}" \
        --num-days 30 --person-threshold 0.90 \
        --decision-engine adaptive --force-algorithm louvain \
        --rebuild-every 5 \
        --parallel-rebuild --rebuild-duration ${K} \
        --experiment-name "H${H_NUM}_rebuild5d_K${K}"
done

echo ""
echo "  Group H complete"
echo ""
fi

# ── GROUP I: REBUILD TIMING (8 runs) ─────────────────────────────────

if run_group I; then
echo "=== GROUP I: REBUILD TIMING (8 runs, ~16 min) ==="
echo "  (single rebuild trigger × K; tests the trigger + K ≤ 29 boundary)"

# I1-I4: triggers that complete OUTSIDE the 30-day window (0 swaps)
run_experiment "I1_day29_K1" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --force-algorithm louvain \
    --rebuild-every 29 \
    --parallel-rebuild --rebuild-duration 1 \
    --experiment-name "I1_day29_K1"

run_experiment "I2_day29_K3" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --force-algorithm louvain \
    --rebuild-every 29 \
    --parallel-rebuild --rebuild-duration 3 \
    --experiment-name "I2_day29_K3"

run_experiment "I3_day27_K3" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --force-algorithm louvain \
    --rebuild-every 27 \
    --parallel-rebuild --rebuild-duration 3 \
    --experiment-name "I3_day27_K3"

run_experiment "I4_day25_K5" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --force-algorithm louvain \
    --rebuild-every 25 \
    --parallel-rebuild --rebuild-duration 5 \
    --experiment-name "I4_day25_K5"

# I5-I8: triggers that complete INSIDE the 30-day window (1 swap each)
run_experiment "I5_day28_K1" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --force-algorithm louvain \
    --rebuild-every 28 \
    --parallel-rebuild --rebuild-duration 1 \
    --experiment-name "I5_day28_K1"

run_experiment "I6_day27_K2" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --force-algorithm louvain \
    --rebuild-every 27 \
    --parallel-rebuild --rebuild-duration 2 \
    --experiment-name "I6_day27_K2"

run_experiment "I7_day26_K3" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --force-algorithm louvain \
    --rebuild-every 26 \
    --parallel-rebuild --rebuild-duration 3 \
    --experiment-name "I7_day26_K3"

run_experiment "I8_day24_K5" \
    ${COMMON} --output-dir "${OUTPUT_DIR}" \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --force-algorithm louvain \
    --rebuild-every 24 \
    --parallel-rebuild --rebuild-duration 5 \
    --experiment-name "I8_day24_K5"

echo ""
echo "  Group I complete"
echo ""
fi

# ── MULTI-SEED (optional) ───────────────────────────────────────────

if [ "$MULTI_SEED" -eq 1 ]; then
echo "============================================================"
echo "  MULTI-SEED EXPERIMENTS (seeds 43, 44)"
echo "  8 key experiments per seed: A1-A4, E1, E4, F5, G1"
echo "============================================================"
echo ""

for EXTRA_SEED in 43 44; do
    echo "--- Generating synthetic data for seed ${EXTRA_SEED} ---"
    python3 -m mlops_evaluation.integrated_synthetic_generator \
        --diagnostics "${DIAGNOSTICS}" \
        --num-people 5000 --num-orgs 1000 \
        --num-departments 20 --num-contracts 500 --person-dept-rate 0.3 \
        --num-days 30 --seed ${EXTRA_SEED} \
        --output-dir "${DATA_DIR}" 2>&1 | tail -10

    SEED_OUTPUT="${OUTPUT_DIR}_seed${EXTRA_SEED}"
    mkdir -p "${SEED_OUTPUT}"

    SEED_COMMON="--person-data ${DATA_DIR}/synthetic_person_records.csv \
        --org-data ${DATA_DIR}/synthetic_org_records.csv \
        --person-ground-truth ${DATA_DIR}/person_ground_truth.json \
        --org-ground-truth ${DATA_DIR}/org_ground_truth.json \
        --department-data ${DATA_DIR}/synthetic_departments.csv \
        --contract-data ${DATA_DIR}/synthetic_contracts.csv \
        --contract-records-data ${DATA_DIR}/synthetic_contract_records.csv \
        --person-dept-data ${DATA_DIR}/person_department_assignments.csv \
        --password ${PASSWORD} --database ${DATABASE} --clear --seed ${EXTRA_SEED}"

    echo ">>> Seed ${EXTRA_SEED}: Ablation (A1-A4)"

    run_experiment "A1_ablation_no_signals_s${EXTRA_SEED}" \
        ${SEED_COMMON} --output-dir "${SEED_OUTPUT}" \
        --num-days 5 --person-threshold 0.90 \
        --decision-engine adaptive --clustering louvain \
        --no-cascading --no-contract-signal \
        --experiment-name "A1_ablation_no_signals"

    run_experiment "A2_ablation_cascading_only_s${EXTRA_SEED}" \
        ${SEED_COMMON} --output-dir "${SEED_OUTPUT}" \
        --num-days 5 --person-threshold 0.90 \
        --decision-engine adaptive --clustering louvain \
        --no-contract-signal \
        --experiment-name "A2_ablation_cascading_only"

    run_experiment "A3_ablation_all_signals_s${EXTRA_SEED}" \
        ${SEED_COMMON} --output-dir "${SEED_OUTPUT}" \
        --num-days 5 --person-threshold 0.90 \
        --decision-engine adaptive --clustering louvain \
        --experiment-name "A3_ablation_all_signals"

    run_experiment "A4_ablation_contract_only_s${EXTRA_SEED}" \
        ${SEED_COMMON} --output-dir "${SEED_OUTPUT}" \
        --num-days 5 --person-threshold 0.90 \
        --decision-engine adaptive --clustering louvain \
        --no-cascading \
        --experiment-name "A4_ablation_contract_only"

    echo ">>> Seed ${EXTRA_SEED}: Rebuild Impact (E1, E4)"

    run_experiment "E1_rebuild26_louvain_s${EXTRA_SEED}" \
        ${SEED_COMMON} --output-dir "${SEED_OUTPUT}" \
        --num-days 30 --person-threshold 0.90 \
        --decision-engine rule --clustering louvain --force-algorithm louvain \
        --experiment-name "E1_rebuild26_louvain"

    run_experiment "E4_incremental_baseline_s${EXTRA_SEED}" \
        ${SEED_COMMON} --output-dir "${SEED_OUTPUT}" \
        --num-days 30 --person-threshold 0.90 --no-rebuilds \
        --decision-engine adaptive --clustering adaptive --force-algorithm louvain \
        --experiment-name "E4_incremental_louvain_baseline"

    echo ">>> Seed ${EXTRA_SEED}: Single Rebuild + Recommended (F5, G1)"

    run_experiment "F5_rebuild_every29d_s${EXTRA_SEED}" \
        ${SEED_COMMON} --output-dir "${SEED_OUTPUT}" \
        --num-days 30 --person-threshold 0.90 \
        --decision-engine adaptive --clustering adaptive --force-algorithm louvain \
        --rebuild-every 29 \
        --experiment-name "F5_rebuild_every29d"

    run_experiment "G1_recommended_config_s${EXTRA_SEED}" \
        ${SEED_COMMON} --output-dir "${SEED_OUTPUT}" \
        --num-days 30 --person-threshold 0.90 \
        --decision-engine adaptive --clustering adaptive \
        --rebuild-every 29 \
        --experiment-name "G1_recommended_config"

    echo ""
    echo "  Seed ${EXTRA_SEED} complete (results in ${SEED_OUTPUT}/)"
    echo ""
done

# Regenerate seed 42 data (multi-seed overwrites DATA_DIR)
echo "--- Restoring seed ${SEED} synthetic data ---"
python3 -m mlops_evaluation.integrated_synthetic_generator \
    --diagnostics "${DIAGNOSTICS}" \
    --num-people 5000 --num-orgs 1000 \
    --num-departments 20 --num-contracts 500 --person-dept-rate 0.3 \
    --num-days 30 --seed ${SEED} \
    --output-dir "${DATA_DIR}" 2>&1 | tail -5
echo "  Seed ${SEED} data restored"
echo ""

fi

# ── TIMING ───────────────────────────────────────────────────────────

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
MINUTES=$((ELAPSED / 60))
SECONDS=$((ELAPSED % 60))

echo "============================================================"
echo "  ALL ${RUN} EXPERIMENTS COMPLETE"
echo "  Total time: ${MINUTES}m ${SECONDS}s"
echo "  Results in: ${OUTPUT_DIR}/"
if [ "$MULTI_SEED" -eq 1 ]; then
echo "  Seed 43:    ${OUTPUT_DIR}_seed43/"
echo "  Seed 44:    ${OUTPUT_DIR}_seed44/"
fi
echo "============================================================"

# ── VALIDATION ───────────────────────────────────────────────────────

echo ""
echo "Running validation..."
echo ""
python3 validate_experiments.py "${OUTPUT_DIR}/"
if [ "$MULTI_SEED" -eq 1 ]; then
    python3 validate_experiments.py "${OUTPUT_DIR}_seed43/"
    python3 validate_experiments.py "${OUTPUT_DIR}_seed44/"
fi
