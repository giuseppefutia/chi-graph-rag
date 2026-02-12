#!/bin/bash
# run_all_experiments.sh
# Runs all 15 experiments (4 ablation + 3 engine comparison + 8 threshold sensitivity)
# then validates results automatically.
#
# Usage:
#   bash run_all_experiments.sh                           # defaults
#   PASSWORD=mypass DATABASE=mydb bash run_all_experiments.sh  # custom Neo4j
#
# Prerequisites:
#   - Neo4j running with GDS + APOC plugins
#   - Synthetic data generated in DATA_DIR
#   - Python environment with all dependencies installed
#
# Expected runtime: ~22 minutes

set -e

PASSWORD="${PASSWORD:-password}"
DATABASE="${DATABASE:-synthetic}"
DATA_DIR="mlops_evaluation/data/synthetic"
RESULTS="mlops_evaluation/results/full_evaluation"

# ── Preflight checks ──────────────────────────────────────────────────

echo "============================================================"
echo "  KG Entity Resolution — Full Evaluation Suite"
echo "============================================================"
echo ""
echo "  Neo4j database: ${DATABASE}"
echo "  Data directory:  ${DATA_DIR}"
echo "  Results output:  ${RESULTS}"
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

echo "=== GROUP A: ABLATION (4 runs, ~2 min) ==="
echo ""

echo "--- [1/15] ablation_baseline ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/ablation_baseline \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading --no-contract-signal \
    --experiment-name "ablation_baseline"

echo "--- [2/15] ablation_cascading ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/ablation_cascading \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-contract-signal \
    --experiment-name "ablation_cascading"

echo "--- [3/15] ablation_all_signals ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/ablation_all_signals \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --experiment-name "ablation_all_signals"

echo "--- [4/15] ablation_contract_only ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/ablation_contract_only \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading \
    --experiment-name "ablation_contract_only"

echo ""
echo "  ✅ Group A complete"
echo ""

# ── GROUP B: ENGINE COMPARISON (3 runs) ───────────────────────────────

echo "=== GROUP B: ENGINE COMPARISON (3 runs, ~5 min) ==="
echo ""

echo "--- [5/15] comparison_rule ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/comparison_rule \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --experiment-name "comparison_rule"

echo "--- [6/15] comparison_gim ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/comparison_gim \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine gim --clustering louvain \
    --experiment-name "comparison_gim"

echo "--- [7/15] comparison_adaptive ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/comparison_adaptive \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --experiment-name "comparison_adaptive"

echo ""
echo "  ✅ Group B complete"
echo ""

# ── GROUP C: THRESHOLD SENSITIVITY (8 runs) ───────────────────────────

echo "=== GROUP C: THRESHOLD SENSITIVITY (8 runs, ~15 min) ==="
echo ""

RUN=8
for THRESHOLD in 0.80 0.85 0.90 0.95; do
    LABEL=$(echo "$THRESHOLD" | tr -d '.')
    for ENGINE in adaptive rule; do
        if [ "$ENGINE" = "adaptive" ]; then
            CLUSTERING="adaptive"
        else
            CLUSTERING="louvain"
        fi
        echo "--- [${RUN}/15] threshold_${LABEL}_${ENGINE} ---"
        eval python -m mlops_evaluation.experiment_runner_integrated \
            ${COMMON} --output-dir ${RESULTS}/threshold_${LABEL}_${ENGINE} \
            --num-days 30 --person-threshold ${THRESHOLD} \
            --decision-engine ${ENGINE} --clustering ${CLUSTERING} \
            --experiment-name "threshold_${LABEL}_${ENGINE}"
        RUN=$((RUN + 1))
    done
done

echo ""
echo "  ✅ Group C complete"
echo ""

# ── TIMING ────────────────────────────────────────────────────────────

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
MINUTES=$((ELAPSED / 60))
SECONDS=$((ELAPSED % 60))

echo "============================================================"
echo "  ALL 15 EXPERIMENTS COMPLETE"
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