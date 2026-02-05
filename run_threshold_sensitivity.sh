#!/bin/bash
# =============================================================================
# THRESHOLD SENSITIVITY ANALYSIS
# 8 runs: 4 thresholds (0.80, 0.85, 0.90, 0.95) × 2 engines (adaptive, fixed louvain)
#
# Purpose:
#   1. Document how person similarity threshold affects F1/precision/recall
#   2. Characterize singleton ratio behavior across thresholds
#   3. Test threshold × adaptive engine interaction
#
# Usage:
#   chmod +x run_threshold_sensitivity.sh
#   ./run_threshold_sensitivity.sh [--password PASSWORD] [--database DATABASE]
#
# Estimated runtime: ~20-40 min total (8 runs × ~3-5 min each for 30 days)
# =============================================================================

set -e

# Defaults (override with flags)
PASSWORD="${PASSWORD:-password}"
DATABASE="${DATABASE:-synthetic}"
NUM_DAYS=30
BASE_OUTPUT="mlops_evaluation/results/threshold_sensitivity"

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --password) PASSWORD="$2"; shift 2 ;;
        --database) DATABASE="$2"; shift 2 ;;
        --num-days) NUM_DAYS="$2"; shift 2 ;;
        --output-dir) BASE_OUTPUT="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Data paths (adjust if your layout differs)
PERSON_DATA="mlops_evaluation/data/synthetic/synthetic_person_records.csv"
ORG_DATA="mlops_evaluation/data/synthetic/synthetic_org_records.csv"
PERSON_GT="mlops_evaluation/data/synthetic/person_ground_truth.json"
ORG_GT="mlops_evaluation/data/synthetic/org_ground_truth.json"
DEPT_DATA="mlops_evaluation/data/synthetic/synthetic_departments.csv"
CONTRACT_DATA="mlops_evaluation/data/synthetic/synthetic_contracts.csv"
CONTRACT_RECORDS="mlops_evaluation/data/synthetic/synthetic_contract_records.csv"
PERSON_DEPT="mlops_evaluation/data/synthetic/person_department_assignments.csv"

THRESHOLDS=(0.80 0.85 0.90 0.95)
ENGINES=("adaptive" "rule")  # "rule" with fixed louvain = isolate threshold effect

echo "============================================================"
echo "THRESHOLD SENSITIVITY ANALYSIS"
echo "============================================================"
echo "Thresholds: ${THRESHOLDS[*]}"
echo "Engines:    ${ENGINES[*]}"
echo "Days:       ${NUM_DAYS}"
echo "Database:   ${DATABASE}"
echo "Output:     ${BASE_OUTPUT}"
echo "============================================================"
echo ""

RUN_COUNT=0
TOTAL_RUNS=$(( ${#THRESHOLDS[@]} * ${#ENGINES[@]} ))

for THRESHOLD in "${THRESHOLDS[@]}"; do
    for ENGINE in "${ENGINES[@]}"; do
        RUN_COUNT=$((RUN_COUNT + 1))
        
        # Build experiment name and output dir
        THRESH_LABEL=$(echo "$THRESHOLD" | tr -d '.')
        EXP_NAME="threshold_${THRESH_LABEL}_${ENGINE}"
        OUTPUT_DIR="${BASE_OUTPUT}/${EXP_NAME}"
        
        echo ""
        echo "============================================================"
        echo "RUN ${RUN_COUNT}/${TOTAL_RUNS}: threshold=${THRESHOLD}, engine=${ENGINE}"
        echo "  Output: ${OUTPUT_DIR}"
        echo "============================================================"
        
        # Build command
        CMD="python -m mlops_evaluation.experiment_runner_integrated \
            --person-data ${PERSON_DATA} \
            --org-data ${ORG_DATA} \
            --person-ground-truth ${PERSON_GT} \
            --org-ground-truth ${ORG_GT} \
            --department-data ${DEPT_DATA} \
            --contract-data ${CONTRACT_DATA} \
            --contract-records-data ${CONTRACT_RECORDS} \
            --person-dept-data ${PERSON_DEPT} \
            --output-dir ${OUTPUT_DIR} \
            --password ${PASSWORD} \
            --database ${DATABASE} \
            --num-days ${NUM_DAYS} \
            --clear \
            --person-threshold ${THRESHOLD} \
            --decision-engine ${ENGINE} \
            --experiment-name ${EXP_NAME}"
        
        # For "rule" engine, force fixed louvain clustering 
        # (rule engine is the one that switches to WCC, so we use it as our 
        # "non-adaptive" baseline with all its default behavior)
        if [ "$ENGINE" = "rule" ]; then
            CMD="${CMD} --clustering louvain"
        else
            CMD="${CMD} --clustering adaptive"
        fi
        
        echo "Running: ${CMD}"
        echo ""
        
        eval ${CMD}
        
        echo ""
        echo "✓ Run ${RUN_COUNT}/${TOTAL_RUNS} complete: ${EXP_NAME}"
    done
done

echo ""
echo "============================================================"
echo "ALL ${TOTAL_RUNS} RUNS COMPLETE"
echo "============================================================"
echo ""
echo "Results in: ${BASE_OUTPUT}/"
echo ""
echo "Next step: Run the analysis script:"
echo "  python analyze_threshold_sensitivity.py --results-dir ${BASE_OUTPUT}"
echo ""