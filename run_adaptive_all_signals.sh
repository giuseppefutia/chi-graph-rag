#!/bin/bash
# =============================================================================
# ADAPTIVE ENGINE + ALL SIGNALS (30-Day Simulation)
#
# Combines:
#   - Adaptive decision engine (graph-contextual learning)
#   - Cascading resolution (Org→Person)
#   - Contract co-occurrence signal
#   - Department data
#
# This is the "full stack" experiment: adaptive engine managing updates
# while both graph-structure signals are active.
#
# Usage:
#   chmod +x run_adaptive_all_signals.sh
#   ./run_adaptive_all_signals.sh [--password PASSWORD] [--database DATABASE]
# =============================================================================

set -e

# Defaults
PASSWORD="${PASSWORD:-password}"
DATABASE="${DATABASE:-synthetic}"
NUM_DAYS=30
OUTPUT_DIR="mlops_evaluation/results/adaptive_all_signals"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --password) PASSWORD="$2"; shift 2 ;;
        --database) DATABASE="$2"; shift 2 ;;
        --num-days) NUM_DAYS="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Data paths
PERSON_DATA="mlops_evaluation/data/synthetic/synthetic_person_records.csv"
ORG_DATA="mlops_evaluation/data/synthetic/synthetic_org_records.csv"
PERSON_GT="mlops_evaluation/data/synthetic/person_ground_truth.json"
ORG_GT="mlops_evaluation/data/synthetic/org_ground_truth.json"
DEPT_DATA="mlops_evaluation/data/synthetic/synthetic_departments.csv"
CONTRACT_DATA="mlops_evaluation/data/synthetic/synthetic_contracts.csv"
CONTRACT_RECORDS="mlops_evaluation/data/synthetic/synthetic_contract_records.csv"
PERSON_DEPT="mlops_evaluation/data/synthetic/person_department_assignments.csv"

echo "============================================================"
echo "ADAPTIVE ENGINE + ALL SIGNALS (30-Day Simulation)"
echo "============================================================"
echo "Decision engine:       adaptive"
echo "Cascading resolution:  ON"
echo "Contract co-occurrence: ON"
echo "Person threshold:      0.90"
echo "Days:                  ${NUM_DAYS}"
echo "Database:              ${DATABASE}"
echo "Output:                ${OUTPUT_DIR}"
echo "============================================================"
echo ""

python -m mlops_evaluation.experiment_runner_integrated \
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
    --clustering adaptive \
    --decision-engine adaptive \
    --experiment-name "adaptive_all_signals_30day"

echo ""
echo "============================================================"
echo "COMPLETE"
echo "============================================================"
echo "Results in: ${OUTPUT_DIR}/"
echo ""
echo "This run combines the adaptive decision engine with both graph"
echo "signals. Compare against previous runs:"
echo "  - engine_adaptive (adaptive engine, no contract records data)"
echo "  - ablation_3_all_signals (all signals, 5 days, fixed louvain)"
echo ""
echo "Key metrics to compare:"
echo "  1. Person F1: should be >= 76.57% (adaptive alone)"
echo "  2. Org F1: should be >= 85.5% (contract signal active)"
echo "  3. Rebuilds: should be 0 (adaptive learned Louvain is optimal)"
echo "  4. Learned correlations: check _analysis.json"
echo ""
