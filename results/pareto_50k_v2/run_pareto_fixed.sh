#!/bin/bash
# Pareto 50K frequency sweep — FIXED VERSION
# Uses BOTH --no-rebuilds (suppress engine staleness rule) AND --rebuild-every N
# This gives TRUE sparse rebuild schedules, bypassing rule engine auto-rebuild
#
# Previous runs (results/pareto_50k/): engine staleness threshold (72h)
# overrode the schedule, forcing rebuild every day from day 4 onwards.
# Invalidated the "Pareto saturation at 1 rebuild" claim.
#
# This script fixes that by suppressing engine rebuild decisions and
# relying solely on the scheduled --rebuild-every N override.

set -e
cd /Users/giuseppefutia/Desktop/code/chi-graph-rag
source venv/bin/activate

COMMON="--person-data data/synthetic_10x_unbiased/synthetic_person_records.csv \
  --org-data data/synthetic_10x_unbiased/synthetic_org_records.csv \
  --person-ground-truth data/synthetic_10x_unbiased/person_ground_truth.json \
  --org-ground-truth data/synthetic_10x_unbiased/org_ground_truth.json \
  --department-data data/synthetic_10x_unbiased/synthetic_departments.csv \
  --contract-data data/synthetic_10x_unbiased/synthetic_contracts.csv \
  --contract-records-data data/synthetic_10x_unbiased/synthetic_contract_records.csv \
  --person-dept-data data/synthetic_10x_unbiased/person_department_assignments.csv \
  --password password --database synthetic10x --clear --num-days 30 \
  --strategy incremental --force-algorithm wcc \
  --person-threshold 0.70 --diff-employer-threshold 0.85 \
  --nickname-expansion --first-last-retrieval \
  --decision-engine rule --similarity-method component \
  --no-rebuilds \
  --seed 42 --output-dir results/pareto_50k_v2"

echo "=== [1/5] G1 every-29d 50K (FIXED) ==="
python3 -m mlops_evaluation.experiment_runner_integrated \
  $COMMON --rebuild-every 29 \
  --experiment-name G1_pareto_v2_every29d_50k_seed42 \
  > results/pareto_50k_v2/run_every29d.log 2>&1

echo "=== [2/5] G1 every-15d 50K (FIXED) ==="
python3 -m mlops_evaluation.experiment_runner_integrated \
  $COMMON --rebuild-every 15 \
  --experiment-name G1_pareto_v2_every15d_50k_seed42 \
  > results/pareto_50k_v2/run_every15d.log 2>&1

echo "=== [3/5] G1 every-10d 50K (FIXED) ==="
python3 -m mlops_evaluation.experiment_runner_integrated \
  $COMMON --rebuild-every 10 \
  --experiment-name G1_pareto_v2_every10d_50k_seed42 \
  > results/pareto_50k_v2/run_every10d.log 2>&1

echo "=== [4/5] G1 every-5d 50K (FIXED) ==="
python3 -m mlops_evaluation.experiment_runner_integrated \
  $COMMON --rebuild-every 5 \
  --experiment-name G1_pareto_v2_every5d_50k_seed42 \
  > results/pareto_50k_v2/run_every5d.log 2>&1

echo "=== [5/5] G1 every-3d 50K (FIXED) ==="
python3 -m mlops_evaluation.experiment_runner_integrated \
  $COMMON --rebuild-every 3 \
  --experiment-name G1_pareto_v2_every3d_50k_seed42 \
  > results/pareto_50k_v2/run_every3d.log 2>&1

echo "=== ALL 5 FIXED RUNS COMPLETE ==="
