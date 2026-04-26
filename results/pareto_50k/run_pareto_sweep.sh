#!/bin/bash
# Pareto 50K frequency sweep — G1 config at 50K calibrated, seed 42
# Runs sequentially on synthetic10x DB (each uses --clear)
# Expected runtime: ~3.5 hours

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
  --seed 42 --output-dir results/pareto_50k"

echo "=== [1/6] G1 no-rebuild 50K ==="
python3 -m mlops_evaluation.experiment_runner_integrated \
  $COMMON --no-rebuilds \
  --experiment-name G1_pareto_norebuild_50k_seed42 \
  > results/pareto_50k/run_norebuild.log 2>&1

echo "=== [2/6] G1 every-29d 50K ==="
python3 -m mlops_evaluation.experiment_runner_integrated \
  $COMMON --rebuild-every 29 \
  --experiment-name G1_pareto_every29d_50k_seed42 \
  > results/pareto_50k/run_every29d.log 2>&1

echo "=== [3/6] G1 every-15d 50K ==="
python3 -m mlops_evaluation.experiment_runner_integrated \
  $COMMON --rebuild-every 15 \
  --experiment-name G1_pareto_every15d_50k_seed42 \
  > results/pareto_50k/run_every15d.log 2>&1

echo "=== [4/6] G1 every-10d 50K ==="
python3 -m mlops_evaluation.experiment_runner_integrated \
  $COMMON --rebuild-every 10 \
  --experiment-name G1_pareto_every10d_50k_seed42 \
  > results/pareto_50k/run_every10d.log 2>&1

echo "=== [5/6] G1 every-5d 50K ==="
python3 -m mlops_evaluation.experiment_runner_integrated \
  $COMMON --rebuild-every 5 \
  --experiment-name G1_pareto_every5d_50k_seed42 \
  > results/pareto_50k/run_every5d.log 2>&1

echo "=== [6/6] G1 every-3d 50K ==="
python3 -m mlops_evaluation.experiment_runner_integrated \
  $COMMON --rebuild-every 3 \
  --experiment-name G1_pareto_every3d_50k_seed42 \
  > results/pareto_50k/run_every3d.log 2>&1

echo "=== ALL 6 RUNS COMPLETE ==="
