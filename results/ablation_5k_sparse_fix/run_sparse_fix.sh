#!/bin/bash
# §5.4 fix: Rerun ABL1A rule-engine sparse-frequency configs with --no-rebuilds
# to bypass staleness override. 12 runs total:
#   - rule × {wcc, louvain} × {freq3, freq15} × {seed 42, 43, 44}
# Expected runtime: ~5-10 min per run at 5K = ~1.5-2 hours total

set -e
cd /Users/giuseppefutia/Desktop/code/chi-graph-rag
source venv/bin/activate

OUT_DIR="results/ablation_5k_sparse_fix"
mkdir -p "$OUT_DIR"

# Data paths per seed (5K calibrated unbiased)
data_path_for_seed() {
    local seed=$1
    if [ "$seed" = "42" ]; then
        echo "data/synthetic_5k_unbiased"
    else
        echo "data/synthetic_5k_unbiased_seed${seed}"
    fi
}

run_one() {
    local cluster_algo=$1  # wcc or louvain
    local reb_every=$2     # 3 or 15
    local seed=$3          # 42, 43, 44
    local data_dir=$(data_path_for_seed $seed)
    local name="ABL1A_${cluster_algo}_rule_freq${reb_every}_seed${seed}_FIXED"
    local log="${OUT_DIR}/${name}.log"
    echo "=== [${name}] ==="
    python3 -m mlops_evaluation.experiment_runner_integrated \
      --person-data ${data_dir}/synthetic_person_records.csv \
      --org-data ${data_dir}/synthetic_org_records.csv \
      --person-ground-truth ${data_dir}/person_ground_truth.json \
      --org-ground-truth ${data_dir}/org_ground_truth.json \
      --department-data ${data_dir}/synthetic_departments.csv \
      --contract-data ${data_dir}/synthetic_contracts.csv \
      --contract-records-data ${data_dir}/synthetic_contract_records.csv \
      --person-dept-data ${data_dir}/person_department_assignments.csv \
      --password password --database synthetic --clear --num-days 30 \
      --strategy incremental --force-algorithm ${cluster_algo} \
      --person-threshold 0.70 --diff-employer-threshold 0.85 \
      --nickname-expansion --first-last-retrieval \
      --decision-engine rule --similarity-method component \
      --no-rebuilds --rebuild-every ${reb_every} \
      --seed ${seed} --experiment-name "${name}" \
      --output-dir "${OUT_DIR}" \
      > "${log}" 2>&1
}

# 12 runs: 2 clustering × 2 frequencies × 3 seeds
for cluster in wcc louvain; do
    for freq in 3 15; do
        for seed in 42 43 44; do
            run_one $cluster $freq $seed
        done
    done
done

echo "=== ALL 12 ABL1A FIXED RUNS COMPLETE ==="
