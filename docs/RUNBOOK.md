# Evaluation Runbook
## End-to-End Instructions for Running the Full Evaluation

---

## Pipeline Overview

```
Step 1  Prerequisites            verify Neo4j, plugins, indexes
Step 2  Graph Diagnostics        python3 -m mlops_evaluation.graph_diagnostics (optional)
Step 3  Generate Synthetic Data  python3 -m mlops_evaluation.integrated_synthetic_generator
        3.1  10× Scale Data      --num-people 50000 --num-orgs 10000 (optional)
Step 4  Run Experiments          bash scripts/run_experiments.sh (53 runs, ~90 min)
        4.3–4.9   Groups A–G    bash scripts/run_experiments.sh A B C D E F G (~48 min)
        4.10–4.11 Groups H–I    bash scripts/run_experiments.sh H I (~26 min)
        4.12–4.13 Groups J–K    bash scripts/run_experiments.sh J K (~13 min)
        4.15      10× Scale      targeted 50K experiments (~5 hours, optional)
Step 5  Validate Results         python3 validate_experiments.py (auto-runs at end of step 4)
Step 6  Analyze Results
        6.1  Notebook             analysis/08_evaluation_results.ipynb (AUC-F1, multi-seed, blue-green)
        6.2  Tables + CSV        python3 analyze_threshold_sensitivity.py
        6.4  Paper figures        python3 paper_figures.py
        6.5  Dashboard            python3 build_dashboard.py → open evaluation_dashboard.html
Step 7  Troubleshooting          only if step 5 flags issues
Step 8  Test Size Guidelines     scaling for larger experiments
```

---

## 1. Prerequisites

### 1.1 System Requirements

| Component | Requirement |
|---|---|
| Neo4j | 5.x |
| Plugins | GDS (Graph Data Science), APOC |
| Python | 3.10+ |
| Python packages | `neo4j`, `pandas`, `numpy`, `matplotlib` |

### 1.2 Neo4j Setup

Ensure Neo4j is running with GDS and APOC enabled. Verify the plugins are loaded:

```cypher
RETURN gds.version();   -- should return a GDS version string
RETURN apoc.version();  -- should return an APOC version string
```

Create the required indexes (idempotent — safe to re-run):

```cypher
CREATE INDEX IF NOT EXISTS FOR (n:PersonRecord) ON (n.id);
CREATE INDEX IF NOT EXISTS FOR (n:Organization) ON (n.id);
CREATE INDEX IF NOT EXISTS FOR (n:Organization) ON (n.trueEntityId);
CREATE FULLTEXT INDEX person_record_fullName IF NOT EXISTS
  FOR (n:PersonRecord) ON EACH [n.fullName];
```

### 1.3 Environment Variables

Set these or pass them as CLI flags:

```bash
export PASSWORD="your-neo4j-password"
export DATABASE="synthetic"
```

---

## 2. Graph Diagnostics (optional)

If you have access to the real Chicago Knowledge Graph, collect diagnostics first. These statistics drive realistic synthetic data generation (entity size distributions, record-per-entity ratios, cross-source overlap rates).

```bash
python3 -m mlops_evaluation.graph_diagnostics \
    --password ${PASSWORD} \
    --database chicago \
    --output diagnostics/graph_diagnostics.json
```

This produces a JSON file with entity counts, distribution parameters, and relationship statistics. The synthetic generator uses it to create data that matches the real graph's characteristics.

**If you don't have the real KG:** Skip this step. The generator has built-in defaults that produce reasonable synthetic data without a diagnostics file — just omit the `--diagnostics` flag in Step 3.

---

## 3. Generate Synthetic Data

This step runs once. All experiments use the same dataset.

> **Critical:** You must specify `--num-days 30` to distribute records across all 30 simulation days. Without this flag, the generator may only distribute data across 5 days, causing days 5–29 to have no new records and producing flat, meaningless metrics.

```bash
python3 -m mlops_evaluation.integrated_synthetic_generator \
    --diagnostics diagnostics/graph_diagnostics.json \
    --output-dir data/synthetic/ \
    --num-people 5000 --num-orgs 1000 \
    --num-departments 20 --num-contracts 500 \
    --person-dept-rate 0.3 --seed 42 \
    --num-days 30
```

If you don't have a diagnostics file (skipped Step 2), omit the `--diagnostics` flag.

**Expected output:**

```
Generated 20 departments
Generated 1000 organizations → ~1555 org records
Generated 500 contracts → ~746 contract records
Generated 5000 people → ~6743 person records
Assigned batch days: 70% day 0, 30% distributed across days 1-29
Wrote 8 files to data/synthetic/
```

**Verify day distribution** (important — if this shows only 1 day, re-run with `--num-days 30`):

```bash
python3 -c "
import csv
from collections import Counter
days = Counter()
with open('data/synthetic/synthetic_person_records.csv') as f:
    for row in csv.DictReader(f):
        days[int(row['BATCH_DAY'])] += 1
print(f'Days with data: {len(days)}')
for d in sorted(days):
    print(f'  Day {d}: {days[d]} records ({days[d]*100/sum(days.values()):.1f}%)')
"
```

Expected: ~70% on day 0, remaining ~30% spread across days 1–29 (roughly 60–80 records per day).

**Files produced:**

| File | Approx Size |
|---|---|
| `synthetic_person_records.csv` | ~800 KB |
| `synthetic_org_records.csv` | ~200 KB |
| `person_ground_truth.json` | ~400 KB |
| `org_ground_truth.json` | ~100 KB |
| `synthetic_departments.csv` | ~2 KB |
| `synthetic_contracts.csv` | ~30 KB |
| `synthetic_contract_records.csv` | ~50 KB |
| `person_department_assignments.csv` | ~100 KB |

**Verify:** Check that `person_ground_truth.json` has entries with multiple record IDs (multi-record entities are required for evaluation).

> **Per-day ground truth slicing:** The evaluation automatically filters ground truth per day using BATCH_DAY from the CSV files. At day *t*, only records with `BATCH_DAY <= t` are included in the expected pairs. This requires both the ground truth JSON and the corresponding CSV to be present in the same directory. No extra generation steps are needed — the existing CSV files contain the BATCH_DAY column used for filtering.

### 3.1 Generate 10× Scale Data (optional)

For scalability validation at 50K people / 10K orgs:

```bash
python3 -m mlops_evaluation.integrated_synthetic_generator \
    --diagnostics diagnostics/graph_diagnostics.json \
    --output-dir data/synthetic_10x/ \
    --num-people 50000 --num-orgs 10000 \
    --num-departments 50 --num-contracts 5000 \
    --person-dept-rate 0.3 --seed 42 \
    --num-days 30
```

**Expected output:**

```
Generated 50 departments
Generated 10000 organizations → ~15467 org records
Generated 5000 contracts → ~7470 contract records
Generated 50000 people → ~67774 person records
Assigned batch days: 70% day 0, 30% distributed across days 1-29
Wrote 8 files to data/synthetic_10x/
```

**Approximate file sizes:**

| File | Approx Size |
|---|---|
| `synthetic_person_records.csv` | ~8 MB |
| `synthetic_org_records.csv` | ~2 MB |
| `person_ground_truth.json` | ~4 MB |
| `org_ground_truth.json` | ~1 MB |

**Generation time:** ~5 minutes (primarily name generation and ground truth computation).

---

## 4. Run Experiments

### 4.1 Experiment Runner CLI Reference

The experiment runner accepts these flags (beyond the standard data/output/Neo4j flags):

| Flag | Values | Purpose |
|---|---|---|
| `--decision-engine` | `rule`, `gim`, `adaptive` | Which engine controls daily decisions |
| `--clustering` | `louvain`, `wcc`, `adaptive` | Clustering algorithm (or engine-managed) |
| `--person-threshold` | 0.80–0.95 | Similarity threshold for CASE 2 pairs |
| `--force-algorithm` | `louvain`, `wcc` | Override engine's algorithm selection every day |
| `--no-rebuilds` | flag | Suppress engine rebuild requests (logged but not executed) |
| `--rebuild-every` | integer | Schedule a full rebuild every N days |
| `--no-cascading` | flag | Disable cascading resolution (org→person) |
| `--no-contract-signal` | flag | Disable contract co-occurrence signal |
| `--num-days` | integer | Number of simulated days |
| `--clear` | flag | Clear database before running |
| `--parallel-rebuild` | flag | Enable parallel rebuild simulation (blue-green dual-database) |
| `--rebuild-duration` | integer | Simulated days per rebuild (K); requires `--parallel-rebuild` |

The rebuild control flags interact as follows:

- **No flags:** Engine decisions are honored (rule engine's rebuilds execute, adaptive's don't fire).
- **`--no-rebuilds`:** Engine rebuild requests are logged but not executed. All days run as incremental.
- **`--rebuild-every N`:** Rebuilds on days divisible by N, regardless of engine decision. Applied after engine check (overrides `--no-rebuilds` suppression on scheduled days).
- **`--no-rebuilds` + `--rebuild-every N`:** Engine requests suppressed; only scheduled rebuilds execute. This is how Group F operates.
- **`--parallel-rebuild` + `--rebuild-duration K`:** Rebuilds are non-blocking. On trigger day *t*, a K-day timer starts. On day *t+K*, the shadow database is rebuilt from a snapshot and swapped to become the live database. During the K-day window, the live database continues incremental processing. Without `--parallel-rebuild`, rebuilds execute inline (K=0). One rebuild at a time; overlapping triggers are skipped.

### 4.2 Common Arguments

All experiments share these arguments. Define them once:

```bash
DATA_DIR="data/synthetic"

COMMON_ARGS="--person-data ${DATA_DIR}/synthetic_person_records.csv \
    --org-data ${DATA_DIR}/synthetic_org_records.csv \
    --person-ground-truth ${DATA_DIR}/person_ground_truth.json \
    --org-ground-truth ${DATA_DIR}/org_ground_truth.json \
    --department-data ${DATA_DIR}/synthetic_departments.csv \
    --contract-data ${DATA_DIR}/synthetic_contracts.csv \
    --contract-records-data ${DATA_DIR}/synthetic_contract_records.csv \
    --person-dept-data ${DATA_DIR}/person_department_assignments.csv \
    --password ${PASSWORD} --database ${DATABASE} --clear --seed ${SEED}"
```

### 4.3 Group A — Ablation Study (6 experiments, ~3 min)

These use 5 days with a fixed algorithm, varying which graph signals are enabled.

```bash
RESULTS="results/experiments"

# #1 Baseline (no cascading, no contract)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/A1_ablation_no_signals \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading --no-contract-signal \
    --experiment-name "A1_ablation_no_signals"

# #2 Cascading only
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/A2_ablation_cascading_only \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-contract-signal \
    --experiment-name "A2_ablation_cascading_only"

# #3 All signals
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/A3_ablation_all_signals \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --experiment-name "A3_ablation_all_signals"

# #4 Contract only
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/A4_ablation_contract_only \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading \
    --experiment-name "A4_ablation_contract_only"

# #5a Dept + cascading (no contract data files)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${DEPT_ONLY_ARGS} --output-dir ${RESULTS}/A5a_dept_cascading_no_contract \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-contract-signal \
    --experiment-name "A5a_dept_cascading_no_contract"

# #5b Dept only (no cascading, no contract data files)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${DEPT_ONLY_ARGS} --output-dir ${RESULTS}/A5b_dept_only_no_cascading \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading --no-contract-signal \
    --experiment-name "A5b_dept_only_no_cascading"
```

Where `DEPT_ONLY_ARGS` uses the same arguments as `COMMON_ARGS` but omits `--contract-data`, `--contract-records-data`, and `--department-data` is included. See `scripts/run_experiments.sh` for the exact definition.

**Expected results (approximate):**

| Run | Person F1 | Org F1 |
|---|---|---|
| A1 Baseline (no signals) | ~0.762 | ~0.810 |
| A2 Cascading only | ~0.792 | ~0.810 |
| A3 All signals | ~0.792 | ~0.828 |
| A4 Contract only | ~0.761 | ~0.828 |
| A5a Dept + cascading | ~0.792 | ~0.810 |
| A5b Dept only | ~0.761 | ~0.810 |

### 4.4 Group B — Engine Comparison (3 experiments, ~5 min)

These use 30 days with all signals enabled, incremental-only processing (`--no-rebuilds`). Measures each engine's algorithm selection behavior.

```bash
# #5 Rule-based (rebuilds suppressed — measures algorithm switching only)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/B1_engine_rule_incremental \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --no-rebuilds \
    --experiment-name "B1_engine_rule_incremental"

# #6 GIM
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/B2_engine_gim_incremental \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine gim --clustering louvain \
    --no-rebuilds \
    --experiment-name "B2_engine_gim_incremental"

# #7 Adaptive
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/B3_engine_adaptive_incremental \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --no-rebuilds \
    --experiment-name "B3_engine_adaptive_incremental"
```

**Expected results:**

| Engine | Person F1 | AUC-F1 | Rebuilds executed |
|---|---|---|---|
| Rule-based | 0.7581 | 0.7767 | 0 (suppressed) |
| GIM | 0.7559 | 0.7759 | 0 |
| Adaptive | 0.7555 | 0.7742 | 0 |

All three engines perform comparably in incremental-only mode (F1 within 0.26 pp). Engine choice is effectively immaterial without rebuilds.

### 4.5 Group C — Threshold Sensitivity (8 experiments, ~15 min)

These vary threshold × engine across 4 thresholds, all incremental-only.

```bash
C_NUM=0
for THRESHOLD in 0.80 0.85 0.90 0.95; do
    LABEL=$(echo "$THRESHOLD" | tr -d '.')
    for ENGINE in adaptive rule; do
        C_NUM=$((C_NUM + 1))
        if [ "$ENGINE" = "adaptive" ]; then CLUSTERING="adaptive"; else CLUSTERING="louvain"; fi
        python3 -m mlops_evaluation.experiment_runner_integrated \
            ${COMMON_ARGS} --output-dir ${RESULTS}/C${C_NUM}_thresh${LABEL}_${ENGINE} \
            --num-days 30 --person-threshold ${THRESHOLD} \
            --decision-engine ${ENGINE} --clustering ${CLUSTERING} \
            --no-rebuilds \
            --experiment-name "C${C_NUM}_thresh${LABEL}_${ENGINE}"
    done
done
```

**Expected results:**

| Threshold | Adaptive F1 | Rule F1 | Adaptive AUC-F1 | Rule AUC-F1 |
|---|---|---|---|---|
| 0.80 | 0.7202 | 0.7175 | 0.7446 | 0.7456 |
| 0.85 | 0.7449 | 0.7426 | 0.7650 | 0.7638 |
| 0.90 | 0.7558 | 0.7582 | 0.7757 | 0.7758 |
| 0.95 | 0.7566 | 0.7569 | 0.7756 | 0.7772 |

**Verify:** Org F1 should be identical across all 8 runs (0.8554 — confirms pipeline independence).

### 4.6 Group D — Algorithm Isolation (4 experiments, ~8 min)

These force a specific algorithm while preserving all other engine behavior. Incremental-only.

```bash
D_NUM=0
for ENGINE in rule adaptive; do
    if [ "$ENGINE" = "adaptive" ]; then CLUSTERING="adaptive"; else CLUSTERING="louvain"; fi
    for ALGO in louvain wcc; do
        D_NUM=$((D_NUM + 1))
        python3 -m mlops_evaluation.experiment_runner_integrated \
            ${COMMON_ARGS} --output-dir ${RESULTS}/D${D_NUM}_algo_${ENGINE}_${ALGO} \
            --num-days 30 --person-threshold 0.90 \
            --decision-engine ${ENGINE} --clustering ${CLUSTERING} \
            --force-algorithm ${ALGO} --no-rebuilds \
            --experiment-name "D${D_NUM}_algo_${ENGINE}_${ALGO}"
    done
done
```

**Expected results:**

| Engine | Algorithm | Person F1 | Duration |
|---|---|---|---|
| Rule | Forced Louvain | ~0.753 | ~60s |
| Rule | Forced WCC | ~0.756 | ~28s |
| Adaptive | Forced Louvain | ~0.757 | ~61s |
| Adaptive | Forced WCC | ~0.765 | ~32s |

All four should produce F1 within ±1.2 pp — confirming that in incremental-only mode, neither algorithm nor engine significantly affects quality.

### 4.7 Group E — Rebuild Impact (4 experiments, ~10 min)

These measure the pure rebuild contribution. The rule engine's 26 rebuild requests are honored (no `--no-rebuilds`).

```bash
# Rule + forced Louvain + real rebuilds
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/E1_rebuild26_louvain \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm louvain \
    --experiment-name "E1_rebuild26_louvain"

# Rule + forced WCC + real rebuilds
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/E2_rebuild26_wcc \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm wcc \
    --experiment-name "E2_rebuild26_wcc"

# Rule + natural algorithm selection + real rebuilds
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/E3_rebuild26_natural_algo \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --experiment-name "E3_rebuild26_natural_algo"

# Baseline: adaptive + forced Louvain + no rebuilds
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/E4_incremental_louvain_baseline \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --no-rebuilds \
    --experiment-name "E4_incremental_louvain_baseline"
```

**Expected results:**

| Experiment | Rebuilds | Person F1 | AUC-F1 |
|---|---|---|---|
| Rule + Louvain (E1) | 26 | 0.8178 | 0.8107 |
| Rule + WCC (E2) | 26 | 0.8240 | 0.8144 |
| Rule + natural (E3) | 26 | 0.8247 | 0.8144 |
| Baseline (E4, no rebuilds) | 0 | 0.7682 | 0.7828 |

Rebuild gain (E1 vs E4): **+4.96 pp** final F1, **+2.79 pp** AUC-F1.

**Key indicator:** Rebuild experiments should have per-day durations that grow with graph size (day 4: ~5s, day 29: ~8s). The baseline should have stable ~2–3s per day. If all experiments take similar time, rebuilds are not executing — check logs for `Import mode: REBUILD`.

### 4.8 Group F — Rebuild Frequency (5 experiments, ~8 min)

These schedule rebuilds at different intervals using `--rebuild-every N`.

```bash
F_NUM=0
for FREQ in 3 5 10 15 29; do
    F_NUM=$((F_NUM + 1))
    PADDED=$(printf "%02d" $FREQ)
    python3 -m mlops_evaluation.experiment_runner_integrated \
        ${COMMON_ARGS} --output-dir ${RESULTS}/F${F_NUM}_rebuild_every${PADDED}d \
        --num-days 30 --person-threshold 0.90 \
        --decision-engine adaptive --clustering adaptive \
        --force-algorithm louvain --rebuild-every ${FREQ} \
        --experiment-name "F${F_NUM}_rebuild_every${PADDED}d"
done
```

**Expected results:**

| Schedule | Rebuilds | Person F1 | AUC-F1 |
|---|---|---|---|
| Every 3 days | 9 | 0.8218 | 0.8142 |
| Every 5 days | 5 | 0.8169 | 0.8099 |
| Every 10 days | 2 | 0.8031 | 0.8033 |
| Every 15 days | 1 | 0.7924 | 0.7960 |
| Day 29 only | 1 | 0.8246 | 0.7855 |

The key finding: one rebuild on day 29 (F1=0.8246) captures the full rebuild benefit compared to 26 daily rebuilds (F1=0.8178). The rebuild gain is +5.64 pp over incremental-only baseline (F1=0.7682). AUC-F1 favors more frequent rebuilds (every 3 days: AUC=0.8142 vs day-29 only: AUC=0.7855), a 2.87 pp operational quality gap. See EVALUATION.md §7.6 for the full cost-benefit analysis.

### 4.9 Group G — Recommended Configuration (1 experiment, ~3 min)

This is the end-to-end proof of the recommended production configuration: adaptive engine with free algorithm selection (no `--force-algorithm`) and one scheduled rebuild at day 29. The engine learns that Louvain is optimal during the first 15 days and uses it for the final rebuild.

```bash
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/G1_recommended_config \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --rebuild-every 29 \
    --experiment-name "G1_recommended_config"
```

**Expected results:**

| Metric | Expected |
|---|---|
| Person F1 | 0.8209 (close to F5's 0.8246) |
| Person AUC-F1 | 0.7759 |
| Org F1 | 0.8554 |
| Algorithm on day 29 | WCC (learned by Context-Aware level) |
| Rebuilds | 1 (day 29) |

The F1 may differ slightly from F5 (which forces Louvain) because the adaptive engine's algorithm exploration creates a marginally different graph structure. The key validation is that the engine selects its learned optimal algorithm for the day 29 rebuild without being told to.

### 4.10 Group H — Parallel Rebuild Latency (5 experiments, ~10 min)

These measure how rebuild duration (K days) erodes the rebuild benefit. They use the same rebuild frequencies as Group F (every 3d and 5d) but with `--parallel-rebuild --rebuild-duration K`. The K=0 baselines are the Group F experiments.

```bash
for K in 1 2 3; do
    python3 -m mlops_evaluation.experiment_runner_integrated \
        ${COMMON_ARGS} --output-dir ${RESULTS} \
        --num-days 30 --person-threshold 0.90 \
        --decision-engine adaptive --clustering adaptive \
        --force-algorithm louvain --rebuild-every 3 \
        --parallel-rebuild --rebuild-duration ${K} \
        --experiment-name "H${K}_rebuild3d_K${K}"
done

for K in 2 3; do
    N=$((K + 3))
    python3 -m mlops_evaluation.experiment_runner_integrated \
        ${COMMON_ARGS} --output-dir ${RESULTS} \
        --num-days 30 --person-threshold 0.90 \
        --decision-engine adaptive --clustering adaptive \
        --force-algorithm louvain --rebuild-every 5 \
        --parallel-rebuild --rebuild-duration ${K} \
        --experiment-name "H${N}_rebuild5d_K${K}"
done
```

**Expected results:**

| Experiment | Freq | K | P-AUC-F1 | P-Final-F1 | Swaps | AUC-F1 vs K=0 |
|---|---|---|---|---|---|---|
| F1 (K=0) | 3d | 0 | 0.8142 | 0.8218 | 9 | — |
| H1 | 3d | 1 | 0.8098 | 0.8151 | 8 | −0.0044 |
| H2 | 3d | 2 | 0.8075 | 0.8151 | 9 | −0.0067 |
| H3 | 3d | 3 | 0.8050 | 0.8068 | 8 | −0.0091 |
| F2 (K=0) | 5d | 0 | 0.8099 | 0.8169 | 5 | — |
| H4 | 5d | 2 | 0.8044 | 0.8107 | 5 | −0.0055 |
| H5 | 5d | 3 | 0.8021 | 0.8130 | 5 | −0.0078 |

**Verify:** AUC-F1 should decrease monotonically with K for each frequency. Org F1 should be identical across all experiments (0.8554).

### 4.11 Group I — Rebuild Timing with Latency (8 experiments, ~16 min)

These use a single rebuild trigger with varying trigger day and K. The 30-day simulation processes days 0–29; a rebuild must satisfy trigger+K ≤ 29 to complete within the window.

```bash
# "Too late" experiments (trigger + K > 29, 0 swaps expected):
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --rebuild-every 29 \
    --parallel-rebuild --rebuild-duration 1 \
    --experiment-name "I1_day29_K1"

python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --rebuild-every 29 \
    --parallel-rebuild --rebuild-duration 3 \
    --experiment-name "I2_day29_K3"

python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --rebuild-every 27 \
    --parallel-rebuild --rebuild-duration 3 \
    --experiment-name "I3_day27_K3"

python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --rebuild-every 25 \
    --parallel-rebuild --rebuild-duration 5 \
    --experiment-name "I4_day25_K5"

# "Just in time" experiments (trigger + K = 29, 1 swap expected):
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --rebuild-every 28 \
    --parallel-rebuild --rebuild-duration 1 \
    --experiment-name "I5_day28_K1"

python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --rebuild-every 27 \
    --parallel-rebuild --rebuild-duration 2 \
    --experiment-name "I6_day27_K2"

python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --rebuild-every 26 \
    --parallel-rebuild --rebuild-duration 3 \
    --experiment-name "I7_day26_K3"

python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --rebuild-every 24 \
    --parallel-rebuild --rebuild-duration 5 \
    --experiment-name "I8_day24_K5"
```

**Expected results:**

| Experiment | Trigger | K | Swaps | P-Final-F1 | Status |
|---|---|---|---|---|---|
| I1 | day 29 | 1 | 0 | ~0.76 | Too late |
| I5 | day 28 | 1 | 1 | ~0.82 | Just in time |
| I2 | day 29 | 3 | 0 | ~0.76 | Too late |
| I7 | day 26 | 3 | 1 | ~0.81 | Just in time |
| I4 | day 25 | 5 | 0 | ~0.76 | Too late |
| I8 | day 24 | 5 | 1 | ~0.81 | Just in time |

**Verify:** "Too late" experiments must have 0 swaps and P-Final-F1 ≈ incremental-only baseline (~0.76). "Just in time" experiments must have exactly 1 swap and P-Final-F1 ≈ rebuilt quality (~0.81). The difference between paired experiments (e.g., I1 vs I5) should be ≈ +5 pp.

### 4.12 Group J — Smart Composite Engine (4 experiments, ~8 min)

Tests the Thompson Sampling bandit engine under steady-state conditions. Uses the same synthetic data as Groups A–I.

```bash
# J1: Smart engine, incremental only (compare to B3)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine smart --clustering adaptive \
    --no-rebuilds \
    --experiment-name "J1_smart_incremental"

# J2: Smart engine + 1 rebuild at day 29 (compare to G1)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine smart --clustering adaptive \
    --rebuild-every 29 \
    --experiment-name "J2_smart_rebuild29"

# J3: Smart engine + rebuild every 10d (compare to F3)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine smart --clustering adaptive \
    --rebuild-every 10 \
    --experiment-name "J3_smart_rebuild10d"

# J4: Smart engine, 5-day ablation (sanity check — round-robin only)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS} \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine smart --clustering adaptive \
    --no-rebuilds \
    --experiment-name "J4_smart_ablation_5d"
```

**Expected results:**

| Experiment | Strategy | P-Final-F1 | Comparison |
|---|---|---|---|
| J1 | Incremental only | ~0.76 | ≈ B3 (adaptive incremental) |
| J2 | 1 rebuild d29 | ~0.82 | ≈ G1 (recommended config) |
| J3 | Rebuild every 10d | ~0.81 | ≈ F3 (rebuild frequency) |
| J4 | 5-day sanity | ~0.79 | Round-robin phase only |

**Verify:** J1 should match B3 within ±0.5 pp. J2 should match G1 within ±0.5 pp. The analysis JSON (`_analysis.json`) should contain `arm_posteriors` showing 4 arms with similar posterior means.

### 4.13 Group K — Quality Shock & Reactive Rebuild (5 experiments, ~5 min)

Tests the smart engine's reactive rebuild trigger under non-stationary data. Requires shock data in `data/synthetic_shock/` (auto-generated by `run_experiments.sh` if missing).

**Generate shock data (if not using the master script):**

```bash
python3 -m mlops_evaluation.integrated_synthetic_generator \
    --diagnostics diagnostics/graph_diagnostics.json \
    --num-people 5000 --num-orgs 1000 \
    --num-departments 20 --num-contracts 500 --person-dept-rate 0.3 \
    --num-days 30 --seed 42 \
    --quality-shock-day 15 --quality-shock-employer-null-rate 0.80 \
    --output-dir data/synthetic_shock
```

```bash
SHOCK_RESULTS="results/experiments_shock"
SHOCK_COMMON="--database synthetic --clear --seed 42 \
    --person-data data/synthetic_shock/synthetic_person_records.csv \
    --org-data data/synthetic_shock/synthetic_org_records.csv \
    --person-ground-truth data/synthetic_shock/synthetic_person_ground_truth.csv \
    --org-ground-truth data/synthetic_shock/synthetic_org_ground_truth.csv \
    --contract-records data/synthetic_shock/synthetic_contract_records.csv \
    --department-data data/synthetic_shock/synthetic_department_records.csv \
    --password password"

# K1: Smart engine, no rebuilds (baseline under shock)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${SHOCK_COMMON} --output-dir ${SHOCK_RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine smart --clustering adaptive \
    --no-rebuilds \
    --experiment-name "K1_smart_shock"

# K2: Static rule engine at threshold 0.90 (static baseline)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${SHOCK_COMMON} --output-dir ${SHOCK_RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --no-rebuilds \
    --experiment-name "K2_rule_090_shock"

# K3: Static rule engine at threshold 0.85 (oracle comparison)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${SHOCK_COMMON} --output-dir ${SHOCK_RESULTS} \
    --num-days 30 --person-threshold 0.85 \
    --decision-engine rule --clustering louvain \
    --no-rebuilds \
    --experiment-name "K3_rule_085_shock"

# K4: Smart engine + scheduled rebuild d29
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${SHOCK_COMMON} --output-dir ${SHOCK_RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine smart --clustering adaptive \
    --rebuild-every 29 \
    --experiment-name "K4_smart_shock_rebuild"

# K5: Smart engine with reactive rebuild (no --no-rebuilds)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${SHOCK_COMMON} --output-dir ${SHOCK_RESULTS} \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine smart --clustering adaptive \
    --experiment-name "K5_smart_shock_reactive"
```

**Expected results:**

| Experiment | P-Final-F1 | AUC-F1 | Rebuilds |
|---|---|---|---|
| K1 (smart, no rebuild) | ~0.70 | ~0.76 | 0 (detected, suppressed) |
| K2 (rule 0.90) | ~0.71 | ~0.76 | 0 |
| K3 (rule 0.85) | ~0.70 | ~0.76 | 0 |
| K4 (smart, sched d29) | ~0.75 | ~0.77 | 1 |
| K5 (smart, reactive) | ~0.74 | ~0.77 | 1 at day ~21 |

**Verify:** K5 analysis JSON should show `total_rebuilds: 1` and `rebuild_history[0].day` around day 20–22. K5 per-day F1 should show a clear recovery jump (~+4 pp) on the rebuild day. K1–K3 should show monotonic F1 decline from day 15 onward.

### 4.14 Master Script (runs everything)

> **Important:** If you change generator parameters or re-generate the synthetic data, all prior results become invalid and the full suite must be re-run. The ground truth files change with the data, so mixing old results with new data produces meaningless comparisons.

A single script (`scripts/run_experiments.sh`) runs all 53 experiments across 11 groups:

```bash
bash scripts/run_experiments.sh                     # all 11 groups, 53 experiments (~90 min)
bash scripts/run_experiments.sh A B E               # specific groups only
bash scripts/run_experiments.sh H I                 # only parallel rebuild groups (~26 min)
bash scripts/run_experiments.sh G                   # just the recommended config (~3 min)
bash scripts/run_experiments.sh --multi-seed        # all groups + seeds 43,44 for CIs
bash scripts/run_experiments.sh --multi-seed A E G  # specific groups + multi-seed
PASSWORD=mypass bash scripts/run_experiments.sh     # custom Neo4j password
```

The script:

- Checks that all 8 synthetic data files exist before starting
- Runs experiments with progress counter (`[N/53]`)
- Applies `--no-rebuilds` to Groups B, C, D (incremental-only baselines)
- Lets engine rebuilds execute in Group E (rebuild impact measurement)
- Uses `--rebuild-every N` in Group F (frequency experiments)
- Runs Group G with free algorithm selection + one rebuild (recommended config)
- Uses `--parallel-rebuild --rebuild-duration K` for Groups H and I (latency simulation)
- Runs Group J with the smart composite engine (Thompson Sampling bandit)
- Runs Group K with shock data from `data/synthetic_shock/` (auto-generated if missing); K5 allows engine-triggered reactive rebuilds
- With `--multi-seed`: regenerates data for seeds 43 and 44, runs 8 key experiments per seed (A1-A4, E1, E4, F5, G1), then restores seed 42 data

**Configuration via environment variables:**

| Variable | Default | Purpose |
|---|---|---|
| `SEED` | 42 | Random seed for synthetic data and experiments |
| `PASSWORD` | password | Neo4j password |
| `DATABASE` | synthetic | Target Neo4j database |
| `DATA_DIR` | data/synthetic | Synthetic data directory |
| `OUTPUT_DIR` | results/experiments | Results output directory |
| `SHOCK_DATA_DIR` | data/synthetic_shock | Shock data directory (Group K) |
| `SHOCK_OUTPUT_DIR` | results/experiments_shock | Shock results directory (Group K) |
| `DIAGNOSTICS` | diagnostics/graph_diagnostics.json | Graph diagnostics file |

**Total expected runtime:** ~90 minutes (all groups), ~20 minutes additional for multi-seed. Group A is fastest (~3 min), Group I is longest (~16 min). Group K adds ~5 minutes (including shock data generation if needed).

### 4.15 10× Scale Experiments (optional)

For scalability validation at 50K people / 10K orgs. Requires 10× data from Step 3.1.

```bash
DATA_DIR="data/synthetic_10x"
RESULTS="results/experiments_10x_seed42"
PASSWORD="password"
DATABASE="synthetic"
SEED=42

COMMON_ARGS="--person-data ${DATA_DIR}/synthetic_person_records.csv \
    --org-data ${DATA_DIR}/synthetic_org_records.csv \
    --person-ground-truth ${DATA_DIR}/person_ground_truth.json \
    --org-ground-truth ${DATA_DIR}/org_ground_truth.json \
    --department-data ${DATA_DIR}/synthetic_departments.csv \
    --contract-data ${DATA_DIR}/synthetic_contracts.csv \
    --contract-records-data ${DATA_DIR}/synthetic_contract_records.csv \
    --person-dept-data ${DATA_DIR}/person_department_assignments.csv \
    --password ${PASSWORD} --database ${DATABASE} --clear --seed ${SEED}"
```

**Targeted experiments (8 runs, ~5 hours):**

```bash
# A1: Baseline (no signals)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/A1_ablation_no_signals \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading --no-contract-signal \
    --experiment-name "A1_ablation_no_signals"

# A2: Cascading only
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/A2_ablation_cascading_only \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-contract-signal \
    --experiment-name "A2_ablation_cascading_only"

# A3: All signals
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/A3_ablation_all_signals \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --experiment-name "A3_ablation_all_signals"

# A4: Contract only
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/A4_ablation_contract_only \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading \
    --experiment-name "A4_ablation_contract_only"

# A5a: Dept + cascading (omit contract data files)
DEPT_ONLY_ARGS="--person-data ${DATA_DIR}/synthetic_person_records.csv \
    --org-data ${DATA_DIR}/synthetic_org_records.csv \
    --person-ground-truth ${DATA_DIR}/person_ground_truth.json \
    --org-ground-truth ${DATA_DIR}/org_ground_truth.json \
    --department-data ${DATA_DIR}/synthetic_departments.csv \
    --person-dept-data ${DATA_DIR}/person_department_assignments.csv \
    --password ${PASSWORD} --database ${DATABASE} --clear --seed ${SEED}"

python3 -m mlops_evaluation.experiment_runner_integrated \
    ${DEPT_ONLY_ARGS} --output-dir ${RESULTS}/A5a_dept_cascading_no_contract \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-contract-signal \
    --experiment-name "A5a_dept_cascading_no_contract"

# E1: 26 rebuilds (rebuild cost at scale)
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/E1_rebuild26_louvain \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm louvain \
    --experiment-name "E1_rebuild26_louvain"

# E4: Incremental baseline
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/E4_incremental_louvain_baseline \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --no-rebuilds \
    --experiment-name "E4_incremental_louvain_baseline"

# G1: Recommended config
python3 -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/G1_recommended_config \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --rebuild-every 29 \
    --experiment-name "G1_recommended_config"
```

**Expected results:**

| Experiment | Person F1 | Org F1 | Duration |
|---|---|---|---|
| A1 (no signals) | 0.399 | 0.840 | ~100s |
| A2 (cascading only) | 0.422 | 0.840 | ~92s |
| A3 (all signals) | 0.779 | 0.855 | ~104s |
| A4 (contract only) | 0.399 | 0.855 | ~96s |
| A5a (dept+cascading) | 0.764 | 0.840 | ~104s |
| E1 (26 rebuilds) | 0.823 | 0.856 | ~2,275s |
| E4 (incremental) | 0.757 | 0.856 | ~361s |
| G1 (recommended) | 0.823 | 0.856 | ~408s |

**Optional: Rebuild frequency at 10× scale (5 additional runs, ~1 hour):**

```bash
for FREQ in 3 5 10 15 29; do
    case $FREQ in
        3)  NAME="F1_rebuild_every03d" ;;
        5)  NAME="F2_rebuild_every05d" ;;
        10) NAME="F3_rebuild_every10d" ;;
        15) NAME="F4_rebuild_every15d" ;;
        29) NAME="F5_rebuild_every29d" ;;
    esac
    python3 -m mlops_evaluation.experiment_runner_integrated \
        ${COMMON_ARGS} --output-dir ${RESULTS}/${NAME} \
        --num-days 30 --person-threshold 0.90 \
        --decision-engine adaptive --clustering adaptive \
        --force-algorithm louvain --rebuild-every ${FREQ} \
        --experiment-name "${NAME}"
done
```

**Total expected runtime (10× experiments):** ~5 hours for the 8 targeted experiments, ~1 additional hour for the F-group frequency sweep.

---

## 5. Validate Results

Run the validation script after experiments complete. It checks for all known issues automatically.

```bash
python3 validate_experiments.py results/experiments/
```

**Expected output (healthy run):**

```
Validating 53 experiment report(s)...

========================================================================
  integrated_report_E1_rebuild26_louvain.json
  E1_rebuild26_louvain | engine=rule | threshold=0.90
  12 pass, 0 warn, 0 fail — ✅ ALL PASS
========================================================================
  ✅  Report structure: 30 days, all fields present
  ✅  Quality non-zero: Person F1=0.8178, Org F1=0.8554
  ✅  Day count: 30 days processed (expected 30)
  ✅  Rebuild execution: 26 rebuilds, avg=6.5s vs incremental avg=2.1s
  ...

========================================================================
  CROSS-EXPERIMENT CHECKS
========================================================================
  ✅  Cross-experiment org F1 (30d): Org F1 consistent at 0.8554
  ...

────────────────────────────────────────────────────────────────────────
  SUMMARY: 636 checks across 53 experiments
  ✅ 618 pass   ⚠️  18 warn   ❌ 0 fail
────────────────────────────────────────────────────────────────────────
```

**What the 12 per-experiment checks verify:**

| Check | What it catches |
|---|---|
| Report structure | Corrupt or incomplete JSON |
| Quality non-zero | Evaluation failed, ground truth mismatch |
| Day count | Experiments that terminated early |
| Rebuild execution | Rebuilds logged but not actually running (duration flat) |
| Rebuild linearity | Partial rebuilds or very small graph |
| Org F1 invariance | Person decisions leaking into org pipeline |
| F1 progression | Unexpected quality drops (WCC exploration, data issues) |
| Graph dimensions | Adaptive engine not receiving structural data |
| Algorithm diversity | Adaptive engine not exploring both algorithms |
| Decision levels | Adaptive engine stuck in Level 1 or 2 |
| Cross-entity accuracy | Cascading resolution bug |
| Duration | Suspiciously fast (rebuilds missing) or slow (missing indexes) |
| AUC-F1 | Mean daily F1 score; captures operational quality across all days |

**Cross-experiment checks** (when ≥2 reports loaded):

| Check | What it catches |
|---|---|
| Org F1 consistency | Database not cleared between runs, different datasets |
| Rule vs Adaptive gap | Unexpected gap direction or magnitude |

**Options:**

```bash
python3 validate_experiments.py results/ --strict    # exit code 1 on warnings too (for CI)
python3 validate_experiments.py results/ --json       # machine-readable output
```

---

## 6. Analyze Results

### 6.1 Reading Individual Results

Each experiment produces a JSON report in its output directory:

```bash
cat ${RESULTS}/E1_rebuild26_louvain/integrated_report_*.json | python3 -mjson.tool | head -40
```

Key fields in the report:

```json
{
  "config": {
    "decision_engine_mode": "rule",
    "person_similarity_threshold": 0.90,
    "num_days": 30,
    "force_clustering_algorithm": "louvain",
    "suppress_engine_rebuilds": false,
    "rebuild_every_n_days": null
  },
  "person_quality": {
    "precision": 0.8849,
    "recall": 0.7601,
    "f1": 0.8178,
    "auc_f1": 0.8107,
    "normalized_f1": 0.8189
  },
  "org_quality": {
    "precision": 0.9145,
    "recall": 0.8035,
    "f1": 0.8554,
    "auc_f1": 0.8403,
    "normalized_f1": 0.8370
  },
  "rebuild_analysis": {
    "total_rebuilds": 26,
    "marginal_gains": [
      {"day": 1, "person_f1_before": 0.4899, "person_f1_after": 0.5512, "marginal_gain": 0.0613, "duration_sec": 6.5, "roi": 0.00943}
    ]
  },
  "summary": {
    "total_duration_sec": 203.0
  },
  "daily_results": [
    {"day": 0, "person_f1": 0.4899, "update_decision": "incremental", ...},
    {"day": 1, "person_f1": 0.5512, "update_decision": "incremental", ...},
    ...
  ]
}
```

**Additional fields:**

- **`auc_f1`**: Mean of daily F1 scores across all simulation days (Area Under the F1 Curve). Captures operational quality — how good is the system on any given day. Computed using per-day ground truth slicing (see EVALUATION.md §5.1.2).
- **`normalized_f1`**: F1 after a final full rebuild at the end of the simulation. Isolates whether maintenance strategy affects achievable end-state quality.
- **`rebuild_analysis`**: Per-rebuild marginal gain data. For each rebuild event, shows F1 before/after, marginal gain, duration, and ROI (gain/duration).

### 6.1b Evaluation Notebook (Recommended)

`analysis/08_evaluation_results.ipynb` is the primary visualization tool covering all 11 experiment groups (A–K) with interactive figures. It covers features not available in the standalone scripts:

- **AUC-F1**: Bar charts comparing operational quality (mean daily F1) vs final F1
- **Multi-seed confidence intervals**: Error bars across 3 seeds (42, 43, 44) for 8 key experiments
- **Blue-green parallel rebuild**: Latency cost (Group H), timing boundary (Group I), timeline visualization

To run:
```bash
# Option 1: Open in VS Code / Jupyter
jupyter notebook analysis/08_evaluation_results.ipynb

# Option 2: Execute headless and render outputs
python3 -m jupyter nbconvert --execute --to notebook analysis/08_evaluation_results.ipynb
```

The notebook auto-detects result directories using `find_best_results_dir()` (picks the directory with the most experiment reports) and `find_seed_dirs()` (finds matching multi-seed directories). Works with both the unified script layout (`results/experiments/`, `results/experiments_seed43/`) and legacy dated layouts.

### 6.2 Threshold Sensitivity Analysis

Use `analyze_threshold_sensitivity.py` to produce comparison tables and CSV export:

```bash
python3 analyze_threshold_sensitivity.py \
    --results-dir results/experiments \
    --output-csv threshold_results.csv
```

This produces 5 tables: final metrics summary, delta from 0.90 baseline, singleton ratio behavior, adaptive engine behavior with learned correlations, and precision-recall tradeoff by engine. The CSV export can be imported into spreadsheets or LaTeX tables.

### 6.3 Adaptive Engine Analysis

For experiments using the adaptive engine, an additional `*_analysis.json` file contains the full learning state:

```bash
cat ${RESULTS}/B3_engine_adaptive_incremental/*_analysis.json | python3 -mjson.tool
```

Key sections: `quality_history` (F1 per day), `algorithm_outcomes` (per-algorithm F1 distributions), `correlations` (dimension × algorithm matrix), `dimension_history` (26 dimensions per day).

### 6.4 Generate Paper Figures

`paper_figures.py` reads all experiment JSON reports and generates publication-quality figures:

```bash
python3 paper_figures.py \
    --results-dir results/experiments \
    --output-dir figures \
    --format pdf --dpi 300
```

| Figure | Contents |
|---|---|
| fig1_f1_trajectory | Daily F1 progression for all engines, gap annotation, WCC markers |
| fig2_computation_cost | Per-day duration growth (rebuild linear vs incremental flat) |
| fig3_engine_comparison | Three-panel bar chart: F1, duration, precision/recall |
| fig4_threshold_sensitivity | Three-panel line chart: F1, precision, recall across thresholds |
| fig5_quality_cost_tradeoff | F1 vs duration scatter with paired experiments connected |
| fig6_f1_gap_growth | Rebuild advantage by threshold (bar chart) |
| fig7_adaptive_learning | Three-level learning progression with phase colors |

For PNG preview during development: `--format png --dpi 200`. For final submission: `--format pdf --dpi 300` (vector).

> **Note:** These figures cover Groups A–C. Figures for Groups D–F (algorithm isolation bars, rebuild cost-benefit curve) are planned but not yet implemented.

### 6.5 Interactive Dashboard

Build a self-contained dashboard with all experiment data embedded:

```bash
python3 build_dashboard.py \
    --results-dir results/experiments \
    --template evaluation_dashboard_live.html \
    --output evaluation_dashboard.html
```

Then open it:

```bash
open evaluation_dashboard.html
```

The dashboard has 5 interactive tabs: F1 Trajectory, Threshold Sensitivity, Engine Comparison, Adaptive Learning, and Quality–Cost. All data is embedded in the HTML — no server or file loading needed. The dashboard automatically picks up all experiments in the results directory, including Groups D–F.

**Alternative (manual loading):** Open `evaluation_dashboard_live.html` directly and drag-and-drop JSON report files onto the drop zone. This is useful for comparing a subset of experiments or loading results from a different run.

### 6.6 Quick Diagnostics

For a quick sanity check of all results (data distribution, per-day metrics, suspicious patterns):

```bash
python3 diagnose_results.py \
    --results-dir results/experiments \
    --data-dir data/synthetic
```

This checks both synthetic data (day distribution, record counts) and experiment results (zero F1, flat values, decision patterns).

---

## 7. Troubleshooting

### 7.1 Rebuilds Not Executing (Group E)

**Symptom:** Group E rule experiments finish in ~40s (same as Group D); all days take 1–3s; `validate_experiments.py` flags "Rebuild execution: FAIL".

**Cause:** The `--no-rebuilds` flag was accidentally applied, or the runner is not passing `mode_override="rebuild"` to the importer.

**Diagnosis:**
```bash
# Check logs for rebuild execution
grep "Import mode" ${RESULTS}/E1_rebuild26_louvain/*.log
# Should show "Import mode: REBUILD" on days 4+
# If showing "INCREMENTAL" everywhere, rebuilds are suppressed
```

**Fix:** Verify `scripts/run_experiments.sh` does NOT include `--no-rebuilds` for Group E's `E1_rebuild26_*`, `E2_rebuild26_*`, `E3_rebuild26_*` experiments. Group E should let the engine's rebuild requests execute.

### 7.2 All Graph Dimensions Zero

**Symptom:** `validate_experiments.py` warns "No graph dimension data found in daily results" on adaptive experiments.

**Cause:** The validator checks `gim_metrics.graph_dimensions.singleton_ratio` (nested path). If the validator reports zero dimensions but the JSON contains them, check that it reads the correct nested path — not `gim_metrics.singleton_ratio`.

**Fix:** Re-run validation:

```bash
python3 validate_experiments.py results/experiments/
```

The output should show: `✅ Graph dimensions: Dimension data present in daily results (modularity=..., singleton_ratio=...)`.

**If it still warns:** Check that the adaptive engine's `DimensionTracker` has a working Neo4j connection. Verify schema matches: `Person`, `PersonRecord`, `Organization`, `OrganizationGroup`, `RECORD_RESOLVED_TO`, `IS_SIMILAR_TO`, `BELONGS_TO_ORG_GROUP`.

**Note on modularity=1.000:** This is expected. The modularity proxy (`1.0 - cross_cluster_ratio * 2`) measures the fraction of IS_SIMILAR_TO edges connecting records in different Person entities. In a working resolution pipeline, similar records resolve to the same entity, so cross_cluster_ratio ≈ 0 and modularity ≈ 1.0. The proxy is not discriminative — it's a known limitation. The other dimensions (singleton_ratio, node/edge counts, cluster counts) provide real signal and vary day-to-day as expected.

### 7.3 Engine Never Reaches Level 3

**Symptom:** Adaptive engine stays in Outcome-Based level for the entire run.

**Cause:** Fewer than 15 simulated days.

**Fix:** Use `--num-days 30` for full adaptive evaluation.

### 7.4 Slow Similarity Edge Creation

**Symptom:** Each day takes minutes instead of seconds.

**Cause:** Missing fulltext index.

**Fix:**
```cypher
CREATE FULLTEXT INDEX person_record_fullName IF NOT EXISTS
  FOR (n:PersonRecord) ON EACH [n.fullName];
```

### 7.5 Unexpected Org F1 Variation

**Symptom:** Org F1 differs between experiments that should produce identical org results. The validator flags `Cross-experiment org F1: FAIL`.

**Two cases:**

1. **Group A (5-day) spread is expected.** Experiments with contract signal enabled (`all_signals`, `contract_only`) produce higher Org F1 (~0.568) than those without (`baseline`, `cascading`, ~0.554). The contract signal genuinely improves org resolution. This is a known false positive in the validator.

2. **30-day spread is NOT expected.** Org F1 should be identical across all 30-day experiments regardless of engine, threshold, or rebuild config. If it varies, check that `--clear` is being passed (database not cleaned between runs) or that the synthetic data files are the same across runs.

### 7.6 Group B Rule F1 Differs From Group E

**Symptom:** `B1_engine_rule_incremental` (Group B) and `E3_rebuild26_natural_algo` (Group E) produce different F1 despite same engine and threshold.

**Cause:** This is expected. Group B uses `--no-rebuilds` (incremental-only), while Group E lets rebuilds execute. The F1 difference (~0.82 vs ~0.83) is the measured rebuild contribution.

### 7.7 Group D All Results Nearly Identical

**Symptom:** All four algorithm isolation experiments produce F1 within ±0.5 pp.

**Cause:** This is correct behavior. Group D demonstrates that when the algorithm is held constant and no rebuilds execute, all engines produce the same F1 — confirming that the engine's other decisions have no measurable effect in incremental-only mode.

---

## 8. Test Size Guidelines

| Scale | People | Orgs | Contracts | Days | Approx Runtime | Use Case |
|---|---|---|---|---|---|---|
| Smoke test | 500 | 200 | 100 | 5 | ~30s | Quick validation after code changes |
| Standard | 5,000 | 1,000 | 500 | 30 | ~1–3 min/run | Development, single experiments |
| Full suite | 5,000 | 1,000 | 500 | 30 × 53 runs | ~90 min | Complete evaluation (all 11 groups) |
| Partial suite | 5,000 | 1,000 | 500 | 30 × groups | varies | `bash scripts/run_experiments.sh A B` |
| **10× scale** | **50,000** | **10,000** | **5,000** | **30** | **~6–38 min/run** | **Scalability validation** |
| Large scale | 20,000 | 5,000 | 2,000 | 30 | ~15 min/run | Scalability testing |

---

## 9. File Inventory

### Scripts

| File | Purpose | Used by |
|---|---|---|
| `run_experiments.sh` | Runs all 53 experiments across 11 groups (A–K) | Step 4 |
| `validate_experiments.py` | Post-run validation (12 checks per experiment) | Step 5 |
| `diagnose_results.py` | Quick diagnostics for data and results | Step 6.6 |
| `analysis/08_evaluation_results.ipynb` | Evaluation notebook: AUC-F1, multi-seed, blue-green | Step 6.1b |
| `analyze_threshold_sensitivity.py` | Threshold analysis tables and CSV export | Step 6.2 |
| `paper_figures.py` | Publication-quality matplotlib figures | Step 6.4 |
| `build_dashboard.py` | Builds self-contained HTML dashboard | Step 6.5 |
| `evaluation_dashboard_live.html` | Dashboard template (drag-and-drop mode) | Step 6.5 |

### Key Outputs

| File | Location |
|---|---|
| Experiment reports (5K) | `results/experiments/*/integrated_report_*.json` |
| Shock experiment reports | `results/experiments_shock/integrated_report_K*.json` |
| Experiment reports (50K) | `results/experiments_10x_seed42/*/integrated_report_*.json` |
| Multi-seed reports | `results/experiments_seed43/`, `results/experiments_seed44/` |
| Adaptive analysis | `results/experiments/*/integrated_report_*_analysis.json` |
| Threshold CSV | `threshold_results.csv` (from analyze_threshold_sensitivity.py) |
| Paper figures | `figures/fig1_*.pdf` through `figures/fig7_*.pdf` |
| Dashboard | `evaluation_dashboard.html` |

### Synthetic Data

| File | Location | Scale |
|---|---|---|
| Standard synthetic data | `data/synthetic/` (8 files) | 5K people, 1K orgs |
| Shock synthetic data | `data/synthetic_shock/` (8 files) | 5K people, employer-null shock at day 15 |
| 10× synthetic data | `data/synthetic_10x/` (8 files) | 50K people, 10K orgs |