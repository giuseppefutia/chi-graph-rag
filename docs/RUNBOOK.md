# Evaluation Runbook
## End-to-End Instructions for Running the Full Evaluation

---

## Pipeline Overview

```
Step 1  Prerequisites            verify Neo4j, plugins, indexes
Step 2  Graph Diagnostics        python -m mlops_evaluation.graph_diagnostics (optional)
Step 3  Generate Synthetic Data  python -m mlops_evaluation.integrated_synthetic_generator
Step 4  Run Experiments          bash run_all_experiments.sh (29 runs, ~48 min)
Step 5  Validate Results         python validate_experiments.py (auto-runs at end of step 4)
Step 6  Analyze Results
        6.2  Tables + CSV        python analyze_threshold_sensitivity.py
        6.4  Paper figures        python paper_figures.py
        6.5  Dashboard            python build_dashboard.py → open evaluation_dashboard.html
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
python -m mlops_evaluation.graph_diagnostics \
    --password ${PASSWORD} \
    --database chicago \
    --output mlops_evaluation/diagnostics/graph_diagnostics.json
```

This produces a JSON file with entity counts, distribution parameters, and relationship statistics. The synthetic generator uses it to create data that matches the real graph's characteristics.

**If you don't have the real KG:** Skip this step. The generator has built-in defaults that produce reasonable synthetic data without a diagnostics file — just omit the `--diagnostics` flag in Step 3.

---

## 3. Generate Synthetic Data

This step runs once. All experiments use the same dataset.

> **Critical:** You must specify `--num-days 30` to distribute records across all 30 simulation days. Without this flag, the generator may only distribute data across 5 days, causing days 5–29 to have no new records and producing flat, meaningless metrics.

```bash
python -m mlops_evaluation.integrated_synthetic_generator \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir mlops_evaluation/data/synthetic/ \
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
Wrote 8 files to mlops_evaluation/data/synthetic/
```

**Verify day distribution** (important — if this shows only 1 day, re-run with `--num-days 30`):

```bash
python -c "
import csv
from collections import Counter
days = Counter()
with open('mlops_evaluation/data/synthetic/synthetic_person_records.csv') as f:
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

The rebuild control flags interact as follows:

- **No flags:** Engine decisions are honored (rule engine's rebuilds execute, adaptive's don't fire).
- **`--no-rebuilds`:** Engine rebuild requests are logged but not executed. All days run as incremental.
- **`--rebuild-every N`:** Rebuilds on days divisible by N, regardless of engine decision. Applied after engine check (overrides `--no-rebuilds` suppression on scheduled days).
- **`--no-rebuilds` + `--rebuild-every N`:** Engine requests suppressed; only scheduled rebuilds execute. This is how Group F operates.

### 4.2 Common Arguments

All experiments share these arguments. Define them once:

```bash
DATA_DIR="mlops_evaluation/data/synthetic"

COMMON_ARGS="--person-data ${DATA_DIR}/synthetic_person_records.csv \
    --org-data ${DATA_DIR}/synthetic_org_records.csv \
    --person-ground-truth ${DATA_DIR}/person_ground_truth.json \
    --org-ground-truth ${DATA_DIR}/org_ground_truth.json \
    --department-data ${DATA_DIR}/synthetic_departments.csv \
    --contract-data ${DATA_DIR}/synthetic_contracts.csv \
    --contract-records-data ${DATA_DIR}/synthetic_contract_records.csv \
    --person-dept-data ${DATA_DIR}/person_department_assignments.csv \
    --password ${PASSWORD} --database ${DATABASE} --clear"
```

### 4.3 Group A — Ablation Study (4 experiments, ~2 min)

These use 5 days with a fixed algorithm, varying which graph signals are enabled.

```bash
RESULTS="mlops_evaluation/results/full_evaluation"

# #1 Baseline (no cascading, no contract)
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/A1_ablation_no_signals \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading --no-contract-signal \
    --experiment-name "A1_ablation_no_signals"

# #2 Cascading only
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/A2_ablation_cascading_only \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-contract-signal \
    --experiment-name "A2_ablation_cascading_only"

# #3 All signals
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/A3_ablation_all_signals \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --experiment-name "A3_ablation_all_signals"

# #4 Contract only
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/A4_ablation_contract_only \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading \
    --experiment-name "A4_ablation_contract_only"
```

**Expected results (approximate):**

| Run | Person F1 | Org F1 |
|---|---|---|
| Baseline | ~0.509 | ~0.554 |
| + Cascading | ~0.527 | ~0.554 |
| All signals | ~0.532 | ~0.568 |
| Contract only | ~0.511 | ~0.568 |

### 4.4 Group B — Engine Comparison (3 experiments, ~5 min)

These use 30 days with all signals enabled, incremental-only processing (`--no-rebuilds`). Measures each engine's algorithm selection behavior.

```bash
# #5 Rule-based (rebuilds suppressed — measures algorithm switching only)
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/B1_engine_rule_incremental \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --no-rebuilds \
    --experiment-name "B1_engine_rule_incremental"

# #6 GIM
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/B2_engine_gim_incremental \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine gim --clustering louvain \
    --no-rebuilds \
    --experiment-name "B2_engine_gim_incremental"

# #7 Adaptive
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/B3_engine_adaptive_incremental \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --no-rebuilds \
    --experiment-name "B3_engine_adaptive_incremental"
```

**Expected results:**

| Engine | Person F1 | Duration | Rebuilds executed |
|---|---|---|---|
| Rule-based | ~0.821 | ~185s | 0 (26 requested, suppressed) |
| GIM | ~0.764 | ~75s | 0 |
| Adaptive | ~0.754 | ~71s | 0 |

The rule engine's F1 advantage comes from its Louvain→WCC algorithm switch on day 1, not from rebuilds (which are suppressed). Per-day duration is 5–8s for rule (denser graph from initialization) vs 1–3s for adaptive.

### 4.5 Group C — Threshold Sensitivity (8 experiments, ~15 min)

These vary threshold × engine across 4 thresholds, all incremental-only.

```bash
C_NUM=0
for THRESHOLD in 0.80 0.85 0.90 0.95; do
    LABEL=$(echo "$THRESHOLD" | tr -d '.')
    for ENGINE in adaptive rule; do
        C_NUM=$((C_NUM + 1))
        if [ "$ENGINE" = "adaptive" ]; then CLUSTERING="adaptive"; else CLUSTERING="louvain"; fi
        python -m mlops_evaluation.experiment_runner_integrated \
            ${COMMON_ARGS} --output-dir ${RESULTS}/C${C_NUM}_thresh${LABEL}_${ENGINE} \
            --num-days 30 --person-threshold ${THRESHOLD} \
            --decision-engine ${ENGINE} --clustering ${CLUSTERING} \
            --no-rebuilds \
            --experiment-name "C${C_NUM}_thresh${LABEL}_${ENGINE}"
    done
done
```

**Expected results:**

| Threshold | Adaptive F1 | Rule F1 | F1 Gap |
|---|---|---|---|
| 0.80 | ~0.720 | ~0.752 | +3.2 pp |
| 0.85 | ~0.753 | ~0.810 | +5.7 pp |
| 0.90 | ~0.763 | ~0.816 | +5.3 pp |
| 0.95 | ~0.761 | ~0.828 | +6.7 pp |

**Verify:** Org F1 should be identical across all 8 runs (confirms pipeline independence).

### 4.6 Group D — Algorithm Isolation (4 experiments, ~8 min)

These force a specific algorithm while preserving all other engine behavior. Incremental-only.

```bash
D_NUM=0
for ENGINE in rule adaptive; do
    if [ "$ENGINE" = "adaptive" ]; then CLUSTERING="adaptive"; else CLUSTERING="louvain"; fi
    for ALGO in louvain wcc; do
        D_NUM=$((D_NUM + 1))
        python -m mlops_evaluation.experiment_runner_integrated \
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
| Rule | Forced Louvain | ~0.765 | ~82s |
| Rule | Forced WCC | ~0.761 | ~40s |
| Adaptive | Forced Louvain | ~0.761 | ~81s |
| Adaptive | Forced WCC | ~0.762 | ~43s |

All four should produce F1 within ±0.5 pp — confirming that in incremental-only mode, neither algorithm nor engine significantly affects quality.

### 4.7 Group E — Rebuild Impact (4 experiments, ~10 min)

These measure the pure rebuild contribution. The rule engine's 26 rebuild requests are honored (no `--no-rebuilds`).

```bash
# Rule + forced Louvain + real rebuilds
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/E1_rebuild26_louvain \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm louvain \
    --experiment-name "E1_rebuild26_louvain"

# Rule + forced WCC + real rebuilds
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/E2_rebuild26_wcc \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --force-algorithm wcc \
    --experiment-name "E2_rebuild26_wcc"

# Rule + natural algorithm selection + real rebuilds
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/E3_rebuild26_natural_algo \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --experiment-name "E3_rebuild26_natural_algo"

# Baseline: adaptive + forced Louvain + no rebuilds
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/E4_incremental_louvain_baseline \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --force-algorithm louvain --no-rebuilds \
    --experiment-name "E4_incremental_louvain_baseline"
```

**Expected results:**

| Experiment | Rebuilds | Person F1 | Duration |
|---|---|---|---|
| Rule + Louvain | 26 | ~0.830 | ~215s |
| Rule + WCC | 26 | ~0.823 | ~185s |
| Rule + natural (L→WCC) | 26 | ~0.819 | ~185s |
| Baseline (no rebuilds) | 0 | ~0.771 | ~76s |

**Key indicator:** Rebuild experiments should have per-day durations that grow with graph size (day 4: ~5s, day 29: ~8s). The baseline should have stable ~2–3s per day. If all experiments take similar time, rebuilds are not executing — check logs for `Import mode: REBUILD`.

### 4.8 Group F — Rebuild Frequency (5 experiments, ~8 min)

These schedule rebuilds at different intervals using `--rebuild-every N`.

```bash
F_NUM=0
for FREQ in 3 5 10 15 29; do
    F_NUM=$((F_NUM + 1))
    PADDED=$(printf "%02d" $FREQ)
    python -m mlops_evaluation.experiment_runner_integrated \
        ${COMMON_ARGS} --output-dir ${RESULTS}/F${F_NUM}_rebuild_every${PADDED}d \
        --num-days 30 --person-threshold 0.90 \
        --decision-engine adaptive --clustering adaptive \
        --force-algorithm louvain --rebuild-every ${FREQ} \
        --experiment-name "F${F_NUM}_rebuild_every${PADDED}d"
done
```

**Expected results:**

| Schedule | Rebuilds | Person F1 | Duration |
|---|---|---|---|
| Every 3 days | ~9 | ~0.818 | ~135s |
| Every 5 days | ~5 | ~0.818 | ~102s |
| Every 10 days | ~2 | ~0.805 | ~83s |
| Every 15 days | ~1 | ~0.795 | ~79s |
| Day 29 only | 1 | ~0.824 | ~79s |

The key finding: one rebuild on day 29 (F1≈0.824) captures ~89% of the maximum gain from 26 daily rebuilds (F1≈0.830) at negligible extra cost.

### 4.9 Group G — Recommended Configuration (1 experiment, ~3 min)

This is the end-to-end proof of the recommended production configuration: adaptive engine with free algorithm selection (no `--force-algorithm`) and one scheduled rebuild at day 29. The engine learns that Louvain is optimal during the first 15 days and uses it for the final rebuild.

```bash
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} --output-dir ${RESULTS}/G1_recommended_config \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --rebuild-every 29 \
    --experiment-name "G1_recommended_config"
```

**Expected results:**

| Metric | Expected |
|---|---|
| Person F1 | ~0.82 (close to F5_rebuild_every29d's 0.824) |
| Algorithm on day 29 | Louvain (learned by Level 3) |
| Rebuilds | 1 (day 29) |
| Duration | ~79s |

The F1 may be slightly lower than F5 (which forces Louvain) because the adaptive engine's WCC exploration phases (days 0–4) create a marginally different graph structure. The key validation is that the engine selects Louvain for the day 29 rebuild without being told to.

### 4.10 Master Script (runs everything)

> **Important:** If you change generator parameters or re-generate the synthetic data, all prior results become invalid and the full suite must be re-run. The ground truth files change with the data, so mixing old results with new data produces meaningless comparisons.

`run_all_experiments.sh` runs all 29 experiments sequentially:

```bash
bash run_all_experiments.sh                    # all 7 groups (~48 min)
bash run_all_experiments.sh D E F G            # only specific groups
bash run_all_experiments.sh A                  # quick ablation check (~2 min)
bash run_all_experiments.sh G                  # just the recommended config (~3 min)
PASSWORD=mypass bash run_all_experiments.sh    # custom Neo4j password
```

The script:

- Checks that all 8 synthetic data files exist before starting
- Runs experiments with progress counter (`[N/29]`)
- Applies `--no-rebuilds` to Groups B, C, D (incremental-only baselines)
- Lets engine rebuilds execute in Group E (rebuild impact measurement)
- Uses `--rebuild-every N` in Group F (frequency experiments)
- Runs Group G with free algorithm selection + one rebuild (recommended config)
- Runs validation automatically at the end

**Total expected runtime:** ~45 minutes. Group A is fastest (~2 min), Group E is slowest (~10 min due to 26 real rebuilds per experiment).

---

## 5. Validate Results

Run the validation script after experiments complete. It checks for all known issues automatically.

```bash
python validate_experiments.py mlops_evaluation/results/full_evaluation/
```

**Expected output (healthy run):**

```
Validating 29 experiment report(s)...

========================================================================
  integrated_report_E1_rebuild26_louvain.json
  E1_rebuild26_louvain | engine=rule | threshold=0.90
  12 pass, 0 warn, 0 fail — ✅ ALL PASS
========================================================================
  ✅  Report structure: 30 days, all fields present
  ✅  Quality non-zero: Person F1=0.8303, Org F1=0.8554
  ✅  Day count: 30 days processed (expected 30)
  ✅  Rebuild execution: 26 rebuilds, avg=6.5s vs incremental avg=2.1s
  ...

========================================================================
  CROSS-EXPERIMENT CHECKS
========================================================================
  ✅  Cross-experiment org F1 (30d): Org F1 consistent at 0.8554
  ...

────────────────────────────────────────────────────────────────────────
  SUMMARY: 336 checks across 29 experiments
  ✅ 320 pass   ⚠️  16 warn   ❌ 0 fail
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

**Cross-experiment checks** (when ≥2 reports loaded):

| Check | What it catches |
|---|---|
| Org F1 consistency | Database not cleared between runs, different datasets |
| Rule vs Adaptive gap | Unexpected gap direction or magnitude |

**Options:**

```bash
python validate_experiments.py results/ --strict    # exit code 1 on warnings too (for CI)
python validate_experiments.py results/ --json       # machine-readable output
```

---

## 6. Analyze Results

### 6.1 Reading Individual Results

Each experiment produces a JSON report in its output directory:

```bash
cat ${RESULTS}/E1_rebuild26_louvain/integrated_report_*.json | python -m json.tool | head -40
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
    "precision": 0.9010,
    "recall": 0.7699,
    "f1": 0.8303
  },
  "org_quality": {
    "precision": 0.9069,
    "recall": 0.8219,
    "f1": 0.8554
  },
  "summary": {
    "total_duration_sec": 215.0
  },
  "daily_results": [
    {"day": 0, "person_f1": 0.4899, "update_decision": "incremental", ...},
    {"day": 1, "person_f1": 0.5512, "update_decision": "incremental", ...},
    ...
  ]
}
```

### 6.2 Threshold Sensitivity Analysis

Use `analyze_threshold_sensitivity.py` to produce comparison tables and CSV export:

```bash
python analyze_threshold_sensitivity.py \
    --results-dir mlops_evaluation/results/full_evaluation \
    --output-csv threshold_results.csv
```

This produces 5 tables: final metrics summary, delta from 0.90 baseline, singleton ratio behavior, adaptive engine behavior with learned correlations, and precision-recall tradeoff by engine. The CSV export can be imported into spreadsheets or LaTeX tables.

### 6.3 Adaptive Engine Analysis

For experiments using the adaptive engine, an additional `*_analysis.json` file contains the full learning state:

```bash
cat ${RESULTS}/B3_engine_adaptive_incremental/*_analysis.json | python -m json.tool
```

Key sections: `quality_history` (F1 per day), `algorithm_outcomes` (per-algorithm F1 distributions), `correlations` (dimension × algorithm matrix), `dimension_history` (26 dimensions per day).

### 6.4 Generate Paper Figures

`paper_figures.py` reads all experiment JSON reports and generates publication-quality figures:

```bash
python paper_figures.py \
    --results-dir mlops_evaluation/results/full_evaluation \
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
python build_dashboard.py \
    --results-dir mlops_evaluation/results/full_evaluation \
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
python diagnose_results.py \
    --results-dir mlops_evaluation/results/full_evaluation \
    --data-dir mlops_evaluation/data/synthetic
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

**Fix:** Verify `run_all_experiments.sh` does NOT include `--no-rebuilds` for Group E's `E1_rebuild26_*`, `E2_rebuild26_*`, `E3_rebuild26_*` experiments. Group E should let the engine's rebuild requests execute.

### 7.2 All Graph Dimensions Zero

**Symptom:** `validate_experiments.py` warns "No graph dimension data found in daily results" on adaptive experiments.

**Cause:** Prior to the validator fix, the check looked for `gim_metrics.singleton_ratio` instead of `gim_metrics.graph_dimensions.singleton_ratio`. The dimensions were being captured correctly — the validator was reading the wrong path.

**Fix:** Use the updated `validate_experiments.py` which checks the correct nested path. Re-run validation:

```bash
python validate_experiments.py mlops_evaluation/results/full_evaluation/
```

The warning should now show as: `✅ Graph dimensions: Dimension data present in daily results (modularity=..., singleton_ratio=...)`.

**If it still warns after the fix:** Check that the adaptive engine's `DimensionTracker` has a working Neo4j connection. Verify schema matches: `Person`, `PersonRecord`, `Organization`, `OrganizationGroup`, `RECORD_RESOLVED_TO`, `IS_SIMILAR_TO`, `BELONGS_TO_ORG_GROUP`.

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
| Full suite | 5,000 | 1,000 | 500 | 30 × 29 runs | ~48 min | Complete evaluation (all 7 groups) |
| Partial suite | 5,000 | 1,000 | 500 | 30 × groups | varies | `bash run_all_experiments.sh A B` |
| Large scale | 20,000 | 5,000 | 2,000 | 30 | ~15 min/run | Scalability testing |

---

## 9. File Inventory

### Scripts

| File | Purpose | Used by |
|---|---|---|
| `run_all_experiments.sh` | Runs all 29 experiments across 7 groups | Step 4 |
| `validate_experiments.py` | Post-run validation (12 checks per experiment) | Step 5 |
| `diagnose_results.py` | Quick diagnostics for data and results | Step 6.6 |
| `analyze_threshold_sensitivity.py` | Threshold analysis tables and CSV export | Step 6.2 |
| `paper_figures.py` | Publication-quality matplotlib figures | Step 6.4 |
| `build_dashboard.py` | Builds self-contained HTML dashboard | Step 6.5 |
| `evaluation_dashboard_live.html` | Dashboard template (drag-and-drop mode) | Step 6.5 |

### Key Outputs

| File | Location |
|---|---|
| Experiment reports | `mlops_evaluation/results/full_evaluation/*/integrated_report_*.json` |
| Adaptive analysis | `mlops_evaluation/results/full_evaluation/*/integrated_report_*_analysis.json` |
| Threshold CSV | `threshold_results.csv` (from analyze_threshold_sensitivity.py) |
| Paper figures | `figures/fig1_*.pdf` through `figures/fig7_*.pdf` |
| Dashboard | `evaluation_dashboard.html` |