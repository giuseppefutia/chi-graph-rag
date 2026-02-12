# Evaluation Runbook
## End-to-End Instructions for Running the Full Evaluation

---

## Pipeline Overview

```
Step 1  Prerequisites            verify Neo4j, plugins, indexes
Step 2  Graph Diagnostics        python -m mlops_evaluation.graph_diagnostics (optional)
Step 3  Generate Synthetic Data  python -m mlops_evaluation.integrated_synthetic_generator
Step 4  Run Experiments          bash run_all_experiments.sh (15 runs, ~22 min)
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

### 4.1 Common Arguments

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

### 4.2 Group A — Ablation Study (4 experiments, ~2 min each)

These use 5 days with a fixed algorithm (no decision engine), varying which graph signals are enabled.

```bash
RESULTS="mlops_evaluation/results"

# #1 Baseline (no cascading, no contract)
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} \
    --output-dir ${RESULTS}/ablation_baseline \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading --no-contract-signal \
    --experiment-name "ablation_baseline"

# #2 Cascading only
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} \
    --output-dir ${RESULTS}/ablation_cascading \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-contract-signal \
    --experiment-name "ablation_cascading"

# #3 All signals (cascading + contract)
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} \
    --output-dir ${RESULTS}/ablation_all_signals \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --experiment-name "ablation_all_signals"

# #4 Contract only (no cascading)
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} \
    --output-dir ${RESULTS}/ablation_contract_only \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading \
    --experiment-name "ablation_contract_only"
```

**Expected output per run:**

```
Day 0: imported 4720 person records, 1088 org records | Person F1=0.49 | Org F1=0.86
Day 1: imported 155 person records, 35 org records   | Person F1=0.55 | Org F1=0.86
Day 2: imported 148 person records, 32 org records   | Person F1=0.59 | Org F1=0.86
Day 3: imported 152 person records, 34 org records   | Person F1=0.63 | Org F1=0.86
Day 4: imported 149 person records, 33 org records   | Person F1=0.66 | Org F1=0.86
Total duration: ~30-60s
```

**Expected results (approximate):**

| Run | Person F1 | Org F1 |
|---|---|---|
| Baseline | ~0.717 | ~0.837 |
| + Cascading | ~0.764 | ~0.837 |
| All signals | ~0.765 | ~0.855 |
| Contract only | ~0.723 | ~0.855 |

### 4.3 Group B — Engine Comparison (3 experiments, ~1–3 min each)

These use 30 days with all signals enabled, varying the decision engine.

```bash
# #5 Rule-based (26 full rebuilds)
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} \
    --output-dir ${RESULTS}/comparison_rule \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --experiment-name "comparison_rule"

# #6 GIM
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} \
    --output-dir ${RESULTS}/comparison_gim \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine gim --clustering louvain \
    --experiment-name "comparison_gim"

# #7 Adaptive
python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON_ARGS} \
    --output-dir ${RESULTS}/comparison_adaptive \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --experiment-name "comparison_adaptive"
```

**Expected timings:**

| Engine | Duration | Per-day range |
|---|---|---|
| Rule-based | ~180s | Day 0: ~4s → Day 29: ~105s (rebuild grows with graph size) |
| GIM | ~70s | Day 0: ~3s → Day 29: ~6s (stable incremental) |
| Adaptive | ~67s | Day 0: ~3s → Day 29: ~6s (stable incremental) |

**Expected results:**

| Engine | Person F1 | Rebuilds |
|---|---|---|
| Rule-based | ~0.819 | 26 |
| GIM | ~0.760 | 0 |
| Adaptive | ~0.756 | 0 |

**Key indicator that rebuilds are working:** Rule-based duration should grow linearly (~3.5s/day). If all days take similar time (~2–3s), rebuilds are not executing. Check logs for `mode=rebuild` entries.

### 4.4 Group C — Threshold Sensitivity (8 experiments, ~1–4 min each)

These vary threshold × engine across 4 thresholds.

```bash
for THRESHOLD in 0.80 0.85 0.90 0.95; do
    LABEL=$(echo "$THRESHOLD" | tr -d '.')

    # Adaptive
    python -m mlops_evaluation.experiment_runner_integrated \
        ${COMMON_ARGS} \
        --output-dir ${RESULTS}/threshold_${LABEL}_adaptive \
        --num-days 30 --person-threshold ${THRESHOLD} \
        --decision-engine adaptive --clustering adaptive \
        --experiment-name "threshold_${LABEL}_adaptive"

    # Rule-based
    python -m mlops_evaluation.experiment_runner_integrated \
        ${COMMON_ARGS} \
        --output-dir ${RESULTS}/threshold_${LABEL}_rule \
        --num-days 30 --person-threshold ${THRESHOLD} \
        --decision-engine rule --clustering louvain \
        --experiment-name "threshold_${LABEL}_rule"
done
```

**Expected results:**

| Threshold | Adaptive F1 | Rule F1 | F1 Gap |
|---|---|---|---|
| 0.80 | ~0.723 | ~0.761 | +3.8 pp |
| 0.85 | ~0.758 | ~0.803 | +4.5 pp |
| 0.90 | ~0.755 | ~0.814 | +6.0 pp |
| 0.95 | ~0.762 | ~0.822 | +6.0 pp |

**Verify:** Org F1 should be 0.8623 across all 8 runs (confirms pipeline independence).

### 4.5 Master Script (runs everything)

> **Important:** If you change generator parameters or re-generate the synthetic data, all prior results become invalid and the full suite must be re-run. The ground truth files change with the data, so mixing old results with new data produces meaningless comparisons.

For convenience, here is a single script that runs all experiments sequentially:

```bash
#!/bin/bash
set -e

PASSWORD="${PASSWORD:-password}"
DATABASE="${DATABASE:-synthetic}"
DATA_DIR="mlops_evaluation/data/synthetic"
RESULTS="mlops_evaluation/results/full_evaluation"

COMMON="--person-data ${DATA_DIR}/synthetic_person_records.csv \
    --org-data ${DATA_DIR}/synthetic_org_records.csv \
    --person-ground-truth ${DATA_DIR}/person_ground_truth.json \
    --org-ground-truth ${DATA_DIR}/org_ground_truth.json \
    --department-data ${DATA_DIR}/synthetic_departments.csv \
    --contract-data ${DATA_DIR}/synthetic_contracts.csv \
    --contract-records-data ${DATA_DIR}/synthetic_contract_records.csv \
    --person-dept-data ${DATA_DIR}/person_department_assignments.csv \
    --password ${PASSWORD} --database ${DATABASE} --clear"

echo "=== GROUP A: ABLATION (4 runs, ~2 min) ==="

echo "--- ablation_baseline ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/ablation_baseline \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading --no-contract-signal \
    --experiment-name "ablation_baseline"

echo "--- ablation_cascading ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/ablation_cascading \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-contract-signal \
    --experiment-name "ablation_cascading"

echo "--- ablation_all_signals ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/ablation_all_signals \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --experiment-name "ablation_all_signals"

echo "--- ablation_contract_only ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/ablation_contract_only \
    --num-days 5 --person-threshold 0.90 \
    --decision-engine adaptive --clustering louvain \
    --no-cascading \
    --experiment-name "ablation_contract_only"

echo "=== GROUP B: ENGINE COMPARISON (3 runs, ~5 min) ==="

echo "--- comparison_rule ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/comparison_rule \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine rule --clustering louvain \
    --experiment-name "comparison_rule"

echo "--- comparison_gim ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/comparison_gim \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine gim --clustering louvain \
    --experiment-name "comparison_gim"

echo "--- comparison_adaptive ---"
eval python -m mlops_evaluation.experiment_runner_integrated \
    ${COMMON} --output-dir ${RESULTS}/comparison_adaptive \
    --num-days 30 --person-threshold 0.90 \
    --decision-engine adaptive --clustering adaptive \
    --experiment-name "comparison_adaptive"

echo "=== GROUP C: THRESHOLD SENSITIVITY (8 runs, ~15 min) ==="

for THRESHOLD in 0.80 0.85 0.90 0.95; do
    LABEL=$(echo "$THRESHOLD" | tr -d '.')
    for ENGINE in adaptive rule; do
        if [ "$ENGINE" = "adaptive" ]; then
            CLUSTERING="adaptive"
        else
            CLUSTERING="louvain"
        fi
        echo "--- threshold_${LABEL}_${ENGINE} ---"
        eval python -m mlops_evaluation.experiment_runner_integrated \
            ${COMMON} --output-dir ${RESULTS}/threshold_${LABEL}_${ENGINE} \
            --num-days 30 --person-threshold ${THRESHOLD} \
            --decision-engine ${ENGINE} --clustering ${CLUSTERING} \
            --experiment-name "threshold_${LABEL}_${ENGINE}"
    done
done

echo ""
echo "=== ALL 15 EXPERIMENTS COMPLETE ==="
echo "Results in: ${RESULTS}/"
echo "Run: python analyze_threshold_sensitivity.py --results-dir ${RESULTS} to analyze"
```

**Total expected runtime:** ~22 min (mostly Group B rule-based and Group C rule-based runs).

---

## 5. Validate Results

Run the validation script after experiments complete. It checks for all known issues automatically.

```bash
python validate_experiments.py mlops_evaluation/results/full_evaluation/
```

**Expected output (healthy run):**

```
Validating 15 experiment report(s)...

========================================================================
  integrated_report_comparison_rule.json
  comparison_rule | engine=rule | threshold=0.90
  12 pass, 0 warn, 0 fail — ✅ ALL PASS
========================================================================
  ✅  Report structure: 30 days, all fields present
  ✅  Quality non-zero: Person F1=0.8192, Org F1=0.8623
  ✅  Day count: 30 days processed (expected 30)
  ✅  Rebuild execution: 26 rebuilds, duration grows 6.8× (early=5.1s → late=34.6s)
  ✅  Rebuild linearity: slope=3.49s/day, consistent with full rebuilds
  ✅  Org F1 invariance: Org F1 stable at 0.8623 (1 distinct values across 30 days)
  ...

========================================================================
  CROSS-EXPERIMENT CHECKS
========================================================================
  ✅  Cross-experiment org F1: Org F1 consistent at 0.8623 across 15 experiments
  ✅  Rule vs Adaptive @ 0.90: Rule outperforms by +6.0pp (Rule=0.8144, Adaptive=0.7546)

────────────────────────────────────────────────────────────────────────
  SUMMARY: 180 checks across 15 experiments
  ✅ 172 pass   ⚠️  8 warn   ❌ 0 fail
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
| Rule vs Adaptive gap | Rebuild advantage too small (expect 3.8–6.0pp) or inverted |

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
cat ${RESULTS}/comparison_adaptive/integrated_report_*.json | python -m json.tool | head -40
```

Key fields in the report:

```json
{
  "config": {
    "decision_engine_mode": "adaptive",
    "person_similarity_threshold": 0.90,
    "num_days": 30
  },
  "person_quality": {
    "precision": 0.8689,
    "recall": 0.6668,
    "f1": 0.7562
  },
  "org_quality": {
    "precision": 0.9069,
    "recall": 0.8219,
    "f1": 0.8623
  },
  "summary": {
    "total_duration_sec": 67.4
  },
  "daily_results": [
    {"day": 0, "person_f1": 0.4935, "update_decision": "incremental", ...},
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
cat ${RESULTS}/comparison_adaptive/*_analysis.json | python -m json.tool
```

Key sections: `quality_history` (F1 per day), `algorithm_outcomes` (per-algorithm F1 distributions), `correlations` (dimension × algorithm matrix), `dimension_history` (26 dimensions per day).

### 6.4 Generate Paper Figures

`paper_figures.py` reads all experiment JSON reports and generates 7 publication-quality figures automatically:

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

The dashboard has 5 interactive tabs: F1 Trajectory, Threshold Sensitivity, Engine Comparison, Adaptive Learning, and Quality–Cost. All data is embedded in the HTML — no server or file loading needed.

**Alternative (manual loading):** Open `evaluation_dashboard_live.html` directly and drag-and-drop JSON report files onto the drop zone. This is useful for comparing a subset of experiments or loading results from a different run.

---

## 7. Troubleshooting

### 7.1 Rebuilds Not Executing

**Symptom:** Rule-based experiment finishes in ~35s (same as adaptive); all days take similar time; report shows 26 rebuilds but F1 is similar to adaptive.

**Cause:** The `experiment_runner_integrated.py` is not passing the rebuild mode to the importer.

**Fix:** Verify that `_process_day()` checks for `update_decision == 'full_rebuild'` and sets `import_mode_override = 'rebuild'`. See the code changes in `experiment_runner_integrated.py` and `synthetic_importer.py`.

**Verify fix:** Check that rule-based per-day duration grows linearly (~3.5s/day). Day 29 should take ~100s, not ~3s.

### 7.2 "Cannot Delete Node" Error During Rebuild

**Symptom:** Error during `import_rebuild()`: "Cannot delete node, because it still has relationships."

**Cause:** Person nodes have WORKS_FOR_ORG cross-entity relationships that must be deleted before the Person nodes can be removed.

**Fix:** The `_rebuild_cleanup()` method in `batch_people.py` must delete ALL relationships on Person nodes (not just RECORD_RESOLVED_TO), including WORKS_FOR_ORG. Use a catch-all: `MATCH (p:Person)-[r]-() DELETE r`.

### 7.3 All Graph Dimensions Zero

**Symptom:** Adaptive engine `*_analysis.json` shows all dimension values as 0.

**Cause:** Cypher queries using wrong labels or relationship types.

**Fix:** Verify schema matches: `Person`, `PersonRecord`, `Organization`, `OrganizationGroup`, `RECORD_RESOLVED_TO`, `IS_SIMILAR_TO`, `BELONGS_TO_ORG_GROUP`.

### 7.4 Engine Never Reaches Level 3

**Symptom:** Adaptive engine stays in Outcome-Based level for the entire run.

**Cause:** Fewer than 15 simulated days.

**Fix:** Use `--num-days 30` for full adaptive evaluation.

### 7.5 Slow Similarity Edge Creation

**Symptom:** Each day takes minutes instead of seconds.

**Cause:** Missing fulltext index.

**Fix:**
```cypher
CREATE FULLTEXT INDEX person_record_fullName IF NOT EXISTS
  FOR (n:PersonRecord) ON EACH [n.fullName];
```

### 7.6 Unexpected Org F1 Variation

**Symptom:** Org F1 differs between experiments that should produce identical org results.

**Cause:** This should not happen. Org F1 is deterministic and independent of person threshold, decision engine, and clustering algorithm. If it varies, check that `--clear` is being passed (database not cleaned between runs) or that the synthetic data files are the same across runs.

---

## 8. Test Size Guidelines

| Scale | People | Orgs | Contracts | Days | Approx Runtime | Use Case |
|---|---|---|---|---|---|---|
| Smoke test | 500 | 200 | 100 | 5 | ~30s | Quick validation after code changes |
| Standard | 5,000 | 1,000 | 500 | 30 | ~1–3 min | Development, ablation studies |
| Full suite | 5,000 | 1,000 | 500 | 30 × 15 runs | ~22 min | Complete evaluation (all groups) |
| Large scale | 20,000 | 5,000 | 2,000 | 30 | ~15 min | Scalability testing |