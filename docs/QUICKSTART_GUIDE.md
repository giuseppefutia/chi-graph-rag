# Knowledge Graph Entity Resolution: Quick Start Guide
## Step-by-Step Tutorial from Zero to Results

---

## Overview

This guide walks you through the complete pipeline from a fresh start to ablation study results. Follow the steps in order.

**Time required:** ~15 minutes for medium-scale test (5,000 people, 1,000 orgs)

**Prerequisites:**
- Neo4j 5.x running with GDS plugin and APOC
- Python 3.10+
- Required packages: `pip install neo4j pandas numpy`

---

## Step 1: Collect Production Statistics (Optional)

If you have a production knowledge graph, extract statistics to parameterize synthetic generation:

```bash
python mlops_evaluation/graph_diagnostics.py \
    --uri bolt://localhost:7687 \
    --user neo4j \
    --password <your_password> \
    --database chicago \
    --output mlops_evaluation/diagnostics/graph_diagnostics.json
```

**Output:** `graph_diagnostics.json` containing name frequencies, cluster sizes, null rates.

**Skip this step** if you don't have production data — the generator has sensible defaults.

---

## Step 2: Generate Synthetic Data with Ground Truth

Generate test data with known entity mappings for evaluation:

```bash
python mlops_evaluation/integrated_synthetic_generator.py \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir mlops_evaluation/data/synthetic/ \
    --num-people 5000 \
    --num-orgs 1000 \
    --num-departments 20 \
    --num-contracts 500 \
    --seed 42
```

**Expected output:**
```
======================================================================
GENERATION COMPLETE
  Departments: 20
  Organizations: 1000 entities, ~1,555 records
  Contracts: 500 contracts, ~1,000 records
  People: 5000 entities, ~6,743 records
  Employer variants: ~800/1200 multi-record persons got different org record IDs
======================================================================
```

**Files created:**
- `synthetic_person_records.csv` — PersonRecords with name variants
- `synthetic_org_records.csv` — Organizations with name/address variants
- `person_ground_truth.json` — True person→record mappings
- `org_ground_truth.json` — True org→record mappings
- `synthetic_departments.csv` — Department entities
- `synthetic_contracts.csv` — Contract entities
- `synthetic_contract_records.csv` — Contract-vendor links
- `person_department_assignments.csv` — Person-department links

---

## Step 3: Run Ablation Study (4 Experiments)

The ablation study isolates the contribution of each graph-structure signal.

### Run 1: Baseline (No Graph Signals)

```bash
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-data mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --person-ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --org-ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --output-dir mlops_evaluation/results/run1_baseline \
    --password <your_password> \
    --database synthetic \
    --num-days 5 \
    --clustering louvain \
    --clear \
    --no-cascading \
    --no-contract-signal \
    --experiment-name "ablation_1_baseline"
```

**Expected results:**
```
Person F1: ~71.7%
Org F1: ~83.7%
```

---

### Run 2: Cascading Resolution Only

```bash
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-data mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --person-ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --org-ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --output-dir mlops_evaluation/results/run2_cascading \
    --password <your_password> \
    --database synthetic \
    --num-days 5 \
    --clustering louvain \
    --clear \
    --no-contract-signal \
    --experiment-name "ablation_2_cascading"
```

**Expected results:**
```
Person F1: ~76.4%  (+4.7 pp from cascading)
Org F1: ~83.7%     (unchanged)
```

---

### Run 3: All Signals (Cascading + Contract Co-occurrence)

```bash
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-data mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --person-ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --org-ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --department-data mlops_evaluation/data/synthetic/synthetic_departments.csv \
    --contract-data mlops_evaluation/data/synthetic/synthetic_contracts.csv \
    --contract-records-data mlops_evaluation/data/synthetic/synthetic_contract_records.csv \
    --person-dept-data mlops_evaluation/data/synthetic/person_department_assignments.csv \
    --output-dir mlops_evaluation/results/run3_all_signals \
    --password <your_password> \
    --database synthetic \
    --num-days 5 \
    --clustering louvain \
    --clear \
    --experiment-name "ablation_3_all_signals"
```

**Expected results:**
```
Person F1: ~76.5%  (+4.8 pp total)
Org F1: ~85.5%     (+1.8 pp from contracts)
```

---

### Run 4: Contract Signal Only (No Cascading)

```bash
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-data mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --person-ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --org-ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --department-data mlops_evaluation/data/synthetic/synthetic_departments.csv \
    --contract-data mlops_evaluation/data/synthetic/synthetic_contracts.csv \
    --contract-records-data mlops_evaluation/data/synthetic/synthetic_contract_records.csv \
    --person-dept-data mlops_evaluation/data/synthetic/person_department_assignments.csv \
    --output-dir mlops_evaluation/results/run4_contract_only \
    --password <your_password> \
    --database synthetic \
    --num-days 5 \
    --clustering louvain \
    --clear \
    --no-cascading \
    --experiment-name "ablation_4_contract_only"
```

**Expected results:**
```
Person F1: ~72.3%  (+0.6 pp, within noise)
Org F1: ~85.5%     (+1.8 pp from contracts)
```

---

## Step 4: Compile Results

After all 4 runs, compile the ablation table:

| Run | Configuration | Person F1 | Org F1 | Person Δ | Org Δ |
|-----|--------------|-----------|--------|----------|-------|
| 1 | Baseline | 71.7% | 83.7% | — | — |
| 2 | + Cascading | 76.4% | 83.7% | **+4.7 pp** | — |
| 3 | + All signals | 76.5% | 85.5% | +4.8 pp | **+1.8 pp** |
| 4 | Contract only | 72.3% | 85.5% | +0.6 pp | **+1.8 pp** |

**Key findings:**
- **Cascading resolution:** +4.7 pp Person F1 (Run 2 − Run 1)
- **Contract co-occurrence:** +1.8 pp Org F1 (Run 4 − Run 1)
- **Signals are independent:** Each contributes to its target entity type

---

## Step 5: View Detailed Reports (Optional)

Each run produces a JSON report with per-day metrics:

```bash
# View the latest report
cat mlops_evaluation/results/run3_all_signals/integrated_report_*.json | python -m json.tool | head -100
```

Key sections:
- `person_quality` — Final person P/R/F1
- `org_quality` — Final org P/R/F1
- `daily_results` — Per-day decision engine output and metrics

---

## Quick Validation (Single Run)

For a quick check that everything works, run a minimal test:

```bash
# Generate small dataset
python mlops_evaluation/integrated_synthetic_generator.py \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir mlops_evaluation/data/synthetic/ \
    --num-people 500 \
    --num-orgs 200 \
    --seed 42

# Run single experiment
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-data mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --person-ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --org-ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --output-dir mlops_evaluation/results/quick_test \
    --password <your_password> \
    --database synthetic \
    --num-days 3 \
    --clustering louvain \
    --clear \
    --experiment-name "quick_test"
```

**Runtime:** ~30 seconds

---

## Troubleshooting

### "Neo4j connection failed"

```bash
# Check Neo4j is running
curl -s http://localhost:7474 | head -1

# Verify credentials
cypher-shell -u neo4j -p <your_password> -d synthetic "RETURN 1"
```

### "GDS plugin not found"

Ensure GDS is installed:
```cypher
CALL gds.version()
```

If missing, download from Neo4j Graph Data Science and restart Neo4j.

### "Cascading resolution: resolved employer groups for 0"

Orgs must be imported and clustered before persons. Check that `--org-data` is provided and org clustering completed.

### Results don't match expected values

- Verify same `--seed 42` was used for generation
- Ensure `--clear` flag is set to reset database between runs
- Check that all data files exist in `mlops_evaluation/data/synthetic/`

---

## Test Size Options

| Scale | People | Orgs | Contracts | Runtime | Command Modification |
|-------|--------|------|-----------|---------|---------------------|
| Quick | 500 | 200 | — | ~30s | `--num-people 500 --num-orgs 200` |
| Medium | 5,000 | 1,000 | 500 | ~2m | (default in guide) |
| Large | 20,000 | 5,000 | 2,000 | ~15m | `--num-people 20000 --num-orgs 5000 --num-contracts 2000` |

---

## Next Steps

After completing the ablation study:

1. **Read the Research Report** (`RESEARCH_REPORT.md`) for analysis and findings
2. **Consult Technical Reference** (`TECHNICAL_REFERENCE.md`) for flag details and troubleshooting
3. **Experiment with parameters:**
   - Try different `--person-threshold` values (0.85, 0.90, 0.95)
   - Compare `--clustering louvain` vs `--clustering wcc`
   - Increase `--num-days` to see longer-term quality trends

---

## File Checklist

After completing all steps, you should have:

```
mlops_evaluation/
├── diagnostics/
│   └── graph_diagnostics.json          ✓ Step 1
├── data/synthetic/
│   ├── synthetic_person_records.csv    ✓ Step 2
│   ├── synthetic_org_records.csv       ✓ Step 2
│   ├── person_ground_truth.json        ✓ Step 2
│   ├── org_ground_truth.json           ✓ Step 2
│   ├── synthetic_departments.csv       ✓ Step 2
│   ├── synthetic_contracts.csv         ✓ Step 2
│   ├── synthetic_contract_records.csv  ✓ Step 2
│   └── person_department_assignments.csv ✓ Step 2
└── results/
    ├── run1_baseline/                  ✓ Step 3
    ├── run2_cascading/                 ✓ Step 3
    ├── run3_all_signals/               ✓ Step 3
    └── run4_contract_only/             ✓ Step 3
```
