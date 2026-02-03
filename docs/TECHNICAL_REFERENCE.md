# Knowledge Graph Entity Resolution: Technical Reference
## Operational Guide for Reproducibility

---

## 1. System Architecture

### Entity Model

```
PersonRecord ─[:RECORD_RESOLVED_TO]→ Person
     │
     └─ employerId ──→ Organization ─[:BELONGS_TO_ORG_GROUP]→ OrganizationGroup
                            │
                            └─[:HAS_VENDOR]─ ContractRecord ─[:INCLUDED_IN_CONTRACT]→ Contract
```

### File Structure

| File | Purpose |
|------|---------|
| `batch_people.py` | PersonRecord import, similarity, clustering, cascading resolution |
| `batch_orgs.py` | Organization import, address matching, contract co-occurrence |
| `synthetic_importer.py` | Multi-entity import orchestration |
| `experiment_runner_integrated.py` | Experiment execution, evaluation, decision engine |
| `integrated_synthetic_generator.py` | Synthetic data generation with ground truth |
| `evaluation_metrics.py` | Precision, recall, F1 calculation |
| `graph_diagnostics.py` | Production statistics extraction |

---

## 2. Pipeline Execution Order

### Basic Mode (Cascading Resolution Only)

```
1. Import Organizations
2. Create address-based similarity edges
3. Cluster Organizations → OrganizationGroups
4. Import PersonRecords
5. [If cascading enabled] Resolve employer groups via OrganizationGroup
6. Create person similarity edges (employer-aware thresholds)
7. Cluster PersonRecords → Person entities
8. Create cross-entity links (WORKS_FOR_ORG)
```

### Extended Mode (+ Contract Co-occurrence)

```
1. Import Departments
2. Import Organizations → Cluster to OrganizationGroups
3. Import Contracts
4. Import ContractRecords → Create vendor relationships
5. [If contract signal enabled] Create contract co-occurrence edges → Re-cluster orgs
6. Import PersonRecords
7. [If cascading enabled] Resolve employer groups via OrganizationGroup
8. Create person similarity edges → Cluster to Person entities
9. Create person-department links
10. Create cross-entity links
```

**Critical timing:** Cascading resolution must run AFTER PersonRecords are imported but BEFORE similarity computation.

---

## 3. Configuration Flags

### Graph Signal Flags

| Flag | Default | Effect |
|------|---------|--------|
| `--no-cascading` | OFF (cascading enabled) | Disables cascading resolution; raw employerId used |
| `--no-contract-signal` | OFF (contract enabled) | Disables contract co-occurrence edges |

### Experiment Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--clustering` | `louvain` | Algorithm: `louvain`, `wcc`, or `adaptive` |
| `--num-days` | `30` | Number of incremental update days |
| `--person-threshold` | `0.90` | Sørensen-Dice threshold for person similarity |
| `--same-employer-threshold` | `0.60` | Lower threshold when same employer confirmed |
| `--clear` | OFF | Clear database before running |
| `--strategy` | `incremental` | Update strategy: `incremental`, `full_rebuild`, `adaptive` |

---

## 4. Command Reference

### Step 1: Production Diagnostics (Optional)

```bash
python mlops_evaluation/graph_diagnostics.py \
    --uri bolt://localhost:7687 \
    --user neo4j \
    --password <password> \
    --database chicago \
    --output mlops_evaluation/diagnostics/graph_diagnostics.json
```

### Step 2: Generate Synthetic Data

**Basic (persons + orgs only):**
```bash
python mlops_evaluation/integrated_synthetic_generator.py \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir mlops_evaluation/data/synthetic/ \
    --num-people 5000 \
    --num-orgs 1000 \
    --seed 42
```

**Extended (+ departments, contracts):**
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

### Step 3: Run Experiment

**Baseline (no graph signals):**
```bash
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-data mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --person-ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --org-ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --output-dir mlops_evaluation/results/baseline \
    --password <password> --database synthetic \
    --num-days 5 --clustering louvain --clear \
    --no-cascading --no-contract-signal \
    --experiment-name "baseline"
```

**Cascading resolution only:**
```bash
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-data mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --person-ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --org-ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --output-dir mlops_evaluation/results/cascading \
    --password <password> --database synthetic \
    --num-days 5 --clustering louvain --clear \
    --no-contract-signal \
    --experiment-name "cascading_only"
```

**All signals (cascading + contract):**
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
    --output-dir mlops_evaluation/results/all_signals \
    --password <password> --database synthetic \
    --num-days 5 --clustering louvain --clear \
    --experiment-name "all_signals"
```

### Step 4: Standalone Evaluation (Optional)

```bash
# Person evaluation
python mlops_evaluation/evaluation_metrics.py \
    --ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --database synthetic \
    --password <password> \
    --entity-type person

# Organization evaluation
python mlops_evaluation/evaluation_metrics.py \
    --ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --database synthetic \
    --password <password> \
    --entity-type organization
```

---

## 5. Output Files

### Generated Data Files

| File | Description |
|------|-------------|
| `synthetic_person_records.csv` | PersonRecords with name variants, employer references |
| `synthetic_org_records.csv` | Organizations with name/address variants |
| `person_ground_truth.json` | True person entities and record mappings |
| `org_ground_truth.json` | True org entities and record mappings |
| `synthetic_departments.csv` | Department entities (extended mode) |
| `synthetic_contracts.csv` | Contract entities (extended mode) |
| `synthetic_contract_records.csv` | Contract-vendor relationships (extended mode) |
| `person_department_assignments.csv` | Person-department links (extended mode) |

### Experiment Output Files

| File | Contents |
|------|----------|
| `integrated_report_<name>_<timestamp>.json` | Full experiment report with daily metrics |
| `experiment_metrics.csv` | Tabular metrics for analysis |
| `./reports/report_<Importer>_<timestamp>.json` | Step-level timing and memory |

---

## 6. Cascading Resolution: Implementation Details

### Mechanism

Without cascading, PersonRecords compare raw `employerId` values (Organization record IDs):
- Two records referencing different org records → different `employerId` → blocking

With cascading, `resolve_employer_groups()` sets:
```
PersonRecord.resolvedEmployerGroup = OrganizationGroup.clusterId
```

Similarity queries use:
```cypher
COALESCE(p.resolvedEmployerGroup, p.employerId) as emp
```

Two records with different `employerId` but same `resolvedEmployerGroup` → same-employer threshold (0.60).

### Cypher Query

```cypher
MATCH (pr:PersonRecord)
WHERE pr.employerId IS NOT NULL
MATCH (o:Organization) WHERE o.id = pr.employerId
OPTIONAL MATCH (o)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
SET pr.resolvedEmployerGroup = COALESCE(og.clusterId, o.id)
```

---

## 7. Contract Co-occurrence: Implementation Details

### Mechanism

Organizations sharing vendors on the same contract receive similarity edges:

```cypher
MATCH (o1:Organization)<-[:HAS_VENDOR]-(cr1:ContractRecord)
      -[:INCLUDED_IN_CONTRACT]->(c:Contract)
MATCH (o2:Organization)<-[:HAS_VENDOR]-(cr2:ContractRecord)
      -[:INCLUDED_IN_CONTRACT]->(c)
WHERE id(o1) < id(o2)
WITH o1, o2, count(DISTINCT c) as shared_contracts,
     apoc.text.sorensenDiceSimilarity(o1.normalizedName, o2.normalizedName) as name_sim
WHERE name_sim > 0.3
MERGE (o1)-[s:SIMILARITY]->(o2)
SET s.score = name_sim, s.contract_confirmed = true
```

---

## 8. Decision Engine Logic

### Update Strategy Selection

| Condition | Decision | Action |
|-----------|----------|--------|
| Record delta < 100 | `skip` | No processing |
| Staleness > 72 hours | `full_rebuild` | Complete rebuild |
| Precision < 15% | `rebuild_subgraph` | Re-cluster affected area |
| Default | `incremental` | Process new records only |

### Clustering Algorithm Selection

| Condition | Algorithm | Reason |
|-----------|-----------|--------|
| Precision < 15% | Louvain | Noisy edges → avoid transitive merges |
| Precision ≥ 15% | WCC | Clean data → faster processing |

---

## 9. Troubleshooting

### "Cascading resolution: resolved employer groups for 0 PersonRecords"

**Cause:** No OrganizationGroup nodes exist when cascading runs.

**Fix:** Ensure organizations are imported and clustered before persons. Verify `--org-data` is provided.

### "Contract co-occurrence: created 0 additional similarity edges"

**Cause:** No organization pairs share contracts, or name similarity below 0.3 threshold.

**Fix:** Verify contract data was generated with `--num-contracts`. Check ContractRecords link to Organizations.

### Person F1 unchanged between baseline and cascading runs

**Cause:** All PersonRecords of each person reference the same Organization record (no employer variants).

**Fix:** Regenerate data. Check logs for "Employer variants: X/Y multi-record persons got different org record IDs".

### Cross-entity accuracy = 0.0000

**Cause:** WORKS_FOR_ORG link query not matching org record IDs.

**Fix:** Ensure cross-entity link query matches on both `o.id` and `o.trueEntityId`.

---

## 10. Test Size Guidelines

| Scale | People | Orgs | Contracts | Runtime | Use Case |
|-------|--------|------|-----------|---------|----------|
| Small | 500 | 200 | 100 | ~30 sec | Quick validation |
| Medium | 5,000 | 1,000 | 500 | ~2 min | Development testing |
| Large | 20,000 | 5,000 | 2,000 | ~15 min | Full evaluation |
| Production | 400,000 | 140,000 | 40,000 | ~hours | Real deployment |

---

## 11. Requirements

- **Neo4j:** 5.x with GDS plugin and APOC
- **Python:** 3.10+
- **Dependencies:** neo4j, pandas, numpy

### Neo4j Indexes Required

```cypher
CREATE INDEX IF NOT EXISTS FOR (n:PersonRecord) ON (n.id);
CREATE INDEX IF NOT EXISTS FOR (n:Organization) ON (n.id);
CREATE INDEX IF NOT EXISTS FOR (n:Organization) ON (n.trueEntityId);
CREATE FULLTEXT INDEX person_record_fullName IF NOT EXISTS 
  FOR (n:PersonRecord) ON EACH [n.fullName];
```
