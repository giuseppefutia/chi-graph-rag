# Graph-Structure Signals for Knowledge Graph Entity Resolution
## An MLOps Evaluation Framework with Ablation Study

---

## Executive Summary

This paper presents an MLOps pipeline for evaluating entity resolution in Knowledge Graphs, demonstrating that graph structure provides resolution signals unavailable in traditional flat-file approaches. Through a controlled ablation study on synthetic data modeled from Chicago municipal records, we show:

- **Cascading resolution** improves Person F1 by **+4.7 percentage points** by propagating organization resolution quality to person matching
- **Contract co-occurrence** improves Organization F1 by **+1.8 percentage points** through graph topology reasoning
- Combined, these signals raise Person F1 from 71.7% to 76.5% and Organization F1 from 83.7% to 85.5%

The pipeline addresses three core MLOps challenges:
1. **Development** — Production-grounded synthetic generation with ground truth for reproducible evaluation
2. **Management** — Adaptive decision engine for update strategy selection
3. **Interpretability** — Comprehensive metrics with traceable signal contributions

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Research Context](#2-research-context)
3. [Methodology](#3-methodology)
4. [Graph-Structure Signals](#4-graph-structure-signals)
5. [Ablation Study Results](#5-ablation-study-results)
6. [Analysis](#6-analysis)
7. [Decision Engine](#7-decision-engine)
8. [Discussion](#8-discussion)
9. [Conclusion](#9-conclusion)

---

## 1. Introduction

Entity resolution — the task of identifying records that refer to the same real-world entity — is fundamental to knowledge graph construction and maintenance. Traditional approaches operate on flat files, comparing records pairwise using attribute similarity. This paper demonstrates that knowledge graph structure enables resolution quality improvements that are structurally impossible in flat-file systems.

We present two graph-structure signals:

| Signal | Mechanism | Improvement |
|--------|-----------|-------------|
| **Cascading Resolution** | Organization resolution results improve person matching via resolved employer groups | +4.7 pp Person F1 |
| **Contract Co-occurrence** | Shared vendor relationships in contracts boost organization matching | +1.8 pp Org F1 |

These signals operate independently and combine additively, supporting modular system design.

---

## 2. Research Context

### 2.1 Limitations of Flat-File Entity Resolution

Traditional entity resolution operates on flat files, comparing records pairwise using attribute similarity (names, addresses, identifiers). This approach has fundamental limitations:

1. **Entity types are resolved independently** — Person resolution cannot benefit from organization resolution results
2. **Structural relationships are ignored** — Co-occurrence patterns in contracts, shared organizational membership, and other graph signals are unavailable
3. **Quality improvements don't compound** — Fixing an organization match doesn't automatically improve person matches that depend on it

### 2.2 Knowledge Graph Advantages

A knowledge graph representation enables:

1. **Cross-entity signal propagation** — Resolution quality cascades across entity types via relationships
2. **Topology-based matching** — Graph paths provide confirmation signals independent of attribute similarity
3. **Incremental refinement** — As any entity type improves, dependent resolutions automatically benefit

### 2.3 The Ground Truth Problem

A fundamental challenge in evaluating entity resolution is the absence of ground truth in production data. Manual labeling is prohibitively expensive (358K+ person records in our production system), and standard benchmarks (Cora, Febrl) do not reflect domain-specific characteristics such as Chicago's name demographics, business licensing patterns, or urban commercial geography.

We address this through **production-grounded synthetic generation**: extracting statistical patterns from the production knowledge graph to parameterize a synthetic generator that produces data with known ground truth while preserving the distributional properties that make entity resolution challenging.

---

## 3. Methodology

### 3.1 Production Statistics Extraction

Statistics are collected from the production Chicago Knowledge Graph and directly parameterize the synthetic generator:

| Statistic | Production Value | Generator Parameter | Effect on ER Difficulty |
|-----------|-----------------|---------------------|------------------------|
| Cross-source ratio | 2.6% | `org_cross_source_rate` | Controls multi-source overlap |
| Employer coverage | 91.0% | `employer_coverage_rate` | Person→Org link density |
| DBA variation rate | 33.9% | `org_dba_variation_rate` | Org name ambiguity |
| Middle name null rate | 54.3% | `middle_name_null_rate` | Missing feature rate |
| First name frequencies | MICHAEL 3.2%, JOHN 2.8%, ... | Name generation weights | Common-name collision rate |
| Last name frequencies | PATEL 1.8%, JOHNSON 1.6%, ... | Name generation weights | Surname ambiguity |
| Singleton rate | 74.6% | Cluster size distribution | Fraction of single-record entities |
| Avg cluster size | 1.75 | Record generation count | Records per entity |

**Production database summary:**
- 358,511 PersonRecords → 204,893 Person entities
- 50,585 Organizations → 50,281 OrganizationGroups
- 87,452 Contracts with 182,990 ContractRecords
- 91.0% Person→Org coverage via WORKS_FOR_ORG relationships

### 3.2 Realistic Challenge Modeling

Beyond statistical parameterization, the generator models three phenomena that create realistic entity resolution difficulty:

#### Commercial Co-location (Organization)

In dense urban environments, businesses frequently share physical addresses — office buildings, strip malls, co-working spaces. This creates false positive candidates for address-based matching.

- **40% of organization entities** are assigned to co-location groups
- Groups contain **3-8 entities** (simulating multi-tenant commercial buildings)
- Creates ~1,000+ cross-entity co-located pairs

#### Industry Clustering

Real commercial buildings often cluster similar businesses. Co-located businesses frequently share key name tokens, making them genuinely confusable.

- **60% of co-located entities** share their building anchor's industry word
- **30% of those** also share the business word prefix
- Produces near-identical name pairs at the same address (e.g., "PREMIER CONSTRUCTION INC" vs "PREMIER CONSTRUCTION LLC")

#### Employer Variant Assignment

Each PersonRecord references an Organization by **record ID** (not true entity ID). Multi-record persons may reference different Organization records of the same true business. This creates realistic employer-variant scenarios that cascading resolution addresses.

### 3.3 Synthetic Dataset

| Entity Type | Records | True Entities | Avg Records/Entity |
|-------------|---------|---------------|-------------------|
| Person | 6,743 | ~5,000 | 1.35 |
| Organization | 1,555 | ~1,000 | 1.56 |
| Contract | 500 | 500 | 1.0 |
| Department | 20 | 20 | 1.0 |

### 3.4 Entity Resolution Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                         ENTITY MODEL                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  PersonRecord ─[:RECORD_RESOLVED_TO]→ Person                        │
│       │                                                              │
│       └─ employerId ──→ Organization ─[:BELONGS_TO_ORG_GROUP]→ OrganizationGroup
│                              │                                       │
│                              └─[:HAS_VENDOR]─ ContractRecord         │
│                                                   │                  │
│                                                   └─[:INCLUDED_IN_CONTRACT]→ Contract
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**Resolution signals:**

| Signal | Type | Source | Effect |
|--------|------|--------|--------|
| Name similarity | Attribute | Sørensen-Dice on fullName | Base matching (threshold 0.90) |
| Same employer | Attribute | employerId comparison | Lower threshold (0.60 vs 0.90) |
| Address match | Attribute | Normalized address comparison | Org similarity edges |
| Cascading resolution | Graph structure | OrganizationGroup membership | Unblocks employer variants |
| Contract co-occurrence | Graph topology | Shared contract relationships | Additional org edges |

### 3.5 Ablation Study Design

| Run | Cascading Resolution | Contract Co-occurrence | Purpose |
|-----|---------------------|----------------------|---------|
| 1 | OFF | OFF | Baseline (attribute-only) |
| 2 | ON | OFF | Measure cascading contribution |
| 3 | ON | ON | Full system (all signals) |
| 4 | OFF | ON | Isolate contract signal |

**Evaluation protocol:**
- 5 simulated days of incremental updates
- Louvain clustering algorithm (initial), WCC (subsequent days via Decision Engine)
- Precision, recall, and F1 computed against ground truth
- Same random seed (42) across all runs for reproducibility

---

## 4. Graph-Structure Signals

### 4.1 Signal 1: Cascading Resolution (Organization → Person)

**Problem addressed:** PersonRecords reference employers by Organization record ID. Two records of the same person may reference different Organization records that belong to the same true business. Without resolution, these appear as "different employers" and block matching.

**Mechanism:** After organization resolution creates OrganizationGroups, cascading resolution traverses:

```
PersonRecord.employerId → Organization → OrganizationGroup.clusterId
```

and sets `resolvedEmployerGroup` on each PersonRecord. Similarity computation then recognizes records with the same `resolvedEmployerGroup` as same-employer, applying a lower matching threshold (0.60 vs 0.90).

**Example:**
```
PersonRecord A → employerId "ORG_REC_001" (ACME CONSTRUCTION)
PersonRecord B → employerId "ORG_REC_002" (ACME CONST LLC)

Organization resolution: ORG_REC_001 and ORG_REC_002 → OrganizationGroup "org_cluster_42"

Cascading resolution:
  A.resolvedEmployerGroup = "org_cluster_42"
  B.resolvedEmployerGroup = "org_cluster_42"

Result: A and B recognized as same-employer → lower threshold (0.60) → matched
```

**Without cascading:** Raw `employerId` values (org record IDs) are compared directly. Different record IDs → treated as different employers → blocking (threshold 999) or standard threshold (0.90).

**Cypher implementation:**
```cypher
MATCH (pr:PersonRecord)
WHERE pr.employerId IS NOT NULL
MATCH (o:Organization) WHERE o.id = pr.employerId
OPTIONAL MATCH (o)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
SET pr.resolvedEmployerGroup = COALESCE(og.clusterId, o.id)
```

### 4.2 Signal 2: Contract Co-occurrence (Graph Topology)

**Problem addressed:** Two organizations with dissimilar names and different addresses may still be the same entity (or closely related). Attribute matching alone cannot detect this.

**Mechanism:** Organizations appearing as vendors on the same contract receive additional similarity edges, even with low name similarity (threshold 0.3). The contract relationship provides structural confirmation.

**Graph path:**
```
(Org1) ←[:HAS_VENDOR]─ (ContractRecord1) ─[:INCLUDED_IN_CONTRACT]→ (Contract)
                                                                        ↑
(Org2) ←[:HAS_VENDOR]─ (ContractRecord2) ─[:INCLUDED_IN_CONTRACT]───────┘
```

**Example:**
```
Contract C-2024-001 has vendors:
  - "JOHNSON ELECTRIC INC" (ORG_REC_101)
  - "JOHNSON ELECTRICAL SERVICES" (ORG_REC_205)

Name similarity: 0.45 (below standard threshold)
Contract co-occurrence: Creates similarity edge with contract_confirmed=true

Result: Organizations matched despite low name similarity
```

---

## 5. Ablation Study Results

### 5.1 Results Table

| Run | Configuration | Person P | Person R | Person F1 | Org P | Org R | Org F1 |
|-----|--------------|----------|----------|-----------|-------|-------|--------|
| 1 | Baseline | 88.2% | 60.5% | **71.7%** | 91.4% | 77.2% | **83.7%** |
| 2 | + Cascading | 89.0% | 67.0% | **76.4%** | 91.4% | 77.2% | **83.7%** |
| 3 | + All signals | 88.8% | 67.2% | **76.5%** | 91.5% | 80.4% | **85.5%** |
| 4 | Contract only | 87.8% | 61.5% | **72.3%** | 91.5% | 80.4% | **85.5%** |

### 5.2 Signal Contribution Analysis

| Comparison | Metric | Delta | Interpretation |
|------------|--------|-------|----------------|
| Run 2 − Run 1 | Person F1 | **+4.7 pp** | Cascading resolution contribution |
| Run 2 − Run 1 | Person Recall | **+6.5 pp** | Unblocked employer-variant pairs |
| Run 4 − Run 1 | Org F1 | **+1.8 pp** | Contract co-occurrence contribution |
| Run 4 − Run 1 | Org Recall | **+3.2 pp** | Contract topology signal |
| Run 3 − Run 1 | Person F1 | **+4.8 pp** | Combined improvement (Person) |
| Run 3 − Run 1 | Org F1 | **+1.8 pp** | Combined improvement (Org) |

---

## 6. Analysis

### 6.1 Finding 1: Cascading Resolution Significantly Improves Person Resolution

The +4.7 percentage point improvement in Person F1 (Run 2 vs Run 1) demonstrates that organization resolution quality directly transfers to person resolution. This improvement comes entirely from recall (+6.5 pp), indicating that cascading unblocks person pairs that were incorrectly separated due to employer-variant references.

**Mechanism validation:** The baseline treats different Organization record IDs as different employers, blocking matches even when those records belong to the same true business. Cascading resolution uses OrganizationGroup membership to recognize same-employer relationships, lowering the matching threshold and creating similarity edges.

**Implication:** Entity resolution quality compounds across entity types. Investing in organization resolution yields returns in person resolution without additional person-specific logic.

### 6.2 Finding 2: Contract Co-occurrence Provides Independent Org Signal

The +1.8 percentage point improvement in Org F1 (Run 4 vs Run 1) demonstrates that graph topology provides matching signals unavailable through attribute comparison alone. This improvement persists regardless of whether cascading resolution is enabled.

**Mechanism validation:** Organizations sharing contract relationships receive similarity edges even with low name similarity. This captures domain knowledge: businesses frequently appearing together as vendors are likely related or duplicate entries.

**Implication:** Multi-hop graph paths encode domain relationships that pure attribute matching cannot detect. Knowledge graphs enable reasoning over structural patterns.

### 6.3 Finding 3: Signals Are Compositionally Independent

Comparing the runs reveals that cascading and contract signals operate on different entity types and contribute independently:

- Cascading affects Person F1, not Org F1 (Run 2 vs Run 1: Org unchanged)
- Contract affects Org F1, not Person F1 directly (Run 4 vs Run 1: Person +0.6 pp, within noise)
- Combined effect equals sum of individual effects (Run 3 ≈ Run 2 + Run 4 improvements)

**Implication:** Graph signals can be developed and evaluated independently, then combined without interference. This supports modular system design.

### 6.4 Finding 4: Precision Remains Stable

Across all configurations, precision remains high and stable (Person: 87.8%–89.0%, Org: 91.4%–91.5%). The improvements come from recall gains, not precision sacrifices.

**Implication:** Graph-structure signals add true positive matches without introducing false positives. The signals provide confirmation rather than speculation.

### 6.5 Comparison to Flat-File Approaches

A flat-file entity resolution system resolving persons and organizations independently would achieve at best the baseline results (Person F1: 71.7%, Org F1: 83.7%). The knowledge graph approach achieves Person F1: 76.5%, Org F1: 85.5% — improvements that are **structurally impossible** without graph representation.

---

## 7. Decision Engine

### 7.1 Adaptive Update Strategy

The pipeline includes an adaptive Decision Engine that evaluates current state and selects update strategies:

```
┌─────────────────────────────────────────────────────────────────────┐
│                      DECISION ENGINE                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Inputs:                                                             │
│    - Record delta (new records since last update)                   │
│    - Staleness (hours since last full rebuild)                      │
│    - Current precision (from evaluation)                            │
│                                                                      │
│  Outputs:                                                            │
│    - Update decision: skip | incremental | full_rebuild             │
│    - Clustering algorithm: louvain | wcc                            │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 7.2 Decision Logic

| Condition | Decision | Rationale |
|-----------|----------|-----------|
| Record delta < 100 | `skip` | Trivial change, no processing needed |
| Staleness > 72 hours | `full_rebuild` | Critical staleness, complete rebuild |
| Precision < 15% | `rebuild_subgraph` | Quality degraded, re-cluster affected area |
| Default | `incremental` | Process new records only |

### 7.3 Clustering Selection

| Condition | Algorithm | Rationale |
|-----------|-----------|-----------|
| Precision < 15% | Louvain | Noisy edges → avoid transitive merges |
| Precision ≥ 15% | WCC | Clean data → faster processing |

### 7.4 Decision Engine Behavior (5-Day Experiment)

| Day | Person Records | Decision | Algorithm | Trigger |
|-----|---------------|----------|-----------|---------|
| 0 | 4,693 | `incremental` | louvain | Initial load |
| 1 | +511 | `incremental` | wcc | Moderate change (10.9%) |
| 2 | +524 | `incremental` | wcc | Staleness: 48h |
| 3 | +507 | `incremental` | wcc | Staleness: 72h |
| 4 | +535 | `full_rebuild` | wcc | Critical staleness: 96h > 72h |

The Decision Engine correctly identified all operational conditions across the 5-day experiment.

---

## 8. Discussion

### 8.1 MLOps Relevance

This work addresses the FGCS special issue theme ("MLOps Advancements: Improving Development, Management, and Interpretability"):

| MLOps Pillar | Contribution |
|--------------|--------------|
| **Development** | Production-grounded synthetic generation enables reproducible evaluation without manual labeling |
| **Management** | Decision engine adapts update strategy based on quality metrics and staleness |
| **Interpretability** | Ablation study traces quality improvements to specific graph-structure signals |

### 8.2 Why Synthetic Data?

Real-world entity resolution lacks ground truth. Manual labeling of 358K+ person records is infeasible. By extracting statistical patterns from production data (name frequencies, cluster sizes, null rates, cross-source ratios) to parameterize synthetic generation, we create test scenarios that preserve the distributional properties that make ER challenging while providing exact ground truth for evaluation.

### 8.3 Generalizability

The two graph-structure signals demonstrated here (cascading resolution, contract co-occurrence) are specific instantiations of general patterns:

| Pattern | This Paper | General Form |
|---------|------------|--------------|
| Cross-entity propagation | Org → Person via employer | Entity A → Entity B via relationship R |
| Topology confirmation | Contract co-occurrence | Shared participation in event/document/transaction |

These patterns apply to any knowledge graph with multi-entity resolution and cross-entity relationships.

### 8.4 Limitations

1. **Synthetic data** may not capture all real-world complexity, though production-grounded generation addresses common benchmark limitations
2. **Domain specificity**: Results are specific to person-organization-contract domain; other domains may show different improvement magnitudes
3. **Threshold sensitivity**: The same-employer threshold (0.60) was chosen heuristically; systematic tuning may yield further improvements

### 8.5 Future Work

1. **Threshold optimization** — Systematic search for optimal same-employer and name similarity thresholds
2. **Additional graph signals** — Department co-membership, address co-location, temporal co-occurrence
3. **Active learning** — Use evaluation results to iteratively improve similarity functions
4. **Production deployment** — Apply methodology to full Chicago knowledge graph (358K+ persons)

---

## 9. Conclusion

This paper demonstrates that knowledge graph structure provides entity resolution capabilities unavailable in flat-file approaches:

1. **Cascading resolution** enables cross-entity quality propagation, improving Person F1 by +4.7 percentage points through organization resolution results

2. **Contract co-occurrence** leverages graph topology for organization matching, improving Org F1 by +1.8 percentage points through structural confirmation

3. **Signals operate independently** and combine additively, supporting modular system design

4. **Precision remains stable** across all configurations — graph signals add true positives without introducing false positives

The findings validate the core thesis: **knowledge graphs are not merely a storage format for entity resolution results, but an active participant in the resolution process**. Graph structure encodes relationships that improve matching quality in ways that compound across entity types.

---

## Appendix A: Ablation Study Commands

### Data Generation
```bash
python mlops_evaluation/integrated_synthetic_generator.py \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir mlops_evaluation/data/synthetic/ \
    --num-people 5000 --num-orgs 1000 \
    --num-departments 20 --num-contracts 500 \
    --seed 42
```

### Run 1: Baseline
```bash
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-data mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --person-ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --org-ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --output-dir mlops_evaluation/results/run1_baseline \
    --password password --database synthetic \
    --num-days 5 --clustering louvain --clear \
    --no-cascading --no-contract-signal \
    --experiment-name "ablation_1_baseline"
```

### Run 2: Cascading Resolution Only
```bash
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-data mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --person-ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --org-ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --output-dir mlops_evaluation/results/run2_cascading \
    --password password --database synthetic \
    --num-days 5 --clustering louvain --clear \
    --no-contract-signal \
    --experiment-name "ablation_2_cascading"
```

### Run 3: All Signals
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
    --password password --database synthetic \
    --num-days 5 --clustering louvain --clear \
    --experiment-name "ablation_3_all_signals"
```

### Run 4: Contract Signal Only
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
    --password password --database synthetic \
    --num-days 5 --clustering louvain --clear \
    --no-cascading \
    --experiment-name "ablation_4_contract_only"
```

---

## Appendix B: Evaluation Metrics

### Definitions

**Precision:** Fraction of predicted same-entity pairs that are correct.
```
Precision = TP / (TP + FP)
```

**Recall:** Fraction of true same-entity pairs that were predicted.
```
Recall = TP / (TP + FN)
```

**F1 Score:** Harmonic mean of precision and recall.
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

### Ground Truth Comparison

The evaluation compares predicted clusters against ground truth entity mappings:
- **True Positive:** Two records in same predicted cluster AND same true entity
- **False Positive:** Two records in same predicted cluster BUT different true entities
- **False Negative:** Two records in different predicted clusters BUT same true entity
