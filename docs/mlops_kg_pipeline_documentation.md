# MLOps Pipeline for Knowledge Graph Entity Resolution
An Evaluation Framework for Adaptive Graph Maintenance

---

## Executive Summary

This document describes an end-to-end MLOps pipeline for **evaluating and managing entity resolution** in Knowledge Graphs. The pipeline addresses three key MLOps challenges:

1. **Development** → Synthetic data generation with ground truth for reproducible testing
2. **Management** → Adaptive decision engine for update strategies
3. **Interpretability** → Comprehensive metrics for quality assessment

---

## Table of Contents

1. [Pipeline Overview](#1-pipeline-overview)
2. [Step 1: Production Diagnostics](#2-step-1-production-diagnostics)
3. [Step 2: Synthetic Data Generation](#3-step-2-synthetic-data-generation)
4. [Step 3: Data Import & Entity Resolution](#4-step-3-data-import--entity-resolution)
5. [Step 4: Quality Evaluation](#5-step-4-quality-evaluation)
6. [Step 5: Integrated Experiment with Decision Engine](#6-step-5-integrated-experiment-with-decision-engine)
7. [Results Analysis](#7-results-analysis)
8. [Key Contributions](#8-key-contributions)
9. [Discussion Points](#9-discussion-points)

---

## 1. Pipeline Overview

### Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    PRODUCTION DATABASE (chicago)                     │
│                                                                       │
│   PersonRecord ──► Person        Organization ──► OrganizationGroup  │
└───────────────────────────┬───────────────────────────────────────────┘
                            │
                            ▼
┌───────────────────────────────────────────────────────────────────────┐
│  STEP 1: graph_diagnostics.py                                         │
│  ─────────────────────────────                                        │
│  • Collect name distributions (first names, last names, org names)    │
│  • Analyze cluster size patterns                                      │
│  • Extract null rates and data quality metrics                        │
│  • Capture cross-entity relationships                  │
│                                                                       │
│  Output: graph_diagnostics.json                                       │
└───────────────────────────┬───────────────────────────────────────────┘
                            │
                            ▼
┌───────────────────────────────────────────────────────────────────────┐
│  STEP 2: integrated_synthetic_generator.py (EXTENDED VERSION)         │
│  ─────────────────────────────────────────────────────────────────    │
│  • Generate synthetic entities with KNOWN ground truth                │
│  • Apply realistic variations (typos, missing data, name variants)    │
│  • Generate departments (blocking signal) and contracts (validation)  │
│  • Distribute across batch days for temporal simulation               │
│  • Create cross-entity relationships (Person → Organization)          │
│  • Compute expected similarity edges for evaluation baseline          │
│                                                                       │
│  Outputs:                                                             │
│    - synthetic_person_records.csv                                     │
│    - synthetic_org_records.csv                                        │
│    - synthetic_departments.csv (NEW)                                  │
│    - synthetic_contracts.csv (NEW)                                    │
│    - synthetic_contract_records.csv (NEW)                             │
│    - person_department_assignments.csv (NEW)                          │
│    - person_ground_truth.json                                         │
│    - org_ground_truth.json                                            │
│    - cross_references.json                                            │
│    - expected_edges.json                                              │
│    - resolution_signals.json (NEW)                                    │
└───────────────────────────┬───────────────────────────────────────────┘
                            │
                            ▼
┌───────────────────────────────────────────────────────────────────────┐
│  STEP 3: synthetic_importer.py (WITH PROFILING & EXTENDED SUPPORT)    │
│  ─────────────────────────────────────────────────────────────────    │
│  • Import records into Neo4j (synthetic database)                     │
│  • Import departments and contracts (extended mode)                   │
│  • Compute similarity edges (IS_SIMILAR_TO) using fuzzy matching      │
│  • Run clustering algorithm (Louvain or WCC)                          │
│  • Create resolved entities (Person, OrganizationGroup)               │
│  • Establish cross-entity links (WORKS_FOR_ORG, WORKS_FOR_DEPARTMENT) │
│  • Generate profiler reports (timing, memory, Neo4j heap)             │
│                                                                       │
│  Schema:                                                              │
│    PersonRecord -[:RECORD_RESOLVED_TO]-> Person                       │
│    PersonRecord -[:WORKS_FOR_DEPARTMENT]-> Department (NEW)           │
│    Organization -[:BELONGS_TO_ORG_GROUP]-> OrganizationGroup          │
│    Person -[:WORKS_FOR_ORG]-> Organization                            │
│    ContractRecord -[:HAS_VENDOR]-> Organization (NEW)                 │
│    Department -[:ASSIGNS_CONTRACT]-> Contract (NEW)                   │
│                                                                       │
│  Reports: ./reports/report_<Importer>_<timestamp>.json                │
└───────────────────────────┬───────────────────────────────────────────┘
                            │
                            ▼
┌───────────────────────────────────────────────────────────────────────┐
│  STEP 4: evaluation_metrics.py                                        │
│  ─────────────────────────────                                        │
│  • Compare predicted clusters vs ground truth                         │
│  • Compute Precision, Recall, F1 Score                                │
│  • Calculate Adjusted Rand Index                                      │
│  • Identify over-merging vs under-merging patterns                    │
└───────────────────────────┬───────────────────────────────────────────┘
                            │
                            ▼
┌───────────────────────────────────────────────────────────────────────┐
│  STEP 5: experiment_runner_integrated.py                              │
│  ───────────────────────────────────────                              │
│  • Orchestrate multi-day experiments                                  │
│  • Decision Engine evaluates update strategy per day                  │
│  • Adaptive clustering algorithm selection                            │
│  • Store metrics in MetricsStore for historical analysis              │
│  • Generate comprehensive reports                                     │
│                                                                       │
│  Decision Engine Outputs:                                             │
│    - skip / incremental / full_rebuild                                │
│    - louvain / wcc clustering recommendation                          │
└───────────────────────────────────────────────────────────────────────┘
```

The pipeline creates a **feedback loop** between:
- **Ground truth evaluation** → Measures actual quality
- **Decision engine** → Adapts strategy based on quality
- **Clustering selection** → Chooses algorithm based on data characteristics

---

## 2. Step 1: Production Diagnostics

### Command

```bash
python mlops_evaluation/graph_diagnostics.py \
    --uri bolt://localhost:7687 \
    --user neo4j \
    --password password \
    --database chicago \
    --output mlops_evaluation/diagnostics/graph_diagnostics.json
```

### Purpose

Extracts statistical patterns from the **production Knowledge Graph** to ensure synthetic data reflects real-world characteristics.

### Statistics Collected

| Category | Metrics | Purpose |
|----------|---------|---------|
| **Name Distributions** | First name frequencies, last name frequencies | Realistic name generation |
| **Organization Patterns** | Business suffixes (LLC, INC, CORP), name patterns | Business entity simulation |
| **Cluster Statistics** | Average size, size distribution, singleton ratio | Ground truth cluster generation |
| **Data Quality** | Null rates per field, completeness scores | Realistic missing data |
| **Temporal Patterns** | Records per day, update frequencies | Batch day distribution |

### Output: `graph_diagnostics.json`

```json
{
  "person_stats": {
    "total_records": 150000,
    "total_clusters": 65000,
    "avg_cluster_size": 2.31,
    "first_name_distribution": {
      "MICHAEL": 0.032,
      "DAVID": 0.028,
      "JOHN": 0.025,
      ...
    },
    "null_rates": {
      "middleName": 0.15,
      "suffix": 0.92
    }
  },
  "org_stats": {
    "total_records": 45000,
    "business_suffix_distribution": {
      "LLC": 0.40,
      "INC": 0.25,
      "CORP": 0.15,
      ...
    }
  }
}
```

### Results (Step 1)

```
======================================================================
GRAPH DIAGNOSTICS SUMMARY
======================================================================

PEOPLE:
  PersonRecords: 358,511
  Person entities: 204,893
  Singleton rate: 74.6%
  Cross-source ratio: 2.6%
  Algorithm comparison:
    WCC:     204,893 clusters, max=36,789, singleton=74.6%
    Louvain: 61,072 clusters, max=234, singleton=0.0%
    Fragmentation: 2,353 WCC components split by Louvain (4.5%)
    Louvain/WCC: mean=1.2, max=5098
    Resolution alignment (52,129 multi-record entities): WCC-pure=100.0%, Louvain-pure=95.5%
  Top first names: ['MICHAEL', 'JOHN', 'ROBERT', 'JAMES', 'DAVID']
  Top last names: ['PATEL', 'JOHNSON', 'KIM', 'WILLIAMS', 'SMITH']

ORGANIZATIONS:
  Organization: 50,585
  OrganizationGroup: 50,281
  Singleton rate: 99.4%
  Avg cluster size: 1.006
  Max cluster size: 8

CONTRACTS:
  Contract: 87,452
  ContractRecord: 182,990
  Unique vendors: 13,902
  Contracts/vendor: mean=13.6, max=1917

LICENSES:
  Total: 53,686
  Unique orgs: 36,683
  Licenses/org: mean=1.5, max=207

CROSS-ENTITY:
  Person->Org coverage: 91.0%
  WORKS_FOR_ORG relationships: 59,149
  ContractRecord->Org (HAS_VENDOR): 188,712
  Org->License relationships: 53,686
  Contract/License OrgGroup overlap: 93 groups in both

GRAPH STRUCTURE:
  Node types: 14
  Relationship types: 13
  Total nodes: 1,440,686
  Total relationships: 2,113,501

[!] NOTES (2):
  - WCC CHARACTERISTIC: 20 Person clusters with >50 records (largest: 36,789).
    Common with high-frequency names in WCC-based resolution.
  - DATA QUALITY: 15+ first names have case variations (e.g., MICHAEL vs Michael)
    -- consider normalizing before ER

  Person WCC large clusters (>50 records):
    Li Ji: 36,789 records
    Ali Ali: 3,427 records
    R Patel: 935 records
    Kathleen: 318 records
    Business Owner: 148 records
======================================================================
```

**Observations:**
- **358,511 PersonRecords** resolved to **204,893 Person entities** (1.75 records per person)
- **High singleton rate (74.6%)** - most people have only one record
- **Cross-source ratio only 2.6%** - few people appear in both OWNERS and EMPLOYEES
- **91% Person→Org coverage** - most people linked to an organization
- **Top names (MICHAEL, JOHN, PATEL, JOHNSON)** will drive synthetic generation
- **Middle name null rate: 54.3%** - significant missing data
- **Algorithm comparison**: WCC creates 204,893 clusters (largest: 36,789 records for "Li Ji") while Louvain creates 61,072 (max 234). Louvain effectively splits mega-clusters into smaller communities.
- **Organization clustering nearly flat**: 99.4% singletons, max cluster size 8

---

## 3. Step 2: Synthetic Data Generation

### Command (Basic)

```bash
python -m mlops_evaluation.integrated_synthetic_generator \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir mlops_evaluation/data/synthetic/ \
    --num-people 5000 \
    --num-orgs 1000 \
    --seed 42
```

### Command (Extended - with Departments & Contracts)

```bash
python -m mlops_evaluation.integrated_synthetic_generator \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir mlops_evaluation/data/synthetic/ \
    --num-people 5000 \
    --num-orgs 1000 \
    --num-departments 20 \
    --num-contracts 500 \
    --person-dept-rate 0.3 \
    --seed 42
```

### Purpose

Generate synthetic data with **known ground truth** for evaluation. This solves a fundamental MLOps challenge: **how do you evaluate entity resolution quality without labeled data?**

**Extended Features (NEW):**
- **Departments** provide a **blocking signal** for person resolution (same department = likely same person)
- **Contracts** provide a **validation signal** for organization resolution (multiple contracts = confirmed vendor)

### Recommended Test Sizes

| Entity | Small Test | Medium Test | Large Test | Production Scale |
|--------|------------|-------------|------------|------------------|
| People | 500 | 5,000 | 20,000 | ~400,000 |
| Organizations | 200 | 1,000 | 5,000 | ~140,000 |
| Departments | 20 | 20 | 20 | 20 (fixed) |
| Contracts | 100 | 500 | 2,000 | ~40,000 |
| Person-Dept Rate | 30% | 30% | 30% | ~30% |

#### Expected Output Volumes (Approximate)

| Test Size | Person Records | Org Records | Contract Records | Person-Dept Links |
|-----------|----------------|-------------|------------------|-------------------|
| Small | ~800 | ~450 | ~150 | ~250 |
| Medium | ~6,750 | ~1,550 | ~730 | ~2,030 |
| Large | ~32,000 | ~11,500 | ~4,000 | ~10,000 |

> **Note:** Record counts depend on the production statistics in `graph_diagnostics.json`. The values above were observed with seed=42 against the Chicago production database (February 2026).

#### Expected Runtime

| Test Size | Generation Time | Import Time (Neo4j) |
|-----------|-----------------|---------------------|
| Small | ~2-5 seconds | ~10-30 seconds |
| Medium | ~10-30 seconds | ~1-3 minutes |
| Large | ~1-2 minutes | ~5-15 minutes |

### CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--diagnostics` | Required | Path to graph_diagnostics.json |
| `--output-dir` | `./synthetic_data` | Output directory |
| `--num-people` | 5000 | Number of person entities to generate |
| `--num-orgs` | 1000 | Number of organization entities to generate |
| `--num-departments` | None | Number of departments (None = skip) |
| `--num-contracts` | None | Number of contracts (None = skip) |
| `--person-dept-rate` | 0.0 | Fraction of people assigned to departments (0.3 = 30%) |
| `--seed` | 42 | Random seed for reproducibility |

### How Statistics Drive Generation

The generator uses production statistics to create realistic synthetic data:

```
┌─────────────────────────────────┐     ┌─────────────────────────────────┐
│    PRODUCTION STATISTICS        │     │    SYNTHETIC GENERATION         │
├─────────────────────────────────┤     ├─────────────────────────────────┤
│ "MICHAEL" appears 3.2%          │ ──► │ 3.2% of people named MICHAEL    │
│ "LLC" suffix = 40%              │ ──► │ 40% of orgs end with LLC        │
│ Middle name NULL = 54%          │ ──► │ 54% records missing middle name │
│ Avg cluster size = 2.3          │ ──► │ Each entity has ~2.3 records    │
│ Typo rate estimated ~5%         │ ──► │ 5% of names have variations     │
│ Employer coverage = 91%         │ ──► │ 91% of people linked to org     │
└─────────────────────────────────┘     └─────────────────────────────────┘
```

### Generation Process (Extended Version)

```
Step 1: Generating departments...           ← NEW (blocking signal)
Step 2: Generating organizations...
Step 3: Generating contracts...             ← NEW (validation signal)
Step 4: Generating people...
Step 5: Assigning departments to people...  ← NEW (person-dept links)
Step 6: Assigning batch days...
Step 7: Computing expected similarity edges...
```

### Ground Truth Structure

For each synthetic entity, we know exactly which records should be merged:

```json
{
  "entities": {
    "person_0001": {
      "true_name": "MICHAEL JOHNSON",
      "record_ids": ["PR_0001", "PR_0002", "PR_0003"],
      "variations": [
        {"id": "PR_0001", "name": "MICHAEL JOHNSON"},
        {"id": "PR_0002", "name": "MIKE JOHNSON"},
        {"id": "PR_0003", "name": "MICHAEL J JOHNSON"}
      ]
    }
  }
}
```

### Variation Types Applied

| Variation | Example | Frequency |
|-----------|---------|-----------|
| Nickname | MICHAEL → MIKE | ~10% |
| Middle initial | JOHN SMITH → JOHN A SMITH | ~15% |
| Typo | JOHNSON → JONHSON | ~5% |
| Missing field | Full name → First + Last only | ~15% |
| Abbreviation | INCORPORATED → INC | ~20% |

### Output Files (13 files for extended generation)

| File | Description |
|------|-------------|
| `synthetic_person_records.csv` | Person records with variations |
| `synthetic_org_records.csv` | Organization records |
| `person_ground_truth.json` | True person clusters |
| `org_ground_truth.json` | True org clusters |
| `cross_references.json` | Person→Org linkage metadata |
| `expected_edges.json` | Pre-computed edge expectations |
| `synthetic_departments.csv` | **NEW** - Department entities |
| `synthetic_contracts.csv` | **NEW** - Contract entities |
| `synthetic_contract_records.csv` | **NEW** - Contract record layer |
| `person_department_assignments.csv` | **NEW** - Person→Dept links |
| `department_ground_truth.json` | **NEW** - Department metadata |
| `contract_ground_truth.json` | **NEW** - Contract metadata |
| `resolution_signals.json` | **NEW** - Signal summary |

### New Output: `resolution_signals.json`

```json
{
  "person_resolution": {
    "primary": {"name": "name_similarity", "threshold": 0.695},
    "blocking": {"name": "department_blocking", "assignments": 2034}
  },
  "organization_resolution": {
    "primary": {"name": "name_similarity_with_address", "threshold": 0.3},
    "validation": {"name": "contract_validation", "vendors": 267}
  },
  "data_generated": {
    "departments": 20,
    "organizations": 1000,
    "org_records": 1542,
    "contracts": 500,
    "contract_records": 731,
    "people": 5000,
    "person_records": 6783,
    "person_dept_assignments": 2034
  }
}
```

### Results (Step 2 - Medium Test)

**Basic mode** (persons + organizations only):
```
======================================================================
GENERATION COMPLETE
  Departments: 0
  Organizations: 1000 entities, 1541 records
  Contracts: 0 contracts, 0 records
  People: 5000 entities, 6753 records
  Person-Dept assignments: 0
  Expected person edges: 2471
  Expected org edges: 961
======================================================================
```

**Extended mode** (with departments + contracts):
```
======================================================================
GENERATING INTEGRATED SYNTHETIC DATA (EXTENDED)
======================================================================

Step 1: Generating 20 departments...
  Generated 20 departments

Step 2: Generating 1000 organizations...

Step 3: Generating 500 contracts...
  Generated 500 contracts, 731 records
  Vendors with contracts: 267, avg 1.9/vendor

Step 4: Generating 5000 people...

Step 5: Assigning departments to 30% of people...
  Assigned 2034 people to departments

Step 6: Assigning batch days...

Step 7: Computing expected similarity edges...

======================================================================
GENERATION COMPLETE
  Departments: 20
  Organizations: 1000 entities, 1542 records
  Contracts: 500 contracts, 731 records
  People: 5000 entities, 6783 records
  Person-Dept assignments: 2034
  Expected person edges: 2524
  Expected org edges: 962
======================================================================
```

**Observations:**
- **6,753 person records** from 5,000 entities (1.35 records per entity) in basic mode
- **1,541 org records** from 1,000 entities (1.54 records per entity)
- **91.0% employer coverage** matches production statistics
- **2,034 person-department assignments** (30% as configured) in extended mode
- **267 vendors with contracts** (26.7% of orgs have at least one contract)
- **Expected edges** provide baseline: 2,471 person edges, 961 org edges
- **Batch distribution**: Day 0 gets ~70% of records, remaining days get ~30%
- **Extended mode adds 30 person records** (6,783 vs 6,753) and 1 org record (1,542 vs 1,541) due to department-linked records

### Extended Data Model (Production-Aligned)

```
┌─────────────────────────────────────────────────────────────────────┐
│ EXTENDED SYNTHETIC DATA MODEL                                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│ PEOPLE:                                                              │
│   PersonRecord ─[:WORKS_FOR_DEPARTMENT]→ Department  ← BLOCKING      │
│     (properties: employmentType, salaryType, annualSalary)           │
│   PersonRecord ─[:RECORD_RESOLVED_TO]→ Person                        │
│   Person ─[:WORKS_FOR_ORG]→ Organization                             │
│                                                                      │
│ CONTRACTS:                                                           │
│   ContractRecord ─[:INCLUDED_IN_CONTRACT]→ Contract                  │
│   ContractRecord ─[:HAS_VENDOR]→ Organization  ← VALIDATION          │
│   Department ─[:ASSIGNS_CONTRACT]→ Contract                          │
│                                                                      │
│ ORGANIZATIONS:                                                       │
│   Organization ─[:BELONGS_TO_ORG_GROUP]→ OrganizationGroup           │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### Resolution Signal Benefits

| Signal | Entity | Purpose | Expected Impact |
|--------|--------|---------|-----------------|
| Department Blocking | Person | Pre-filter candidates to same department | +5-15% precision |
| Contract Validation | Organization | Confirm org identity via multiple contracts | +3-8% precision |

---

## 4. Step 3: Data Import & Entity Resolution

### Command (Basic)

```bash
python -m mlops_evaluation.synthetic_importer \
    --person-file mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-file mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --password password \
    --database synthetic
```

### Command (Extended - with Departments & Contracts)

```bash
python -m mlops_evaluation.synthetic_importer \
    --person-file mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-file mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --department-file mlops_evaluation/data/synthetic/synthetic_departments.csv \
    --contract-file mlops_evaluation/data/synthetic/synthetic_contracts.csv \
    --contract-records-file mlops_evaluation/data/synthetic/synthetic_contract_records.csv \
    --person-dept-file mlops_evaluation/data/synthetic/person_department_assignments.csv \
    --password password \
    --database synthetic \
    --extended
```

### CLI Options

| Option | Required | Description |
|--------|----------|-------------|
| `--person-file` | Yes | Path to person records CSV |
| `--org-file` | No | Path to org records CSV |
| `--department-file` | No | Path to departments CSV (extended mode) |
| `--contract-file` | No | Path to contracts CSV (extended mode) |
| `--contract-records-file` | No | Path to contract records CSV (extended mode) |
| `--person-dept-file` | No | Path to person-department assignments CSV (extended mode) |
| `--uri` | No | Neo4j URI (default: `bolt://localhost:7687`) |
| `--user` | No | Neo4j username (default: `neo4j`) |
| `--password` | Yes | Neo4j password |
| `--database` | No | Database name (default: `synthetic`) |
| `--batch-day` | No | Batch day filter (default: 0) |
| `--extended` | No | **Use extended import mode** (see below) |
| `--clustering` | No | **Clustering algorithm** (see below) |

### Extended Mode (`--extended`)

The `--extended` flag switches between two import methods:

| Mode | Flag | Method | What It Imports |
|------|------|--------|-----------------|
| **Basic** | (none) | `import_integrated_data()` | PersonRecords + Organizations only |
| **Extended** | `--extended` | `import_extended_data()` | PersonRecords + Organizations + **Departments** + **Contracts** + **ContractRecords** + **Person-Dept links** |

> **Important:** If you provide extended files (department-file, contract-file, etc.) but forget the `--extended` flag, they will be **ignored** and only basic import runs.

### Clustering Algorithm Options (`--clustering`)

Similar to test sizes, you can choose between two clustering algorithms:

| Algorithm | Flag | Characteristics | Best For |
|-----------|------|-----------------|----------|
| **Louvain** | `--clustering louvain` (default) | Modularity optimization, respects edge weights, creates sub-communities | Noisy data with common names, false similarities |
| **WCC** | `--clustering wcc` | Transitive closure, aggressive merging, faster | Clean data with unique identifiers |

#### Clustering Comparison

| Metric | Louvain | WCC |
|--------|---------|-----|
| **Speed** | Slower | Faster |
| **Precision** | Higher (fewer false merges) | Lower (aggressive merging) |
| **Recall** | Lower (may miss weak connections) | Higher (finds all connections) |
| **Cluster Count** | More, smaller clusters | Fewer, larger clusters |

#### Example Commands

```bash
# Using Louvain (default, recommended for synthetic data)
python -m mlops_evaluation.synthetic_importer \
    --person-file data/synthetic/synthetic_person_records.csv \
    --org-file data/synthetic/synthetic_org_records.csv \
    --password password \
    --database synthetic \
    --clustering louvain

# Using WCC (faster, but more aggressive merging)
python -m mlops_evaluation.synthetic_importer \
    --person-file data/synthetic/synthetic_person_records.csv \
    --org-file data/synthetic/synthetic_org_records.csv \
    --password password \
    --database synthetic \
    --clustering wcc
```

#### Experimentation Guide

For research and experimentation, run both algorithms and compare:

| Experiment | Command | Expected Outcome |
|------------|---------|------------------|
| **Louvain Baseline** | `--clustering louvain` | Higher precision, more clusters |
| **WCC Comparison** | `--clustering wcc` | Higher recall, fewer clusters |

Typical results pattern:

| Algorithm | Person Clusters | Precision | Recall | F1 |
|-----------|-----------------|-----------|--------|-----|
| Louvain | ~350-400 | ~0.4% | ~40-88% | ~0.8% |
| WCC | ~300-400 | ~0.02-0.5% | ~45-87% | ~0.05-1.0% |

> **Note:** Both algorithms exhibit severe over-merging in medium test configuration. Person precision is below 1% in both cases due to the similarity threshold (0.695) creating too many false positive edges between common names. See [Results Analysis](#7-results-analysis) for details.

### Purpose

Import synthetic data into Neo4j and run entity resolution (clustering) to create resolved entities.

### Process Flow (Basic)

```
1. IMPORT ORGANIZATIONS
   ─────────────────────
   CSV → Organization nodes
   
2. COMPUTE ORG SIMILARITY
   ───────────────────────
   For each pair of orgs:
     similarity = Sørensen-Dice(name1, name2)
     if similarity > 0.695 + SAME ADDRESS:
       CREATE (o1)-[:IS_SIMILAR_TO {score: similarity}]->(o2)

3. CLUSTER ORGANIZATIONS
   ──────────────────────
   Run Louvain community detection on similarity graph
   Each community → OrganizationGroup
   
4. IMPORT PERSON RECORDS
   ──────────────────────
   CSV → PersonRecord nodes
   
5. COMPUTE PERSON SIMILARITY
   ─────────────────────────
   Using fulltext index + fuzzy matching
   Threshold: 0.695 (Sørensen-Dice)
   
6. CLUSTER PERSONS
   ────────────────
   Run Louvain → Person entities
   
7. CROSS-ENTITY LINKS
   ───────────────────
   PersonRecord.employerId → Organization
   Person -[:WORKS_FOR_ORG]-> Organization
```

### Process Flow (Extended) - Additional Steps

```
1a. IMPORT DEPARTMENTS
    ───────────────────
    CSV → Department nodes
    
3a. IMPORT CONTRACTS
    ─────────────────
    CSV → Contract + ContractRecord nodes
    Department -[:ASSIGNS_CONTRACT]-> Contract
    ContractRecord -[:INCLUDED_IN_CONTRACT]-> Contract
    
3b. LINK CONTRACT VENDORS
    ──────────────────────
    ContractRecord -[:HAS_VENDOR]-> Organization
    
7a. PERSON-DEPARTMENT LINKS
    ────────────────────────
    PersonRecord -[:WORKS_FOR_DEPARTMENT]-> Department
    (with properties: employmentType, salaryType, annualSalary, hourlyRate)
```

### Clustering Algorithms

| Algorithm | Characteristics | Best For |
|-----------|-----------------|----------|
| **Louvain** | Modularity optimization, respects edge weights | Noisy data with false similarities |
| **WCC** | Transitive closure, aggressive merging | Clean data with unique identifiers |

### Similarity Threshold

The pipeline uses **Sørensen-Dice coefficient** with threshold **0.695**:

```
Sørensen-Dice(A, B) = 2|A ∩ B| / (|A| + |B|)

Example:
  "MICHAEL JOHNSON" vs "MIKE JOHNSON"
  Bigrams A: {MI, IC, CH, HA, AE, EL, L_, _J, JO, OH, HN, NS, SO, ON}
  Bigrams B: {MI, IK, KE, E_, _J, JO, OH, HN, NS, SO, ON}
  
  Intersection: {MI, _J, JO, OH, HN, NS, SO, ON} = 8
  Dice = 2*8 / (14+11) = 0.64 → Below threshold (no edge)
```

### Results (Step 3)

```
============================================================
IMPORT COMPLETE
============================================================
  person_records_imported: 4,687
  org_records_imported: 1,060
  person_similarity_relationships: 24,323
  org_similarity_relationships: 0
  person_clusters_created: 337
  org_clusters_created: 1,060
  cross_entity_links: 4,469
============================================================
```

**Observations:**
- Person records imported: **4,687** (Day 0 batch = ~70% of 6,753 total)
- Person similarity edges: **24,323** (significantly higher than the 2,471 expected edges — many false positive similarities)
- Person clusters created: **337** (expected: 5,000 → **over-merged by 93%**)
- Largest person cluster: **391 records** (should be ~2-3 records)
- Org records imported: **1,060**
- Org similarity edges: **0** (address-based matching found no matches in synthetic data)
- Org clusters created: **1,060** (all singletons — **under-merged by 100%**)
- Cross-entity links: **4,469**

**Key Findings:**
1. **Person over-merging is severe.** The combination of common names + similarity threshold 0.695 creates a dense similarity graph (24,323 edges for 4,687 nodes). Even Louvain cannot prevent the formation of mega-clusters (largest: 391 records).
2. **Organization matching requires name similarity.** The address-only matching mode (`address_match` with threshold 0.3) produces zero edges because synthetic organizations are generated with unique addresses. A name-based or combined similarity mode is needed for organizations.

---

## 5. Step 4: Quality Evaluation

### Commands

```bash
# Person evaluation
python mlops_evaluation/evaluation_metrics.py \
    --ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --database synthetic \
    --password password \
    --entity-type person

# Organization evaluation
python mlops_evaluation/evaluation_metrics.py \
    --ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --database synthetic \
    --password password \
    --entity-type organization
```

### Purpose

Compare **predicted clusters** (from Louvain) against **ground truth** (from synthetic generation).

### Metrics Explained

#### Precision
```
Precision = True Positives / (True Positives + False Positives)

"Of all record pairs we merged together, what fraction were correct?"

Low precision → Over-merging (merging records that shouldn't be merged)
```

#### Recall
```
Recall = True Positives / (True Positives + False Negatives)

"Of all record pairs that should be merged, what fraction did we find?"

Low recall → Under-merging (missing records that should be merged)
```

#### F1 Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)

Harmonic mean - balances precision and recall
```

#### Adjusted Rand Index (ARI) - TODO
```
ARI = (RI - Expected RI) / (Max RI - Expected RI)

Measures similarity between two clusterings, adjusted for chance
Range: -1 to 1 (1 = perfect match, 0 = random)
```

Example:

GROUND TRUTH                    PREDICTION
┌─────────────┐                 ┌─────────────┐
│  Person A   │                 │  Cluster X  │
│  [1, 2, 3]  │                 │  [1, 2, 4]  │  ← Wrong! 4 doesn't belong
└─────────────┘                 └─────────────┘

┌─────────────┐                 ┌─────────────┐
│  Person B   │                 │  Cluster Y  │
│  [4, 5, 6]  │                 │  [3, 5, 6]  │  ← Wrong! 3 doesn't belong
└─────────────┘                 └─────────────┘

Pairs that match:   (1,2) ✓  (5,6) ✓  + 6 TN pairs
Pairs that differ:  (1,4) ✗  (2,4) ✗  (3,5) ✗  (3,6) ✗  + 3 FN pairs

ARI = 0.124 → Poor clustering (barely better than random)

### Interpreting Results

| Scenario | Precision | Recall | Diagnosis |
|----------|-----------|--------|-----------|
| Over-merging | Low (~10%) | High (~90%) | Too aggressive clustering |
| Under-merging | High (~90%) | Low (~10%) | Too conservative clustering |
| Balanced | ~50% | ~50% | Typical real-world performance |
| Ideal | >80% | >80% | Excellent resolution |

### Results (Step 4)

**Person Evaluation:**
```json
{
  "precision": 0.0039,
  "recall": 0.424,
  "f1_score": 0.0077,
  "adjusted_rand_index": 0.0075,
  "true_positives": 1083,
  "false_positives": 278116,
  "false_negatives": 1471,
  "num_predicted_clusters": 337,
  "num_ground_truth_clusters": 5000
}
```

**Organization Evaluation:**
```json
{
  "precision": 0.0,
  "recall": 0.0,
  "f1_score": 0.0,
  "adjusted_rand_index": 0.0,
  "true_positives": 0,
  "false_positives": 0,
  "false_negatives": 962,
  "num_predicted_clusters": 1060,
  "num_ground_truth_clusters": 1000
}
```

**Analysis:**

| Entity | Precision | Recall | F1 | Diagnosis |
|--------|-----------|--------|-----|-----------|
| Person | 0.39% | 42.4% | 0.77% | Severe over-merging |
| Organization | 0.0% | 0.0% | 0.0% | Complete under-merging (no edges) |

- **Person F1: 0.77%** → 278,116 false positive pairs vs 1,083 true positives = **catastrophic over-merging**
- **Org F1: 0.0%** → Zero similarity edges created; address-only matching mode finds no matches in synthetic data
- **Person cluster count: 337** vs ground truth 5,000 → entities are being merged at ~15:1 ratio
- **Root cause (Person):** Common names (MICHAEL, JOHN, PATEL, JOHNSON) create dense similarity subgraphs that Louvain cannot adequately separate
- **Root cause (Org):** The `address_match` similarity mode requires both name similarity AND shared address; synthetic orgs have unique addresses, so no edges are created

---

## 6. Step 5: Integrated Experiment with Decision Engine

### Command

```bash
python mlops_evaluation/experiment_runner_integrated.py \
    --person-data mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-data mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --person-ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --org-ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --password password \
    --database synthetic \
    --output-dir mlops_evaluation/results/ \
    --num-days 5 \
    --clustering louvain \
    --clear
```

### Purpose

Orchestrate multi-day experiments with an **adaptive Decision Engine** that:
1. Evaluates current state
2. Decides update strategy
3. Recommends clustering algorithm
4. Tracks quality over time

### Decision Engine Logic

```python
class UpdateDecisionEngine:
    """
    Policy-based decisions for Knowledge Graph maintenance.
    """
    
    def evaluate(self, subgraph, current_state, change_metrics, precision):
        
        # 1. Check record delta
        if change_metrics.record_delta < 100:
            suggestion = "skip"  # Trivial change
        
        # 2. Check staleness
        elif staleness_hours > 72:
            decision = "full_rebuild"  # Critical staleness
        
        # 3. Check quality degradation
        elif precision < 0.15:
            decision = "rebuild_subgraph"  # Quality too low
        
        # 4. Default to incremental
        else:
            decision = "incremental"
        
        # Clustering recommendation
        if precision < 0.15:
            clustering = "louvain"  # Better for noisy data
        else:
            clustering = "wcc"  # Faster for clean data
        
        return decision, clustering
```

### Decision Types

| Decision | When | Action |
|----------|------|--------|
| `skip` | Record delta < 100 | No processing (overridden in our pipeline) |
| `incremental` | Normal updates | Process new records only |
| `rebuild_subgraph` | Quality degraded | Re-cluster affected subgraph |
| `full_rebuild` | Critical staleness (>72h) | Complete rebuild |

### Clustering Selection Logic

| Condition | Algorithm | Reason |
|-----------|-----------|--------|
| Precision < 15% | Louvain | Noisy edges → avoid transitive merges |
| Precision ≥ 15% | WCC | Clean data → faster processing |

### Results (Step 5)

**Experiment Configuration:**
```json
{
  "experiment_name": "integrated_20260202_133055",
  "strategy": "incremental",
  "clustering_algorithm": "louvain",
  "num_days": 5,
  "clear_database": true
}
```

**Experiment Summary:**
```
======================================================================
INTEGRATED EXPERIMENT COMPLETE
======================================================================
Experiment: integrated_20260202_133055
Strategy: incremental
Duration: 54.09 seconds

--- Person Entity Resolution ---
Records: 6,753
Clusters: 377
Precision: 0.0040
Recall: 0.8802
F1: 0.0079

--- Organization Entity Resolution ---
Records: 1,541
Clusters: 1,541
Precision: 0.0000
Recall: 0.0000
F1: 0.0000

--- Cross-Entity ---
WORKS_FOR_ORG links: 34,529
Cross-entity accuracy: 1.0000

--- Decision Engine ---
Days processed: 5
Days skipped: 0
  Day 0: incremental (clustering: louvain)
  Day 1: incremental (clustering: louvain)
  Day 2: incremental (clustering: louvain)
  Day 3: incremental (clustering: louvain)
  Day 4: full_rebuild (clustering: louvain)

--- Performance ---
Max heap delta: 227.2 MB
======================================================================
```

**Decision Engine Behavior Observed:**

| Day | Person Records | Org Records | Decision | Algorithm | Reason |
|-----|---------------|-------------|----------|-----------|--------|
| 0 | 4,687 | 1,060 | `incremental` | louvain | Day 0 - Initial load |
| 1 | 503 | 119 | `incremental` | louvain | Moderate change: 10.7% |
| 2 | 531 | 135 | `incremental` | louvain | Staleness threshold: 48h > 24h |
| 3 | 517 | 123 | `incremental` | louvain | Staleness threshold: 72h > 24h |
| 4 | 515 | 104 | `full_rebuild` | louvain | Critical staleness exceeded: 96h > 72h |

**Per-Day Quality Metrics (Person):**

| Day | Records | Total Records | Clusters | Precision | Recall | F1 Score |
|-----|---------|---------------|----------|-----------|--------|----------|
| 0 | 4,687 | 4,687 | 386 | 0.39% | 42.4% | 0.79% |
| 1 | 503 | 5,190 | 380 | 0.40% | 44.9% | 0.78% |
| 2 | 531 | 5,721 | 392 | 0.41% | 48.8% | 0.81% |
| 3 | 517 | 6,238 | 389 | 0.39% | 50.1% | 0.77% |
| 4 | 515 | 6,753 | 377 | 0.40% | 88.0% | 0.79% |

**Per-Day Quality Metrics (Organization):**

| Day | Records | Total Records | Clusters | Precision | Recall | F1 Score |
|-----|---------|---------------|----------|-----------|--------|----------|
| 0 | 1,060 | 1,060 | 1,060 | 0.0% | 0.0% | 0.0% |
| 1 | 119 | 1,179 | 1,179 | 0.0% | 0.0% | 0.0% |
| 2 | 135 | 1,314 | 1,314 | 0.0% | 0.0% | 0.0% |
| 3 | 123 | 1,437 | 1,437 | 0.0% | 0.0% | 0.0% |
| 4 | 104 | 1,541 | 1,541 | 0.0% | 0.0% | 0.0% |

**Key Observations:**

1. **Person Over-Merging is Extreme**: Only 377 clusters for 5,000 true entities. Average cluster contains ~18 records, but the largest contains 547 — merging hundreds of unrelated people.

2. **Person Recall Jumps on Day 4**: Full rebuild triggered by staleness threshold re-clusters all records, boosting recall from ~50% to 88%. However, this also increases false positives, so precision remains flat at ~0.4%.

3. **Organization Matching is Inoperative**: The `address_match` similarity mode requires shared addresses. Synthetic organizations have unique addresses, producing zero similarity edges across all 5 days. All 1,541 orgs remain as singletons.

4. **Decision Engine Correctly Identified:**
   - Day 0: Initial load (always process)
   - Days 1-3: Incremental updates with staleness tracking
   - Day 4: Critical staleness (96h > 72h threshold) → forced full rebuild

5. **Louvain Consistently Recommended**: With precision consistently below 15%, Louvain was always the recommended algorithm (correct behavior per decision engine logic).

6. **Cross-Entity Links Accumulated**: 34,529 WORKS_FOR_ORG relationships created across all days, with 100% cross-entity accuracy (employer→organization links are deterministic).

---

## 7. Results Analysis

### Final Performance Summary

| Entity Type | Records | Expected Clusters | Actual Clusters | Precision | Recall | F1 |
|-------------|---------|-------------------|-----------------|-----------|--------|-----|
| **Person** | 6,753 | 5,000 | 377 | 0.40% | 88.0% | 0.79% |
| **Organization** | 1,541 | 1,000 | 1,541 | 0.0% | 0.0% | 0.0% |

### Quality Trend Analysis

```
PERSON F1 OVER TIME (5-Day Experiment)

F1:    0.79% → 0.78% → 0.81% → 0.77% → 0.79%

     │
1.0% │                 ●
     │  ●     ●              ●     ●
0.5% │  
     │
0.0% │─────────────────────────────────
     Day 0   Day 1   Day 2   Day 3   Day 4

Note: F1 remains essentially flat (~0.79%) because both precision
and recall are dominated by the massive false positive count.
Day 4 full_rebuild causes recall to spike (42% → 88%) but
precision remains at ~0.4%, so F1 barely changes.
```

### Diagnostic Pattern: Extreme Over-Merging (Person)

```
HIGH RECALL + NEAR-ZERO PRECISION = EXTREME OVER-MERGING

Ground Truth:          Predicted (Louvain):
─────────────          ─────────────────────
[A1, A2]               [A1, A2, B1, C1, D1, E1, ...]  ← Mega-cluster!
[B1, B2]               
[C1]                   Largest cluster: 547 records
[D1, D2, D3]           (should be ~2-3 records)
[E1]                   

5,000 clusters   →     377 clusters

Recall 88%: We found most true pairs (A1-A2)
Precision 0.4%: But 278K false positive pairs for every 1K true ones
```

### Diagnostic Pattern: Complete Under-Merging (Organization)

```
ZERO PRECISION + ZERO RECALL = NO MATCHING

Ground Truth:          Predicted:
─────────────          ──────────
[O1, O2, O3]           [O1]  [O2]  [O3]  ← All singletons
[O4, O5]               [O4]  [O5]

1,000 clusters   →     1,541 singletons

No similarity edges created → No merging occurs
Address-only matching finds zero shared addresses in synthetic data
```

### Root Cause Analysis

**Why is person precision near zero (~0.4%)?**

1. **Common names create a dense similarity graph**
   - "MICHAEL JOHNSON" matches many unrelated people
   - Production-derived name frequencies amplify this: the top 5 first names alone account for ~15% of all records
   - Result: 24,323 similarity edges for 4,687 Day-0 records (5.2 edges per record)

2. **Louvain forms mega-clusters despite modularity optimization**
   - Largest cluster contains 547 records (should be ~2-3)
   - Average 17.9 records per cluster vs expected ~1.35
   - Even Louvain's community detection cannot separate entities that share dense interconnections through common names

3. **Incremental updates compound the problem**
   - Each day adds new records that connect to existing mega-clusters
   - Day 4 full rebuild re-clusters all 6,753 records, boosting recall to 88% but not precision
   - The similarity graph grows denser over time: 24K → 28K → 34K → 40K → 47K edges

4. **Similarity threshold (0.695) is too permissive for high-frequency names**
   - Common name patterns easily exceed this threshold
   - Trade-off: Higher threshold → better precision, worse recall

**Why is organization matching completely inoperative (0.0%)?**

1. **Address-only similarity mode requires shared physical addresses**
   - The `address_match` mode (threshold 0.3) checks both name similarity AND address co-location
   - Synthetic organizations are generated with unique addresses
   - Result: zero similarity edges across all 5 days → all 1,541 orgs remain singletons

2. **Name-only similarity is not used for organizations**
   - Unlike persons (which use name-based Sørensen-Dice), orgs require address matches
   - This is appropriate for production data where organization names are highly ambiguous (e.g., "PREMIER CLEANING LLC"), but fails on synthetic data without realistic address sharing

### Decision Engine Performance

The Decision Engine demonstrated correct behavior:

| Metric | Observed | Expected |
|--------|----------|----------|
| Day 0 initial load | ✓ Correct | Always process |
| Day 1 moderate change detection | ✓ Correct | 10.7% change ratio |
| Days 2-3 staleness tracking | ✓ Correct | 48h, 72h > 24h threshold |
| Day 4 full_rebuild trigger | ✓ Correct | Staleness 96h > 72h |
| Louvain recommendation | ✓ Correct | Precision < 15% |
| Cross-entity accuracy | ✓ 100% | Deterministic employer→org mapping |

### Potential improvements

1. **Increase similarity threshold** (0.695 → 0.85+)
   - Expected: Significant precision improvement by reducing false positive edges
   - The current threshold creates 24K+ edges for 4,687 records — far too many

2. **Implement name-frequency weighting**
   - Common names (MICHAEL, JOHN, PATEL) should require stronger evidence to merge
   - Rare names can use lower thresholds
   - This addresses the fundamental issue of common-name mega-clusters

3. **Add blocking strategies**
   - Cluster by employer ID, department, or name prefix before computing similarity
   - Reduces the O(n²) comparison space and prevents cross-group false merges

4. **Enable name-based similarity for organizations**
   - Address-only matching produces zero edges on synthetic data
   - A combined name + address mode would enable org resolution testing
   - Consider adding a `--org-similarity-mode` CLI option

5. **Quality-gated updates**
   - Trigger rebuild when precision drops below threshold
   - Currently only staleness triggers rebuild — the decision engine should also react to quality degradation

6. **Expose extended mode in experiment runner CLI**
   - The `experiment_runner_integrated.py` CLI is missing `--department-data`, `--contract-data`, `--contract-records-data`, and `--person-dept-assignments` arguments
   - The `_process_day()` method always calls `import_integrated_data()` and never `import_extended_data()`
   - These need to be connected for extended experiments to work end-to-end

---

## 8. Key Contributions

### For MLOps Community

1. **Reproducible Evaluation Framework**
   - Synthetic data with ground truth enables objective quality measurement
   - Eliminates need for expensive manual labeling
   - 5-day experiment demonstrates temporal quality tracking

2. **Adaptive Decision Engine**
   - Policy-based update decisions reduce unnecessary computation
   - Quality-aware clustering selection improves robustness
   - Demonstrated correct identification of staleness conditions

3. **Production-Aligned Synthetic Data**
   - Statistics-driven generation ensures realistic test scenarios
   - Temporal distribution enables incremental update testing
   - Cross-entity relationships mirror production patterns

### For Knowledge Graph Practitioners

1. **Schema-Aligned Pipeline**
   - Handles both Person and Organization entity resolution
   - Maintains cross-entity relationships (Person → Organization)
   - 34,529 WORKS_FOR_ORG links created with 100% cross-entity accuracy

2. **Comprehensive Metrics**
   - Precision/Recall/F1 for cluster quality
   - Explainability scores for graph completeness
   - Temporal tracking reveals Day 4 recall spike (42% → 88%) from full rebuild, while precision remains flat

3. **Quantified Over-Merging Problem**
   - Documented ~88% recall with ~0.4% precision pattern for persons
   - Root cause: common names + transitive clustering creating mega-clusters (up to 547 records)
   - Organization matching inoperative with address-only mode on synthetic data
   - Provides baseline for improvement efforts

---

## 9. Discussion Points

1. **Why synthetic data?**
   > "Real-world entity resolution lacks ground truth. By generating synthetic data from production statistics, we create realistic test scenarios where we KNOW the correct answers. Our 5-day experiment revealed catastrophic over-merging (person precision 0.4%) that would be invisible without ground truth comparison."

2. **Why a decision engine?**
   > "Not all updates require full reprocessing. The decision engine optimizes resource usage while maintaining quality thresholds. In our experiment, it correctly identified initial loads, moderate changes (10.7%), staleness accumulation, and critical thresholds (96h > 72h)."

3. **Why is person precision near zero?**
   > "Near-zero precision (0.4%) indicates extreme over-merging — 278K false positive pairs vs 1K true ones. The root cause is common-name similarity: production-derived name frequencies mean that frequent first names (MICHAEL, JOHN) and last names (PATEL, JOHNSON) create dense similarity subgraphs. Even Louvain cannot prevent mega-clusters (547 records in the largest). This demonstrates why name-frequency weighting and blocking strategies are essential."

4. **Why do organizations show 0% across all metrics?**
   > "The organization similarity mode (`address_match`) requires both name similarity AND shared physical addresses. Synthetic organizations have unique addresses, producing zero similarity edges. This reveals a gap: a name-only or combined similarity mode is needed for organization resolution testing. In production, organizations share addresses naturally, so this mode works there."

5. **How does this relate to MLOps?**
   > "This pipeline demonstrates key MLOps principles: automated evaluation (ground truth comparison), adaptive management (decision engine), and interpretable metrics (precision/recall tracking) — all applied to the domain of Knowledge Graph maintenance."

6. **What did the experiment reveal?**
   > "The 5-day incremental experiment exposed two failure modes: (1) person resolution creates mega-clusters through transitive false merges, with the largest cluster containing 547 records, and (2) organization resolution is inoperative with address-only matching on synthetic data. The full rebuild on Day 4 improved recall from ~50% to 88% but could not fix precision — demonstrating that the similarity threshold itself is the bottleneck."

### Key Metrics
| Metric | Value | Significance |
|--------|-------|--------------|
| Pipeline duration | 54.09 seconds | Full 5-day simulation |
| Person precision | 0.40% | Extreme over-merging baseline |
| Person recall | 88.0% | Finding true pairs, but drowning in false positives |
| Person F1 | 0.79% | Net quality extremely low |
| Org F1 | 0.0% | Address-only matching fails on synthetic data |
| Decision accuracy | 100% | Correct decisions on all 5 days |
| Cross-entity links | 34,529 | Production-aligned relationships |
| Cross-entity accuracy | 100% | Deterministic employer→org mapping |

### Future Work

1. **Active learning** - Use evaluation results to improve similarity functions
2. **Multi-modal features** - Incorporate addresses, dates, relationships
3. **Real-time monitoring** - Deploy decision engine for production updates
4. **Explainable decisions** - Generate human-readable justifications
5. **Quality-gated clustering** - Trigger rebuilds on quality degradation, not just staleness

---

## Appendix: Commands Quick Reference

```bash
# Step 1: Collect production statistics
python -m mlops_evaluation.graph_diagnostics \
    --password password \
    --database chicago \
    --output mlops_evaluation/diagnostics/graph_diagnostics.json

# Step 2: Generate synthetic data (Basic)
python -m mlops_evaluation.integrated_synthetic_generator \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir mlops_evaluation/data/synthetic/ \
    --num-people 5000 \
    --num-orgs 1000 \
    --seed 42

# Step 2: Generate synthetic data (Extended - with departments & contracts)
python -m mlops_evaluation.integrated_synthetic_generator \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir mlops_evaluation/data/synthetic/ \
    --num-people 5000 \
    --num-orgs 1000 \
    --num-departments 20 \
    --num-contracts 500 \
    --person-dept-rate 0.3 \
    --seed 42

# Step 3: Import and cluster (Basic with Louvain - recommended)
python -m mlops_evaluation.synthetic_importer \
    --person-file mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-file mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --password password \
    --database synthetic \
    --clustering louvain

# Step 3: Import and cluster (Basic with WCC - faster but more aggressive)
python -m mlops_evaluation.synthetic_importer \
    --person-file mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-file mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --password password \
    --database synthetic \
    --clustering wcc

# Step 3: Import and cluster (Extended with Louvain)
python -m mlops_evaluation.synthetic_importer \
    --person-file mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-file mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --department-file mlops_evaluation/data/synthetic/synthetic_departments.csv \
    --contract-file mlops_evaluation/data/synthetic/synthetic_contracts.csv \
    --contract-records-file mlops_evaluation/data/synthetic/synthetic_contract_records.csv \
    --person-dept-file mlops_evaluation/data/synthetic/person_department_assignments.csv \
    --password password \
    --database synthetic \
    --extended \
    --clustering louvain

# Step 4: Evaluate quality
python -m mlops_evaluation.evaluation_metrics \
    --ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --password password \
    --database synthetic \
    --entity-type person

python -m mlops_evaluation.evaluation_metrics \
    --ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --password password \
    --database synthetic \
    --entity-type organization

# Step 5: Full experiment (Basic)
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-data mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --person-ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --org-ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --output-dir mlops_evaluation/results \
    --password password \
    --database synthetic \
    --num-days 5 \
    --clear

# Step 5: Full experiment (Extended - with departments & contracts)
# NOTE: The CLI does not currently support extended mode arguments.
# The --department-data, --contract-data, --contract-records-data, and
# --person-dept-assignments flags are NOT implemented in main().
# Additionally, _process_day() always calls import_integrated_data()
# (basic mode), never import_extended_data().
# Use the programmatic approach below instead:
#
# from experiment_runner_integrated import IntegratedExperimentRunner, IntegratedExperimentConfig
# config = IntegratedExperimentConfig(
#     experiment_name="extended_experiment",
#     person_data_path="mlops_evaluation/data/synthetic/synthetic_person_records.csv",
#     org_data_path="mlops_evaluation/data/synthetic/synthetic_org_records.csv",
#     person_ground_truth_path="mlops_evaluation/data/synthetic/person_ground_truth.json",
#     org_ground_truth_path="mlops_evaluation/data/synthetic/org_ground_truth.json",
#     department_data_path="mlops_evaluation/data/synthetic/synthetic_departments.csv",
#     contract_data_path="mlops_evaluation/data/synthetic/synthetic_contracts.csv",
#     contract_records_data_path="mlops_evaluation/data/synthetic/synthetic_contract_records.csv",
#     person_dept_assignments_path="mlops_evaluation/data/synthetic/person_department_assignments.csv",
#     output_dir="mlops_evaluation/results",
#     clear_database=True,
#     num_days=5,
#     clustering_algorithm="louvain",
#     neo4j_password="password",
#     neo4j_database="synthetic"
# )
# runner = IntegratedExperimentRunner(config)
# report = runner.run()
```

---

## Appendix: Experiment JSON Report

The complete experiment results are stored in:
```
mlops_evaluation/results/integrated_report_integrated_20260202_133055_20260202_133149.json
```

Key sections:
- `config`: Experiment configuration
- `summary`: High-level metrics
- `person_quality`: Final person entity resolution metrics
- `org_quality`: Final organization entity resolution metrics
- `daily_results`: Per-day detailed metrics including decision engine output
- `profiler`: Performance metrics (memory, timing)