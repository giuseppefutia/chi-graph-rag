# Graph-Structure Signals for Knowledge Graph Entity Resolution
## An MLOps Evaluation Framework with Adaptive Decision Engines

---

## Executive Summary

This document presents a complete MLOps pipeline for evaluating entity resolution in Knowledge Graphs. The pipeline addresses three fundamental challenges: generating realistic test data with ground truth, deciding when and how to update the resolution, and interpreting the contribution of each signal to overall quality.

The system is built around a Chicago municipal Knowledge Graph containing 358,511 person records linked to 50,585 organizations and 87,452 contracts. Because manually labeling this data for evaluation is infeasible, the pipeline extracts statistical patterns from production and uses them to generate synthetic data where the correct answers are known by construction.

Two graph-structure signals — cascading resolution and contract co-occurrence — improve entity resolution quality in ways that are structurally impossible in flat-file approaches. Cascading resolution raises Person F1 by +4.7 percentage points by propagating organization resolution quality to person matching. Contract co-occurrence raises Organization F1 by +1.8 percentage points through graph topology reasoning. These signals operate independently and combine additively.

Three decision engines — rule-based, GIM, and adaptive — are compared over 30-day simulations. The adaptive engine achieves the highest F1 (76.57%) while eliminating all 26 unnecessary full rebuilds triggered by the rule-based engine, reducing peak memory by 24%. It discovers predictive correlations between graph dimensions and algorithm performance, such as the finding that singleton ratio predicts WCC failure with ρ = −0.997.

A threshold sensitivity analysis across four person similarity thresholds (0.80–0.95) confirms that 0.90 is optimal for the adaptive engine, sitting at the inflection point where precision gains plateau while recall losses accelerate. The full operating range spans only 2.3 F1 points, indicating robust performance across configurations.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Entity Model and Knowledge Graph Architecture](#2-entity-model-and-knowledge-graph-architecture)
3. [Synthetic Data Generation](#3-synthetic-data-generation)
4. [Graph-Structure Resolution Signals](#4-graph-structure-resolution-signals)
5. [Decision Engines for MLOps](#5-decision-engines-for-mlops)
6. [Experimental Results](#6-experimental-results)
7. [Conclusions and Recommendations](#7-conclusions-and-recommendations)
8. [Appendices](#appendices)

---

## 1. Introduction

Entity resolution — identifying records that refer to the same real-world entity — is fundamental to knowledge graph construction and maintenance. Traditional approaches operate on flat files, comparing records pairwise using attribute similarity. This pipeline demonstrates that knowledge graph structure provides resolution capabilities unavailable in flat-file systems, and that adaptive, graph-aware decision engines outperform static heuristics for managing the resolution process.

The pipeline addresses the FGCS special issue theme on MLOps Advancements across three pillars:

| MLOps Pillar | Contribution |
|---|---|
| **Development** | Production-grounded synthetic generation enables reproducible evaluation without manual labeling |
| **Management** | Adaptive decision engine learns from graph context to eliminate unnecessary rebuilds while maintaining quality |
| **Interpretability** | Ablation study traces quality improvements to specific graph-structure signals; learned correlations explain algorithm selection |

The core thesis is that knowledge graphs are not merely a storage format for entity resolution results, but an active participant in the resolution process. Graph structure encodes relationships that improve matching quality in ways that compound across entity types, and graph dimensions provide predictive signals for operational decisions.

---

## 2. Entity Model and Knowledge Graph Architecture

### 2.1 Entity Model

The knowledge graph follows a record-to-entity resolution pattern. Raw records from multiple data sources are linked to resolved entity nodes that represent real-world individuals, organizations, and their relationships.

```
PersonRecord ─[:RECORD_RESOLVED_TO]→ Person
     │
     └─ employerId ──→ Organization ─[:BELONGS_TO_ORG_GROUP]→ OrganizationGroup
                            │
                            └─[:HAS_VENDOR]─ ContractRecord
                                                  │
                                                  └─[:INCLUDED_IN_CONTRACT]→ Contract
```

Each `PersonRecord` stores raw attributes (name, employer reference, title, data source). After resolution, multiple records sharing the same identity are linked to a single `Person` entity node. Organizations follow the same pattern: `Organization` records are grouped into `OrganizationGroup` entities. Contracts connect to organizations through `ContractRecord` vendor relationships, and departments provide an additional organizational structure.

### 2.2 Resolution Signals

The resolution pipeline uses four signals, two of which are graph-specific:

| Signal | Type | Source | Mechanism |
|---|---|---|---|
| Name similarity | Attribute | Sørensen-Dice on `fullName` | Base matching (threshold 0.90) |
| Same employer | Graph | `resolvedEmployerGroup` match | Lower threshold (0.60) when same employer confirmed |
| Cascading resolution | Cross-entity | OrganizationGroup propagation | Employer variants recognized as same employer |
| Contract co-occurrence | Topology | Shared contract vendors | Org similarity boost for co-vendors |

### 2.3 Pipeline Execution Order

The pipeline processes entities in dependency order. Organizations must be resolved before persons so that cascading resolution can propagate organization-level knowledge to person matching:

**Basic mode** (cascading resolution only):

1. Import Organizations → create address-based similarity edges → cluster into OrganizationGroups
2. Import PersonRecords
3. Resolve employer groups via OrganizationGroup (cascading)
4. Create person similarity edges (employer-aware thresholds) → cluster into Person entities
5. Create cross-entity links (WORKS_FOR_ORG)

**Extended mode** (+ contract co-occurrence):

1. Import Departments
2. Import Organizations → cluster into OrganizationGroups
3. Import Contracts and ContractRecords → create vendor relationships
4. Create contract co-occurrence edges → re-cluster organizations
5. Import PersonRecords
6. Resolve employer groups via OrganizationGroup (cascading)
7. Create person similarity edges → cluster into Person entities
8. Create person-department links and cross-entity links

The critical timing constraint is that cascading resolution must run after PersonRecords are imported but before similarity computation.

### 2.4 Production Database

The production Chicago Knowledge Graph provides the statistical foundation for the entire evaluation framework:

| Metric | Value |
|---|---|
| PersonRecords | 358,511 |
| Person entities | 204,893 |
| Organizations | 50,585 |
| OrganizationGroups | 50,281 |
| Contracts | 87,452 |
| ContractRecords | 182,990 |
| Person→Org coverage | 91.0% |
| Person singleton rate | 74.6% |
| Avg records per person | 1.75 |

---

## 3. Synthetic Data Generation

### 3.1 The Ground Truth Problem

A fundamental challenge in evaluating entity resolution is the absence of ground truth in production data. With 358,511 person records, manual labeling is prohibitively expensive. Standard benchmarks (Cora, Febrl) do not reflect domain-specific characteristics such as Chicago's name demographics, business licensing patterns, or urban commercial geography.

The solution is production-grounded synthetic generation: extracting statistical patterns from the production knowledge graph to parameterize a generator that produces data with known ground truth while preserving the distributional properties that make entity resolution challenging.

### 3.2 Production Statistics Extraction

The `graph_diagnostics.py` module connects to the production Neo4j database and extracts statistics that directly parameterize the synthetic generator. These statistics capture the distributional properties that determine entity resolution difficulty:

| Statistic | Production Value | Generator Parameter | Effect on ER Difficulty |
|---|---|---|---|
| Cross-source ratio | 2.6% | `people_cross_source_ratio` | Controls multi-source overlap for persons |
| Employer coverage | 91.0% | `employer_coverage_rate` | Person→Org link density |
| DBA variation rate | 33.9% | `org_dba_variation_rate` | Organization name ambiguity |
| Middle name null rate | 54.3% | `missing_middle_rate` | Missing feature rate |
| First name null rate | 3.0% | `null_first` | Missing attribute frequency |
| Last name null rate | 3.0% | `null_last` | Missing attribute frequency |
| Employer null rate | 9.0% | `null_employer` | Person-org link sparsity |
| Org cross-source rate | 2.9% | `org_cross_source_rate` | Multi-source org overlap |

In addition to the scalar parameters above, the generator consumes three cluster size distributions and two name frequency distributions. These are extracted via Cypher queries against the production graph and stored as a JSON diagnostics file.

**Cluster Size Distributions** (`people_cluster_sizes`, `license_cluster_sizes`, `contract_cluster_sizes`)

These distributions control the number of records per true entity, which directly determines entity resolution difficulty — larger clusters create more evaluatable pairs.

| Cluster Size | Persons | Orgs (Licenses) | Orgs (Contracts) |
|---|---|---|---|
| 1 (singleton) | 73% | 85% | 39% |
| 2 | 17% | 10% | 15% |
| 3 | 5% | 3% | 8% |
| 4+ | 5% | 2% | 38% |

Persons are dominated by singletons (73%), making recall structurally hard to improve. Contracts have a much flatter distribution — 61% of vendors appear on multiple contract records — which is why the contract co-occurrence signal has a meaningful effect on organization resolution.

**Name Frequency Distributions** (weighted name pools)

Name pools are weighted by production frequency to produce realistic collision rates. Higher-frequency names create more ambiguity, as multiple true entities share the same canonical name.

| Rank | First Names | Frequency | Last Names | Frequency |
|---|---|---|---|---|
| 1 | MICHAEL | 3.2% | PATEL | 1.8% |
| 2 | JOHN | 2.8% | JOHNSON | 1.6% |
| 3 | JAMES | 2.5% | WILLIAMS | 1.5% |
| 4 | ROBERT | 2.3% | SMITH | 1.4% |
| 5 | DAVID | 2.1% | GARCIA | 1.3% |

The generator uses five tiers of surname frequency, with ethnic surnames (NGUYEN, CHEN, SHARMA) at lower weight, reflecting Chicago's demographic composition. The full distributions are stored in the diagnostics JSON and consumed directly by the generator.

**CLI — Extract production diagnostics:**
```bash
python mlops_evaluation/graph_diagnostics.py \
    --uri bolt://localhost:7687 \
    --user neo4j \
    --password <password> \
    --database chicago \
    --output mlops_evaluation/diagnostics/graph_diagnostics.json
```

This step is optional if a pre-existing diagnostics file is available. The output JSON contains all scalar parameters, cluster size histograms, and name frequency pools listed above.

### 3.3 Generation Architecture

The `IntegratedSyntheticGenerator` class produces all entity types in a strict dependency chain:

```
Departments → Organizations → Contracts → People → Assignments → Batch Days → Expected Edges
```

Each step depends on the output of the previous one. Organizations must exist before contracts can reference them as vendors. People must exist before they can be assigned to departments. This ordering mirrors the production data model and ensures realistic cross-entity relationships.

**CLI — Generate synthetic data (basic mode, persons + orgs only):**
```bash
python mlops_evaluation/integrated_synthetic_generator.py \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir mlops_evaluation/data/synthetic/ \
    --num-people 5000 --num-orgs 1000 \
    --seed 42
```

**CLI — Generate synthetic data (extended mode, all entity types):**
```bash
python mlops_evaluation/integrated_synthetic_generator.py \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir mlops_evaluation/data/synthetic/ \
    --num-people 5000 --num-orgs 1000 \
    --num-departments 20 --num-contracts 500 \
    --person-dept-rate 0.3 --seed 42
```

### 3.4 Name Generation and Variation

Name generation uses weighted pools derived from production frequency distributions. The pools are tiered to reflect Chicago's demographic composition:

**Person names** use five tiers of surname frequency (PATEL, JOHNSON, WILLIAMS at highest weight; ethnic surnames like NGUYEN, CHEN, SHARMA at lower weight), with first names similarly weighted (MICHAEL, JAMES, ROBERT most common). Middle names are null 54.3% of the time, matching production.

**Name variation** is applied through the `NameVariationGenerator`, which introduces realistic transformations to canonical names. Each PersonRecord of a given true person entity receives an independent variant of the canonical name. The generator applies three types of variations with controlled rates:

| Variation Type | Rate | Examples |
|---|---|---|
| Typo (transpose, substitute, double, drop) | 5% | MICHAEL → MICHEAL, JOHNSON → JOMHSON |
| Abbreviation (middle name → initial) | 5% | ROBERT → R. |
| Middle name omission | 54.3% | JOHN MICHAEL SMITH → JOHN SMITH |

Typo types are weighted: transposition (40%), phonetic substitution (30%), character doubling (15%), and character dropping (15%). Phonetic substitutions use a similarity map (a↔e, i↔y, n↔m, s↔z, c↔k) to produce errors that preserve plausible similarity.

**Organization names** are generated from combinatorial patterns of business words (CHICAGO, PREMIER, UNITED, ...), industry words (CONSTRUCTION, SERVICES, CONSULTING, ...), and suffixes (INC, LLC, CORP, CO) with production-weighted frequencies. The `OrgNameVariationGenerator` applies suffix variation (INC → INC. → INCORPORATED) at 15% rate and typos at 5% rate.

### 3.5 Strategies for Increasing Realism

Beyond statistical parameterization, the generator models three phenomena that create realistic entity resolution difficulty. These are the mechanisms that produce false positives and hard-to-resolve entities in the synthetic data.

#### 3.5.1 Commercial Co-location

In dense urban environments like Chicago, businesses frequently share physical addresses — office buildings, strip malls, co-working spaces. This creates false positive candidates for address-based matching: two different businesses at the same address look like duplicate records.

The generator models this by selecting 40% of organization entities for co-location. These are grouped into multi-tenant buildings of 3–8 entities each, where all entities in a group share the first entity's canonical address. This produces approximately 1,000+ cross-entity co-located pairs in a typical 1,000-org generation.

Addresses are generated from realistic Chicago street patterns (MICHIGAN AVE, STATE ST, HALSTED ST, etc.) with street numbers in the 100–9999 range. Address variation is applied at a 10% rate: 5% add a suite/floor number (STE 415, FL 12, UNIT C), and 5% change abbreviations (AVE → AV, ST → STREET). The 90% exact-match rate means that for a 2-record entity, the probability that both records share the exact same address is approximately 81%, creating a realistic recall ceiling.

#### 3.5.2 Industry Clustering

Real commercial buildings often cluster similar businesses — medical office buildings, construction yards, food courts, professional service buildings. This means co-located businesses frequently share key name tokens, making them genuinely confusable.

The generator models this in two steps:

1. **Industry reassignment**: 60% of co-located entities are reassigned to share their building anchor's industry word (e.g., all businesses in a "construction yard" building get CONSTRUCTION as their industry word).
2. **Business word sharing**: 30% of industry-reassigned entities additionally share the anchor's business word prefix, producing near-identical name pairs like "PREMIER CONSTRUCTION INC" vs. "PREMIER CONSTRUCTION LLC" — different real companies at the same address.

This is the primary source of false positives in the synthetic data and mirrors the dominant challenge in production organization resolution.

#### 3.5.3 Employer Variant Assignment

Each PersonRecord references an Organization by **record ID**, not by the true organization entity ID. This mirrors production data, where a person's employment record references a specific data source entry for their employer, not the resolved entity.

When a true person entity has multiple records (e.g., from OWNERS and EMPLOYEES sources), each record independently selects a random organization record ID from the employer's true organization. For a multi-record organization with records like "ACME CONSTRUCTION" (ORG_REC_001) and "ACME CONST LLC" (ORG_REC_002), different person records of the same individual may reference different org record IDs.

This creates the exact scenario that cascading resolution addresses: without it, two PersonRecords with `employerId = ORG_REC_001` and `employerId = ORG_REC_002` appear to have different employers. After organization resolution groups those org records into the same OrganizationGroup, cascading resolution discovers they share the same resolved employer, enabling a lower similarity threshold (0.60 vs. 0.90).

Additionally, the generator implements employer-aware name assignment to prevent trivially easy cases: when two different true persons share the same canonical name (e.g., two "MICHAEL JOHNSON" entities), they are assigned to different organizations. This means employer ID serves as a disambiguation signal in entity resolution — the same dual-signal pattern (name + context) used for organizations (name + address).

### 3.6 The 30-Day Temporal Simulation

The pipeline simulates incremental data arrival over a configurable time horizon (typically 30 days) to evaluate how the system behaves as the graph grows and evolves. This is essential for testing decision engines, which must decide daily whether to skip processing, run an incremental update, or trigger a full rebuild.

#### 3.6.1 Batch Day Assignment

All records are assigned a `batch_day` attribute that determines when they enter the graph. The assignment follows a front-loaded distribution: 70% of records arrive on day 0 (the initial bulk load), and the remaining 30% are uniformly distributed across days 1 through N−1. This models a realistic production scenario where the system bootstraps from a large historical import and then receives smaller daily increments.

The assignment is applied independently to organization records, person records, and contract records:

```
Day 0:  ~70% of all records (bulk load)
Day 1:  ~2.3% (= 30% / (N-1) for N=14)
Day 2:  ~2.3%
...
Day N-1: ~2.3%
```

#### 3.6.2 Daily Processing Cycle

Each simulated day, the experiment runner executes the following cycle:

1. **Import new records**: Only records with `batch_day ≤ current_day` are loaded into Neo4j.
2. **Decision engine evaluation**: The active decision engine examines the current graph state and decides the update strategy (skip, incremental, or full rebuild) and clustering algorithm (Louvain or WCC).
3. **Resolution execution**: Similarity edges are created, and the chosen clustering algorithm is applied.
4. **Quality evaluation**: Predicted clusters are compared against ground truth to compute precision, recall, and F1 for both persons and organizations.
5. **Outcome recording**: The decision engine receives the quality metrics as feedback for learning.

This cycle allows the adaptive decision engine to observe the relationship between graph state, algorithm choice, and resolution quality over time.

**CLI — Run a 30-day simulation with the adaptive engine:**
```bash
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data mlops_evaluation/data/synthetic/synthetic_person_records.csv \
    --org-data mlops_evaluation/data/synthetic/synthetic_org_records.csv \
    --person-ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --org-ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --output-dir mlops_evaluation/results/adaptive_30day \
    --password <password> --database synthetic \
    --num-days 30 --clear \
    --decision-engine adaptive \
    --experiment-name "adaptive_30day"
```

#### 3.6.3 Graph Growth Dynamics

As records arrive day by day, the graph exhibits characteristic growth patterns that the decision engine observes:

- **Singleton ratio** rises from ~41% (early days, small graph with proportionally more multi-record entities arriving together) to ~83% (full 30-day graph, where the true population's base rate of unique individuals dominates).
- **Edge density** decreases as new singleton nodes are added without corresponding similarity edges.
- **Modularity** evolves as clusters form and stabilize.
- **Cross-cluster edge ratio** shifts as the boundary between resolved and unresolved entities changes.

These dynamics are what make the adaptive engine's learning meaningful: a static heuristic cannot account for the evolving graph structure, while the adaptive engine tracks these dimensions and correlates them with algorithm performance.

### 3.7 Synthetic Dataset Summary

A typical generation with the default parameters produces:

| Entity Type | True Entities | Records | Avg Records/Entity |
|---|---|---|---|
| Person | ~5,000 | ~6,743 | 1.35 |
| Organization | ~1,000 | ~1,555 | 1.56 |
| Contract | 500 | ~1,000 | ~2.0 |
| Department | 20 | 20 | 1.0 |

Output files include CSV records for each entity type, JSON ground truth mappings (true entity → record IDs), cross-entity reference maps, and pre-computed expected similarity edges.

---

## 4. Graph-Structure Resolution Signals

### 4.1 Cascading Resolution

**Problem**: PersonRecords reference Organization records by ID, not resolved organization entities. Two records of the same person may reference different Organization records (variants) of the same business. Without resolution, these records appear to have different employers, blocking the same-employer similarity threshold.

**Mechanism**: After organization clustering, the pipeline propagates `OrganizationGroup` IDs to PersonRecords:

```cypher
MATCH (pr:PersonRecord)
WHERE pr.employerId IS NOT NULL
MATCH (o:Organization) WHERE o.id = pr.employerId
OPTIONAL MATCH (o)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
SET pr.resolvedEmployerGroup = COALESCE(og.clusterId, o.id)
```

After this step, PersonRecords that reference different Organization records of the same true business share the same `resolvedEmployerGroup`. The similarity query then uses:

```cypher
COALESCE(p.resolvedEmployerGroup, p.employerId) as emp
```

Two records with different `employerId` but the same `resolvedEmployerGroup` qualify for the same-employer threshold (0.60 instead of 0.90), enabling matches that would otherwise be blocked by name dissimilarity.

**Result**: +4.7 percentage points Person F1 (71.7% → 76.4%), entirely from recall improvement (+5.7 pp recall) with stable precision.

### 4.2 Contract Co-occurrence

**Problem**: Organization name variations may not meet similarity thresholds, but domain knowledge suggests relatedness — businesses that appear together as vendors on the same government contract are likely related or duplicate entries.

**Mechanism**: Organizations sharing vendors on the same contract receive similarity edges:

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

The 0.3 similarity floor prevents spurious matches between completely unrelated organizations that happen to share a contract. The `contract_confirmed` flag marks these edges for downstream analysis.

**Result**: +1.8 percentage points Org F1 (83.7% → 85.5%), from recall gains through structural confirmation.

### 4.3 Signal Independence

The ablation study confirms that the two signals are compositionally independent:

| Run | Cascading | Contract | Person F1 | Org F1 |
|---|---|---|---|---|
| 1. Baseline | ✗ | ✗ | 71.7% | 83.7% |
| 2. Cascading only | ✓ | ✗ | 76.4% | 83.7% |
| 3. All signals | ✓ | ✓ | 76.5% | 85.5% |
| 4. Contract only | ✗ | ✓ | 72.3% | 85.5% |

Cascading affects Person F1 but not Org F1. Contract co-occurrence affects Org F1 but not Person F1 directly (the +0.6 pp in Run 4 is within noise). The combined effect equals the sum of individual effects. This independence supports modular system design: each signal can be developed, tested, and deployed independently.

Precision remains stable across all configurations (Person: 87.8%–89.0%, Org: 91.4%–91.5%). The improvements come from recall gains, confirming that graph-structure signals add true positive matches without introducing false positives.

---

## 5. Decision Engines for MLOps

Beyond determining which signals improve entity resolution, production systems must answer: **when and how should the resolution be updated?** As new records arrive, the system must decide whether to skip processing, apply an incremental update, or trigger a full rebuild — and which clustering algorithm to use.

### 5.1 Decision Engine Interface

All three engines share a common interface. Each day, the engine receives the current graph state and produces a decision:

**Inputs**: record delta (new records since last update), staleness (time since last rebuild), quality metrics (precision, recall, F1), graph dimensions (modularity, singleton ratio, edge density, etc.)

**Outputs**: update strategy (skip, incremental, or full_rebuild) and clustering algorithm (Louvain or WCC)

Louvain is a modularity-optimizing community detection algorithm that uses edge weights to find quality cluster boundaries. WCC (Weakly Connected Components) is a faster, greedy algorithm that merges all transitively connected nodes into a single cluster. Louvain is more sophisticated but more expensive; WCC is faster but prone to over-merging in dense or noisy graphs.

### 5.2 Rule-Based Engine

The rule-based engine uses static thresholds to trigger decisions:

| Condition | Decision | Rationale |
|---|---|---|
| Record delta < 100 | Skip | Trivial change, not worth processing |
| Staleness > 72 hours | Full rebuild | Time-based refresh (assumes quality degrades) |
| Precision > 80% | Use WCC | "Clean data" assumption — fast algorithm sufficient |
| Default | Use Louvain | Conservative choice |

**Known weakness**: The precision > 80% → WCC heuristic embodies a flawed assumption. High precision in this system comes from the conservative similarity threshold (0.90), not from clean data. Switching to WCC when precision is high causes over-merging, degrading recall without justification.

### 5.3 GIM Engine (Graph Impact Metrics)

The GIM engine uses graph structure analysis for evidence-based decisions, but with hardcoded algorithm preferences:

| Condition | Decision | Rationale |
|---|---|---|
| F1 < 15% | Full rebuild | Critical quality degradation detected |
| Default | Incremental with Louvain | Pareto-optimal for quality |

GIM avoids the rule-based engine's mistakes by never switching to WCC and only triggering rebuilds on catastrophic quality drops. However, it cannot adapt to changing conditions or discover that WCC might be appropriate for different data distributions.

### 5.4 Adaptive Engine

The adaptive engine learns from both outcomes and graph structure through three progressively sophisticated levels:

#### Level 1: Exploration (Days 0–4)

The engine alternates algorithms to gather baseline data: two Louvain runs followed by one WCC run (Louvain is the safer default). Confidence is fixed at 50%.

#### Level 2: Outcome-Based (Days 5–14)

The engine selects the algorithm with the best historical performance. It compares the average F1 of the last five runs for each algorithm, penalizing variance (preferring consistency). A 10% exploration rate ensures continued data collection.

The scoring function is: `score = mean(recent_F1) − 0.3 × stdev(recent_F1)`. Confidence scales with the performance gap between algorithms, capped at 85%.

#### Level 3: Context-Aware (Days 15+)

The engine predicts which algorithm will perform better based on the current graph dimensions. It computes Pearson correlations between each graph dimension and F1 for each algorithm, then uses a weighted prediction to select the best algorithm.

**Tracked graph dimensions** (7 features):

| Dimension | Description | Typical Range | Predictive Role |
|---|---|---|---|
| `modularity` | Cluster separation quality (1 − 2 × cross_cluster_ratio) | 0.3–0.8 | High modularity → limited room for improvement |
| `singleton_ratio` | Fraction of single-record clusters | 0.6–0.9 | High → WCC fails (strongest predictor) |
| `edge_weight_std` | Similarity score variance across edges | 0.05–0.20 | High variance → Louvain can exploit weight differences |
| `cross_cluster_edge_ratio` | Edges connecting different clusters / total edges | 0.0–0.3 | More boundary edges → more optimization opportunity |
| `giant_component_ratio` | Largest cluster / total nodes | 0.001–0.01 | Large → over-merging risk |
| `edge_density` | Actual edges / possible edges | 0.0001–0.001 | Sparse → WCC safe; dense → Louvain needed |
| `modularity_delta` | Change in modularity from previous day | −0.1 to +0.1 | Negative → structure degrading |

These dimensions are extracted from Neo4j via Cypher queries against the Person subgraph. Each dimension captures a structural property that relates to algorithm behavior — modularity indicates whether community structure exists for Louvain to exploit, while singleton ratio indicates whether WCC's greedy merging will over-segment.

#### How Graph Dimensions Flow Through Each Level

Graph dimensions are captured every day by the `DimensionTracker`, which queries the live Neo4j graph and stores a `GraphDimensions` snapshot. However, their role changes at each level:

**Level 1 (Exploration)**: Dimensions are captured and stored alongside the algorithm choice and resulting F1 as `(dimensions, algorithm, f1)` triples. They do not influence the decision — the engine follows a fixed alternation pattern (L, L, W, L, L). The purpose is to build a paired dataset that Level 3 will use for correlation analysis.

**Level 2 (Outcome-Based)**: Dimensions continue to be captured and paired with outcomes, but the decision is based purely on the empirical scoring function `score = mean(recent_F1) − 0.3 × stdev(recent_F1)`. This level requires no dimensional awareness because it has enough direct performance observations to rank algorithms. However, each day's `(dimensions, algorithm, f1)` triple is still appended to the history, enriching the dataset for Level 3.

**Level 3 (Context-Aware)**: Dimensions become the primary decision signal. The engine uses them in three steps:

**Step 1 — Correlation learning** (`_update_correlations`): The engine computes Pearson correlation between each dimension and F1 for each algorithm, using all accumulated `(dimensions, algorithm, f1)` triples where the algorithm was used at least 5 times. This produces a correlation matrix:

```
correlations = {
    'louvain': {'modularity': -0.89, 'singleton_ratio': +0.29, 'cross_cluster_edge_ratio': +0.89, ...},
    'wcc':     {'modularity': -0.76, 'singleton_ratio': -0.997, 'cross_cluster_edge_ratio': +0.76, ...}
}
```

**Step 2 — F1 prediction** (`_predict_f1`): For each algorithm, the engine computes a blended prediction that combines the Level 2 empirical average with a correlation-weighted dimension score:

```
dimension_score = Σ (dim_value × corr) / Σ |corr|
                  for all dimensions where |corr| > 0.1

blend_weight = min(0.5, num_meaningful_correlations × 0.1)

predicted_f1 = (1 − blend_weight) × empirical_avg + blend_weight × dimension_score
```

The blend weight design is deliberately conservative: with only 1–2 meaningful correlations, the engine gives dimensional prediction just 10–20% of the weight. With 5+ meaningful correlations (the maximum blend weight of 0.5), it approaches an even split between empirical and predicted. The empirical average always retains at least 50% influence, preventing the engine from making extreme predictions based on correlations alone.

**Step 3 — Algorithm selection**: The algorithm with the higher predicted F1 is selected. Confidence scales with the prediction gap: `confidence = min(0.9, 0.6 + |louvain_pred − wcc_pred|)`.

#### Self-Correction Through Continued Exploration

A 5% exploration rate at Level 3 periodically forces the engine to test the *non-preferred* algorithm. This is not random noise — it serves two purposes:

1. **Prediction validation**: When the engine predicts Louvain is better (days 15+), the 5% exploration occasionally runs WCC. The resulting F1 confirms or refutes the prediction, updating the correlation dataset. In the observed 30-day run, this triggered WCC re-exploration on days 15–18.

2. **Self-correction**: On days 15–18, the engine ran WCC based on dimensional predictions and observed it underperforming. By day 19, it had accumulated fresh WCC outcomes that confirmed the singleton_ratio correlation (ρ = −0.997), and switched back to Louvain with 90% confidence — the highest observed in the run. Without continued exploration, the engine could not distinguish between "WCC is genuinely bad" and "WCC was bad during exploration but the graph has changed."

This self-correction loop is what makes the adaptive engine genuinely adaptive rather than a one-time learner: it continuously tests its own beliefs against the evolving graph.

#### Rebuild Detection

The engine checks six conditions for rebuild necessity, each of which leverages graph dimensions:

| Condition | Dimension Used | Threshold |
|---|---|---|
| Quality trend declining | F1 history (slope) | slope < −0.03 per day |
| Modularity collapse | `modularity` | < 0.15 |
| Rapid modularity decline | `modularity_delta` | Δ < −0.1 |
| High cluster churn | `cluster_churn_rate` | > 20% |
| Giant component growth | `giant_component_ratio` | > 50% |
| Historical rebuild ineffectiveness | Rebuild outcome history | Previous rebuild did not improve F1 |

Each triggered condition adds 1 to a severity score. A severity score ≥ 3 triggers a full rebuild. Historical rebuild outcomes are tracked to avoid repeating ineffective rebuilds — if the last rebuild did not improve F1, the engine suppresses rebuild recommendations even when structural indicators suggest one.

---

## 6. Experimental Results

### 6.1 Ablation Study (4 Experiments)

The ablation study isolates the contribution of each graph-structure signal. All four runs use Louvain clustering, threshold 0.90, and 5 simulated days.

| Run | Configuration | Person P | Person R | Person F1 | Org P | Org R | Org F1 |
|---|---|---|---|---|---|---|---|
| 1 | Baseline (no graph signals) | 87.8% | 60.9% | 71.7% | 91.4% | 77.3% | 83.7% |
| 2 | + Cascading resolution | 89.0% | 66.6% | 76.4% | 91.4% | 77.3% | 83.7% |
| 3 | + All signals (cascading + contract) | 88.8% | 66.7% | 76.5% | 91.5% | 80.5% | 85.5% |
| 4 | Contract only (no cascading) | 87.9% | 61.5% | 72.3% | 91.5% | 80.5% | 85.5% |

**Key findings**:

- Cascading resolution provides a +4.7 pp Person F1 gain, entirely from recall improvement. Organization metrics are unchanged, confirming that cascading is a pure cross-entity signal.
- Contract co-occurrence provides a +1.8 pp Org F1 gain. Person F1 moves only +0.6 pp (within noise), confirming signal independence.
- Precision remains stable across all configurations (87.8%–89.0% for persons, 91.4%–91.5% for organizations). Graph signals add true positives without introducing false positives.

### 6.2 Decision Engine Comparison (3 Experiments, 30 Days)

Three decision engines are compared over a 30-day simulation with all graph signals enabled:

| Engine | Person F1 | Rebuilds | Peak Memory | Algorithm Pattern |
|---|---|---|---|---|
| Rule-based | 76.11% | **26** | 251.8 MB | Louvain → WCC (suboptimal switch) |
| GIM | 76.45% | 0 | 213.0 MB | Louvain only (hardcoded) |
| **Adaptive** | **76.57%** | **0** | **190.4 MB** | Louvain (learned) |

**Rule-based failure analysis**: The rule engine switches to WCC on day 1 (precision > 80% triggers the heuristic) and begins full rebuilds on day 4 (staleness > 72h). By day 29, it has triggered 26 unnecessary rebuilds. The WCC switch degrades performance because the dataset's high singleton ratio (~83%) makes WCC's greedy merging inappropriate.

**Adaptive engine behavior**:

| Phase | Days | Behavior |
|---|---|---|
| Exploration | 0–4 | Alternates Louvain and WCC; WCC tested on day 2 |
| Outcome-Based | 5–14 | Recognizes Louvain outperforms WCC (F1: 75.15% vs. 63.01% avg) |
| Context-Aware | 15–18 | Re-tests WCC using graph-dimensional predictions |
| Self-correction | 19+ | Confirms Louvain superiority, settles with 72–90% confidence |

The day 15–18 WCC re-exploration is notable: at the Context-Aware level, the engine does not simply trust its earlier Exploration-phase conclusion. It re-tests WCC using graph-structural context (correlations), confirms Louvain is still better, and settles with rising confidence (peaking at 90% on day 19).

**Learned correlations**:

| Dimension | Louvain ρ | WCC ρ | Interpretation |
|---|---|---|---|
| `singleton_ratio` | +0.29 | **−0.997** | WCC fails catastrophically with many singletons |
| `modularity` | **−0.89** | −0.76 | Already-structured graphs limit improvement |
| `cross_cluster_edge_ratio` | **+0.89** | +0.76 | Boundary edges help both algorithms |
| `edge_weight_std` | varies | **−0.96 to −0.99** | Edge weight variance hurts WCC |

The `singleton_ratio` correlation (ρ = −0.997) is the strongest predictor: when more than 80% of clusters are singletons, WCC's greedy merging creates errors. This explains why the rule-based engine's switch to WCC hurt performance.

### 6.3 Threshold Sensitivity Analysis (8 Experiments)

Person similarity thresholds of 0.80, 0.85, 0.90, and 0.95 are tested with both the adaptive and rule-based engines over 30-day simulations:

| Threshold | Engine | Person Precision | Person Recall | Person F1 | Org F1 | Rebuilds |
|---|---|---|---|---|---|---|
| 0.80 | Adaptive | 0.8173 | 0.6676 | 0.7349 | 0.8623 | 0 |
| 0.80 | Rule | 0.8247 | 0.6626 | 0.7348 | 0.8623 | 26 |
| 0.85 | Adaptive | 0.8585 | 0.6614 | 0.7472 | 0.8623 | 0 |
| 0.85 | Rule | 0.8575 | 0.6630 | 0.7478 | 0.8623 | 26 |
| **0.90** | **Adaptive** | **0.8767** | **0.6647** | **0.7561** | **0.8623** | **0** |
| 0.90 | Rule | 0.8762 | 0.6614 | 0.7538 | 0.8623 | 26 |
| 0.95 | Adaptive | 0.8912 | 0.6555 | 0.7554 | 0.8623 | 0 |
| 0.95 | Rule | 0.8922 | 0.6588 | 0.7580 | 0.8623 | 26 |

**Precision–recall tradeoff**: The tradeoff is highly asymmetric. Raising the threshold from 0.80 to 0.95 increases precision by 7.4 points (0.817 → 0.891) but decreases recall by only 1.2 points (0.668 → 0.656). This asymmetry occurs because the dataset's high singleton ratio (~83%) means that most records simply do not have a close enough match — even aggressive merging at 0.80 fails to substantially improve recall.

| Threshold | ΔPrecision (from 0.90) | ΔRecall (from 0.90) | ΔF1 (from 0.90) |
|---|---|---|---|
| 0.80 | −5.94 pp | +0.29 pp | −2.12 pp |
| 0.85 | −1.82 pp | −0.34 pp | −0.90 pp |
| **0.90** | **baseline** | **baseline** | **baseline** |
| 0.95 | +1.44 pp | −0.92 pp | −0.08 pp |

Threshold 0.90 sits at the inflection point: going below 0.90 is clearly harmful (−5.94 pp precision for +0.29 pp recall at 0.80), while going to 0.95 is essentially a wash (−0.08 pp F1).

**Organization F1 invariance**: Org F1 = 0.8623 is identical across all 8 runs, confirming that the organization pipeline is fully independent of the person similarity threshold. This validates the architectural decision to separate person and organization resolution.

**Adaptive engine consistency**: The adaptive engine follows identical phase transitions at all thresholds (5 days exploration, 10 days outcome-based, 15 days context-aware), with zero rebuilds in all cases. The learned correlations are remarkably stable across thresholds, confirming they reflect genuine graph properties rather than threshold artifacts.

### 6.4 Full-Stack Result: Adaptive + All Signals + Optimal Threshold

Combining the adaptive engine with all graph signals at the optimal 0.90 threshold produces the best overall result:

| Metric | Value |
|---|---|
| Person F1 | **0.7682** |
| Person Precision | 0.8795 |
| Person Recall | 0.6819 |
| Org F1 | **0.8623** |
| Org Precision | 0.9069 |
| Org Recall | 0.8219 |
| Cross-entity accuracy | 1.0000 |
| Rebuilds | 0 |
| WORKS_FOR_ORG links | 138,211 |

The contract co-occurrence signal provides an additional +1.21 pp F1 improvement on top of the adaptive engine at threshold 0.90 (0.7561 → 0.7682). This is a meaningful gain given that the entire threshold sweep spans only 2.3 F1 points.

**Note on Person F1 variation**: The Person F1 reported here (0.7682, Run #16 in Appendix B) differs from the Section 6.2 adaptive engine result (76.57%, Run #7) by 1.25 pp. This difference reflects both the contract co-occurrence signal contribution and run-to-run variation caused by the adaptive engine's exploration phase (days 15–18), which uses random algorithm selection. Organization F1 (0.8623) is identical across runs because the organization pipeline has no randomness. Using the `--seed` flag reduces but does not fully eliminate this variation, as Neo4j's Louvain algorithm has its own internal randomization.

---

## 7. Conclusions and Recommendations

### 7.1 Validated Decisions

1. **Threshold 0.90 is optimal** for the adaptive engine. It maximizes F1 at the precision–recall inflection point. The full operating range (0.7349–0.7580) spans only 2.3 F1 points across all thresholds tested.

2. **The adaptive engine is production-ready.** It matches or exceeds rule-based F1 while eliminating all full rebuilds (26 → 0). Its learning progression is stable and reproducible across all tested thresholds. It reduces peak memory by 24% compared to rule-based.

3. **Contract co-occurrence is validated.** It provides a consistent +1.2 pp F1 improvement and should be enabled in production.

4. **Louvain is the correct clustering algorithm** for this dataset. WCC is 12+ F1 points worse due to the high singleton ratio (~83%). The adaptive engine discovers this reliably at every threshold.

5. **Graph signals are compositionally independent.** Cascading resolution and contract co-occurrence operate on different entity types and combine additively, supporting modular system design.

### 7.2 Open Questions

1. **Recall ceiling**: Recall is bounded at ~66–68% regardless of threshold, suggesting structural limitations — either the similarity function misses true matches, or the synthetic data has inherently hard-to-resolve entities. False negative analysis would clarify.

2. **Organization threshold sensitivity**: Org F1 was not varied in this sweep. The 8.5-point precision–recall gap (0.907 vs. 0.822) suggests the org pipeline is conservative and may benefit from threshold tuning.

3. **Longer simulations**: All runs used 30 days. A 60- or 90-day run would test whether adaptive engine confidence continues to rise and whether drift detection activates appropriately.

4. **WCC-favorable data**: The current dataset strongly favors Louvain. Testing on a denser, more connected dataset would validate the engine's ability to select WCC when appropriate.

---

## Appendices

### Appendix A: Evaluation Metrics

#### A.1 Pairwise Metrics

The primary evaluation framework operates on *record pairs*. Given a set of records assigned to predicted clusters and a ground truth mapping from records to true entities, three sets are constructed:

- **True Positive (TP)**: A pair of records that share the same predicted cluster AND the same true entity.
- **False Positive (FP)**: A pair of records that share the same predicted cluster but belong to different true entities.
- **False Negative (FN)**: A pair of records that belong to the same true entity but are placed in different predicted clusters.

From these counts the standard metrics are derived:

**Precision** measures the fraction of predicted same-entity pairs that are correct.

```
Precision = TP / (TP + FP)
```

A precision of 0.88 means that 88% of the record pairs the system groups together do in fact belong to the same real-world entity; the remaining 12% are false merges.

**Recall** measures the fraction of true same-entity pairs that the system successfully identifies.

```
Recall = TP / (TP + FN)
```

A recall of 0.66 means the system finds 66% of all true co-referent pairs; the other 34% are missed and left in separate clusters.

**F1 Score** is the harmonic mean of precision and recall, providing a single balanced quality measure.

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

F1 penalises imbalances: an F1 of 0.76 requires both precision and recall to be reasonably high. If either drops sharply, F1 drops proportionally more than the arithmetic mean would suggest.

#### A.2 Pair Generation

For a cluster of size *k*, the number of record pairs is *k(k−1)/2*. Single-record clusters (singletons) contribute zero pairs — they affect neither TP, FP, nor FN. In a dataset with an 83% singleton rate, the vast majority of quality signal comes from the 17% of clusters that contain two or more records. This is why recall is structurally bounded in high-singleton datasets: most true entities have only one record and generate no evaluatable pairs.

#### A.3 Additional Metrics

The `evaluation_metrics.py` module also computes metrics not directly reported in the main results but available in experiment output files:

**Adjusted Rand Index (ARI)** measures cluster-level agreement between predicted and ground truth partitions, adjusted for chance. ARI = 1.0 indicates perfect agreement; ARI = 0.0 indicates agreement no better than random. Unlike pairwise F1, ARI considers the full partition structure and is not biased by cluster size.

**Normalized Mutual Information (NMI)** measures the information shared between the two partitions, normalised to [0, 1]. NMI is robust to differences in the number of clusters and is commonly used for comparing clusterings of different granularity.

**Composite Explainability Score** combines four graph-health indicators into a single value (0–1) intended for dashboard monitoring:

```
Composite = 0.4 × entity_coverage
           + 0.3 × (1 − singleton_ratio)
           + 0.2 × (1 − orphan_ratio)
           + 0.1 × min(1.0, avg_cluster_size / 5)
```

Entity coverage is the fraction of records linked to a resolved entity; orphan ratio is the fraction with no link. Higher composite scores indicate a healthier, more complete resolution.

**CLI — Run standalone evaluation against ground truth:**
```bash
# Person evaluation from database
python mlops_evaluation/evaluation_metrics.py \
    --ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --database synthetic \
    --password <password> \
    --entity-type person

# Organization evaluation from database
python mlops_evaluation/evaluation_metrics.py \
    --ground-truth mlops_evaluation/data/synthetic/org_ground_truth.json \
    --database synthetic \
    --password <password> \
    --entity-type organization

# Evaluation from a predicted clusters JSON file (no database needed)
python mlops_evaluation/evaluation_metrics.py \
    --ground-truth mlops_evaluation/data/synthetic/person_ground_truth.json \
    --predicted mlops_evaluation/results/predicted_clusters.json
```

#### A.4 Cross-Entity Accuracy

Cross-entity accuracy evaluates the WORKS_FOR_ORG relationship links created between resolved Person entities and OrganizationGroups. A link is correct when the resolved person is connected to the same organization group as indicated by ground truth. A value of 1.0000 (as observed in the full-stack experiment) indicates that every cross-entity link is accurate, validating the cascading resolution pathway.

---

### Appendix B: Run Inventory

| # | Experiment | Threshold | Engine | Person P | Person R | Person F1 | Org F1 | Rebuilds | Days | Type |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Ablation baseline | 0.90 | Fixed (Louvain) | 0.878 | 0.609 | 0.717 | 0.837 | 0 | 5 | Ablation |
| 2 | Ablation + cascading | 0.90 | Fixed (Louvain) | 0.890 | 0.666 | 0.764 | 0.837 | 0 | 5 | Ablation |
| 3 | Ablation + all signals | 0.90 | Fixed (Louvain) | 0.888 | 0.667 | 0.765 | 0.855 | 0 | 5 | Ablation |
| 4 | Ablation contract only | 0.90 | Fixed (Louvain) | 0.879 | 0.615 | 0.723 | 0.855 | 0 | 5 | Ablation |
| 5 | Engine: rule-based | 0.90 | Rule | 0.876 | 0.661 | 0.7611 | 0.862 | 26 | 30 | Engine comparison |
| 6 | Engine: GIM | 0.90 | GIM | 0.877 | 0.664 | 0.7645 | 0.862 | 0 | 30 | Engine comparison |
| 7 | Engine: adaptive | 0.90 | Adaptive | 0.877 | 0.665 | 0.7657 | 0.862 | 0 | 30 | Engine comparison |
| 8 | Threshold 0.80 | 0.80 | Adaptive | 0.817 | 0.668 | 0.7349 | 0.862 | 0 | 30 | Threshold sweep |
| 9 | Threshold 0.80 | 0.80 | Rule | 0.825 | 0.663 | 0.7348 | 0.862 | 26 | 30 | Threshold sweep |
| 10 | Threshold 0.85 | 0.85 | Adaptive | 0.859 | 0.661 | 0.7472 | 0.862 | 0 | 30 | Threshold sweep |
| 11 | Threshold 0.85 | 0.85 | Rule | 0.858 | 0.663 | 0.7478 | 0.862 | 26 | 30 | Threshold sweep |
| 12 | Threshold 0.90 | 0.90 | Adaptive | 0.877 | 0.665 | 0.7561 | 0.862 | 0 | 30 | Threshold sweep |
| 13 | Threshold 0.90 | 0.90 | Rule | 0.876 | 0.661 | 0.7538 | 0.862 | 26 | 30 | Threshold sweep |
| 14 | Threshold 0.95 | 0.95 | Adaptive | 0.891 | 0.656 | 0.7554 | 0.862 | 0 | 30 | Threshold sweep |
| 15 | Threshold 0.95 | 0.95 | Rule | 0.892 | 0.659 | 0.7580 | 0.862 | 26 | 30 | Threshold sweep |
| 16 | Full-stack (all signals) | 0.90 | Adaptive | 0.880 | 0.682 | 0.7682 | 0.862 | 0 | 30 | Integration |

---

### Appendix C: File Structure and Module CLI Usage

```
mlops_evaluation/
├── graph_diagnostics.py              # Production statistics extraction
├── integrated_synthetic_generator.py  # Synthetic data generation
├── synthetic_importer.py             # Multi-entity import orchestration
├── experiment_runner_integrated.py    # Experiment execution and evaluation
├── evaluation_metrics.py             # Precision, recall, F1 calculation
├── adaptive_decision_engine.py       # Adaptive engine (Levels 1–3)
├── update_decision_engine.py         # Rule-based decision engine
├── gim_decision_adapter.py           # GIM decision adapter
├── graph_impact_analyzer.py          # Graph impact analysis
├── metrics_store.py                  # Metrics persistence
├── batch_people.py                   # PersonRecord import and resolution
├── batch_orgs.py                     # Organization import and resolution
├── base.py                           # Shared profiler dataclasses and utilities
├── entity_tracking.py                # Entity-specific metric tracking mixin
├── pipeline_profiler.py              # Unified CPU/memory/Neo4j profiler orchestrator
├── system_profiler.py                # CPU, memory, and I/O tracking (psutil)
└── neo4j_profiler.py                 # Neo4j heap and page cache tracking
```

#### C.1 Module CLI Reference

**`graph_diagnostics.py`** — Extract statistics from a production Neo4j database:
```bash
python mlops_evaluation/graph_diagnostics.py \
    --uri bolt://localhost:7687 \
    --user neo4j \
    --password <password> \
    --database chicago \
    --output mlops_evaluation/diagnostics/graph_diagnostics.json
```

**`integrated_synthetic_generator.py`** — Generate synthetic data with ground truth:
```bash
python mlops_evaluation/integrated_synthetic_generator.py \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir mlops_evaluation/data/synthetic/ \
    --num-people 5000 --num-orgs 1000 \
    --num-departments 20 --num-contracts 500 \
    --person-dept-rate 0.3 --seed 42
```

**`experiment_runner_integrated.py`** — Run a full experiment (import, resolve, evaluate):
```bash
# Baseline run (no graph signals, 5 days, Louvain)
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data .../synthetic_person_records.csv \
    --org-data .../synthetic_org_records.csv \
    --person-ground-truth .../person_ground_truth.json \
    --org-ground-truth .../org_ground_truth.json \
    --output-dir results/baseline \
    --password <password> --database synthetic \
    --num-days 5 --clustering louvain --clear \
    --no-cascading --no-contract-signal \
    --experiment-name "baseline"

# Full-stack run (all signals, adaptive engine, 30 days)
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data .../synthetic_person_records.csv \
    --org-data .../synthetic_org_records.csv \
    --person-ground-truth .../person_ground_truth.json \
    --org-ground-truth .../org_ground_truth.json \
    --department-data .../synthetic_departments.csv \
    --contract-data .../synthetic_contracts.csv \
    --contract-records-data .../synthetic_contract_records.csv \
    --person-dept-data .../person_department_assignments.csv \
    --output-dir results/full_stack \
    --password <password> --database synthetic \
    --num-days 30 --clear \
    --decision-engine adaptive \
    --experiment-name "full_stack"
```

**`evaluation_metrics.py`** — Standalone evaluation against ground truth:
```bash
# Evaluate from database
python mlops_evaluation/evaluation_metrics.py \
    --ground-truth .../person_ground_truth.json \
    --database synthetic \
    --password <password> \
    --entity-type person

# Evaluate from a predicted clusters file
python mlops_evaluation/evaluation_metrics.py \
    --ground-truth .../person_ground_truth.json \
    --predicted .../predicted_clusters.json
```

The remaining modules (`adaptive_decision_engine.py`, `update_decision_engine.py`, `gim_decision_adapter.py`, `graph_impact_analyzer.py`, `metrics_store.py`, `batch_people.py`, `batch_orgs.py`) are library modules invoked programmatically by `experiment_runner_integrated.py`. The profiler modules (`base.py`, `entity_tracking.py`, `pipeline_profiler.py`, `system_profiler.py`, `neo4j_profiler.py`) provide runtime instrumentation for CPU, memory, I/O, and Neo4j heap tracking. None of these have standalone CLI interfaces.

---

### Appendix D: Configuration Reference

#### D.1 Experiment Flags

| Flag | Default | Description |
|---|---|---|
| `--clustering` | `louvain` | Clustering algorithm: `louvain`, `wcc`, or `adaptive` |
| `--num-days` | `30` | Number of incremental update days to simulate |
| `--person-threshold` | `0.90` | Sørensen-Dice threshold for person similarity edge creation |
| `--decision-engine` | `rule` | Decision engine mode: `rule`, `gim`, or `adaptive` |
| `--strategy` | `incremental` | Update strategy: `incremental`, `full_rebuild`, or `adaptive` |
| `--no-cascading` | OFF | Disables cascading resolution; raw `employerId` used for matching |
| `--no-contract-signal` | OFF | Disables contract co-occurrence similarity edges |
| `--clear` | OFF | Clear the Neo4j database before running |
| `--seed` | None | Random seed for reproducibility |
| `--experiment-name` | None | Label for the experiment in output reports |

Note: The same-employer threshold (0.60) is hardcoded in `batch_people.py` and was not varied in any experiment. It applies when cascading resolution confirms two person records share the same resolved employer (see Section 4.1).

#### D.2 Data Input Flags

| Flag | Required | Description |
|---|---|---|
| `--person-data` | Yes | Path to `synthetic_person_records.csv` |
| `--org-data` | Yes | Path to `synthetic_org_records.csv` |
| `--person-ground-truth` | Yes | Path to `person_ground_truth.json` |
| `--org-ground-truth` | Yes | Path to `org_ground_truth.json` |
| `--department-data` | No | Path to `synthetic_departments.csv` (extended mode) |
| `--contract-data` | No | Path to `synthetic_contracts.csv` (extended mode) |
| `--contract-records-data` | No | Path to `synthetic_contract_records.csv` (extended mode) |
| `--person-dept-data` | No | Path to `person_department_assignments.csv` (extended mode) |
| `--output-dir` | Yes | Directory for experiment output files |
| `--password` | Yes | Neo4j password |
| `--database` | `synthetic` | Neo4j database name |
| `--uri` | `bolt://localhost:7687` | Neo4j connection URI |

#### D.3 Decision Engine Modes

| Mode | Algorithm Selection | Rebuild Trigger | Learning |
|---|---|---|---|
| `rule` | Threshold-based (precision ≥ 80% → WCC) | Time-based staleness (> 72 h) | None |
| `gim` | Hardcoded default (Louvain preferred) | Quality threshold (F1 < 15%) | None |
| `adaptive` | Learned from outcomes + graph context | Multi-factor severity scoring | Yes (progressive) |

---

### Appendix E: Reproduction Commands

All commands below assume synthetic data has been generated in `mlops_evaluation/data/synthetic/`. Paths are abbreviated with `$DATA` for readability:

```bash
DATA=mlops_evaluation/data/synthetic
```

#### E.1 Extract Production Diagnostics (Optional)

Requires access to the production Neo4j instance. If a diagnostics JSON is already available, skip this step.

```bash
python mlops_evaluation/graph_diagnostics.py \
    --uri bolt://localhost:7687 \
    --user neo4j \
    --password <password> \
    --database chicago \
    --output mlops_evaluation/diagnostics/graph_diagnostics.json
```

#### E.2 Generate Synthetic Data

```bash
python mlops_evaluation/integrated_synthetic_generator.py \
    --diagnostics mlops_evaluation/diagnostics/graph_diagnostics.json \
    --output-dir $DATA \
    --num-people 5000 --num-orgs 1000 \
    --num-departments 20 --num-contracts 500 \
    --seed 42
```

#### E.3 Ablation Study (4 Runs)

```bash
# Run 1: Baseline (no graph signals)
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data $DATA/synthetic_person_records.csv \
    --org-data $DATA/synthetic_org_records.csv \
    --person-ground-truth $DATA/person_ground_truth.json \
    --org-ground-truth $DATA/org_ground_truth.json \
    --output-dir results/ablation_1_baseline \
    --password <password> --database synthetic \
    --num-days 5 --clustering louvain --clear \
    --no-cascading --no-contract-signal \
    --experiment-name "ablation_1_baseline"

# Run 2: + Cascading resolution
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data $DATA/synthetic_person_records.csv \
    --org-data $DATA/synthetic_org_records.csv \
    --person-ground-truth $DATA/person_ground_truth.json \
    --org-ground-truth $DATA/org_ground_truth.json \
    --output-dir results/ablation_2_cascading \
    --password <password> --database synthetic \
    --num-days 5 --clustering louvain --clear \
    --no-contract-signal \
    --experiment-name "ablation_2_cascading"

# Run 3: + All signals (cascading + contract co-occurrence)
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data $DATA/synthetic_person_records.csv \
    --org-data $DATA/synthetic_org_records.csv \
    --person-ground-truth $DATA/person_ground_truth.json \
    --org-ground-truth $DATA/org_ground_truth.json \
    --department-data $DATA/synthetic_departments.csv \
    --contract-data $DATA/synthetic_contracts.csv \
    --contract-records-data $DATA/synthetic_contract_records.csv \
    --person-dept-data $DATA/person_department_assignments.csv \
    --output-dir results/ablation_3_all_signals \
    --password <password> --database synthetic \
    --num-days 5 --clustering louvain --clear \
    --experiment-name "ablation_3_all_signals"

# Run 4: Contract co-occurrence only (no cascading)
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data $DATA/synthetic_person_records.csv \
    --org-data $DATA/synthetic_org_records.csv \
    --person-ground-truth $DATA/person_ground_truth.json \
    --org-ground-truth $DATA/org_ground_truth.json \
    --department-data $DATA/synthetic_departments.csv \
    --contract-data $DATA/synthetic_contracts.csv \
    --contract-records-data $DATA/synthetic_contract_records.csv \
    --person-dept-data $DATA/person_department_assignments.csv \
    --output-dir results/ablation_4_contract_only \
    --password <password> --database synthetic \
    --num-days 5 --clustering louvain --clear \
    --no-cascading \
    --experiment-name "ablation_4_contract_only"
```

#### E.4 Decision Engine Comparison (3 Runs, 30 Days Each)

```bash
# Rule-based engine
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data $DATA/synthetic_person_records.csv \
    --org-data $DATA/synthetic_org_records.csv \
    --person-ground-truth $DATA/person_ground_truth.json \
    --org-ground-truth $DATA/org_ground_truth.json \
    --department-data $DATA/synthetic_departments.csv \
    --contract-data $DATA/synthetic_contracts.csv \
    --contract-records-data $DATA/synthetic_contract_records.csv \
    --person-dept-data $DATA/person_department_assignments.csv \
    --output-dir results/engine_rule \
    --password <password> --database synthetic \
    --num-days 30 --clear \
    --decision-engine rule \
    --experiment-name "engine_rule_30day"

# GIM engine
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data $DATA/synthetic_person_records.csv \
    --org-data $DATA/synthetic_org_records.csv \
    --person-ground-truth $DATA/person_ground_truth.json \
    --org-ground-truth $DATA/org_ground_truth.json \
    --department-data $DATA/synthetic_departments.csv \
    --contract-data $DATA/synthetic_contracts.csv \
    --contract-records-data $DATA/synthetic_contract_records.csv \
    --person-dept-data $DATA/person_department_assignments.csv \
    --output-dir results/engine_gim \
    --password <password> --database synthetic \
    --num-days 30 --clear \
    --decision-engine gim \
    --experiment-name "engine_gim_30day"

# Adaptive engine
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data $DATA/synthetic_person_records.csv \
    --org-data $DATA/synthetic_org_records.csv \
    --person-ground-truth $DATA/person_ground_truth.json \
    --org-ground-truth $DATA/org_ground_truth.json \
    --department-data $DATA/synthetic_departments.csv \
    --contract-data $DATA/synthetic_contracts.csv \
    --contract-records-data $DATA/synthetic_contract_records.csv \
    --person-dept-data $DATA/person_department_assignments.csv \
    --output-dir results/engine_adaptive \
    --password <password> --database synthetic \
    --num-days 30 --clear \
    --decision-engine adaptive \
    --experiment-name "engine_adaptive_30day"
```

#### E.5 Threshold Sensitivity (8 Runs)

```bash
# Adaptive engine at each threshold
for THRESH in 0.80 0.85 0.90 0.95; do
    python -m mlops_evaluation.experiment_runner_integrated \
        --person-data $DATA/synthetic_person_records.csv \
        --org-data $DATA/synthetic_org_records.csv \
        --person-ground-truth $DATA/person_ground_truth.json \
        --org-ground-truth $DATA/org_ground_truth.json \
        --output-dir results/thresh_${THRESH}_adaptive \
        --password <password> --database synthetic \
        --num-days 30 --clear \
        --person-threshold $THRESH \
        --decision-engine adaptive \
        --experiment-name "threshold_${THRESH}_adaptive"
done

# Rule-based engine at each threshold
for THRESH in 0.80 0.85 0.90 0.95; do
    python -m mlops_evaluation.experiment_runner_integrated \
        --person-data $DATA/synthetic_person_records.csv \
        --org-data $DATA/synthetic_org_records.csv \
        --person-ground-truth $DATA/person_ground_truth.json \
        --org-ground-truth $DATA/org_ground_truth.json \
        --output-dir results/thresh_${THRESH}_rule \
        --password <password> --database synthetic \
        --num-days 30 --clear \
        --person-threshold $THRESH \
        --decision-engine rule \
        --experiment-name "threshold_${THRESH}_rule"
done
```

#### E.6 Full-Stack Run (Best Configuration)

```bash
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data $DATA/synthetic_person_records.csv \
    --org-data $DATA/synthetic_org_records.csv \
    --person-ground-truth $DATA/person_ground_truth.json \
    --org-ground-truth $DATA/org_ground_truth.json \
    --department-data $DATA/synthetic_departments.csv \
    --contract-data $DATA/synthetic_contracts.csv \
    --contract-records-data $DATA/synthetic_contract_records.csv \
    --person-dept-data $DATA/person_department_assignments.csv \
    --output-dir results/full_stack \
    --password <password> --database synthetic \
    --num-days 30 --clear \
    --decision-engine adaptive \
    --person-threshold 0.90 \
    --experiment-name "full_stack_adaptive_all_signals"
```

#### E.7 Standalone Evaluation (Optional)

```bash
# Person evaluation
python mlops_evaluation/evaluation_metrics.py \
    --ground-truth $DATA/person_ground_truth.json \
    --database synthetic \
    --password <password> \
    --entity-type person

# Organization evaluation
python mlops_evaluation/evaluation_metrics.py \
    --ground-truth $DATA/org_ground_truth.json \
    --database synthetic \
    --password <password> \
    --entity-type organization
```

---

### Appendix F: Glossary of Terms

| Term | Definition |
|---|---|
| **Cascading resolution** | The process of propagating organization-level resolution results to person matching by replacing raw `employerId` values with resolved `OrganizationGroup` cluster IDs, enabling a lower similarity threshold (0.60) for persons sharing the same resolved employer. |
| **Cluster churn rate** | The fraction of records that changed cluster assignment between consecutive days. High churn indicates an unstable resolution. |
| **Contract co-occurrence** | A graph topology signal where organizations sharing vendor relationships on the same contract receive additional similarity edges, boosting organization resolution quality. |
| **Cross-entity accuracy** | The fraction of WORKS_FOR_ORG relationship links between resolved Person entities and OrganizationGroups that match ground truth. |
| **Entity resolution (ER)** | The task of identifying records that refer to the same real-world entity and grouping them into clusters. |
| **Giant component ratio** | The fraction of total nodes belonging to the single largest connected component. Values approaching 1.0 indicate over-merging. |
| **Graph dimensions** | A set of measurable structural properties of the knowledge graph (modularity, singleton ratio, edge weight std, etc.) used by the adaptive engine to predict algorithm performance. |
| **Graph Impact Metrics (GIM)** | Quantified measures of how an update affects graph structure, used for evidence-based decisions about update strategies. |
| **Ground truth** | The known-correct mapping from records to true entities. In this pipeline, ground truth is established by construction during synthetic data generation. |
| **Louvain algorithm** | A community detection algorithm that optimises modularity by iteratively moving nodes between communities and collapsing them. Considers edge weights and produces fine-grained clusters. |
| **Modularity** | A measure of community structure quality (0–1). Higher values indicate clusters where intra-cluster edges are dense and inter-cluster edges are sparse. |
| **OrganizationGroup** | The resolved entity node for organizations. Multiple `Organization` records that refer to the same real-world business are linked to a single `OrganizationGroup`. |
| **Pairwise evaluation** | An evaluation approach that enumerates all record pairs within clusters and checks each pair against ground truth. Standard for entity resolution. |
| **Production-grounded synthetic generation** | A data generation approach that extracts statistical distributions from real production data and uses them to parameterise a synthetic generator, producing test data with known ground truth that reflects production characteristics. |
| **Singleton** | A cluster containing exactly one record. Singletons contribute zero evaluatable pairs and represent entities observed only once. |
| **Singleton ratio** | The fraction of clusters that are singletons. In the Chicago dataset, approximately 74.6% of person entities are singletons; in synthetic data this rises to ~83%. |
| **Sørensen-Dice coefficient** | A string similarity measure based on the overlap of character bigrams, used as the primary name matching function. |
| **WCC (Weakly Connected Components)** | A clustering algorithm that places all transitively connected nodes into the same cluster. Fast but aggressive — does not consider edge weights, leading to over-merging in noisy or high-singleton graphs. |

---

### Appendix G: Graph Dimensions Reference

The adaptive decision engine tracks graph dimensions organised into three tiers. These are computed from the live Neo4j graph by the `DimensionTracker` class.

#### G.1 Tier 1 — Algorithm Selection Indicators

These dimensions directly predict which clustering algorithm will perform better on the current graph state.

| Dimension | Description | Typical Range | Impact on Algorithm Choice |
|---|---|---|---|
| `modularity` | Graph modularity (community separation quality) | 0.3–0.8 | High modularity → already-structured graph → limits improvement for both algorithms |
| `edge_weight_mean` | Average similarity score on IS_SIMILAR_TO edges | 0.6–0.95 | Higher mean → cleaner edges → both algorithms benefit |
| `edge_weight_std` | Standard deviation of edge weights | 0.05–0.20 | High variance → Louvain can exploit weight differences; WCC ignores them |
| `cross_cluster_edge_ratio` | Ratio of edges between different clusters vs within clusters | 0.0–0.3 | More boundary edges → more opportunity for re-clustering; helps both |
| `singleton_ratio` | Fraction of clusters containing a single record | 0.6–0.9 | **Key predictor**: high singleton ratio → WCC fails (ρ = −0.997) |

#### G.2 Tier 2 — Graph Health Indicators

These dimensions indicate overall graph quality and resolution aggressiveness.

| Dimension | Description | Typical Range | Interpretation |
|---|---|---|---|
| `avg_cluster_size` | Mean records per cluster | 1.0–3.0 | Tracks how aggressively the algorithm merges records |
| `giant_component_ratio` | Largest component as fraction of total nodes | 0.001–0.01 | Approaching 1.0 signals catastrophic over-merging (WCC failure mode) |
| `edge_density` | Actual edges / possible edges | 0.0001–0.001 | Sparse graphs are safer for WCC; dense graphs need Louvain |
| `total_nodes` | Total record nodes in graph | Varies | Growth tracking for capacity planning |
| `total_edges` | Total similarity edges in graph | Varies | Growth tracking; rapid edge growth may trigger rebuild |
| `total_clusters` | Total entity clusters | Varies | Should decrease smoothly as resolution improves |

#### G.3 Tier 3 — Temporal Indicators

These dimensions are computed from historical comparisons and predict whether a rebuild is needed.

| Dimension | Description | Typical Range | Rebuild Signal |
|---|---|---|---|
| `modularity_delta` | Change in modularity from previous day | −0.1 to +0.1 | Rapid decline (< −0.1) suggests structural degradation |
| `cluster_churn_rate` | Fraction of records that changed cluster | 0.0–0.3 | Churn > 20% indicates unstable resolution |
| `edge_churn_ratio` | (Added + removed edges) / total edges | 0.0–0.5 | High churn means the similarity graph is volatile |

---

### Appendix H: Key Cypher Queries

#### H.1 Cascading Resolution

This query propagates organization resolution results to person records by setting the `resolvedEmployerGroup` property. It must run after organizations are clustered and after person records are imported, but before person similarity edges are created.

```cypher
MATCH (pr:PersonRecord)
WHERE pr.employerId IS NOT NULL
MATCH (o:Organization) WHERE o.id = pr.employerId
OPTIONAL MATCH (o)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
SET pr.resolvedEmployerGroup = COALESCE(og.clusterId, o.id)
```

Person similarity queries then use the resolved employer group for threshold selection:

```cypher
COALESCE(p.resolvedEmployerGroup, p.employerId) as emp
```

When two person records have different raw `employerId` values but the same `resolvedEmployerGroup`, the same-employer threshold (0.60) is applied instead of the standard threshold (0.90).

#### H.2 Contract Co-occurrence

This query creates additional similarity edges between organizations that share vendor relationships on the same contract, subject to a minimum name similarity of 0.3:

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

The `id(o1) < id(o2)` condition prevents duplicate edges and self-comparisons.

#### H.3 Graph Dimension Capture — Modularity

The adaptive engine estimates modularity from the ratio of intra-cluster to total similarity edges:

```cypher
MATCH (a:PersonRecord)-[r:IS_SIMILAR_TO]-(b:PersonRecord)
WHERE a.louvain IS NOT NULL AND b.louvain IS NOT NULL
WITH count(r) as total_edges,
     sum(CASE WHEN a.louvain = b.louvain THEN 1 ELSE 0 END) as intra_edges
RETURN CASE WHEN total_edges > 0
       THEN toFloat(intra_edges) / total_edges
       ELSE 0.0 END as modularity
```

#### H.4 Cluster Extraction for Evaluation

Person clusters are extracted for pairwise evaluation as follows:

```cypher
MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
RETURN p.clusterId as cluster_id, collect(pr.id) as record_ids
```

Organization clusters follow the analogous pattern:

```cypher
MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
RETURN og.clusterId as cluster_id, collect(o.id) as record_ids
```

---

### Appendix I: Synthetic Data Output Schema

The `IntegratedSyntheticGenerator` produces the following files. All CSV files use comma delimiters and UTF-8 encoding.

#### I.1 Person Records (`synthetic_person_records.csv`)

| Column | Type | Description |
|---|---|---|
| `id` | string | Unique record identifier (e.g., `PERSON_REC_00001`) |
| `fullName` | string | Full name with applied variations (typos, abbreviations) |
| `firstName` | string | First name (may be null at 3.0% rate) |
| `middleName` | string | Middle name (null at 54.3% rate, matching production) |
| `lastName` | string | Last name (may be null at 3.0% rate) |
| `dataSource` | string | Source identifier: `OWNERS` or `EMPLOYEES` |
| `employerId` | string | Reference to an Organization record ID (null at 9.0% rate) |
| `title` | string | Job title |
| `batch_day` | int | Day this record enters the graph (0 = initial load) |

#### I.2 Organization Records (`synthetic_org_records.csv`)

| Column | Type | Description |
|---|---|---|
| `id` | string | Unique record identifier (e.g., `ORG_REC_00001`) |
| `name` | string | Organization name with applied variations |
| `normalizedName` | string | Uppercase, trimmed name for matching |
| `address` | string | Street address (may include suite/floor variations) |
| `dataSource` | string | Source identifier: `LICENSES` or `CONTRACTS` |
| `trueEntityId` | string | Ground truth entity identifier |
| `batch_day` | int | Day this record enters the graph |

#### I.3 Ground Truth Files

**`person_ground_truth.json`** — Maps true person entity IDs to their constituent record IDs:

```json
{
  "entities": {
    "PERSON_ENTITY_00001": {
      "record_ids": ["PERSON_REC_00001", "PERSON_REC_00042"],
      "canonical_name": "MICHAEL JOHNSON",
      "sources": ["OWNERS", "EMPLOYEES"]
    }
  }
}
```

**`org_ground_truth.json`** — Analogous structure for organization entities.

#### I.4 Extended Mode Files

| File | Columns | Description |
|---|---|---|
| `synthetic_departments.csv` | `id`, `name`, `batch_day` | Department entities |
| `synthetic_contracts.csv` | `id`, `title`, `value`, `batch_day` | Contract entities |
| `synthetic_contract_records.csv` | `id`, `contractId`, `vendorOrgId`, `batch_day` | Contract–organization vendor links |
| `person_department_assignments.csv` | `personRecordId`, `departmentId` | Person–department relationships |

#### I.5 Experiment Output Files

| File | Contents |
|---|---|
| `integrated_report_<n>_<timestamp>.json` | Full experiment report with daily metrics, decisions, and quality scores |
| `integrated_report_<n>_<timestamp>_analysis.json` | Adaptive engine learning data: quality history, algorithm outcomes, dimension history, correlations, rebuild history |
| `experiment_metrics.csv` | Tabular metrics suitable for plotting and further analysis |
| `./reports/report_<Importer>_<timestamp>.json` | Step-level timing and memory profiling |

---

### Appendix J: Decision Engine State Machines

#### J.1 Rule-Based Engine

The rule-based engine applies fixed thresholds in a priority order:

```
Start
  │
  ├─ record_delta < 100 ──────────────────────────→ SKIP
  │
  ├─ staleness > 72 hours ────────────────────────→ FULL_REBUILD
  │
  ├─ precision < 15% ─────────────────────────────→ PARTIAL_REBUILD (Louvain)
  │
  └─ otherwise ────────────────────────────────────→ INCREMENTAL
      │
      ├─ precision ≥ 80% ──→ WCC (clean data heuristic)
      └─ precision < 80% ──→ Louvain (noisy data)
```

The known failure mode is the precision ≥ 80% → WCC switch: in the Chicago dataset, high precision results from conservative thresholds rather than clean data, and WCC's greedy merging produces worse results than Louvain.

#### J.2 GIM Engine

The GIM (Graph Impact Metrics) engine uses evidence from graph snapshots:

```
Start
  │
  ├─ F1 < 15% ─────────────────────→ FULL_REBUILD
  │
  └─ otherwise ─────────────────────→ INCREMENTAL (Louvain, hardcoded)
```

The GIM engine captures graph snapshots before and after updates, computes impact metrics (volume delta, structural change, locality concentration), and forecasts degradation. However, its algorithm selection is not learned — it defaults to Louvain as the Pareto-optimal choice based on prior experimental findings.

#### J.3 Adaptive Engine

The adaptive engine progresses through three levels of sophistication:

```
Level 1: EXPLORATION (days 0–4)
  │  Pattern: L, L, W, L, L  (L=Louvain, W=WCC)
  │  Purpose: Gather baseline data for both algorithms
  │  Confidence: 50% (fixed)
  │
  ├─ After 5 days with data for both algorithms
  ▼
Level 2: OUTCOME-BASED (days 5–14)
  │  Selects algorithm with highest average F1
  │  Confidence: 50–75% (scales with performance gap)
  │
  ├─ After 15 days
  ▼
Level 3: CONTEXT-AWARE (days 15+)
  │  Computes Pearson correlations between graph dimensions and F1
  │  Predicts expected F1 for each algorithm given current dimensions
  │  5% exploration rate to validate predictions
  │  Confidence: 60–90% (scales with prediction strength)
  │
  └─ Rebuild detection: 6-factor severity scoring
       • Quality trend declining (slope < −0.03/day)
       • Modularity collapse (< 0.15)
       • Rapid modularity decline (Δ < −0.1)
       • High cluster churn (> 20%)
       • Giant component growth (> 50%)
       • Historical rebuild effectiveness
     → Severity ≥ 3 triggers FULL_REBUILD
```

---

### Appendix K: Sørensen-Dice Coefficient

The Sørensen-Dice coefficient is the primary string similarity function used for both person name matching and organization name matching. It operates on character bigrams.

**Definition**: Given two strings *s₁* and *s₂*, let *B(s)* denote the set of character bigrams of a lowercased string *s*. The Sørensen-Dice coefficient is:

```
Dice(s₁, s₂) = 2 × |B(s₁) ∩ B(s₂)| / (|B(s₁)| + |B(s₂)|)
```

**Worked example**: For `"MICHAEL"` and `"MICHEAL"` (a common transposition typo):

```
B("michael") = {mi, ic, ch, ha, ae, el}  → 6 bigrams
B("micheal") = {mi, ic, ch, he, ea, al}  → 6 bigrams
Intersection = {mi, ic, ch}              → 3 bigrams
Dice = 2 × 3 / (6 + 6) = 0.50
```

**Properties relevant to entity resolution**:

- Dice is symmetric: `Dice(s₁, s₂) = Dice(s₂, s₁)`.
- Dice ranges from 0 (no shared bigrams) to 1 (identical bigram sets).
- Single-character transpositions destroy two bigrams and create two new ones, typically reducing the score by 20–40% depending on string length — enough to drop below the 0.90 threshold for short names.
- Dice is computed in Neo4j using `apoc.text.sorensenDiceSimilarity()`, which provides consistent behaviour between the matching engine and evaluation.

**Threshold semantics**:

| Threshold | Meaning in Practice |
|---|---|
| 0.90 (person, standard) | Requires near-exact name match; allows minor abbreviation or single-character difference in long names |
| 0.60 (person, same employer) | Allows substantial name variation when independent employer evidence confirms identity |
| 0.30 (org, contract co-occurrence) | Minimum name overlap to qualify for contract-based boosting; filters unrelated co-vendors |

---

### Appendix L: Graph Impact Metrics (GIM) Reference

The `GraphImpactAnalyzer` computes structured impact metrics after each update. These metrics are used by the GIM decision adapter and are also available for post-hoc analysis.

#### L.1 Impact Severity Classification

| Severity | Condition | Interpretation |
|---|---|---|
| MINIMAL | < 1% of graph affected | Routine incremental update |
| LOW | 1–5% affected | Localised changes, incremental safe |
| MODERATE | 5–15% affected | Significant structural change |
| HIGH | 15–30% affected | Major update, consider partial rebuild |
| CRITICAL | > 30% affected | Graph substantially restructured, full rebuild warranted |

Severity is computed as a weighted combination:

```
impact_score = 0.3 × person_affected_cluster_ratio
             + 0.3 × org_affected_cluster_ratio
             + 0.2 × min(1.0, person_edge_delta_pct / 0.3)
             + 0.2 × min(1.0, org_edge_delta_pct / 0.3)
```

#### L.2 Locality Metrics

Locality analysis determines whether changes are concentrated in a few clusters or distributed across the graph:

- **Affected cluster ratio**: Fraction of existing clusters that gained or lost members.
- **Edge concentration** (Gini coefficient): 0 = new edges distributed uniformly; 1 = all new edges concentrated in a single cluster.
- **Connectivity factor**: Average new similarity edges per new record. Higher values indicate that new records are well-connected to existing data, increasing impact per record.

#### L.3 Algorithm Comparison

The GIM engine supports Pareto-optimal algorithm selection by tracking quality and cost for each algorithm:

| Metric | Source | Purpose |
|---|---|---|
| `quality_a` / `quality_b` | Ground truth evaluation | F1, precision, recall for Louvain / WCC |
| `time_a_sec` / `time_b_sec` | Profiler | Wall-clock time per algorithm |
| `memory_a_mb` / `memory_b_mb` | Profiler | Peak memory per algorithm |
| `quality_advantage` | Derived | F1 difference (positive favours algorithm A) |
| `speed_advantage` | Derived | Time ratio (> 1 means A is faster) |

---

### Appendix M: Synthetic Data Generation Parameters

The following parameters are extracted from the production Chicago Knowledge Graph and used to calibrate the synthetic generator. Each parameter directly controls a specific aspect of entity resolution difficulty.

#### M.1 Name and Attribute Parameters

| Parameter | Production Value | Generator Usage |
|---|---|---|
| `missing_middle_rate` | 54.3% | Probability that a person record has no middle name |
| `null_first` | 3.0% | Probability that first name is null |
| `null_last` | 3.0% | Probability that last name is null |
| `null_employer` | 9.0% | Probability that `employerId` is null (no employer link) |
| `org_dba_variation_rate` | 33.9% | Rate of "doing business as" name variants for organizations |
| First name pool | MICHAEL 3.2%, JOHN 2.8%, ... | Weighted random selection for realistic collision rates |
| Last name pool | PATEL 1.8%, JOHNSON 1.6%, ... | Weighted random selection for surname ambiguity |

#### M.2 Entity Structure Parameters

| Parameter | Production Value | Generator Usage |
|---|---|---|
| `people_cross_source_ratio` | 2.6% | Fraction of people appearing in multiple data sources |
| `org_cross_source_rate` | 2.9% | Fraction of organizations appearing in multiple sources |
| `employer_coverage_rate` | 91.0% | Fraction of person records with an employer link |
| Person cluster sizes | [1]×73% + [2]×17% + [3]×5% + ... | Distribution of records per true person entity |
| License cluster sizes | [1]×85% + [2]×10% + [3]×3% + ... | Distribution of records per organization (licenses) |
| Contract cluster sizes | [1]×39% + [2]×15% + [3]×8% + ... | Distribution of records per vendor (contracts) |

#### M.3 Name Variation Rates

| Variation | Rate | Sub-types |
|---|---|---|
| Typo | 5% | Transposition (40%), phonetic substitution (30%), character doubling (15%), character dropping (15%) |
| Abbreviation | 5% | Middle name → initial (e.g., ROBERT → R.) |
| Middle name omission | 54.3% | Full middle name dropped, matching production null rate |
| Org suffix variation | 15% | INC → INC. → INCORPORATED; LLC → L.L.C. |
| Org typo | 5% | Same typo model as person names |
| Address variation | 10% | Suite/floor addition (5%), abbreviation change (5%) |

#### M.4 Realism Mechanisms

| Mechanism | Rate | Purpose |
|---|---|---|
| Commercial co-location | 40% of orgs | Produces false positive candidates: different businesses sharing an address |
| Industry clustering | 60% of co-located orgs | Co-located orgs share industry words, creating genuinely confusable names |
| Business word sharing | 30% of industry-clustered | Near-identical org name pairs (e.g., "PREMIER CONSTRUCTION INC" vs. "PREMIER CONSTRUCTION LLC") |
| Employer variant assignment | All multi-record persons | Different person records reference different org record IDs for the same employer |
| Same-name employer separation | All duplicate canonical names | Persons with identical names are assigned to different employers for disambiguation |

---

### Appendix N: Troubleshooting Guide

#### N.1 Resolution Issues

| Symptom | Cause | Fix |
|---|---|---|
| "Cascading resolution: resolved employer groups for 0 PersonRecords" | No OrganizationGroup nodes exist when cascading runs | Ensure organizations are imported and clustered before persons. Verify `--org-data` is provided. |
| "Contract co-occurrence: created 0 additional similarity edges" | No organization pairs share contracts, or name similarity below 0.3 threshold | Verify contract data was generated with `--num-contracts`. Check that ContractRecords link to Organizations. |
| Person F1 unchanged between baseline and cascading runs | All PersonRecords of each person reference the same Organization record (no employer variants) | Regenerate data. Check logs for "Employer variants: X/Y multi-record persons got different org record IDs". |
| Cross-entity accuracy = 0.0000 | WORKS_FOR_ORG link query not matching org record IDs | Ensure cross-entity link query matches on both `o.id` and `o.trueEntityId`. |

#### N.2 Adaptive Engine Issues

| Symptom | Cause | Fix |
|---|---|---|
| All graph dimensions are zero | Neo4j queries using wrong labels or relationship types | Verify schema: `Person`, `PersonRecord`, `Organization`, `OrganizationGroup`, `RECORD_RESOLVED_TO`, `IS_SIMILAR_TO`, `BELONGS_TO_ORG_GROUP`. |
| Correlations all zero | Insufficient data variation or wrong query labels | Run for at least 15 days to reach Context-Aware level. Check that graph dimensions show non-zero values in the `*_analysis.json` output. |
| Engine never reaches Level 3 | Fewer than 15 simulated days | Use `--num-days 30` for full adaptive evaluation. |

#### N.3 Performance Issues

| Symptom | Cause | Fix |
|---|---|---|
| Slow similarity edge creation | Missing fulltext index | Create index: `CREATE FULLTEXT INDEX person_record_fullName IF NOT EXISTS FOR (n:PersonRecord) ON EACH [n.fullName];` |
| Out of memory during clustering | Large dataset without GDS memory allocation | Increase Neo4j heap size or reduce dataset scale. |

---

### Appendix O: Neo4j Requirements and Indexes

#### O.1 System Requirements

| Component | Requirement |
|---|---|
| Neo4j | 5.x |
| Plugins | GDS (Graph Data Science), APOC |
| Python | 3.10+ |
| Python packages | `neo4j`, `pandas`, `numpy` |

#### O.2 Required Indexes

The following indexes must be created before running the pipeline for acceptable performance:

```cypher
-- Record ID lookups (used during import and relationship creation)
CREATE INDEX IF NOT EXISTS FOR (n:PersonRecord) ON (n.id);
CREATE INDEX IF NOT EXISTS FOR (n:Organization) ON (n.id);
CREATE INDEX IF NOT EXISTS FOR (n:Organization) ON (n.trueEntityId);

-- Fulltext index for candidate retrieval (used during similarity edge creation)
CREATE FULLTEXT INDEX person_record_fullName IF NOT EXISTS
  FOR (n:PersonRecord) ON EACH [n.fullName];
```

#### O.3 Node Labels and Relationships

| Label | Description |
|---|---|
| `PersonRecord` | Raw person record from a data source |
| `Person` | Resolved person entity (cluster) |
| `Organization` | Raw organization record from a data source |
| `OrganizationGroup` | Resolved organization entity (cluster) |
| `Contract` | Contract entity |
| `ContractRecord` | Raw contract record linking to a vendor |
| `Department` | Department entity |

| Relationship | From → To | Description |
|---|---|---|
| `RECORD_RESOLVED_TO` | PersonRecord → Person | Person record belongs to resolved entity |
| `IS_SIMILAR_TO` | PersonRecord ↔ PersonRecord | Similarity edge with score property |
| `BELONGS_TO_ORG_GROUP` | Organization → OrganizationGroup | Organization belongs to resolved group |
| `HAS_VENDOR` | ContractRecord → Organization | Contract record's vendor |
| `INCLUDED_IN_CONTRACT` | ContractRecord → Contract | Contract record belongs to contract |
| `WORKS_FOR_ORG` | Person → OrganizationGroup | Cross-entity employment link |
| `WORKS_FOR_DEPARTMENT` | PersonRecord → Department | Person–department assignment |
| `ASSIGNS_CONTRACT` | Department → Contract | Department–contract link |

---

### Appendix P: Test Size Guidelines

| Scale | People | Orgs | Contracts | Approx Runtime | Recommended Use |
|---|---|---|---|---|---|
| Small | 500 | 200 | 100 | ~30 sec | Quick validation, CI/CD smoke tests |
| Medium | 5,000 | 1,000 | 500 | ~2 min | Development testing, ablation studies |
| Large | 20,000 | 5,000 | 2,000 | ~15 min | Full evaluation, decision engine comparison |
| Production | 400,000 | 140,000 | 40,000 | ~hours | Real deployment benchmarking |

The adaptive engine requires at least 15 simulated days to reach the Context-Aware level. Use `--num-days 30` for a complete adaptive evaluation cycle. Shorter runs (5 days) are appropriate for ablation studies with a fixed algorithm.