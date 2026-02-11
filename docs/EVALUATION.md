# Graph-Structure Signals for Knowledge Graph Entity Resolution
## An MLOps Evaluation Framework with Adaptive Decision Engines

---

## Executive Summary

This document presents an MLOps pipeline for evaluating entity resolution in Knowledge Graphs. The system is built around a Chicago municipal Knowledge Graph (358,511 person records, 50,585 organizations, 87,452 contracts). Because manual labeling is infeasible, the pipeline extracts statistical patterns from production and generates synthetic data where correct answers are known by construction.

Two graph-structure signals — cascading resolution and contract co-occurrence — improve entity resolution quality in ways structurally impossible in flat-file approaches. Three decision engines (rule-based, GIM, adaptive) are compared over 30-day simulations. Key findings:

- **Quality-cost tradeoff.** The rule-based engine with full rebuilds achieves the highest F1 (0.8192 at threshold 0.90) but costs 2.7× more compute than the adaptive engine (F1=0.7562, zero rebuilds). The entire F1 gap comes from recall: rebuilds correct incremental drift by re-clustering the full graph.
- **Threshold sensitivity.** Across four thresholds (0.80–0.95), rule-based with rebuilds consistently outperforms adaptive by 3.8–6.0 pp F1. The gap widens with stricter thresholds as sparser similarity graphs accumulate more incremental drift.
- **Adaptive learning.** The adaptive engine discovers stable structural explanations for algorithm performance (singleton_ratio × WCC: ρ = −0.997) regardless of threshold, and correctly identifies Louvain as optimal in all configurations.

The framework demonstrates that the choice between rebuild-based quality and incremental efficiency is the central operational decision in KG entity resolution — more impactful than algorithm selection or threshold tuning.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Architecture](#2-architecture)
3. [Entity Resolution Mechanics](#3-entity-resolution-mechanics)
4. [Decision Engines](#4-decision-engines)
5. [Evaluation Metrics](#5-evaluation-metrics)
6. [Experimental Design](#6-experimental-design)
7. [Results](#7-results)
8. [Analysis](#8-analysis)
9. [Graph Dimensions](#9-graph-dimensions)
10. [Contribution Mapping](#10-contribution-mapping)

---

## 1. System Overview

### 1.1 Purpose

This framework answers three questions that any production KG maintenance team faces:

1. **Do graph-structure signals improve entity resolution?** (and by how much?)
2. **When and how should the resolution be updated?** (skip, incremental, or full rebuild?)
3. **Which clustering algorithm should be used, and when?** (Louvain vs WCC?)

The production Knowledge Graph (a Chicago municipal database) has no ground truth — nobody has manually labeled which records refer to the same person or business. The framework solves this by extracting statistical patterns from production and using them to generate synthetic data where every record has a `trueEntityId`. This makes precise measurement possible.

### 1.2 What the System Produces

A single experiment run produces daily quality metrics (precision, recall, F1 for persons and organizations), decision engine logs (algorithm chosen each day, why, with what confidence), learned correlations (which graph dimensions predict algorithm success), and a final JSON report.

### 1.3 High-Level Architecture

```
┌───────────────────────────────────────────────────────────────────────────┐
│                     EXPERIMENT RUNNER (orchestrator)                     │
│                   experiment_runner_integrated.py                        │
├────────────┬────────────┬────────────┬────────────┬─────────────────────┤
│ DIAGNOSTICS│ GENERATION │  IMPORT    │ DECISION   │    EVALUATION       │
│            │            │            │            │                     │
│ graph_     │ integrated_│ synthetic_ │ adaptive_  │ evaluation_         │
│ diagnostics│ synthetic_ │ importer   │ decision_  │ metrics             │
│            │ generator  │            │ engine     │                     │
│            │            │ batch_     │ update_    │                     │
│            │            │ people     │ decision_  │                     │
│            │            │            │ engine     │                     │
│            │            │ batch_     │            │                     │
│            │            │ orgs       │ gim_       │                     │
│            │            │            │ decision_  │                     │
│            │            │            │ adapter    │                     │
├────────────┴────────────┴────────────┴────────────┴─────────────────────┤
│                        INFRASTRUCTURE                                    │
│  base.py · entity_tracking.py · pipeline_profiler.py                     │
│  system_profiler.py · neo4j_profiler.py · metrics_store.py               │
└──────────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │    Neo4j + GDS   │
                    │  Graph Database  │
                    └──────────────────┘
```

Data flows left to right: diagnostics are extracted from production, used to generate synthetic data, which is imported into Neo4j, where the decision engine controls the resolution process, and the evaluator measures results.

---

## 2. Architecture

### 2.1 Production Diagnostics

**Module:** `graph_diagnostics.py` — Extracts the statistical fingerprint of the production KG so synthetic data can replicate its characteristics. Runs once before experiments.

The collector issues ~30 Cypher queries against the production graph, extracting scalar parameters (e.g., 54.3% missing middle names, 91.0% employer coverage, 33.9% DBA variation rate), cluster size distributions (stored as compact histograms, not raw arrays), and name frequency distributions (weighted pools reflecting Chicago demographics). Output is a JSON file that directly parameterizes the generator.

### 2.2 Synthetic Data Generation

**Module:** `integrated_synthetic_generator.py` — Generates records with known ground truth matching production statistics. Runs once after diagnostics.

Entities are created in a strict dependency chain: Departments → Organizations → Contracts → People → Assignments. For each entity type, the generator creates true entities, records (with name variations, missing fields), and ground truth mappings (true entity ID → list of record IDs).

**Realism mechanisms** that create entity resolution difficulty:

- **Commercial co-location** (40% of orgs): Multiple businesses share a physical address, creating false positive candidates for address-based matching.
- **Industry clustering** (60% of co-located orgs): Co-located businesses share industry words, producing near-identical name pairs like "PREMIER CONSTRUCTION INC" vs "PREMIER CONSTRUCTION LLC" at the same address — different entities that look like duplicates.
- **Employer variant assignment**: Different records of the same person reference different organization record IDs for the same employer — the scenario cascading resolution addresses.
- **Name variation**: Typos (5%), abbreviations (5%), and middle name omission (54.3%) introduce realistic noise.

**Batch day assignment**: 70% of records arrive on day 0 (bulk load); the remaining 30% are uniformly distributed across days 1 through N−1.

### 2.3 Import Orchestration

**Modules:** `synthetic_importer.py` (orchestrator), `batch_people.py`, `batch_orgs.py`

The import layer processes entities each simulated day. `synthetic_importer.py` coordinates import order and manages cross-entity operations; the batch importers handle similarity computation and clustering.

**Import modes:**

- **Initial load** (day 0): Imports ~70% of all records. Full similarity edge creation and clustering.
- **Incremental** (days 1+): Imports only new day's records. Finds affected existing records, creates similarity edges for the affected subgraph, re-clusters affected components.
- **Full rebuild**: Imports new day's records, then deletes all resolution artifacts (entity nodes, similarity edges, cluster assignments) and re-creates everything from scratch. This corrects incremental drift at the cost of reprocessing the entire graph.

**Extended mode execution sequence** (per day):

1. Import Organizations → address-based similarity → cluster into OrganizationGroups
2. Link Organizations to Address nodes
3. Import Contracts and ContractRecords → vendor links
4. Contract co-occurrence signal → re-cluster organizations
5. Import PersonRecords → cascading resolution → employer-aware similarity → cluster into Person entities
6. Create Person-Department and cross-entity links (WORKS_FOR_ORG)

### 2.4 Evaluation

**Module:** `evaluation_metrics.py` — Computes pairwise precision, recall, and F1 by comparing system-predicted clusters against ground truth. Also computes cross-entity accuracy (whether WORKS_FOR_ORG links correctly connect Person entities to the right organizations). Runs after each simulated day.

### 2.5 Infrastructure

Profiling tracks CPU time, memory usage, I/O, and Neo4j heap utilization (`pipeline_profiler.py`, `system_profiler.py`, `neo4j_profiler.py`). Entity tracking (`entity_tracking.py`) monitors cluster composition changes. The metrics store (`metrics_store.py`) provides file-based persistence for cross-experiment comparison.

**Requirements:** Neo4j 5.x with GDS (Graph Data Science) and APOC plugins. Python 3.10+ with `neo4j`, `pandas`, `numpy`.

---

## 3. Entity Resolution Mechanics

### 3.1 Entity Model

```
PersonRecord ─[:RECORD_RESOLVED_TO]→ Person
     │
     └─ employerId ──→ Organization ─[:BELONGS_TO_ORG_GROUP]→ OrganizationGroup
                            │
                            └─[:HAS_VENDOR]─ ContractRecord ─[:INCLUDED_IN_CONTRACT]→ Contract
```

Raw records from multiple data sources are linked to resolved entity nodes. Multiple `PersonRecord` nodes sharing the same identity are linked to a single `Person` entity. Organizations follow the same pattern: `Organization` records are grouped into `OrganizationGroup` entities.

### 3.2 Similarity Function

The pipeline uses the Sørensen-Dice coefficient on character bigrams, computed via `apoc.text.sorensenDiceSimilarity()`:

```
Sørensen-Dice = 2 × |intersection of bigrams| / (|bigrams_A| + |bigrams_B|)
```

Representative scores for the synthetic name variations:

| Variation | Example | Score |
|---|---|---|
| Identical | "MICHAEL JOHNSON" vs "MICHAEL JOHNSON" | 1.00 |
| Single typo | "MICHAEL JOHNSON" vs "MICHALE JOHNSON" | 0.93 |
| Middle name omission | "MICHAEL JAMES JOHNSON" vs "MICHAEL JOHNSON" | 0.74 |
| Abbreviation | "MICHAEL J. JOHNSON" vs "MICHAEL JAMES JOHNSON" | 0.82 |
| Character drop | "MICHAEL JOHNSON" vs "MICHAEL JOHNON" | 0.86 |

### 3.3 Three-Case Employer-Aware Matching

The person similarity threshold is not applied uniformly. The system uses a three-case strategy:

**CASE 1 — Same employer (threshold = 0.60, fixed):** When two records share the same resolved employer group, the threshold drops to 0.60. This catches middle name omissions (0.74), abbreviations (0.82), and typos (0.93). This case is unaffected by the `--person-threshold` flag.

**CASE 2 — Null employer (threshold = variable):** When one or both records lack employer information, only name similarity is available. This is the case controlled by `--person-threshold`. At 0.90, only typos pass; at 0.80, abbreviations and some drops also pass.

**CASE 3 — Different employers (threshold = 999.0, blocked):** When records have different resolved employer groups, no edge is created regardless of name similarity.

The threshold sweep (Section 7.3) only affects CASE 2 pairs. Since ~70% of records have employer information, most pairs fall into CASE 1 or CASE 3, limiting the sweep's scope.

### 3.4 Graph-Structure Signals

**Cascading resolution** propagates organization resolution quality to person matching. When `batch_people` runs, it resolves each PersonRecord's `employerId` through the organization resolution graph:

```
PersonRecord A (employerId = ORG_REC_042_L) → resolvedEmployerGroup = "og_42"
PersonRecord B (employerId = ORG_REC_042_C) → resolvedEmployerGroup = "og_42"
```

Without cascading, A and B reference different organization record IDs — they appear to work at different employers and fall into CASE 3 (blocked). With cascading, both are resolved to the same OrganizationGroup, qualifying for CASE 1 (threshold 0.60).

**Contract co-occurrence** boosts organization similarity when two organization records appear as vendors on the same contract. If their name similarity exceeds 0.3, a co-occurrence similarity edge is created, and organizations are re-clustered with the augmented edge set.

### 3.5 Clustering Algorithms

**Louvain** is a modularity-optimizing community detection algorithm. It evaluates whether merges improve community structure, preventing chains of weak edges from creating oversized clusters. More sophisticated but more expensive.

**WCC (Weakly Connected Components)** merges all transitively connected nodes into a single cluster. Faster than Louvain but prone to over-merging in graphs with high singleton ratios, where chains of marginal similarity edges can create large incorrect clusters.

### 3.6 Organization Resolution

Organization resolution uses address-based similarity. Two organizations at the same address need only 0.3 name similarity; without address match, the threshold rises to 0.70. Name normalization standardizes suffixes (INCORPORATED → INC, CORPORATION → CORP) before comparison. Organizations always use Louvain (hardcoded in `batch_orgs.py`).

---

## 4. Decision Engines

All three engines answer the same daily question: given the current graph state, what action (skip, incremental, or full_rebuild) and algorithm (Louvain or WCC) should we use? They share a common interface so the experiment runner can swap between them with `--decision-engine`.

### 4.1 Common Interface

```
Each day:
  1. Runner calls engine.decide()
  2. Engine returns: { action, algorithm, reason, confidence }
  3. Runner uses algorithm to configure the importer
  4. Importer runs (import + cluster)
  5. Evaluator measures quality (precision, recall, F1)
  6. Runner calls engine.record_outcome(quality)    ← feedback loop
```

The feedback loop is critical: the adaptive engine uses it to learn; the GIM engine uses it for degradation forecasting; the rule-based engine ignores it.

### 4.2 Rule-Based Engine

**Module:** `update_decision_engine.py`

Uses static thresholds in priority order:

1. **Critical staleness** (> 72 hours since last rebuild → full_rebuild). In the simulation, staleness = day × 24.0, so this triggers on day 4 (96h > 72h) and every subsequent day.
2. **Quality degradation** (modularity drop > 0.1 or orphan ratio increase > 5% → full_rebuild).
3. **Trivial changes** (< 100 records changed → skip).
4. **Major volume change** (> 30% of graph changed → full_rebuild).
5. **Default**: incremental.

**Algorithm selection:** If historical precision > 80% → WCC ("clean data" assumption); otherwise → Louvain. This heuristic is flawed: high precision comes from the conservative 0.90 threshold, not clean data. Switching to WCC causes over-merging.

**Observed behavior:** Triggers 26 full rebuilds in a 30-day run (days 4–29). The staleness timer fires every day once it starts, because no rebuild resets the staleness counter in the simulation. With actual rebuilds now executing, the rule-based engine achieves the highest F1 across all configurations — the rebuilds correct incremental drift, improving recall by 8–10 pp over incremental-only approaches.

### 4.3 GIM Engine (Graph Impact Metrics)

**Modules:** `graph_impact_analyzer.py`, `gim_decision_adapter.py`

Uses graph structure analysis for evidence-based decisions with hardcoded algorithm preferences. Captures graph snapshots, computes impact metrics, and uses Pareto-optimal analysis for action selection. Rebuilds are only triggered on catastrophic quality drops (F1 < 15%). Algorithm preference (Louvain) is determined by structural analysis, not learning.

**Observed behavior:** 0 rebuilds, all Louvain, all incremental. Slightly outperforms adaptive (F1=0.7605 vs 0.7562) with simpler logic, because it avoids the adaptive engine's exploratory WCC phases.

### 4.4 Adaptive Engine

**Module:** `adaptive_decision_engine.py`

Learns from both outcomes and graph structure through three progressively sophisticated levels:

**Level 1 — Exploration (Days 0–4):** Alternates algorithms (L, L, W, L, L) to gather baseline data. Confidence fixed at 50%. Graph dimensions are captured and stored as (dimensions, algorithm, F1) triples for later correlation analysis but do not influence decisions.

**Level 2 — Outcome-Based (Days 5–14):** Selects the algorithm with the best recent performance using `score = mean(recent_F1) − 0.3 × stdev(recent_F1)`. A 10% exploration rate ensures continued data collection. Confidence scales with performance gap, capped at 85%.

**Level 3 — Context-Aware (Days 15+):** Computes Pearson correlations between 7 graph dimensions and F1 for each algorithm. Uses a blended prediction combining empirical average with correlation-weighted dimension scores. A 5% re-exploration rate occasionally retests WCC; the correlations are reinforced.

**Rebuild detection:** Multi-factor, evidence-based. Checks F1 trend, modularity collapse, cluster churn, giant component ratio, and other signals across both person and organization subgraphs. A rebuild triggers only when severity ≥ 3 (multiple converging signals). In all experiments, severity remains at 0.

**Observed behavior:** Discovers Louvain dominance by day 5, learns singleton_ratio × WCC correlation (ρ = −0.997) by day 15, settles with rising confidence (72–90%) by day 19. Zero rebuilds at all thresholds. The days 15–18 WCC re-exploration slightly depresses final F1 compared to never testing WCC.

---

## 5. Evaluation Metrics

### 5.1 Pairwise Precision, Recall, and F1

Entity resolution quality is evaluated at the pair level. The system decides which records belong together (predicted clusters), and ground truth specifies which records actually belong together (true entities).

- **True Positive (TP):** A pair the system grouped together that truly belongs to the same entity.
- **False Positive (FP):** A pair the system grouped together that belongs to different entities (over-merging).
- **False Negative (FN):** A pair that belongs to the same entity but the system placed in different clusters (under-merging).

```
Precision = TP / (TP + FP)     — "Of predicted merges, what fraction are correct?"
Recall    = TP / (TP + FN)     — "Of true matches, what fraction did the system find?"
F1        = 2 × P × R / (P + R) — harmonic mean; penalizes imbalances
```

F1 is the primary metric because neither precision alone nor recall alone tells the full story. A system that never merges has perfect precision but zero recall; a system that puts everything in one cluster has perfect recall but terrible precision.

### 5.2 Cross-Entity Accuracy

Measures whether WORKS_FOR_ORG links correctly connect Person entities to the right OrganizationGroups. This is deterministic (no threshold involved) and achieves 1.0 in all experiments because the employer reference chain through cascading resolution is exact.

### 5.3 The Recall Ceiling

Recall is structurally bounded at ~66–68% regardless of threshold. Four factors:

1. **Singleton entities (~83%)**: Most true entities have only one record, generating zero evaluatable pairs. Recall is concentrated on a small subset of multi-record entities.
2. **CASE 3 blocking**: Records at different employers are blocked from matching. Some true-entity records have unresolved employer variants.
3. **Similarity function limits**: Some true matches have names too different for any threshold (e.g., score 0.72 for middle name omissions below 0.80).
4. **Candidate generation coverage**: The fulltext fuzzy search (~0.65 fuzziness) may miss candidates with very different tokens.

---

## 6. Experimental Design

### 6.1 Overview

The evaluation runs experiments organized into three groups. Each experiment is a complete end-to-end pipeline run: synthetic data imported into Neo4j, entity resolution performed daily, quality measured against ground truth after each day. All experiments use the same synthetic dataset (seed 42), same ground truth, and same Neo4j instance (cleared between runs).

| Group | Experiments | What It Tests | Days |
|---|---|---|---|
| A. Ablation Study | 4 | Which graph signals improve resolution quality? | 5 |
| B. Engine Comparison | 3 | Which engine manages the process best? (with rebuilds) | 30 |
| C. Threshold Sensitivity | 8 | How does threshold interact with engine and rebuild strategy? | 30 |

### 6.2 Group A — Ablation Study

Holds constant: threshold 0.90, fixed algorithm (no decision engine). Varies: cascading resolution × contract co-occurrence (2×2 factorial).

```
#1  no cascading,  no contract    (baseline)
#2  cascading ON,  no contract    (isolates cascading effect)
#3  cascading ON,  contract ON    (combined effect)
#4  no cascading,  contract ON    (isolates contract effect)
```

This design isolates each signal's contribution. If cascading and contract effects are independent, the combined effect should equal the sum of individual effects.

### 6.3 Group B — Engine Comparison

Holds constant: threshold 0.90, all signals ON, extended mode. Varies: decision engine.

```
#5  rule-based    (staleness-triggered rebuilds, precision-based algorithm selection)
#6  GIM           (evidence-based, no learning, hardcoded Louvain)
#7  adaptive      (three-level learning, exploration → outcome → context-aware)
```

The rule-based engine triggers 26 full rebuilds; the other two trigger 0. With the rebuild fix implemented, this group now measures the actual quality-cost tradeoff of rebuild vs incremental strategies.

### 6.4 Group C — Threshold Sensitivity

Holds constant: all signals ON. Varies: threshold × engine (4 thresholds × 2 engines).

```
#8   threshold 0.80, adaptive       #9   threshold 0.80, rule-based
#10  threshold 0.85, adaptive       #11  threshold 0.85, rule-based
#12  threshold 0.90, adaptive       #13  threshold 0.90, rule-based
#14  threshold 0.95, adaptive       #15  threshold 0.95, rule-based
```

Pairing each threshold with both engines reveals the threshold × rebuild interaction: how much do rebuilds help at each threshold?

---

## 7. Results

### 7.1 Group A — Ablation (Signal Contributions)

> **Note:** These results use v1 data (pre-rebuild fix). Ablation experiments use a fixed algorithm with no decision engine, so rebuilds are not involved and results are unaffected by the rebuild fix. Re-run pending to confirm; placeholders marked with *.

| Run | Cascading | Contract | Person F1 | Org F1 | ΔPerson F1 |
|---|---|---|---|---|---|
| 1. Baseline | ✗ | ✗ | 0.717* | 0.837* | — |
| 2. + Cascading | ✓ | ✗ | 0.764* | 0.837* | +4.7 pp* |
| 3. + All signals | ✓ | ✓ | 0.765* | 0.855* | +4.8 pp* |
| 4. Contract only | ✗ | ✓ | 0.723* | 0.855* | +0.6 pp* |

**Key findings (pending re-confirmation):**

- Cascading resolution raises Person F1 by +4.7 pp — larger than the entire threshold sweep range.
- Contract co-occurrence raises Org F1 by +1.8 pp through graph topology reasoning.
- The signals are independent and additive: cascading affects Person F1 but not Org F1; contract affects Org F1 but not Person F1 directly.
- Precision remains stable across all configurations; improvements come from recall gains.

### 7.2 Group B — 30-Day Engine Comparison (v2, with real rebuilds)

| Metric | Rule-Based | GIM | Adaptive |
|---|---|---|---|
| Person F1 | **0.8192** | 0.7605 | 0.7562 |
| Person Precision | 0.8761 | 0.8710 | 0.8689 |
| Person Recall | **0.7695** | 0.6688 | 0.6668 |
| Org F1 | 0.8623 | 0.8623 | 0.8623 |
| Duration | 182.9s | 71.4s | 67.4s |
| Max Heap | 184.7 MB | 209.2 MB | 266.9 MB |
| Rebuilds | 26 | 0 | 0 |
| Algorithm Pattern | All WCC | All Louvain | L→L→W→L→...→L |

**Key findings:**

1. **Rule-based wins on F1 by +6.3 pp over adaptive (+5.9 pp over GIM).** This is entirely due to recall: rebuilds find +10 pp more true matches by re-clustering the full graph, correcting connections that incremental updates miss.

2. **Rebuilds cost 2.7× more compute** (183s vs 67s). Rebuild duration grows linearly with graph size (~3.5s/day), reaching 105s on day 29 as the full graph is reprocessed each time.

3. **Precision is nearly identical** across all engines (0.87–0.88). The quality difference is exclusively in recall.

4. **Org F1 is identical** (0.8623) across all engines — the organization pipeline is fully independent of the person decision engine.

5. **GIM slightly outperforms adaptive** (0.7605 vs 0.7562) because it avoids the adaptive engine's exploratory WCC phases on days 15–18, which temporarily depress F1.

**Adaptive engine learning progression:**

| Phase | Days | Algorithm | Confidence | Key Event |
|---|---|---|---|---|
| Exploration | 0–4 | L, L, W, L, L | 50% | WCC tested on day 2 |
| Outcome-Based | 5–14 | All Louvain | 50–85% | Louvain avg 0.74 vs WCC 0.63 |
| Context-Aware (re-exploration) | 15–18 | Mostly Louvain, WCC retested | 40–72% | Correlations computed; 7 dimension correlations |
| Context-Aware (settled) | 19–29 | Louvain | 72–90% | Confidence rising, singleton_ratio ρ = −0.997 |

### 7.3 Group C — Threshold Sensitivity (v2, with real rebuilds)

| Threshold | Engine | Person F1 | Precision | Recall | Duration | Rebuilds | Heap |
|---|---|---|---|---|---|---|---|
| 0.80 | Adaptive | 0.7233 | 0.7874 | 0.6689 | 66.9s | 0 | 320.5 MB |
| 0.80 | Rule | 0.7613 | 0.7548 | 0.7678 | 213.5s | 26 | 212.3 MB |
| 0.85 | Adaptive | 0.7579 | 0.8524 | 0.6823 | 71.4s | 0 | 99.1 MB |
| 0.85 | Rule | 0.8027 | 0.8511 | 0.7594 | 177.7s | 26 | 112.4 MB |
| 0.90 | Adaptive | 0.7546 | 0.8689 | 0.6668 | 70.9s | 0 | 255.0 MB |
| 0.90 | Rule | 0.8144 | 0.8802 | 0.7578 | 178.7s | 26 | 246.6 MB |
| 0.95 | Adaptive | 0.7621 | 0.8907 | 0.6660 | 68.2s | 0 | 240.6 MB |
| 0.95 | Rule | 0.8216 | 0.8973 | 0.7578 | 178.2s | 26 | 304.2 MB |

**Key findings:**

1. **Rebuilds beat incremental at every threshold.** The F1 gap ranges from +3.8 pp (threshold 0.80) to +6.0 pp (thresholds 0.90, 0.95).

2. **The gap grows with threshold strictness:**

    | Threshold | F1 Gap (rule − adaptive) | Interpretation |
    |---|---|---|
    | 0.80 | +3.8 pp | Loose threshold → denser edges → incremental stays closer |
    | 0.85 | +4.5 pp | |
    | 0.90 | +6.0 pp | Strict threshold → sparser edges → more incremental drift |
    | 0.95 | +6.0 pp | Saturates at ~6 pp |

3. **Precision is similar; recall is the differentiator.** At every threshold, the entire F1 gap comes from recall: rebuilds find ~8–10 pp more true links by re-discovering connections that incremental local re-clustering misses.

4. **Cost is stable.** Rule-based: 178–214s regardless of threshold. Adaptive: 67–71s. Cost ratio: 2.5–3.2×.

5. **Threshold × algorithm interaction.** At threshold 0.80, rule-based precision (0.75) is below the WCC trigger (0.80), so it stays on Louvain. At 0.85+, precision exceeds the trigger, switching to WCC. This affects rebuild behavior because WCC re-clustering during rebuilds produces different cluster structure than Louvain.

6. **Highest F1 overall:** threshold 0.95, rule-based (0.8216). **Most efficient:** threshold 0.95, adaptive (F1/sec = 0.01117).

---

## 8. Analysis

### 8.1 The Quality-Cost Tradeoff

The central finding is that rebuild strategy — not algorithm selection or threshold tuning — is the most impactful operational decision. Rebuilds improve F1 by 3.8–6.0 pp across all configurations but cost 2.5–3.2× more compute time.

This represents a genuine tradeoff, not a clear winner:

- **If quality is paramount** (regulatory, fraud detection): Rule-based with rebuilds. F1=0.82, but compute budget must accommodate ~3× overhead and linear growth in per-rebuild time.
- **If efficiency is paramount** (real-time, cost-sensitive): Adaptive with incremental-only. F1=0.76, but 2.7× faster with stable per-day cost.
- **Hybrid approach** (not yet implemented): The adaptive engine's multi-factor rebuild detection could trigger targeted rebuilds only when quality drift is detected, potentially capturing most of the rebuild benefit at a fraction of the cost.

### 8.2 Why Rebuilds Help

Incremental updates re-cluster only the affected subgraph — records connected to newly imported records. Over time, this local re-clustering misses opportunities:

1. **Transitive connections through new records:** A new record might bridge two existing clusters that should merge, but incremental processing only re-clusters the new record's immediate neighborhood.
2. **Accumulated edge effects:** As similarity edges accumulate over days, the global community structure shifts, but incremental processing never re-evaluates old clusters in light of the new global structure.
3. **Full rebuilds re-create all similarity edges and re-cluster the entire graph**, discovering connections that were invisible to incremental local processing.

The recall gap (8–10 pp) quantifies exactly how many true matches incremental processing misses. The precision similarity (~1–3 pp) confirms that rebuilds don't introduce false positives — they find genuine matches that incremental updates overlooked.

### 8.3 Adaptive Engine Behavior

The adaptive engine's behavior is **threshold-robust**: changing the threshold does not change what the engine learns. At every threshold, it discovers the same structural truth (Louvain is optimal because of high singleton ratio), follows the same three-phase progression, computes the same correlations (singleton_ratio × WCC: ρ ≈ −0.99 at all thresholds), and triggers zero rebuilds.

The **days 15–18 WCC re-exploration** is a consistent cost of the adaptive architecture. When entering Level 3 (Context-Aware), the engine re-tests WCC using correlation-based predictions, temporarily depressing F1. This explains why GIM (which never tests WCC) slightly outperforms adaptive in raw F1 despite having no learning capability.

### 8.4 Threshold Effects

The threshold sweep only affects CASE 2 pairs (null employer). Since ~70% of records have employer information, most pairs are in CASE 1 (same employer, threshold 0.60) or CASE 3 (different employers, blocked). This limits the sweep's impact to a 2.3 pp F1 range across [0.80, 0.95] for adaptive, and a wider 6.0 pp range for rule-based (because rebuilds amplify the effect of threshold changes).

The **precision-recall asymmetry** is striking: going from 0.90 to 0.80 loses ~8.5 pp precision but gains only ~0.3 pp recall. This occurs because the dataset's high singleton ratio means most records don't have a matchable pair — lowering the threshold can't find matches that don't exist.

---

## 9. Graph Dimensions

The adaptive engine tracks 26 graph dimensions (14 person + 12 organization) captured daily via Cypher queries. The 7 person dimensions used for correlation-based prediction:

| Dimension | Description | Typical Range | Predictive Role |
|---|---|---|---|
| `modularity` | 1 − 2 × cross_cluster_edge_ratio | 0.3–0.8 | High → limited improvement room |
| `singleton_ratio` | Single-record clusters / total clusters | 0.6–0.9 | **Strongest predictor**: high → WCC fails |
| `edge_weight_std` | Similarity score variance across edges | 0.05–0.20 | High variance → Louvain exploits weight differences |
| `cross_cluster_edge_ratio` | Boundary edges / total edges | 0.0–0.3 | More boundary → more optimization opportunity |
| `giant_component_ratio` | Largest cluster / total nodes | 0.001–0.01 | Large → over-merging risk |
| `edge_density` | Actual edges / possible edges | 0.0001–0.001 | Sparse → WCC safe; dense → Louvain needed |
| `modularity_delta` | Change in modularity from previous day | −0.1 to +0.1 | Negative → structure degrading |

The remaining 19 dimensions include organization-subgraph equivalents (org_modularity, org_singleton_ratio, etc.), node/edge counts, and temporal metrics (cluster_churn, edge_churn).

**Correlation stability across thresholds:**

| Dimension × Algorithm | 0.80 | 0.85 | 0.90 | 0.95 |
|---|---|---|---|---|
| singleton_ratio × WCC | ρ ≈ −0.99 | ρ ≈ −0.99 | ρ ≈ −0.997 | ρ ≈ −0.99 |
| modularity × Louvain | ρ ≈ −0.87 | ρ ≈ −0.88 | ρ ≈ −0.89 | ρ ≈ −0.88 |
| edge_weight_std × WCC | ρ ≈ −0.95 | ρ ≈ −0.96 | ρ ≈ −0.97 | ρ ≈ −0.96 |

Correlations vary by < 0.03 across thresholds, confirming they reflect genuine graph structure properties.

---

## 10. Contribution Mapping

### 10.1 Target Venue

**Journal:** Future Generation Computer Systems (FGCS), Elsevier — Q1 SJR, Impact Factor 8.95 (2024). Special Issue: "MLOps Advancements: Improving Development, Management, and Interpretability in AI and Machine Learning."

### 10.2 Primary Contributions

| FGCS Topic | Contribution |
|---|---|
| **Topic 7** — MLOps for Knowledge/Semantic Representation | 6-layer architecture purpose-built for KG entity resolution; graph dimensions as operational observables; cascading resolution as KG-specific MLOps pattern |
| **Topic 6** — Interpretability/Explainability | Learned dimension-to-outcome correlations; human-readable decision reasons; three-level transparency; exportable analysis state |
| **Topic 5** — Model monitoring/observability | DimensionTracker (26 dimensions via Cypher); multi-factor rebuild detection (8 checks, severity scoring); dual-subgraph health tracking |
| **Topic 3** — Reproducibility/traceability | Synthetic generation with ground truth; configuration-driven experiments; ablation design; full metric traceability |
| **Topic 2** — Pipeline orchestration | 7-step import sequence; cross-entity ordering; decision engine as pipeline controller; closed-loop feedback |

### 10.3 What's Novel vs Existing

| Novel to this work | Existing/standard |
|---|---|
| Graph dimensions as operational observables | Pairwise P/R/F1 for ER evaluation |
| Adaptive algorithm selection for graph clustering | Louvain and WCC algorithms |
| Quality-cost tradeoff analysis for rebuild strategy | Sørensen-Dice similarity |
| Correlation-based interpretability for operational decisions | Synthetic data generation |
| Cascading cross-entity resolution signals | Record-to-entity resolution pattern |
| Production-grounded synthetic generation with ground truth | Neo4j + GDS infrastructure |

### 10.4 Paper Framing

The contribution is not a better ER algorithm — it is an operational infrastructure for maintaining a KG in production. The key insight is the quality-cost tradeoff: full rebuilds improve F1 by 3.8–6.0 pp but cost 2.5–3.2× more compute. The adaptive engine represents one point on this tradeoff curve (favoring efficiency), while the rule-based engine represents another (favoring quality). The framework enables measuring this tradeoff precisely through controlled experiments with known ground truth.

### 10.5 Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Synthetic data limits generalizability | Architecture and patterns generalize; correlation stability across thresholds suggests robustness; production validation planned |
| Only two clustering algorithms | Framework supports any number; adaptive correlation-based prediction generalizes to additional algorithms |
| Rule-based outperforms adaptive on F1 | Reframe: this validates rebuilds, not the engine. The adaptive engine correctly identifies zero rebuilds as optimal for efficiency. Hybrid approach (adaptive + targeted rebuilds) is the natural next step |

---

## Appendix A: Production Database Statistics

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

## Appendix B: Generation Parameters

### B.1 Scalar Parameters

| Parameter | Production Value | Effect |
|---|---|---|
| `missing_middle_rate` | 54.3% | Person records missing middle name |
| `null_first` | 3.0% | Null first name |
| `null_last` | 3.0% | Null last name |
| `null_employer` | 9.0% | No employer link |
| `org_dba_variation_rate` | 33.9% | DBA name variants for orgs |
| `people_cross_source_ratio` | 2.6% | People in multiple data sources |
| `org_cross_source_rate` | 2.9% | Orgs in multiple sources |
| `employer_coverage_rate` | 91.0% | Person records with employer link |

### B.2 Variation Rates

| Variation | Rate | Sub-types |
|---|---|---|
| Person typo | 5% | Transposition (40%), phonetic (30%), doubling (15%), dropping (15%) |
| Abbreviation | 5% | Middle name → initial |
| Middle name omission | 54.3% | Full middle name dropped |
| Org suffix variation | 15% | INC → INC. → INCORPORATED |
| Org typo | 5% | Same model as person names |
| Address variation | 10% | Suite/floor addition (5%), abbreviation change (5%) |

### B.3 Realism Mechanisms

| Mechanism | Rate | Purpose |
|---|---|---|
| Commercial co-location | 40% of orgs | False positive candidates (different businesses, same address) |
| Industry clustering | 60% of co-located orgs | Genuinely confusable names at same address |
| Business word sharing | 30% of industry-clustered | Near-identical org name pairs |
| Employer variant assignment | All multi-record persons | Different org record IDs for same employer |
| Same-name employer separation | All duplicate canonical names | Disambiguation via employer signal |

## Appendix C: Neo4j Schema

### C.1 Node Labels

| Label | Description |
|---|---|
| `PersonRecord` | Raw person record from a data source |
| `Person` | Resolved person entity (cluster) |
| `Organization` | Raw organization record |
| `OrganizationGroup` | Resolved organization entity (cluster) |
| `Contract` | Contract entity |
| `ContractRecord` | Raw contract record (vendor link) |
| `Department` | Department entity |

### C.2 Relationships

| Relationship | From → To | Description |
|---|---|---|
| `RECORD_RESOLVED_TO` | PersonRecord → Person | Record belongs to resolved entity |
| `IS_SIMILAR_TO` | PersonRecord ↔ PersonRecord | Similarity edge with score |
| `BELONGS_TO_ORG_GROUP` | Organization → OrganizationGroup | Org belongs to resolved group |
| `HAS_VENDOR` | ContractRecord → Organization | Vendor link |
| `INCLUDED_IN_CONTRACT` | ContractRecord → Contract | Contract membership |
| `WORKS_FOR_ORG` | Person → OrganizationGroup | Cross-entity employment link |
| `WORKS_FOR_DEPARTMENT` | PersonRecord → Department | Department assignment |
| `ASSIGNS_CONTRACT` | Department → Contract | Department-contract link |

### C.3 Required Indexes

```cypher
CREATE INDEX IF NOT EXISTS FOR (n:PersonRecord) ON (n.id);
CREATE INDEX IF NOT EXISTS FOR (n:Organization) ON (n.id);
CREATE INDEX IF NOT EXISTS FOR (n:Organization) ON (n.trueEntityId);
CREATE FULLTEXT INDEX person_record_fullName IF NOT EXISTS
  FOR (n:PersonRecord) ON EACH [n.fullName];
```

## Appendix D: Code Reference

| Component | Module | Key Class/Function |
|---|---|---|
| Diagnostics | `graph_diagnostics.py` | `GraphDiagnosticsCollector` |
| Generation | `integrated_synthetic_generator.py` | `IntegratedSyntheticGenerator`, `NameVariationGenerator` |
| Import (orchestrator) | `synthetic_importer.py` | `SyntheticImporter` |
| Import (people) | `batch_people.py` | `BatchPeopleImporter`, `import_rebuild()` |
| Import (orgs) | `batch_orgs.py` | `BatchOrgsImporter`, `import_rebuild()` |
| Decision (rule-based) | `update_decision_engine.py` | `UpdateDecisionEngine`, `SubgraphUpdatePolicy` |
| Decision (GIM) | `graph_impact_analyzer.py`, `gim_decision_adapter.py` | `GraphImpactAnalyzer`, `GIMDecisionAdapter` |
| Decision (adaptive) | `adaptive_decision_engine.py` | `AdaptiveDecisionEngine`, `DimensionTracker` |
| Evaluation | `evaluation_metrics.py` | Pairwise P/R/F1 computation |
| Experiment runner | `experiment_runner_integrated.py` | `IntegratedExperimentRunner` |
| Profiling | `base.py`, `pipeline_profiler.py`, `system_profiler.py`, `neo4j_profiler.py` | `ProfiledImporterMixin` |
| Entity tracking | `entity_tracking.py` | Cluster composition monitoring |
| Metrics store | `metrics_store.py` | `MetricsStore` |
| Factory | `adaptive_decision_engine.py` (line 1346) | `create_decision_engine()` |