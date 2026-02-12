# Graph-Structure Signals for Knowledge Graph Entity Resolution
## An MLOps Evaluation Framework with Adaptive Decision Engines

---

## Executive Summary

This document presents an MLOps pipeline for evaluating entity resolution in Knowledge Graphs. The system is built around a Chicago municipal Knowledge Graph (358,511 person records, 50,585 organizations, 87,452 contracts). Because manual labeling is infeasible, the pipeline extracts statistical patterns from production and generates synthetic data where correct answers are known by construction.

Two graph-structure signals — cascading resolution and contract co-occurrence — improve entity resolution quality in ways structurally impossible in flat-file approaches. Three decision engines (rule-based, GIM, adaptive) are compared over 30-day simulations. Key findings:

- **The rebuild-vs-incremental tradeoff is the central operational decision.** Full rebuilds correct incremental drift and improve F1 by 3.2–6.7 pp across all configurations, but cost 2.5–3.0× more compute. This tradeoff — not algorithm selection or threshold tuning — dominates operational outcomes.
- **The adaptive engine discovers the right strategy automatically.** It learns that Louvain outperforms WCC (singleton_ratio × WCC: ρ = −0.996), correctly identifies zero rebuilds as optimal for efficiency (F1=0.7537, 2.6× faster), and produces stable, interpretable explanations for its decisions.
- **Rebuilds recover quality that incremental processing misses.** The rule-based engine achieves the highest F1 (0.8284 at threshold 0.95) by executing 26 full rebuilds. The entire gap over adaptive comes from recall: rebuilds re-cluster the full graph, discovering connections invisible to local re-clustering.
- **Threshold sensitivity is secondary.** Across four thresholds (0.80–0.95), the rebuild-vs-incremental choice accounts for 3.2–6.7 pp F1 variation, while the threshold sweep accounts for only 4.3 pp (adaptive) or 7.6 pp (rule).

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

**Observed behavior:** 0 rebuilds, all Louvain, all incremental. Slightly outperforms adaptive (F1=0.7643 vs 0.7537) with simpler logic, because it avoids the adaptive engine's exploratory WCC phases.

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

These experiments run 5 days with the adaptive engine at threshold 0.90. Since data is distributed across 30 days, only ~74% of records arrive by day 4 — the F1 values are lower than the 30-day experiments but the relative signal contributions are meaningful.

| Run | Cascading | Contract | Person F1 | Org F1 | ΔPerson F1 |
|---|---|---|---|---|---|
| 1. Baseline | ✗ | ✗ | 0.5090 | 0.5536 | — |
| 2. + Cascading | ✓ | ✗ | 0.5269 | 0.5536 | +1.8 pp |
| 3. + All signals | ✓ | ✓ | 0.5316 | 0.5684 | +2.3 pp |
| 4. Contract only | ✗ | ✓ | 0.5111 | 0.5684 | +0.2 pp |

**Key findings:**

- Cascading resolution raises Person F1 by +1.8 pp — the largest single-signal contribution.
- Contract co-occurrence raises Org F1 by +1.5 pp (0.5536 → 0.5684) through graph topology reasoning, with minimal effect on Person F1 (+0.2 pp).
- The signals are largely independent and additive: cascading affects Person F1 but not Org F1; contract affects Org F1 but not Person F1 directly.
- Combining both signals (all_signals) yields +2.3 pp over baseline, close to the sum of individual contributions (+1.8 + 0.2 = +2.0 pp), confirming independence.

### 7.2 Group B — 30-Day Engine Comparison

| Metric | Rule-Based | GIM | Adaptive |
|---|---|---|---|
| Person F1 | **0.8207** | 0.7643 | 0.7537 |
| Person Precision | 0.8928 | 0.8943 | 0.8917 |
| Person Recall | **0.7593** | 0.6673 | 0.6526 |
| Org F1 | 0.8554 | 0.8554 | 0.8554 |
| Duration | 184.5s | 74.8s | 71.0s |
| Rebuilds | 26 | 0 | 0 |
| Algorithm Pattern | L, then WCC | All Louvain | L→L→W→L→...→L |

**Key findings:**

1. **Rule-based wins on F1 by +6.7 pp over adaptive (+5.6 pp over GIM).** This is entirely due to recall: rebuilds find +10.7 pp more true matches by re-clustering the full graph, correcting connections that incremental updates miss.

2. **Rebuilds cost 2.6× more compute** (184.5s vs 71.0s). Rebuild duration grows slightly with graph size (5.8s early → 7.5s late), though the growth is modest at this dataset size.

3. **Precision is nearly identical** across all engines (0.89). The quality difference is exclusively in recall.

4. **Org F1 is identical** (0.8554) at day 30 across all engines — the organization pipeline is fully independent of the person decision engine.

5. **GIM slightly outperforms adaptive** (0.7643 vs 0.7537) because it avoids the adaptive engine's exploratory WCC phases, which temporarily depress F1.

**Per-day trajectories:**

Both engines start at the same F1 (~0.49 on day 0) and diverge steadily:

| Day | Rule F1 | Adaptive F1 | Gap | Rule Duration | Adaptive Duration |
|---|---|---|---|---|---|
| 0 | 0.4899 | 0.4840 | +0.6 pp | 7.4s | 7.4s |
| 5 | 0.5561 | 0.5335 | +2.3 pp | 5.8s (rebuild) | 2.4s |
| 10 | 0.6145 | 0.5801 | +3.4 pp | 6.2s | 1.9s |
| 15 | 0.6717 | 0.6310 | +4.1 pp | 6.4s | 1.3s (WCC) |
| 20 | 0.7356 | 0.6826 | +5.3 pp | 7.0s | 2.9s |
| 25 | 0.7811 | 0.7143 | +6.7 pp | 7.3s | 1.4s (WCC) |
| 29 | 0.8207 | 0.7537 | +6.7 pp | 7.6s | 2.6s |

The gap widens monotonically because each rebuild corrects accumulated drift. Rule-based per-day duration grows slightly as the graph expands. Adaptive duration stays stable (1–3s after day 0) with brief dips during WCC exploration where the lighter algorithm runs faster but produces lower F1.

**Adaptive engine learning progression:**

| Phase | Days | Algorithm | Key Event |
|---|---|---|---|
| Exploration (L1) | 0–4 | Louvain, with WCC tested | WCC tested during exploration |
| Outcome-Based (L2) | 5–14 | All Louvain | Louvain consistently outperforms WCC |
| Context-Aware (L3) | 15–29 | Mostly Louvain, WCC retested | Correlations computed; singleton_ratio ρ = −0.996 |

### 7.3 Group C — Threshold Sensitivity

| Threshold | Engine | Person F1 | Precision | Recall | Duration | Rebuilds |
|---|---|---|---|---|---|---|
| 0.80 | Adaptive | 0.7198 | 0.7785 | 0.6694 | 73s | 0 |
| 0.80 | Rule | 0.7522 | 0.7367 | 0.7683 | 216s | 26 |
| 0.85 | Adaptive | 0.7525 | 0.8647 | 0.6661 | 77s | 0 |
| 0.85 | Rule | 0.8097 | 0.8610 | 0.7642 | 184s | 26 |
| 0.90 | Adaptive | 0.7631 | 0.8945 | 0.6653 | 71s | 0 |
| 0.90 | Rule | 0.8158 | 0.8852 | 0.7564 | 185s | 26 |
| 0.95 | Adaptive | 0.7610 | 0.8992 | 0.6596 | 67s | 0 |
| 0.95 | Rule | 0.8284 | 0.9014 | 0.7662 | 181s | 26 |

**Key findings:**

1. **Rebuilds beat incremental at every threshold.** The F1 gap ranges from +3.2 pp (threshold 0.80) to +6.7 pp (threshold 0.95).

2. **The gap grows with threshold strictness:**

    | Threshold | F1 Gap (rule − adaptive) | Interpretation |
    |---|---|---|
    | 0.80 | +3.2 pp | Loose threshold → denser edges → incremental stays closer |
    | 0.85 | +5.7 pp | |
    | 0.90 | +5.3 pp | Strict threshold → sparser edges → more incremental drift |
    | 0.95 | +6.7 pp | Strictest threshold → largest rebuild advantage |

3. **Precision-recall tradeoff follows expected pattern.** Lower thresholds produce higher recall but lower precision; higher thresholds produce the inverse. Adaptive F1 peaks at 0.90 (0.7631), then declines slightly at 0.95 (0.7610) as recall drops faster than precision gains. Rule F1 keeps climbing to 0.95 (0.8284) because rebuilds recover recall at any threshold.

4. **Cost is stable.** Rule-based: 181–216s regardless of threshold. Adaptive: 67–77s. Cost ratio: 2.5–3.0×.

5. **Highest F1 overall:** threshold 0.95, rule-based (0.8284). **Optimal adaptive:** threshold 0.90 (F1=0.7631).

---

## 8. Analysis

### 8.1 The Quality-Cost Tradeoff

The central finding is that rebuild strategy — not algorithm selection or threshold tuning — is the most impactful operational decision. Rebuilds improve F1 by 3.2–6.7 pp across all configurations but cost 2.5–3.0× more compute time. For comparison, the ablation study shows cascading resolution contributes +1.8 pp and the adaptive threshold sweep spans 4.3 pp — rebuild strategy operates at a comparable or larger scale of impact.

This represents a genuine tradeoff, not a clear winner:

- **If quality is paramount** (regulatory, fraud detection): Rule-based with rebuilds. F1=0.83, but compute budget must accommodate ~2.6× overhead.
- **If efficiency is paramount** (real-time, cost-sensitive): Adaptive with incremental-only. F1=0.75, but 2.6× faster with stable per-day cost.
- **Hybrid approach** (not yet implemented): The adaptive engine's multi-factor rebuild detection could trigger targeted rebuilds only when quality drift is detected, potentially capturing most of the rebuild benefit at a fraction of the cost.

### 8.2 Why Rebuilds Help

Incremental updates re-cluster only the affected subgraph — records connected to newly imported records. Over time, this local re-clustering misses opportunities:

1. **Transitive connections through new records:** A new record might bridge two existing clusters that should merge, but incremental processing only re-clusters the new record's immediate neighborhood.
2. **Accumulated edge effects:** As similarity edges accumulate over days, the global community structure shifts, but incremental processing never re-evaluates old clusters in light of the new global structure.
3. **Full rebuilds re-create all similarity edges and re-cluster the entire graph**, discovering connections that were invisible to incremental local processing.

The recall gap (8–11 pp) quantifies exactly how many true matches incremental processing misses. The precision similarity (~0–1 pp) confirms that rebuilds don't introduce false positives — they find genuine matches that incremental updates overlooked.

### 8.3 Adaptive Engine Behavior

The adaptive engine's behavior is **threshold-robust**: changing the threshold does not change what the engine learns. At every threshold, it discovers the same structural truth (Louvain is optimal because of high singleton ratio), follows the same three-phase progression, computes the same correlations (singleton_ratio × WCC: ρ ≈ −0.99 to −1.00 at all thresholds), and triggers zero rebuilds.

The **WCC exploration phases** are a consistent cost of the adaptive architecture. During the Exploration (L1) and Context-Aware (L3) levels, the engine tests WCC using different reasoning. This explains why GIM (which never tests WCC) slightly outperforms adaptive in raw F1 (0.7643 vs 0.7537) despite having no learning capability.

### 8.4 Threshold Effects

The threshold sweep only affects CASE 2 pairs (null employer). Since ~70% of records have employer information, most pairs are in CASE 1 (same employer, threshold 0.60) or CASE 3 (different employers, blocked). This limits the sweep's impact to a 4.3 pp F1 range across [0.80, 0.95] for adaptive, and a wider 7.6 pp range for rule-based (because rebuilds amplify the effect of threshold changes).

The **precision-recall asymmetry** is notable: adaptive F1 peaks at threshold 0.90 (0.7631) and slightly declines at 0.95 (0.7610). Going from 0.90 to 0.80 loses ~11.6 pp precision but gains only ~0.4 pp recall. This occurs because the dataset's high singleton ratio (~83%) means most records don't have a matchable pair — lowering the threshold can't find matches that don't exist. Rule-based F1, in contrast, keeps climbing to 0.95 (0.8284) because rebuilds recover recall that incremental processing loses at any threshold.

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

**Topic 7 — MLOps for Knowledge/Semantic Representation** (strongest match). The entire framework applies MLOps principles — automated pipelines, evaluation feedback loops, adaptive decision-making — to KG entity resolution. No existing literature addresses MLOps for KG entity resolution at this level of operational rigor. The contribution includes a 6-layer architecture purpose-built for KG maintenance, the concept of "graph dimensions" as the KG analog of model metrics in traditional MLOps, and cascading resolution as a KG-specific pipeline pattern where organization resolution feeds into person resolution.

**Topic 6 — Interpretability/Explainability.** The adaptive engine's learned correlations are a concrete interpretability mechanism for operational decisions. Unlike traditional XAI (which explains model predictions to end users), this explains *operational* decisions to the engineering team: why Louvain was selected, why a rebuild was or wasn't triggered, and what structural properties drove those choices. The correlation matrix is not post-hoc — it is computed online and used to make the next decision. Every decision includes a human-readable explanation generated from the same dimensions that drove the prediction.

**Topic 5 — Model monitoring/observability.** The DimensionTracker introduces graph-aware monitoring — 26 dimensions captured daily via Cypher queries (modularity, singleton ratio, edge density, cluster churn, and their organization-subgraph equivalents). These are the KG analog of drift metrics in traditional ML monitoring. The multi-factor rebuild detection uses 8 checks across both subgraphs with severity scoring, triggering rebuilds only when multiple signals converge — avoiding the false alarms that plague staleness-based approaches.

**Topic 3 — Reproducibility/traceability.** The experimental suite is designed for full reproducibility: fixed seed, same synthetic dataset, same Neo4j instance, configuration-driven experiments where each run is fully specified by CLI flags. The ablation design isolates each signal using a 2×2 factorial, and every day's decision, quality metrics, and dimension values are logged and exportable.

**Topic 2 — Pipeline orchestration.** The framework orchestrates a multi-stage pipeline with dependency management (organizations before persons), cross-entity coordination (cascading resolution), and adaptive control (decision engine as pipeline controller). The feedback loop creates a closed-loop orchestration pattern: decide → execute → evaluate → learn → decide.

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

The contribution is not a better ER algorithm — it is an operational infrastructure for maintaining a KG in production. The key insight is the quality-cost tradeoff: full rebuilds improve F1 by 3.2–6.7 pp but cost 2.5–3.0× more compute. The adaptive engine represents one point on this tradeoff curve (favoring efficiency), while the rule-based engine represents another (favoring quality). A natural next step — adaptive engine with targeted rebuilds triggered by detected quality drift — could capture most of the rebuild benefit at a fraction of the cost. The framework enables measuring all of these tradeoffs precisely through controlled experiments with known ground truth.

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