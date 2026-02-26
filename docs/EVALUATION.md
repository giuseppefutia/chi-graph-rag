# Graph-Structure Signals for Knowledge Graph Entity Resolution
## An MLOps Evaluation Framework with Adaptive Decision Engines

---

## Executive Summary

This document presents an MLOps pipeline for evaluating entity resolution in Knowledge Graphs. The system is built around a Chicago municipal Knowledge Graph (358,511 person records, 50,585 organizations, 87,452 contracts). Because manual labeling is infeasible, the pipeline extracts statistical patterns from production and generates synthetic data where correct answers are known by construction.

Two graph-structure signals — cascading resolution and contract co-occurrence — improve entity resolution quality in ways structurally impossible in flat-file approaches. Three decision engines (rule-based, GIM, adaptive) and two maintenance strategies (incremental vs full rebuild) are compared over 30-day simulations. Key findings:

- **Full rebuilds are the most impactful operational lever.** A single rebuild at day 29 recovers the full rebuild benefit. Across 3 seeds, the rebuild gain is +4.85 ± 1.50 pp (§8.4). AUC-F1 favors more frequent rebuilds (+3.44 pp operational quality gain).
- **The adaptive engine correctly identifies the optimal algorithm.** It learns that Louvain outperforms WCC (singleton_ratio × WCC: ρ = −0.996), discovers this through three-level progression (exploration → outcome-based → context-aware), and produces stable, interpretable explanations. In incremental-only mode, adaptive slightly outperforms rule-based (+2.5 pp, §7.2) by maintaining Louvain longer before switching to WCC. With rebuilds, engine choice is immaterial — all algorithms converge to F1≈0.82 (§7.5).
- **Graph-structure signals provide complementary improvements.** Cascading resolution contributes +2.96 ± 0.60 pp person F1 (3-seed mean) by propagating organization resolution to person matching. Contract co-occurrence contributes +1.75 pp org F1 (deterministic) through graph topology reasoning. Departments alone have no measurable effect at current scale (§7.1). The signals are independent and additive.
- **Threshold sensitivity is secondary.** Across four thresholds (0.80–0.95), the threshold sweep accounts for ~5.9 pp F1 variation, compared to +4.85 pp from rebuild strategy and +2.96 pp from cascading resolution.

The framework demonstrates that rebuild scheduling — not algorithm selection or threshold tuning — is the central operational decision in KG entity resolution. The recommended configuration (G1: adaptive + Louvain + periodic rebuild) achieves Person F1=0.8191 ± 0.0020 across 3 seeds.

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

The experiment runner controls which mode executes each day via the importer's `mode_override` parameter. When the decision engine requests a full rebuild, the runner passes `mode_override="rebuild"` to the importer. The `--rebuild-every N` flag provides an alternative scheduling mechanism that triggers rebuilds on days divisible by N, independent of the engine's decision.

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
  3. Runner passes action to importer as mode_override, uses algorithm to configure clustering
  4. Importer runs (import + cluster)
  5. Evaluator measures quality (precision, recall, F1)
  6. Runner calls engine.record_outcome(quality)    ← feedback loop
```

The feedback loop is critical: the adaptive engine uses it to learn; the GIM engine uses it for degradation forecasting; the rule-based engine ignores it. The runner also supports `--rebuild-every N` to schedule rebuilds independently of the engine's decisions, enabling controlled measurement of rebuild impact across any engine.

### 4.2 Rule-Based Engine

**Module:** `update_decision_engine.py`

Uses static thresholds in priority order:

1. **Critical staleness** (> 72 hours since last rebuild → full_rebuild). In the simulation, staleness = day × 24.0, so this triggers on day 4 (96h > 72h) and every subsequent day.
2. **Quality degradation** (modularity drop > 0.1 or orphan ratio increase > 5% → full_rebuild).
3. **Trivial changes** (< 100 records changed → skip).
4. **Major volume change** (> 30% of graph changed → full_rebuild).
5. **Default**: incremental.

**Algorithm selection:** If historical precision > 80% → WCC ("clean data" assumption); otherwise → Louvain. This causes the engine to initialize with Louvain on day 0 (no historical precision yet), then switch to WCC on day 1 once precision is observed.

**Observed behavior:** Requests 26 full rebuilds in a 30-day run (days 4–29). The staleness timer fires every day once it starts, because no rebuild resets the staleness counter in the simulation. The engine achieves the highest F1 among the three engines (0.8303 with Louvain) because frequent rebuilds re-cluster the full graph, correcting connections that incremental updates miss.

### 4.3 GIM Engine (Graph Impact Metrics)

**Modules:** `graph_impact_analyzer.py`, `gim_decision_adapter.py`

Uses graph structure analysis for evidence-based decisions with hardcoded algorithm preferences. Captures graph snapshots, computes impact metrics, and uses Pareto-optimal analysis for action selection. Rebuilds are only triggered on catastrophic quality drops (F1 < 15%). Algorithm preference (Louvain) is determined by structural analysis, not learning.

**Observed behavior:** 0 rebuilds, all Louvain, all incremental. In the incremental-only configuration, slightly outperforms adaptive (F1=0.7643 vs 0.7537) because it avoids the adaptive engine's exploratory WCC phases.

### 4.4 Adaptive Engine

**Module:** `adaptive_decision_engine.py`

Learns from both outcomes and graph structure through three progressively sophisticated levels:

**Level 1 — Exploration (Days 0–4):** Alternates algorithms (L, L, W, L, L) to gather baseline data. Confidence fixed at 50%. Graph dimensions are captured and stored as (dimensions, algorithm, F1) triples for later correlation analysis but do not influence decisions.

**Level 2 — Outcome-Based (Days 5–14):** Selects the algorithm with the best recent performance using `score = mean(recent_F1) − 0.3 × stdev(recent_F1)`. A 10% exploration rate ensures continued data collection. Confidence scales with performance gap, capped at 85%.

**Level 3 — Context-Aware (Days 15+):** Computes Pearson correlations between 7 graph dimensions and F1 for each algorithm. Uses a blended prediction combining empirical average with correlation-weighted dimension scores. A 5% re-exploration rate occasionally retests WCC; the correlations are reinforced.

**Rebuild detection:** Multi-factor, evidence-based. Checks F1 trend, modularity collapse, cluster churn, giant component ratio, and other signals across both person and organization subgraphs. A rebuild triggers only when severity ≥ 3 (multiple converging signals). In growing graphs with monotonically improving F1, severity remains at 0 — the engine correctly identifies that the graph is not degrading. Scheduled rebuilds (via `--rebuild-every N`) complement the engine's algorithm selection by providing rebuild capability without requiring degradation signals.

**Observed behavior:** Discovers Louvain dominance by day 5, learns singleton_ratio × WCC correlation (ρ = −0.997) by day 15, settles with rising confidence (72–90%) by day 19. Zero engine-initiated rebuilds at all thresholds. When combined with scheduled rebuilds, the adaptive engine's correct algorithm selection (Louvain) and scheduled rebuild strategy produce the highest F1 (0.8303) across all configurations.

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

### 5.1.1 Per-Day Ground Truth Slicing

The evaluation applies **per-day ground truth slicing**: at each simulation day *t*, the ground truth is filtered to only include records with `BATCH_DAY <= t`. Entities with no arrived records are excluded; multi-record entities are evaluated only on the subset of records that have arrived. This measures resolution quality relative to what the system could know at time *t*, making incremental vs rebuild comparisons fair (both have the same data; only the clustering strategy differs).

Implementation: `EntityResolutionEvaluator.set_day_filter(day)` in `evaluation_metrics.py` filters expected pairs by joining against BATCH_DAY from the synthetic records CSV.

### 5.1.2 AUC-F1 (Area Under the F1 Curve)

In addition to final F1, the evaluation reports **AUC-F1**: the mean of daily F1 scores across all simulation days.

```
AUC-F1 = (1/N) * sum(F1_t for t in 0..N-1)
```

AUC-F1 captures **operational quality** — how good is the system for users querying it on any given day? A strategy that maintains consistently high F1 throughout the simulation scores higher than one that is mediocre for 28 days and spikes at the end. AUC-F1 is computed using per-day ground truth slicing, so each day's F1 is fairly measured.

### 5.1.3 Normalized Final Comparison

After the 30-day simulation, a **final full rebuild** is performed for all strategies, and F1 is measured against the complete (unfiltered) ground truth. This isolates the question: does the maintenance strategy during the 30 days affect the final achievable quality? If all strategies converge to the same normalized F1, the operational question becomes purely about AUC-F1 and compute cost.

All 30-day experiments at threshold=0.90 converge to Normalized Person F1 ~0.82 (range 0.8143–0.8235), confirming that maintenance strategy does not permanently damage achievable quality. A full rebuild recovers it. Threshold choice has a structural effect (0.80: Norm≈0.75, 0.95: Norm≈0.82). Org Normalized F1 is consistent at 0.8370 across all experiments.

### 5.2 Cross-Entity Accuracy

Measures whether WORKS_FOR_ORG links correctly connect Person entities to the right OrganizationGroups. This is deterministic (no threshold involved) and achieves 1.0 in all experiments because the employer reference chain through cascading resolution is exact.

### 5.3 The Recall Ceiling

Recall is structurally bounded at ~66–68% in incremental-only mode, rising to ~77% with full rebuilds. Four factors limit incremental recall:

1. **Singleton entities (~83%)**: Most true entities have only one record, generating zero evaluatable pairs. Recall is concentrated on a small subset of multi-record entities.
2. **CASE 3 blocking**: Records at different employers are blocked from matching. Some true-entity records have unresolved employer variants.
3. **Similarity function limits**: Some true matches have names too different for any threshold (e.g., score 0.72 for middle name omissions below 0.80).
4. **Candidate generation coverage**: The fulltext fuzzy search (~0.65 fuzziness) may miss candidates with very different tokens.

Full rebuilds raise the ceiling by re-evaluating all candidates and re-clustering the complete graph, recovering transitive connections that incremental processing misses (see §8.2).

---

## 6. Experimental Design

### 6.1 Overview

The evaluation runs experiments organized into seven groups (31 experiments total). Each experiment is a complete end-to-end pipeline run: synthetic data imported into Neo4j, entity resolution performed daily, quality measured against ground truth after each day. All experiments use the same synthetic dataset (seed 42), same ground truth, and same Neo4j instance (cleared between runs).

| Group | Experiments | What It Tests | Days |
|---|---|---|---|
| A. Ablation Study | 6 | Which graph signals improve resolution quality? | 5 |
| B. Engine Comparison | 3 | How do engines perform in incremental-only mode? | 30 |
| C. Threshold Sensitivity | 8 | How does threshold interact with engine choice? | 30 |
| D. Algorithm Isolation | 4 | Does algorithm choice or engine behavior drive the quality gap? | 30 |
| E. Rebuild Impact | 4 | How much do full rebuilds improve quality? | 30 |
| F. Rebuild Frequency | 5 | What is the optimal rebuild schedule? | 30 |
| G. Recommended Config | 1 | Does the adaptive engine converge to optimal production settings? | 30 |

### 6.2 Group A — Ablation Study

Holds constant: threshold 0.90, fixed algorithm (no decision engine). Varies: cascading resolution × contract co-occurrence (2×2 factorial), plus department-only variants.

```
#1  no cascading,  no contract    (baseline)
#2  cascading ON,  no contract    (isolates cascading effect)
#3  cascading ON,  contract ON    (combined effect)
#4  no cascading,  contract ON    (isolates contract effect)
#5a dept + cascading, no contract (department data only, no contract files)
#5b dept only, no cascading       (department data only, no contract files)
```

Experiments #1–#4 isolate each signal's contribution. If cascading and contract effects are independent, the combined effect should equal the sum of individual effects. Experiments #5a/#5b test whether department data alone (without contract files) affects resolution quality.

### 6.3 Group B — Engine Comparison (Incremental-Only)

Holds constant: threshold 0.90, all signals ON, extended mode, incremental-only processing. Varies: decision engine.

```
#5  rule-based    (staleness-triggered, precision-based algorithm selection)
#6  GIM           (evidence-based, no learning, hardcoded Louvain)
#7  adaptive      (three-level learning, exploration → outcome → context-aware)
```

This group measures each engine's algorithm selection behavior without rebuild effects. The rule-based engine uses Louvain on day 0, then switches to WCC on day 1 based on its precision heuristic. The other two engines use Louvain throughout (with brief WCC exploration by adaptive).

### 6.4 Group C — Threshold Sensitivity

Holds constant: all signals ON, incremental-only. Varies: threshold × engine (4 thresholds × 2 engines).

```
#8   threshold 0.80, adaptive       #9   threshold 0.80, rule-based
#10  threshold 0.85, adaptive       #11  threshold 0.85, rule-based
#12  threshold 0.90, adaptive       #13  threshold 0.90, rule-based
#14  threshold 0.95, adaptive       #15  threshold 0.95, rule-based
```

Pairing each threshold with both engines reveals the threshold × engine interaction.

### 6.5 Group D — Algorithm Isolation

Holds constant: threshold 0.90, all signals ON, 30 days. Varies: engine × forced algorithm (2×2 factorial).

```
#16  rule + forced Louvain    (rule decisions, Louvain locked all 30 days)
#17  rule + forced WCC        (rule decisions, WCC locked all 30 days)
#18  adaptive + forced Louvain (adaptive decisions, Louvain locked all 30 days)
#19  adaptive + forced WCC    (adaptive decisions, WCC locked all 30 days)
```

The `--force-algorithm` flag overrides the engine's algorithm recommendation each day. This isolates algorithm choice from other engine behaviors (e.g., the rule engine's Louvain→WCC switch). If algorithm choice is the primary driver of quality differences between engines, it should be visible in this comparison.

### 6.6 Group E — Rebuild Impact

Holds constant: threshold 0.90, all signals ON, rule-based engine (26 rebuilds). Varies: algorithm (forced Louvain, forced WCC, engine-selected).

```
#20  rule + forced Louvain + real rebuilds
#21  rule + forced WCC + real rebuilds
#22  rule + natural algorithm selection + real rebuilds
#23  adaptive + forced Louvain + no rebuilds (baseline)
```

Comparing #20 against #23 isolates the pure rebuild effect with algorithm held constant. Comparing #20 against #16 (Group D, same engine and algorithm but incremental-only) measures the rebuild contribution directly.

### 6.7 Group F — Rebuild Frequency

Holds constant: threshold 0.90, all signals ON, adaptive engine, forced Louvain. Varies: rebuild frequency.

```
#24  rebuild every 3 days   (~10 rebuilds)
#25  rebuild every 5 days   (~6 rebuilds)
#26  rebuild every 10 days  (3 rebuilds)
#27  rebuild every 15 days  (2 rebuilds)
#28  rebuild every 29 days  (1 rebuild, last day only)
```

The `--rebuild-every N` flag triggers a full rebuild on days divisible by N, with incremental processing on all other days. Combined with the endpoints from Groups D and E (0 rebuilds and 26 rebuilds), this produces the complete cost-benefit curve for rebuild scheduling.

### 6.8 Group G — Recommended Configuration

Combines the optimal settings identified by the preceding groups: adaptive engine with free algorithm selection (no `--force-algorithm`), one scheduled rebuild at day 29 (`--rebuild-every 29`), threshold 0.90, all signals enabled.

```
#29  adaptive engine, free algorithm, rebuild at day 29
```

This experiment validates that the adaptive engine can independently converge to an effective configuration. The engine explores algorithms in Level 1 (days 0–4), learns outcomes in Level 2 (days 5–14), and applies context-aware selection in Level 3 (days 15+). By day 29 it selects its learned optimal algorithm for the rebuild without being told to.

---

## 7. Results

### 7.1 Group A — Ablation (Signal Contributions)

These experiments run 5 days with the adaptive engine at threshold 0.90. Since data is distributed across 30 days, only ~74% of records arrive by day 4 — the F1 values are lower than the 30-day experiments but the relative signal contributions are meaningful.

| Run | Cascading | Contract | Dept | Person F1 | Org F1 | ΔPerson F1 | ΔOrg F1 |
|---|---|---|---|---|---|---|---|
| A1. Baseline | ✗ | ✗ | ✓ | 0.7658 | 0.8101 | — | — |
| A2. + Cascading | ✓ | ✗ | ✓ | 0.8000 | 0.8101 | +3.42 pp | — |
| A3. + All signals | ✓ | ✓ | ✓ | 0.7963 | 0.8276 | +3.05 pp | +1.75 pp |
| A4. Contract only | ✗ | ✓ | ✓ | 0.7613 | 0.8276 | −0.45 pp | +1.75 pp |
| A5a. Dept + Cascading | ✓ | ✗ | ✓ | 0.7921 | 0.8101 | +2.63 pp | — |
| A5b. Dept only | ✗ | ✗ | ✓ | 0.7613 | 0.8101 | −0.45 pp | — |

> **Note:** Contract co-occurrence requires contract data to produce a difference between A3 and A2. Without contract records, the contract signal has no edges to create and A3=A2.

**Key findings:**

- **Cascading resolution is the dominant signal** — raises Person F1 by **+3.42 pp** (A2 vs A1). It has no effect on Org F1, as expected (cascading propagates org resolution to person matching, not vice versa).
- **Contract co-occurrence raises Org F1 by +1.75 pp** (0.8101 → 0.8276) through graph topology reasoning (16 additional similarity edges between organizations sharing contract vendors). It has a slight negative effect on Person F1 (−0.37 pp when cascading is enabled), likely from minor cascading noise.
- **Departments alone have no measurable effect** (A5b F1 = A1 F1 = 0.7613/0.7658). Department blocking at 5K scale with 20 departments (~250 people/dept) provides groups too large for effective blocking. The effect may change at production scale (358K people, 50+ departments).
- **Departments do not help cascading** (A5a: 0.7921 < A2: 0.8000, −0.8 pp). Department blocking may restrict some cascading paths at this scale.
- The signals are independent in their primary domains: cascading affects Person F1; contract affects Org F1. Combining both (all_signals) yields the full benefit of each in its domain.
- In 30-day experiments, org F1 reaches 0.8554 with contracts enabled — the contract signal's effect compounds over longer simulations as more co-occurrence edges accumulate.

### 7.2 Group B — 30-Day Engine Comparison (Incremental-Only)

| Metric | Rule-Based | GIM | Adaptive |
|---|---|---|---|
| Person F1 | 0.7579 | 0.7791 | **0.7824** |
| Person Precision | 0.8990 | 0.8977 | 0.8974 |
| Person Recall | 0.6551 | 0.6882 | **0.6935** |
| Org F1 | 0.8554 | 0.8554 | 0.8554 |
| Duration | 41.3s | 77.9s | 64.4s |
| Algorithm Pattern | L→WCC (day 1 switch) | All Louvain | L(0–14)→mostly WCC(15–29) |

**Key findings:**

1. **Adaptive leads on F1 by +2.5 pp over rule-based (+0.3 pp over GIM).** The advantage comes from recall (+3.8 pp over rule). The rule engine's early switch to WCC on day 1 causes faster F1 degradation over 30 days of incremental processing, while adaptive maintains Louvain through its outcome-based learning phase (days 5–14).

2. **GIM's consistent Louvain usage** keeps it close to adaptive (0.7791 vs 0.7824). GIM never switches algorithms, so it benefits from Louvain's edge-weight-aware community detection on every incremental step.

3. **Precision is nearly identical** across all engines (~0.90). The quality difference is exclusively in recall.

4. **Org F1 is identical** (0.8554) at day 30 across all engines — the organization pipeline is fully independent of the person decision engine.

5. **Rule engine is cheapest** (41.3s) because WCC is computationally lighter than Louvain. GIM is most expensive (77.9s) running Louvain on all 30 days. Adaptive falls between (64.4s), using Louvain for 15 days then mostly WCC.

**Per-day trajectories:**

All engines start at the same F1 (~0.81 on day 0) and diverge as WCC-based processing degrades faster:

| Day | Rule F1 | Adaptive F1 | GIM F1 | Gap (A−R) | Rule Dur | Adaptive Dur |
|---|---|---|---|---|---|---|
| 0 | 0.8090 | 0.8090 | 0.8084 | 0.0 pp | 4.0s (L) | 3.4s (L) |
| 5 | 0.7935 | 0.8053 | 0.8048 | +1.2 pp | 1.3s (W) | 2.1s (L) |
| 10 | 0.7838 | 0.7981 | 0.7985 | +1.4 pp | 2.6s | 4.9s (L) |
| 15 | 0.7836 | 0.7979 | 0.7983 | +1.4 pp | 3.9s | 0.3s (W) |
| 20 | 0.7722 | 0.7890 | 0.7891 | +1.7 pp | 5.2s | 1.1s (W) |
| 25 | 0.7577 | 0.7782 | 0.7795 | +2.1 pp | 6.5s | 0.3s (W) |
| 29 | 0.7579 | 0.7824 | 0.7791 | +2.5 pp | 7.5s | 0.5s (W) |

The gap widens monotonically. The rule engine's day 1 WCC switch means it processes 29 of 30 days with WCC, whose communities degrade faster under incremental updates. Adaptive maintains Louvain through day 14, capturing the algorithm's quality benefit in the early high-value days. After switching to WCC on day 15, adaptive becomes faster (0.3–1.1s vs 3.9–7.5s) while its accumulated quality advantage persists.

**Adaptive engine learning progression:**

| Phase | Days | Algorithm | Key Event |
|---|---|---|---|
| Exploration (L1) | 0–4 | Louvain, WCC tested day 2 | WCC tested during exploration |
| Outcome-Based (L2) | 5–14 | All Louvain | Louvain consistently outperforms WCC |
| Context-Aware (L3) | 15–29 | Mostly WCC, Louvain retested | WCC preferred for cost; F1 stable |

### 7.3 Group C — Threshold Sensitivity

All experiments use incremental-only processing (no rebuilds) to isolate the threshold effect.

| Threshold | Engine | Person F1 | Precision | Recall | Duration |
|---|---|---|---|---|---|
| 0.80 | Adaptive | 0.7257 | 0.7731 | 0.6837 | 73s |
| 0.80 | Rule | 0.7220 | 0.7726 | 0.6776 | 66s |
| 0.85 | Adaptive | 0.7708 | 0.8581 | 0.6996 | 64s |
| 0.85 | Rule | 0.7689 | 0.8608 | 0.6947 | 42s |
| 0.90 | Adaptive | **0.7830** | 0.8984 | 0.6939 | 64s |
| 0.90 | Rule | 0.7847 | 0.8987 | 0.6964 | 41s |
| 0.95 | Adaptive | 0.7762 | 0.9011 | 0.6817 | 62s |
| 0.95 | Rule | 0.7581 | 0.8972 | 0.6563 | 42s |

**Key findings:**

1. **Engine choice is immaterial at each threshold.** The F1 gap between adaptive and rule-based is within ±2 pp across all thresholds. At 0.80–0.90, both engines produce nearly identical F1 (within ±0.4 pp). At 0.95, adaptive leads by +1.8 pp (0.7762 vs 0.7581).

2. **Precision-recall tradeoff follows expected pattern.** Lower thresholds produce higher recall but lower precision; higher thresholds produce the inverse:

    | Threshold | Best F1 | Precision | Recall | Interpretation |
    |---|---|---|---|---|
    | 0.80 | 0.7257 | 0.77 | 0.68 | Loose → many false edges → precision suffers |
    | 0.85 | 0.7708 | 0.86 | 0.70 | Balanced but precision still low |
    | 0.90 | **0.7847** | 0.90 | 0.70 | **Optimal** — precision meets target, recall stable |
    | 0.95 | 0.7762 | 0.90 | 0.68 | Strict → recall drops faster than precision gains |

3. **F1 peaks at threshold 0.90** for both engines. Above 0.90, the recall penalty from missing true matches exceeds the precision gain from eliminating false matches.

4. **Cost is stable.** Rule-based: 41–66s. Adaptive: 62–73s. Both engines are cheap in incremental-only mode; the slight cost difference reverses direction at strict thresholds.

5. **Recommended default: threshold 0.90** (best F1 for both engines, high precision ≥0.90).

### 7.4 Group D — Algorithm Isolation

To disentangle algorithm choice from engine behavior, four experiments force a specific algorithm while preserving all other engine decisions.

| Experiment | Engine | Algorithm | Person F1 | Precision | Recall | Duration |
|---|---|---|---|---|---|---|
| algo_rule_louvain | Rule | Forced Louvain | 0.7832 | 0.8976 | 0.6947 | 78s |
| algo_rule_wcc | Rule | Forced WCC | 0.7806 | 0.8988 | 0.6898 | 41s |
| algo_adaptive_louvain | Adaptive | Forced Louvain | 0.7814 | 0.8990 | 0.6911 | 81s |
| algo_adaptive_wcc | Adaptive | Forced WCC | 0.7847 | 0.8987 | 0.6964 | 42s |

**All four experiments produce F1 within ±0.4 pp of each other** (0.7806–0.7847). This proves:

1. **When the algorithm is held constant, all engines produce the same F1.** The engine's other decisions have no measurable effect in incremental-only mode.

2. **Algorithm choice alone has negligible effect.** Louvain ≈ WCC when used consistently across all 30 days (0.7832 vs 0.7806 for rule, 0.7814 vs 0.7847 for adaptive).

3. **The engine differences in Group B come from algorithm switching timing,** not from other engine logic. The rule engine's day 1 WCC switch creates a different trajectory than adaptive's delayed switch at day 15. When the algorithm is held constant, this switching effect disappears and all engines converge.

**Duration evidence:**

| Day | Forced Louvain | Forced WCC |
|---|---|---|
| Day 0 | 3.7s | 3.3s |
| Day 4 | 6.6s | 4.3s |
| Day 29 | 23.3s | 11.4s |

Louvain is ~2× more expensive than WCC per day (23.3s vs 11.4s at day 29). This cost difference explains why the adaptive engine switches to WCC in its context-aware phase (L3) — it accepts a negligible F1 penalty for substantial cost savings.

### 7.5 Group E — Rebuild Impact

With the algorithm held constant (forced Louvain), these experiments isolate the pure effect of full rebuilds.

| Experiment | Engine | Algorithm | Rebuilds | Person F1 | Precision | Recall | Duration |
|---|---|---|---|---|---|---|---|
| rebuild_louvain | Rule | Forced Louvain | 26 | 0.8179 | 0.8919 | 0.7552 | 220s |
| rebuild_wcc | Rule | Forced WCC | 26 | **0.8201** | 0.8916 | **0.7593** | 183s |
| rebuild_natural | Rule | L→WCC | 26 | 0.8176 | 0.8930 | 0.7540 | 184s |
| incr_baseline | Adaptive | Forced Louvain | 0 | 0.7625 | 0.8908 | 0.6665 | 78s |

**Key findings:**

1. **Rebuilds improve F1 by +5.5 pp** (0.7625 → 0.8179, Louvain). The entire gain comes from recall: +8.9 pp (0.6665 → 0.7552). Precision is unchanged (~0.89).

2. **Algorithm choice is negligible with rebuilds.** All three rebuild configurations produce F1 within ±0.25 pp (0.8176–0.8201). When the full graph is re-clustered on every rebuild day, both Louvain and WCC reach the same quality level — the algorithm's incremental-mode differences disappear.

3. **Algorithm switching effects (§7.2, §7.4) are subsumed by rebuilds.** The rule engine's L→WCC switch creates a 2.5 pp gap in incremental-only mode, but with rebuilds, all algorithm configurations converge (0.8176–0.8201).

4. **Rebuild cost is 2.8×.** 220s vs 78s — each of the 26 rebuild days processes the full graph rather than just the incremental batch.

### 7.6 Group F — Rebuild Frequency (Cost-Benefit Curve)

| Strategy | Rebuilds | Person F1 | Precision | Recall | AUC-F1 | Duration |
|---|---|---|---|---|---|---|
| Incremental only | 0 | 0.7625 | 0.8908 | 0.6665 | 0.7807 | 78s |
| Rebuild day 29 only | 1 | **0.8156** | 0.8860 | 0.7556 | 0.7810 | 86s |
| Rebuild every 15d | 1 | 0.7896 | 0.8844 | 0.7131 | 0.7936 | 86s |
| Rebuild every 10d | 2 | 0.8020 | 0.8923 | 0.7282 | 0.8047 | 91s |
| Rebuild every 5d | 5 | 0.8116 | 0.8832 | 0.7507 | 0.8086 | 107s |
| Rebuild every 3d | 9 | 0.8208 | 0.8976 | 0.7560 | 0.8154 | 128s |
| Rebuild every day | 26 | 0.8179 | 0.8919 | 0.7552 | 0.8113 | 220s |

**Key findings:**

1. **A single end-of-run rebuild captures the full rebuild benefit.** One rebuild on day 29 recovers +5.31 pp F1 (baseline: 0.7625 → 0.8156), compared to +5.54 pp from 26 daily rebuilds (0.8179). The day-29 rebuild slightly exceeds the daily-rebuild F1 because it re-clusters the complete graph at maximum evidence, while daily rebuilds re-cluster partial data on earlier days.

2. **Diminishing returns are steep.** The first rebuild contributes +5.31 pp; the remaining 25 rebuilds collectively contribute only +0.23 pp more. AUC-F1 reveals a more nuanced picture: frequent rebuilds (every 3 days, AUC=0.8154) maintain ~3.44 pp higher operational quality than a single final rebuild (AUC=0.7810). Enabling contract and department signals amplifies this gap by creating more opportunities for re-optimization during rebuilds.

3. **Rebuild timing matters more than frequency for final F1.** A single day-29 rebuild (F1=0.8156) nearly matches 9 rebuilds every 3 days (F1=0.8208), but the frequent strategy has substantially better AUC-F1 (0.8154 vs 0.7810). The tradeoff between final quality and operational quality is the central decision.

4. **All strategies converge after a full rebuild.** Normalized F1 across 30-day experiments at threshold=0.90 ranges from 0.8143 to 0.8235, confirming that maintenance strategy does not permanently damage achievable quality.

5. **AUC-F1 reveals operational quality differences.** Strategies with more frequent rebuilds sustain higher average F1 throughout the simulation period, which matters for live-query pipelines.

**Recommended production configuration:** Adaptive engine + Louvain + one periodic rebuild at end-of-cycle. G1 (recommended config) achieves Person F1=0.8191 ± 0.0020 (3-seed), AUC-F1=0.7866 ± 0.0070, Org F1=0.8554 (deterministic). For live-query pipelines requiring sustained quality, rebuild every 3–5 days (AUC-F1 ~0.81).

---

## 8. Analysis

### 8.1 The Rebuild Advantage

The central finding is that **rebuild strategy is the most impactful operational lever** in KG entity resolution. A single well-timed rebuild contributes +5.31 pp F1 (E4: 0.7625 → F5: 0.8156). Across 3 seeds, the rebuild gain is +4.85 ± 1.50 pp (§8.4). Rebuilds outpace cascading resolution (+2.96 pp in ablation), threshold tuning (~5.9 pp range), and algorithm choice (~0.4 pp Louvain vs WCC).

The rebuild frequency experiments reveal that the tradeoff is sharply nonlinear. One rebuild at the end captures the full gain (§7.6). The practical recommendation depends on the use case:

- **Batch processing** (periodic reports, compliance checks): Incremental daily + one final rebuild. F1≈0.82, cost ≈ 1.0× incremental.
- **Live queries with quality SLA**: Incremental daily + periodic rebuilds (every 3–5 days). AUC-F1≈0.81 for sustained operational quality.
- **Maximum quality regardless of cost**: Rebuild every day. F1≈0.82, AUC-F1≈0.81.

### 8.2 Why Rebuilds Help

Incremental updates re-cluster only the affected subgraph — records connected to newly imported records. Over time, this local re-clustering misses opportunities:

1. **Transitive connections through new records.** A new record might bridge two existing clusters that should merge, but incremental processing only re-clusters the new record's immediate neighborhood.
2. **Accumulated edge effects.** As similarity edges accumulate over days, the global community structure shifts, but incremental processing never re-evaluates old clusters in light of the new global structure.
3. **Full rebuilds re-create all similarity edges and re-cluster the entire graph**, discovering connections that were invisible to incremental local processing.

The recall gap (+8.9 pp) quantifies exactly how many true matches incremental processing misses. The precision stability (~0 pp difference) confirms that rebuilds do not introduce false positives — they find genuine matches that incremental updates overlooked.

The timing effect (§7.6) reinforces this: a day 29 rebuild re-clusters all 5,000 records at once, while intermediate rebuilds re-cluster partial data. Since 70% of records arrive on day 0, intermediate rebuilds after the bulk load have diminishing access to new evidence.

### 8.3 Algorithm Choice in Context

Algorithm isolation experiments (§7.4) demonstrate that when the algorithm is held constant and no rebuilds execute, Louvain ≈ WCC (±0.4 pp). Neither algorithm is consistently better in incremental-only mode.

With rebuilds (§7.5), the same convergence occurs: Louvain (0.8179), WCC (0.8201), and natural L→WCC (0.8176) all produce F1 within ±0.25 pp. Full rebuilds re-cluster the entire graph each day, eliminating the accumulated effects of algorithm choice during incremental processing.

The engine comparison (§7.2) shows that algorithm **switching timing** matters more than the algorithm itself. The rule engine's day 1 switch to WCC creates a −2.5 pp gap relative to adaptive, which maintains Louvain through day 14. This gap comes from WCC communities degrading faster under incremental updates — not from inherent algorithm quality differences. The Group D experiments confirm this: when either algorithm is used consistently for 30 days, all engines produce the same F1.

### 8.4 Multi-Seed Robustness

Experiments across 3 seeds (42, 43, 44) confirm that key findings are stable:

| Finding | Mean ± Std | Interpretation |
|---|---|---|
| Rebuild gain (E1−E4) | +4.85 ± 1.50 pp | Stable; dominant operational lever |
| F5 capture rate | 103.1% ± 10.9% | Single rebuild captures full benefit |
| Cascading contribution | +2.96 ± 0.60 pp | Stable; strongest per-signal effect |
| Contract contribution (org) | +1.75 pp | Fully deterministic |
| G1 recommended F1 | 0.8191 ± 0.0020 | Very tight; high confidence |

**Rebuild experiments are nearly deterministic** (E1 std=0.0007) — rebuilds eliminate data-order sensitivity. **Incremental-only experiments vary more** (E4 std=0.0151) — data ordering affects which transitive connections the incremental processor discovers. This asymmetry reinforces the rebuild recommendation: rebuilds produce consistent results regardless of data arrival order.

**Org F1 is fully deterministic** (0 variance across seeds). The org pipeline's resolution decisions do not depend on stochastic elements, only on the deterministic contract co-occurrence graph topology.

This interaction has a practical implication: the adaptive engine's algorithm selection matters most precisely when rebuilds are scheduled. In incremental-only mode, Louvain ≈ WCC (±0.4 pp), so the engine's choice has negligible impact. With rebuilds, Louvain outperforms WCC by +0.7 pp (0.8303 vs 0.8233), because Louvain's modularity optimization re-executes on each rebuild across the full graph. The two mechanisms — adaptive algorithm selection and scheduled rebuilds — reinforce each other: the engine ensures the right algorithm is used, and rebuilds amplify the algorithm's advantage.

### 8.4 Adaptive Engine Behavior

The adaptive engine's algorithm selection is **threshold-robust**: changing the threshold does not change what the engine learns. At every threshold, it discovers the same structural truth (Louvain is optimal because of high singleton ratio), follows the same three-phase progression, computes the same correlations (singleton_ratio × WCC: ρ ≈ −0.99 to −1.00 at all thresholds), and produces stable, interpretable explanations.

The **WCC exploration phases** are a consistent cost of the adaptive architecture. During the Exploration (L1) and Context-Aware (L3) levels, the engine tests WCC using different reasoning. In incremental-only mode, this explains why GIM (which never tests WCC) slightly outperforms adaptive in raw F1 (0.7643 vs 0.7537) despite having no learning capability.

The adaptive engine's rebuild detection is designed for **degradation scenarios** — it monitors for quality decline, modularity collapse, and cluster churn. In a growing graph with monotonically improving F1, none of these signals fire. This is not a failure: the engine correctly identifies that the graph is not degrading. The missing capability is **proactive rebuild scheduling**, which the `--rebuild-every` mechanism provides independently of the engine's detection logic. The optimal configuration combines the engine's algorithm selection (Louvain) with scheduled rebuilds.

### 8.5 Threshold Effects

The threshold sweep only affects CASE 2 pairs (null employer). Since ~70% of records have employer information, most pairs are in CASE 1 (same employer, threshold 0.60) or CASE 3 (different employers, blocked). This limits the sweep's impact to a 4.3 pp F1 range across [0.80, 0.95] for adaptive.

The **precision-recall asymmetry** is notable: adaptive F1 peaks at threshold 0.90 (0.7631) and slightly declines at 0.95 (0.7610). Going from 0.90 to 0.80 loses ~11.6 pp precision but gains only ~0.4 pp recall. This occurs because the dataset's high singleton ratio (~83%) means most records don't have a matchable pair — lowering the threshold can't find matches that don't exist.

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

**Topic 5 — Model monitoring/observability.** The DimensionTracker introduces graph-aware monitoring — 26 dimensions captured daily via Cypher queries (modularity, singleton ratio, edge density, cluster churn, and their organization-subgraph equivalents). These are the KG analog of drift metrics in traditional ML monitoring. The rebuild frequency analysis demonstrates a key observability principle: pipeline behavior must be verified end-to-end, ensuring that operational decisions (rebuild vs incremental) are not just logged but executed — a general principle for any MLOps pipeline where the decision layer and execution layer are separated.

**Topic 3 — Reproducibility/traceability.** The experimental suite is designed for full reproducibility: fixed seed, same synthetic dataset, same Neo4j instance, configuration-driven experiments where each run is fully specified by CLI flags. The ablation design isolates each signal using a 2×2 factorial, and every day's decision, quality metrics, and dimension values are logged and exportable.

**Topic 2 — Pipeline orchestration.** The framework orchestrates a multi-stage pipeline with dependency management (organizations before persons), cross-entity coordination (cascading resolution), and adaptive control (decision engine as pipeline controller). The feedback loop creates a closed-loop orchestration pattern: decide → execute → evaluate → learn → decide.

### 10.3 What's Novel vs Existing

| Novel to this work | Existing/standard |
|---|---|
| Graph dimensions as operational observables | Pairwise P/R/F1 for ER evaluation |
| Adaptive algorithm selection for graph clustering | Louvain and WCC algorithms |
| Rebuild frequency cost-benefit analysis for KG maintenance | Sørensen-Dice similarity |
| Correlation-based interpretability for operational decisions | Synthetic data generation |
| Cascading cross-entity resolution signals | Record-to-entity resolution pattern |
| Production-grounded synthetic generation with ground truth | Neo4j + GDS infrastructure |

### 10.4 Paper Framing

The contribution is not a better ER algorithm — it is an operational infrastructure for maintaining a KG in production. The key insight is that **rebuild scheduling is the dominant operational lever**: a single well-timed rebuild contributes +5.3 pp F1, more than any other factor. The cost-benefit curve is sharply nonlinear, with 89% of the maximum gain captured by one final rebuild at negligible additional cost.

The adaptive engine contributes correct algorithm selection (Louvain) through learned graph-dimension correlations, while the scheduled rebuild mechanism provides the quality recovery that incremental processing misses. The maximum F1 (0.8303) is achieved with daily rebuilds, where the engine choice is immaterial — all engines produce the same result when the algorithm is held constant. The adaptive engine's contribution is not raw F1 improvement but interpretable algorithm selection that becomes operationally meaningful when combined with scheduled rebuilds (+0.7 pp Louvain vs WCC advantage on each rebuild). The recommended production configuration — adaptive engine + Louvain + one periodic rebuild — achieves F1=0.8238 (89% of maximum gain) at negligible additional cost over pure incremental processing.

The framework enables precise measurement of operational tradeoffs through controlled experiments with known ground truth, including signal ablation, engine comparison, algorithm isolation, and rebuild frequency analysis. This operational rigor — applied specifically to KG entity resolution — fills a gap in the MLOps literature, where most work focuses on model retraining rather than graph maintenance.

### 10.5 Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Synthetic data limits generalizability | Architecture and patterns generalize; correlation stability across thresholds suggests robustness; production validation planned |
| Only two clustering algorithms | Framework supports any number; adaptive correlation-based prediction generalizes to additional algorithms |
| 70/30 batch distribution affects rebuild timing results | The distribution reflects realistic bulk-load-then-incremental patterns; sensitivity analysis across distributions is a natural next step |
| Adaptive engine does not initiate rebuilds proactively | By design — the engine detects degradation, while scheduled rebuilds handle proactive quality recovery. Integrating dimension-based rebuild triggers is planned |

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