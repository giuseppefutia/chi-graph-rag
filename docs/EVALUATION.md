# Graph-Structure Signals for Knowledge Graph Entity Resolution
## An MLOps Evaluation Framework with Adaptive Decision Engines

---

## Executive Summary

This document presents an MLOps pipeline for evaluating entity resolution in Knowledge Graphs. The system is built around a Chicago municipal Knowledge Graph (358,511 person records, 50,585 organizations, 87,452 contracts). Because manual labeling is infeasible, the pipeline extracts statistical patterns from production and generates synthetic data where correct answers are known by construction.

Two graph-structure signals — cascading resolution and contract co-occurrence — improve entity resolution quality in ways structurally impossible in flat-file approaches. Four decision engines (rule-based, GIM, adaptive, and smart composite) and two maintenance strategies (incremental vs full rebuild) are compared over 30-day simulations, including realistic rebuild latency via a blue-green dual-database deployment pattern and non-stationary data conditions via quality shocks. Key findings:

- **Full rebuilds are the most impactful operational lever.** A single rebuild at day 29 recovers the full rebuild benefit. Across 3 seeds, the rebuild gain is +5.07 ± 0.10 pp (§8.4). AUC-F1 favors more frequent rebuilds (F1 every 3d: AUC-F1=0.8142 vs single rebuild F5: AUC-F1=0.7855).
- **Rebuild latency has a measurable but manageable cost.** Each day of rebuild latency (K) costs approximately 0.0015–0.003 AUC-F1 per rebuild cycle for frequent rebuilds (§7.7). For single-rebuild strategies, the trigger must satisfy trigger_day + K ≤ window_end; one day too late yields zero benefit (§7.8). A blue-green dual-database pattern enables zero-downtime rebuilds with snapshot import and backlog replay (§2.3).
- **All three engines achieve comparable incremental quality.** The adaptive engine (F1=0.7555), rule engine (0.7581), and GIM (0.7559) produce F1 within ±0.3 pp of each other in incremental-only mode (§7.2). The adaptive engine's detrended learning identifies WCC as the preferred algorithm, but GDS clustering non-determinism (±1–2 pp across identical configurations, §7.3) exceeds the engine gap. With rebuilds, all algorithms converge to F1~0.82 (§7.5).
- **Graph-structure signals provide complementary improvements.** Cascading resolution contributes +3.25 ± 0.61 pp person F1 (3-seed mean) by propagating organization resolution to person matching. Contract co-occurrence contributes +1.75 pp org F1 (deterministic) through graph topology reasoning. Departments alone have no measurable effect at current scale (§7.1). The signals are independent and additive.
- **Threshold sensitivity is secondary.** Across four thresholds (0.80–0.95), the threshold sweep accounts for ~5.5 pp F1 variation, compared to +5.07 pp from rebuild strategy and +3.25 pp from cascading resolution.
- **Reactive rebuild timing demonstrates adaptive value under non-stationary conditions.** When data quality degrades mid-simulation (employer-null shock at day 15), the smart composite engine detects the F1 drop within 6 days and triggers a rebuild that recovers +4.56 pp F1 immediately (§7.11). The reactive engine achieves AUC-F1=0.7709, outperforming static baselines (K2: 0.7643, K3: 0.7576) and approaching scheduled rebuild quality (K4: 0.7727) — without requiring human-planned rebuild schedules (§8.9).
- **Findings scale to 10× larger graphs.** At 50K people / 10K orgs, the recommended configuration (G1) maintains Person F1=0.823, virtually identical to the 5K result (0.821). Rebuild gain amplifies from +4.96 pp to +6.60 pp (§7.9). Operational costs scale super-linearly: total runtime grows from 64s to 361s (5.6×) for incremental and from 203s to 2,275s (11.2×) for daily rebuilds (§8.8). Similarity computation dominates the cost increase.

The framework demonstrates that rebuild scheduling is the central operational decision in KG entity resolution, while algorithm and engine choice are secondary in incremental mode. The recommended configuration (G1: adaptive + periodic rebuild) achieves Person F1=0.8147 ± 0.0083 across 3 seeds at 5K, and F1=0.8228 at 50K. For production deployment where rebuilds take K days, the planning rule is: trigger_day ≤ window_end − K (§8.7). Under non-stationary conditions, the smart composite engine's reactive rebuild trigger provides data-driven recovery from quality degradation (§8.9).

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
10. [Scalability Validation (10×)](#10-scalability-validation-10)
11. [Contribution Mapping](#11-contribution-mapping)

---

## 1. System Overview

### 1.1 Purpose

This framework answers four questions that any production KG maintenance team faces:

1. **Do graph-structure signals improve entity resolution?** (and by how much?)
2. **When and how should the resolution be updated?** (skip, incremental, or full rebuild?)
3. **Which clustering algorithm should be used, and when?** (Louvain vs WCC?)
4. **How does rebuild latency affect scheduling decisions?** (what if a rebuild takes K days instead of being instantaneous?)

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
             ┌────────────────────────────────────┐
             │           Neo4j + GDS              │
             │  ┌──────────┐   ┌──────────────┐  │
             │  │   LIVE   │   │    SHADOW    │  │
             │  │ database │◄──│   database   │  │
             │  └──────────┘   └──────────────┘  │
             │     (queries)    (rebuild in bg)   │
             └────────────────────────────────────┘
```

Data flows left to right: diagnostics are extracted from production, used to generate synthetic data, which is imported into Neo4j, where the decision engine controls the resolution process, and the evaluator measures results. For parallel rebuilds (K>0), two databases alternate roles: users query the live database while the shadow database is rebuilt from a snapshot, then the databases swap.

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
- **Full rebuild** (K=0, inline): Imports new day's records, then deletes all resolution artifacts (entity nodes, similarity edges, cluster assignments) and re-creates everything from scratch. This corrects incremental drift at the cost of reprocessing the entire graph.
- **Snapshot import** (K>0, parallel rebuild): Imports all records through a given day into the shadow database using the `batch_day_max` filter. Combined with backlog replay, this enables zero-downtime rebuilds.

The experiment runner controls which mode executes each day via the importer's `mode_override` parameter. When the decision engine requests a full rebuild, the runner passes `mode_override="rebuild"` to the importer. The `--rebuild-every N` flag provides an alternative scheduling mechanism that triggers rebuilds on days divisible by N, independent of the engine's decision.

**Parallel rebuild with latency (K>0):**

When `--parallel-rebuild` is enabled, the runner maintains two databases that alternate roles (blue-green pattern). On a rebuild trigger day *t*, the runner records the snapshot and continues incremental processing on the live database. After K simulated days, on day *t+K*, the swap executes:

```
              Day t (trigger)       Day t+1..t+K-1 (stale)     Day t+K (swap)
LIVE DB:     [incr]─────────────── [incr][incr]... ─────────── ← becomes SHADOW
                │                     ↓ backlog
SHADOW DB:   (empty)── snapshot ──→ [replay backlog] ────────→ ← becomes LIVE
```

The swap procedure (`_execute_parallel_swap`):
1. Clear shadow database (DROP + CREATE for clean state)
2. Import snapshot (all records through day *t*) into shadow as initial load
3. Replay backlog (days *t+1* through *t+K-1*) incrementally on shadow
4. Evaluate quality on rebuilt shadow database
5. Swap: shadow becomes live, old live becomes shadow

During the K-day window, users query the live database (incremental-only quality). The rebuild benefit arrives only at the swap. This models the realistic cost of rebuilding a production graph where rebuild duration is non-trivial.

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

**Observed behavior:** Requests 26 full rebuilds in a 30-day run (days 4–29). The staleness timer fires every day once it starts, because no rebuild resets the staleness counter in the simulation. With daily rebuilds (Group E), all engines converge to similar F1 (~0.82) because frequent rebuilds re-cluster the full graph, correcting connections that incremental updates miss. In incremental-only mode, the rule engine achieves the highest F1 among the three engines (0.7581) due to its deterministic Louvain selection avoiding exploratory WCC phases.

### 4.3 GIM Engine (Graph Impact Metrics)

**Modules:** `graph_impact_analyzer.py`, `gim_decision_adapter.py`

Uses graph structure analysis for evidence-based decisions with hardcoded algorithm preferences. Captures graph snapshots, computes impact metrics, and uses Pareto-optimal analysis for action selection. Rebuilds are only triggered on catastrophic quality drops (F1 < 15%). Algorithm preference (Louvain) is determined by structural analysis, not learning.

**Observed behavior:** 0 rebuilds, all Louvain, all incremental. In incremental-only mode, GIM achieves F1=0.7559, comparable to rule (0.7581) and adaptive (0.7555). All three engines produce F1 within ±0.3 pp in incremental-only mode.

### 4.4 Adaptive Engine

**Module:** `adaptive_decision_engine.py`

Learns from both outcomes and graph structure through three progressively sophisticated levels:

**Level 1 — Exploration (Days 0–4):** Alternates algorithms evenly (L, W, L, W, L) to gather balanced baseline data. Confidence fixed at 50%. Graph dimensions are captured and stored as (dimensions, algorithm, F1) triples for later correlation analysis but do not influence decisions.

**Level 2 — Outcome-Based (Days 5–14):** Selects the algorithm with the best recent performance using detrended F1 comparisons: `score = mean(residuals) − 0.3 × stdev(residuals)`, where residuals remove the global F1 time trend (F1 naturally declines as data accumulates). When data is insufficient, the engine selects the algorithm with fewer observations to balance data collection. Confidence scales with performance gap, capped at 85%.

**Level 3 — Context-Aware (Days 15+):** Computes Pearson correlations between detrended graph dimensions and detrended F1 for each algorithm, removing spurious time-driven correlations. Uses a blended prediction combining empirical average with correlation-weighted dimension scores. A 5% re-exploration rate periodically retests the non-preferred algorithm.

**Rebuild detection:** Multi-factor, evidence-based. Checks F1 trend, modularity collapse, cluster churn, giant component ratio, and other signals across both person and organization subgraphs. A rebuild triggers only when severity ≥ 3 (multiple converging signals). In growing graphs with monotonically improving F1, severity remains at 0 — the engine correctly identifies that the graph is not degrading. Scheduled rebuilds (via `--rebuild-every N`) complement the engine's algorithm selection by providing rebuild capability without requiring degradation signals.

**Observed behavior:** Balanced exploration (L,W,L,W,L) through day 4, learns WCC preference through detrended comparison by day 12, settles on WCC with rising confidence by day 15. Achieves F1=0.7555 in incremental-only mode — comparable to rule (0.7581) and GIM (0.7559). The engines produce F1 within ±0.3 pp, with GDS clustering non-determinism (±1–2 pp) exceeding the engine gap. Zero engine-initiated rebuilds at all thresholds. When combined with scheduled rebuilds, the adaptive engine's algorithm selection and scheduled rebuild strategy produce F1=0.8209 (G1 recommended config).

### 4.5 Smart Composite Engine (Thompson Sampling)

**Module:** `smart_composite_engine.py`

Uses Thompson Sampling (a multi-armed bandit algorithm) to jointly select clustering algorithm and similarity threshold. The arm space consists of 4 combinations: (louvain, 0.85), (louvain, 0.90), (wcc, 0.85), (wcc, 0.90). Each arm maintains a Beta posterior updated with a median-relative reward signal (F1 ≥ rolling median = success).

**Phase 1 — Round-robin (Days 0–3):** Cycles through all 4 arms once to collect initial data.

**Phase 2 — Thompson Sampling (Days 4+):** Draws from Beta posteriors, selects the arm with the highest sample. A 10% uniform exploration rate ensures continued learning.

**Reactive rebuild detection:** Compares the mean F1 of the last 5 days against the prior 5 days. When the drop exceeds 2 pp, the engine returns `FULL_REBUILD` (with 5-day cooldown and minimum 6-day warmup). This mechanism is designed for non-stationary environments where data quality shifts mid-simulation.

**Observed behavior in steady-state (Group J):** All 4 arms produce similar F1 (Louvain avg 0.7762, WCC avg 0.7799) because the bimodal Sørensen-Dice similarity distribution places only 6.3% of true match pairs in the 0.85–0.90 threshold-sensitive range. The bandit converges weakly to wcc_0.85 but the posterior means are indistinguishable. J1 achieves F1=0.7589, comparable to B3 (adaptive, 0.7555).

**Observed behavior under quality shock (Group K):** When employer-null shock degrades post-day-15 records, F1 drops ~3–5 pp over 5 days across all configurations. The reactive rebuild trigger fires at day 21, recovering +4.56 pp F1 immediately. K5 (reactive) achieves AUC-F1=0.7709, outperforming static baselines (K2: 0.7643, K3: 0.7576).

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

The evaluation runs experiments organized into eleven groups (53 experiments total). Each experiment is a complete end-to-end pipeline run: synthetic data imported into Neo4j, entity resolution performed daily, quality measured against ground truth after each day. Groups A–J use the same synthetic dataset (seed 42), same ground truth, and same Neo4j instance (cleared between runs). Group K uses separate shock data with degraded post-day-15 records.

| Group | Experiments | What It Tests | Days |
|---|---|---|---|
| A. Ablation Study | 6 | Which graph signals improve resolution quality? | 5 |
| B. Engine Comparison | 3 | How do engines perform in incremental-only mode? | 30 |
| C. Threshold Sensitivity | 8 | How does threshold interact with engine choice? | 30 |
| D. Algorithm Isolation | 4 | Does algorithm choice or engine behavior drive the quality gap? | 30 |
| E. Rebuild Impact | 4 | How much do full rebuilds improve quality? | 30 |
| F. Rebuild Frequency | 5 | What is the optimal rebuild schedule (K=0)? | 30 |
| G. Recommended Config | 1 | Does the adaptive engine converge to optimal production settings? | 30 |
| H. Parallel Rebuild Latency | 5 | How does rebuild duration (K) erode the rebuild benefit? | 30 |
| I. Rebuild Timing with Latency | 8 | How early must a rebuild trigger to complete within the maintenance window? | 30 |
| J. Smart Composite Engine | 4 | Does Thompson Sampling improve over adaptive/rule engines? | 5–30 |
| K. Quality Shock & Reactive Rebuild | 5 | Can the engine detect and recover from data quality degradation? | 30 |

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

This group measures each engine's algorithm selection behavior without rebuild effects. The rule-based engine uses Louvain on day 0, then switches to WCC on day 1 based on its precision heuristic. GIM uses Louvain throughout. The adaptive engine explores both algorithms (L,W alternation in L1), then settles on WCC via detrended learning in L2/L3.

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
#24  rebuild every 3 days   (9 rebuilds)
#25  rebuild every 5 days   (5 rebuilds)
#26  rebuild every 10 days  (2 rebuilds)
#27  rebuild every 15 days  (1 rebuild)
#28  rebuild every 29 days  (1 rebuild, last day only)
```

The `--rebuild-every N` flag triggers a full rebuild on days divisible by N, with incremental processing on all other days. Combined with the endpoints from Groups D and E (0 rebuilds and 26 rebuilds), this produces the complete cost-benefit curve for rebuild scheduling.

### 6.8 Group G — Recommended Configuration

Combines the optimal settings identified by the preceding groups: adaptive engine with free algorithm selection (no `--force-algorithm`), one scheduled rebuild at day 29 (`--rebuild-every 29`), threshold 0.90, all signals enabled.

```
#29  adaptive engine, free algorithm, rebuild at day 29
```

This experiment validates that the adaptive engine can independently converge to an effective configuration. The engine explores algorithms in Level 1 (days 0–4), learns outcomes in Level 2 (days 5–14), and applies context-aware selection in Level 3 (days 15+). By day 29 it selects its learned optimal algorithm for the rebuild without being told to.

### 6.9 Group H — Parallel Rebuild Latency

Holds constant: threshold 0.90, all signals ON, adaptive engine, forced Louvain, rebuild frequency (3d or 5d). Varies: rebuild duration K (simulated days per rebuild).

```
#30  rebuild every 3d, K=1   (H1, baseline comparison: F1)
#31  rebuild every 3d, K=2   (H2)
#32  rebuild every 3d, K=3   (H3)
#33  rebuild every 5d, K=2   (H4, baseline comparison: F2)
#34  rebuild every 5d, K=3   (H5)
```

Each experiment uses `--parallel-rebuild --rebuild-duration K`. During the K-day rebuild window, the live database serves incremental-only quality while the shadow database is rebuilt. At K=0 (Group F baselines), the rebuild benefit is immediate; at K>0, it is delayed by K days. The AUC-F1 gap between K=0 and K>0 quantifies the operational cost of realistic rebuild latency.

### 6.10 Group I — Rebuild Timing with Latency

Holds constant: threshold 0.90, all signals ON, adaptive engine, forced Louvain. Varies: trigger day × K (single rebuild, varying when it fires and how long it takes).

```
# Too late (trigger + K > 29, rebuild never completes within window):
#35  trigger day 29, K=1   (I1, completes day 30 — outside)
#36  trigger day 29, K=3   (I2, completes day 32 — outside)
#37  trigger day 27, K=3   (I3, completes day 30 — outside)
#38  trigger day 25, K=5   (I4, completes day 30 — outside)

# Just in time (trigger + K ≤ 29, rebuild completes on the last processable day):
#39  trigger day 28, K=1   (I5, completes day 29 — inside)
#40  trigger day 27, K=2   (I6, completes day 29 — inside)
#41  trigger day 26, K=3   (I7, completes day 29 — inside)
#42  trigger day 24, K=5   (I8, completes day 29 — inside)
```

The 30-day simulation processes days 0–29. A rebuild triggered on day *t* with duration K completes on day *t+K*. If *t+K > 29*, the swap never executes and the experiment runs as incremental-only. This group directly answers: "given that a rebuild takes K days, how early must you trigger it to realize the benefit?"

The contrast between paired experiments (e.g., I1 vs I5: same K=1, trigger shifted by one day) isolates the boundary condition. The "just in time" experiments (I5–I8) show the rebuild benefit arriving on the last possible day, while the "too late" experiments (I1–I4) show the consequence of missing the window.

### 6.11 Group J — Smart Composite Engine

Holds constant: threshold 0.90 (default arm), all signals ON, smart composite engine. Varies: rebuild strategy.

```
#43  incremental only, 30 days       (J1, compare to B3)
#44  rebuild every 29 days            (J2, compare to G1)
#45  rebuild every 10 days            (J3, compare to F3)
#46  incremental only, 5 days         (J4, sanity check — round-robin only)
```

This group answers: "does the Thompson Sampling bandit improve over the adaptive engine under steady-state conditions?" J1 vs B3 compares incremental quality, J2 vs G1 compares with rebuilds, and J4 verifies that the round-robin phase produces reasonable baseline quality in 5 days.

### 6.12 Group K — Quality Shock & Reactive Rebuild

Holds constant: all signals ON, 30 days, smart composite engine for K1/K4/K5. Varies: engine type, threshold, rebuild strategy. Uses **shock data** (`data/synthetic_shock/`): identical to standard synthetic data except that 80% of records arriving on day ≥ 15 have their `employer_id` nulled. This forces those records from the permissive same-employer threshold (0.60) to the name-only threshold (0.85/0.90), simulating a data quality degradation.

```
#47  smart engine, no rebuilds            (K1, baseline under shock)
#48  rule engine, threshold 0.90, no rebuilds  (K2, static baseline)
#49  rule engine, threshold 0.85, no rebuilds  (K3, oracle comparison)
#50  smart engine, scheduled rebuild d29  (K4, scheduled recovery)
#51  smart engine, reactive rebuild       (K5, engine-triggered recovery)
```

This group answers: "can the smart engine detect and recover from data quality degradation?" K1–K3 establish that threshold choice doesn't help (bimodal similarity distribution). K4 shows scheduled rebuild value. K5 tests the reactive rebuild trigger — the engine monitors F1 and triggers a rebuild when quality drops.

---

## 7. Results

### 7.1 Group A — Ablation (Signal Contributions)

These experiments run 5 days with the adaptive engine at threshold 0.90. Since data is distributed across 30 days, only ~74% of records arrive by day 4 — the F1 values are lower than the 30-day experiments but the relative signal contributions are meaningful.

| Run | Cascading | Contract | Dept | Person F1 | Org F1 | ΔPerson F1 | ΔOrg F1 |
|---|---|---|---|---|---|---|---|
| A1. Baseline | ✗ | ✗ | ✓ | 0.7620 | 0.8101 | — | — |
| A2. + Cascading | ✓ | ✗ | ✓ | 0.7921 | 0.8101 | +3.01 pp | — |
| A3. + All signals | ✓ | ✓ | ✓ | 0.7921 | 0.8276 | +3.01 pp | +1.75 pp |
| A4. Contract only | ✗ | ✓ | ✓ | 0.7613 | 0.8276 | −0.07 pp | +1.75 pp |
| A5a. Dept + Cascading | ✓ | ✗ | ✓ | 0.7921 | 0.8101 | +3.01 pp | — |
| A5b. Dept only | ✗ | ✗ | ✓ | 0.7613 | 0.8101 | −0.07 pp | — |

> **Note:** Contract co-occurrence requires contract data to produce a difference between A3 and A2. Without contract records, the contract signal has no edges to create and A3=A2.

**Key findings:**

- **Cascading resolution is the dominant signal** — raises Person F1 by **+3.01 pp** (A2 vs A1). It has no effect on Org F1, as expected (cascading propagates org resolution to person matching, not vice versa).
- **Contract co-occurrence raises Org F1 by +1.75 pp** (0.8101 → 0.8276) through graph topology reasoning (16 additional similarity edges between organizations sharing contract vendors). It has no measurable effect on Person F1 (A3 = A2 = 0.7921 with cascading enabled).
- **Departments alone have no measurable effect** (A5b F1 = A1 F1 ≈ 0.76). Department blocking at 5K scale with 20 departments (~250 people/dept) provides groups too large for effective blocking. The effect may change at production scale (358K people, 50+ departments).
- **Departments do not interfere with cascading** (A5a = A2 = 0.7921). At this scale, department blocking neither helps nor hurts cascading resolution.
- The signals are independent in their primary domains: cascading affects Person F1; contract affects Org F1. Combining both (all_signals) yields the full benefit of each in its domain.
- In 30-day experiments, org F1 reaches 0.8554 with contracts enabled — the contract signal's effect compounds over longer simulations as more co-occurrence edges accumulate.

### 7.2 Group B — 30-Day Engine Comparison (Incremental-Only)

| Metric | Rule-Based | GIM | Adaptive |
|---|---|---|---|
| Person F1 | **0.7581** | 0.7559 | 0.7555 |
| Person Precision | 0.8912 | 0.8890 | 0.8930 |
| Person Recall | 0.6596 | 0.6575 | 0.6547 |
| Org F1 | 0.8554 | 0.8554 | 0.8554 |
| Duration | 31.4s | 59.1s | 54.5s |
| Algorithm Pattern | L→WCC (day 1 switch) | All Louvain | L,W,L,W,L(0–4)→mixed(5–14)→mostly WCC(15–29) |

**Key findings:**

1. **All three engines achieve comparable incremental quality** — rule (0.7581), GIM (0.7559), and adaptive (0.7555) produce F1 within ±0.3 pp. GDS clustering non-determinism (±1–2 pp across identical configurations, visible in the threshold sensitivity results §7.3) exceeds the engine gap, meaning the observed differences are not significant.

2. **Rule and GIM use fixed strategies** — rule switches to WCC on day 1 based on its precision heuristic; GIM uses Louvain throughout. Neither learns from outcomes. The adaptive engine explores both algorithms and settles on WCC via detrended learning.

3. **Precision and recall are similar across engines.** Adaptive precision (0.8930) is comparable to rule (0.8912) and GIM (0.8890). Recall follows the same pattern: adaptive (0.6547), rule (0.6596), GIM (0.6575).

4. **Org F1 is identical** (0.8554) at day 30 across all engines — the organization pipeline is fully independent of the person decision engine.

5. **GIM is the slowest** (59.1s, all Louvain). Adaptive (54.5s) and rule (31.4s) are faster because WCC dominates their later days.

**Per-day trajectories:**

All engines start at similar F1 on day 0 and follow similar declining trajectories as data accumulates:

| Day | Rule F1 | Adaptive F1 | GIM F1 | Gap (Adap−Rule) | Adaptive Algo |
|---|---|---|---|---|---|
| 0 | 0.8046 | 0.8046 | 0.8046 | 0.0 pp | L |
| 5 | 0.7888 | 0.7918 | 0.7888 | +0.3 pp | L |
| 10 | 0.7783 | 0.7797 | 0.7782 | +0.1 pp | L |
| 15 | 0.7805 | 0.7797 | 0.7780 | −0.1 pp | W |
| 20 | 0.7699 | 0.7682 | 0.7689 | −0.2 pp | W |
| 25 | 0.7583 | 0.7557 | 0.7568 | −0.3 pp | W |
| 29 | 0.7581 | 0.7555 | 0.7559 | −0.3 pp | W |

The three engines track closely throughout the 30-day simulation (within ±0.3 pp). The adaptive engine switches to WCC around day 15 via context-aware learning, but the algorithm switch does not produce a measurable advantage over the rule engine's deterministic approach. The gap is well within GDS clustering non-determinism (±1–2 pp).

**Adaptive engine learning progression:**

| Phase | Days | Algorithm | Key Event |
|---|---|---|---|
| Exploration (L1) | 0–4 | Alternating L,W,L,W,L | Balanced data collection |
| Outcome-Based (L2) | 5–14 | Mixed (7L, 3W) | Detrended comparison; learning WCC preference |
| Context-Aware (L3) | 15–29 | Mostly WCC (Louvain retested days 17, 24) | WCC predicted via detrended correlations |

### 7.3 Group C — Threshold Sensitivity

All experiments use incremental-only processing (no rebuilds) to isolate the threshold effect.

| Threshold | Engine | Person F1 | Precision | Recall | Duration |
|---|---|---|---|---|---|
| 0.80 | Adaptive | 0.7232 | 0.8064 | 0.6555 | 61s |
| 0.80 | Rule | 0.7175 | 0.7843 | 0.6612 | 38s |
| 0.85 | Adaptive | 0.7442 | 0.8656 | 0.6526 | 51s |
| 0.85 | Rule | 0.7426 | 0.8572 | 0.6551 | 30s |
| 0.90 | Adaptive | **0.7780** | 0.8997 | 0.6853 | 52s |
| 0.90 | Rule | 0.7582 | 0.8921 | 0.6592 | 30s |
| 0.95 | Adaptive | 0.7595 | 0.9003 | 0.6567 | 50s |
| 0.95 | Rule | 0.7569 | 0.8970 | 0.6547 | 31s |

**Key findings:**

1. **F1 peaks at threshold 0.90.** The adaptive engine achieves its highest F1 (0.7780) at threshold 0.90, with rule achieving 0.7582 at the same threshold. The range across all thresholds is ~5.5 pp (0.7175–0.7780).

2. **Precision-recall tradeoff follows expected pattern.** Lower thresholds produce higher recall but lower precision; higher thresholds produce the inverse:

    | Threshold | Best F1 | Precision | Recall | Interpretation |
    |---|---|---|---|---|
    | 0.80 | 0.7232 | 0.81 | 0.66 | Loose → many false edges → precision suffers |
    | 0.85 | 0.7442 | 0.87 | 0.65 | Balanced but precision still low |
    | 0.90 | **0.7780** | 0.90 | 0.69 | **Optimal** — precision meets target, recall peaks |
    | 0.95 | 0.7595 | 0.90 | 0.66 | Strict → recall drops, F1 decreases |

3. **GDS clustering non-determinism is visible.** The adaptive engine at threshold 0.90 achieves F1=0.7780 in the C group (C5) and 0.7555 in the B group (B3) — identical configurations producing ±2.2 pp variation. This variance exceeds the engine gap (±0.3 pp in §7.2), confirming that GDS clustering non-determinism is the dominant source of run-to-run variation.

4. **Cost is stable.** Rule-based: 30–38s. Adaptive: 50–61s. Both engines are cheap in incremental-only mode.

5. **Recommended default: threshold 0.90** (best F1, high precision ≥0.89).

### 7.4 Group D — Algorithm Isolation

To disentangle algorithm choice from engine behavior, four experiments force a specific algorithm while preserving all other engine decisions.

| Experiment | Engine | Algorithm | Person F1 | Precision | Recall | Duration |
|---|---|---|---|---|---|---|
| algo_rule_louvain | Rule | Forced Louvain | 0.7530 | 0.8883 | 0.6535 | 60s |
| algo_rule_wcc | Rule | Forced WCC | 0.7556 | 0.8880 | 0.6575 | 28s |
| algo_adaptive_louvain | Adaptive | Forced Louvain | 0.7572 | 0.8910 | 0.6584 | 61s |
| algo_adaptive_wcc | Adaptive | Forced WCC | 0.7648 | 0.8912 | 0.6698 | 32s |

**All four experiments produce F1 within ±1.2 pp of each other** (0.7530–0.7648). This confirms:

1. **When the algorithm is held constant, engines produce similar F1.** The engine's other decisions have minimal effect in incremental-only mode. The largest gap is 1.2 pp (D4 adaptive-WCC vs D1 rule-Louvain).

2. **Algorithm choice alone has small effect.** WCC slightly outperforms Louvain when used consistently across all 30 days (0.7556 vs 0.7530 for rule, 0.7648 vs 0.7572 for adaptive), likely because WCC's simpler partitioning better tolerates incremental degradation.

3. **The engine convergence in Group B is confirmed** — when both engine and algorithm are varied, F1 stays within a narrow range, confirming that no combination provides a decisive advantage in incremental-only mode.

**Duration evidence:**

| Day | Forced Louvain | Forced WCC |
|---|---|---|
| Day 0 | 6.4s | 5.2s |
| Day 4 | 1.8s | 0.7s |
| Day 29 | 1.9s | 0.9s |

Louvain is ~2× more expensive than WCC per day (1.9s vs 0.9s at day 29). The adaptive engine switches to WCC in its context-aware phase (L3) based on detrended dimension correlations, with the cost savings as an additional benefit.

### 7.5 Group E — Rebuild Impact

With the algorithm held constant (forced Louvain), these experiments isolate the pure effect of full rebuilds.

| Experiment | Engine | Algorithm | Rebuilds | Person F1 | Precision | Recall | Duration |
|---|---|---|---|---|---|---|---|
| rebuild_louvain | Rule | Forced Louvain | 26 | 0.8178 | 0.8849 | 0.7601 | 203s |
| rebuild_wcc | Rule | Forced WCC | 26 | 0.8240 | 0.8912 | **0.7662** | 174s |
| rebuild_natural | Rule | L→WCC | 26 | **0.8247** | 0.8929 | **0.7662** | 176s |
| incr_baseline | Adaptive | Forced Louvain | 0 | 0.7682 | 0.8910 | 0.6751 | 64s |

**Key findings:**

1. **Rebuilds improve F1 by +4.96 pp** (0.7682 → 0.8178, Louvain). The entire gain comes from recall: +8.50 pp (0.6751 → 0.7601). Precision is unchanged (~0.89).

2. **Algorithm choice is small with rebuilds.** All three rebuild configurations produce F1 within ±0.69 pp (0.8178–0.8247). WCC-based configurations slightly outperform pure Louvain (E2=0.8240, E3=0.8247 vs E1=0.8178), consistent with Group D findings. When the full graph is re-clustered on every rebuild day, both algorithms reach high quality levels.

3. **Rebuilds make engine choice irrelevant.** In incremental mode, all three engines are already within ±0.3 pp (§7.2). With daily rebuilds, all configurations converge further (F1 ~0.82). The dominant factor is whether rebuilds happen at all.

4. **Rebuild cost is ~3×.** 203s vs 64s — each of the 26 rebuild days processes the full graph rather than just the incremental batch.

### 7.6 Group F — Rebuild Frequency (Cost-Benefit Curve)

| Strategy | Rebuilds | Person F1 | Precision | Recall | AUC-F1 | Duration |
|---|---|---|---|---|---|---|
| Incremental only | 0 | 0.7682 | 0.8910 | 0.6751 | 0.7828 | 64s |
| Rebuild day 29 only | 1 | 0.8246 | 0.8936 | 0.7654 | 0.7855 | 68s |
| Rebuild every 15d | 1 | 0.7924 | 0.8896 | 0.7143 | 0.7960 | 68s |
| Rebuild every 10d | 2 | 0.8031 | 0.8885 | 0.7327 | 0.8033 | 77s |
| Rebuild every 5d | 5 | 0.8169 | 0.8913 | 0.7540 | 0.8099 | 92s |
| Rebuild every 3d | 9 | **0.8218** | 0.8915 | 0.7622 | **0.8142** | 114s |
| Rebuild every day | 26 | 0.8178 | 0.8849 | 0.7601 | 0.8112 | 203s |

**Key findings:**

1. **A single end-of-run rebuild captures the full rebuild benefit for final F1.** One rebuild on day 29 recovers +5.64 pp F1 (baseline: 0.7682 → 0.8246), compared to +4.96 pp from 26 daily rebuilds (0.8178). The day-29 rebuild slightly exceeds the daily-rebuild F1 because it re-clusters the complete graph at maximum evidence, while daily rebuilds re-cluster partial data on earlier days.

2. **Diminishing returns are steep for final F1, but AUC-F1 reveals the operational story.** The first rebuild contributes +5.64 pp to final F1; the remaining 25 rebuilds collectively add nothing more (+0.0 pp). AUC-F1 reveals a more nuanced picture: frequent rebuilds (every 3 days, AUC=0.8142) maintain ~2.87 pp higher operational quality than a single final rebuild (AUC=0.7855).

3. **Rebuild timing matters more than frequency for final F1.** A single day-29 rebuild (F1=0.8246) slightly exceeds 9 rebuilds every 3 days (F1=0.8218), but the frequent strategy has substantially better AUC-F1 (0.8142 vs 0.7855). The tradeoff between final quality and operational quality is the central decision.

4. **All strategies converge after a full rebuild.** Normalized F1 across 30-day experiments at threshold=0.90 confirms that maintenance strategy does not permanently damage achievable quality.

5. **AUC-F1 reveals operational quality differences.** Strategies with more frequent rebuilds sustain higher average F1 throughout the simulation period, which matters for live-query pipelines.

**Recommended production configuration:** Adaptive engine + one periodic rebuild at end-of-cycle. G1 (recommended config) achieves Person F1=0.8147 ± 0.0083 (3-seed), AUC-F1=0.7713 ± 0.0043, Org F1=0.8554 (deterministic). For live-query pipelines requiring sustained quality, rebuild every 3–5 days (AUC-F1 ~0.81). See §7.7 for how these recommendations shift when rebuild latency is non-zero.

### 7.7 Group H — Parallel Rebuild Latency

These experiments use the same rebuild frequencies as Group F but with simulated rebuild duration K>0. The K=0 baselines (F1, F2) serve as the upper bound.

| Experiment | Frequency | K | P-AUC-F1 | P-Final-F1 | Swaps | AUC-F1 vs K=0 |
|---|---|---|---|---|---|---|
| F1 (K=0 baseline) | 3d | 0 | 0.8142 | 0.8218 | 9 | — |
| H1_rebuild3d_K1 | 3d | 1 | 0.8098 | 0.8151 | 8 | −0.0044 |
| H2_rebuild3d_K2 | 3d | 2 | 0.8075 | 0.8151 | 9 | −0.0067 |
| H3_rebuild3d_K3 | 3d | 3 | 0.8050 | 0.8068 | 8 | −0.0091 |
| F2 (K=0 baseline) | 5d | 0 | 0.8099 | 0.8169 | 5 | — |
| H4_rebuild5d_K2 | 5d | 2 | 0.8044 | 0.8107 | 5 | −0.0055 |
| H5_rebuild5d_K3 | 5d | 3 | 0.8021 | 0.8130 | 5 | −0.0078 |

**Key findings:**

1. **Each day of rebuild latency costs ~0.002–0.003 AUC-F1** for 3-day frequency. The cost is approximately linear in K: K=1 loses 0.0044, K=2 loses 0.0067, K=3 loses 0.0091 (slope ≈ 0.0024 per day). For 5-day frequency, the per-K cost is similar (~0.002–0.003 per K-day).

2. **Organization F1 is invariant** to rebuild latency (O-Final-F1=0.8554 across all experiments). The org resolution pipeline is deterministic from contract co-occurrence signal and unaffected by the parallel rebuild mechanism.

3. **H3 loses one swap** compared to F1 (8 vs 9). With K=3, the rebuild triggered at day 27 completes at day 30, which exceeds the 0–29 simulation range. The last rebuild is lost.

4. **Final F1 is more resilient than AUC-F1.** H1 and H2 achieve the same final F1 (0.8151) despite different K, because the last swap completes within the window in both cases. AUC-F1 captures the intermediate stale-day quality degradation that final F1 misses.

5. **The latency cost is approximately linear in K.** At 3-day frequency: K=1 → loss 0.0044; K=2 → loss 0.0067; K=3 → loss 0.0091. This enables cost estimation for production scheduling.

### 7.8 Group I — Rebuild Timing with Latency (The Critical Boundary)

These experiments use a single rebuild trigger to isolate the timing constraint. The 30-day window processes days 0–29; a rebuild completes on day trigger+K and must satisfy trigger+K ≤ 29 for the swap to execute.

| Experiment | Trigger | K | Completes | Swaps | P-AUC-F1 | P-Final-F1 | Status |
|---|---|---|---|---|---|---|---|
| I1_day29_K1 | day 29 | 1 | day 30 | 0 | 0.7808 | 0.7626 | Too late |
| **I5_day28_K1** | **day 28** | **1** | **day 29** | **1** | **0.7783** | **0.8172** | Just in time |
| I2_day29_K3 | day 29 | 3 | day 32 | 0 | 0.7775 | 0.7589 | Too late |
| I3_day27_K3 | day 27 | 3 | day 30 | 0 | 0.7765 | 0.7570 | Too late |
| **I7_day26_K3** | **day 26** | **3** | **day 29** | **1** | **0.7783** | **0.8135** | Just in time |
| **I6_day27_K2** | **day 27** | **2** | **day 29** | **1** | **0.7784** | **0.8151** | Just in time |
| I4_day25_K5 | day 25 | 5 | day 30 | 0 | 0.7763 | 0.7567 | Too late |
| **I8_day24_K5** | **day 24** | **5** | **day 29** | **1** | **0.7776** | **0.8060** | Just in time |

**Key findings:**

1. **The boundary is binary.** Trigger+K > 29 → 0 swaps → incremental-only quality (P-Final-F1 ≈ 0.76). Trigger+K ≤ 29 → 1 swap → rebuilt quality (P-Final-F1 ≈ 0.81). One day difference in trigger timing produces a +5.5 pp final F1 change (I1: 0.7626 → I5: 0.8172).

2. **Pre-swap → post-swap F1 gains are substantial.** I5: +0.052, I6: +0.050, I7: +0.047, I8: +0.041. Longer K produces slightly smaller gains because the snapshot is older (more accumulated drift between snapshot and swap).

3. **AUC-F1 is nearly identical** across "too late" and "just in time" experiments (~0.779). The swap affects only the last day, contributing minimally to the area under the curve. The critical difference is in final F1 and whether the rebuild benefit is realized at all.

4. **Comparison with G1 (K=0, single rebuild day 29):**

    | Experiment | P-AUC-F1 | P-Final-F1 | Strategy |
    |---|---|---|---|
    | G1 (K=0) | 0.7759 | 0.8209 | Rebuild day 29 |
    | I5 (K=1) | 0.7783 | 0.8172 | Rebuild day 28, completes day 29 |
    | I7 (K=3) | 0.7783 | 0.8135 | Rebuild day 26, completes day 29 |
    | I8 (K=5) | 0.7776 | 0.8060 | Rebuild day 24, completes day 29 |

    The "just in time" experiments closely match G1. Final F1 decreases with K because the earlier trigger means the snapshot captures less data (more drift from backlog days). The AUC-F1 values are nearly identical because the incremental-only trajectory is the same; the difference is whether and when the single rebuild benefit lands.

### 7.9 Scalability Validation (10×)

To test whether the 5K findings generalize, 13 experiments were run at 50K people / 10K orgs / 5K contracts (10× the standard scale): 8 targeted experiments retesting signal robustness, rebuild impact, and the recommended configuration, plus 5 F-group experiments exploring rebuild frequency at scale.

| Experiment | 5K Person F1 | 50K Person F1 | 5K Time | 50K Time | Scale Factor |
|---|---|---|---|---|---|
| A1 (no signals) | 0.762 | 0.399 | 17s | 100s | 5.9× |
| A2 (cascading only) | 0.792 | 0.422 | 17s | 92s | 5.4× |
| A3 (all signals) | 0.792 | 0.779 | 17s | 104s | 6.1× |
| A4 (contract only) | 0.761 | 0.399 | 17s | 96s | 5.6× |
| A5a (dept+cascading) | 0.792 | 0.764 | 17s | 104s | 6.1× |
| E1 (26 rebuilds) | 0.818 | 0.823 | 203s | 2,275s | 11.2× |
| E4 (incremental) | 0.768 | 0.757 | 64s | 361s | 5.6× |
| G1 (recommended) | 0.821 | 0.823 | 65s | 408s | 6.3× |

**Key findings:**

1. **Graph-structure signals become essential at scale.** Without cascading resolution and contract co-occurrence (A1), person F1 collapses from 0.762 (5K) to 0.399 (50K). This is not a degradation of the baseline algorithm — it is a consequence of increased name collisions at 50K. With all signals enabled (A3), F1 holds at 0.779, demonstrating that the signals provide the disambiguation needed at scale.

2. **Cascading alone is insufficient at 50K.** A2 (cascading only) achieves 0.422 at 50K vs 0.792 at 5K. Cascading resolution propagates organization clusters to person matching, but without the contract co-occurrence signal to improve org resolution, the cascading signal itself is weaker. A5a (dept+cascading, no contracts) achieves 0.764, confirming that the full signal stack is required for robustness.

3. **Rebuild gain amplifies at scale.** The E1−E4 gap grows from +4.96 pp (5K) to +6.60 pp (50K). With more records, incremental processing misses more transitive connections, and full rebuilds recover more of them.

4. **Recommended configuration (G1) is scale-robust.** G1 achieves F1=0.823 at 50K, virtually identical to 0.821 at 5K. The adaptive engine + one periodic rebuild generalizes across a 10× scale increase.

5. **Operational costs scale super-linearly.** Incremental processing (E4) grows 5.6× for a 10× data increase. Daily rebuilds (E1) grow 11.2× — the rebuild cost is dominated by similarity recomputation, which scales approximately O(n²) on the affected subgraph. This makes rebuild frequency a real budget decision at production scale (see §8.8).

6. **Org F1 is stable across scale.** Org F1 = 0.856 at 50K vs 0.855 at 5K, confirming that the contract co-occurrence signal and address-matching pipeline are scale-invariant.

7. **Rebuild frequency cost-quality tradeoff holds at scale.** The F-group sweep at 50K confirms the same pattern as 5K: AUC-F1 improves with more frequent rebuilds, but costs scale super-linearly.

| Schedule | 5K F1 | 50K F1 | 5K AUC-F1 | 50K AUC-F1 | 5K Time | 50K Time | Cost Ratio |
|---|---|---|---|---|---|---|---|
| Every 3d (F1) | 0.8218 | 0.8162 | 0.8142 | 0.7956 | 114s | 1,056s | 9.3× |
| Every 5d (F2) | 0.8169 | 0.8130 | 0.8099 | 0.7922 | 92s | 738s | 8.0× |
| Every 10d (F3) | 0.8031 | 0.7997 | 0.8033 | 0.7874 | 77s | 518s | 6.7× |
| Every 15d (F4) | 0.7924 | 0.7979 | 0.7960 | 0.7865 | 68s | 434s | 6.4× |
| Day 29 only (F5) | 0.8246 | 0.8212 | 0.7855 | 0.7633 | 68s | 442s | 6.5× |

The cost ratio increases with rebuild frequency: from 6.4× (infrequent rebuilds) to 9.3× (every 3d). This confirms that the quality-cost tradeoff shifts at scale — frequent rebuilds that were "free" at 5K become a significant budget item at 50K. The optimal production strategy depends on whether the priority is final F1 (one end-of-cycle rebuild) or sustained AUC-F1 (frequent rebuilds at higher cost).

### 7.10 Group J — Smart Composite Engine

The smart composite engine (Thompson Sampling bandit) is tested under steady-state conditions to compare against the adaptive and rule engines from Groups B and G.

| Run | Strategy | Person F1 | AUC-F1 | Comparison |
|---|---|---|---|---|
| J1. Smart incremental | No rebuilds | 0.7589 | 0.7776 | ≈ B3 adaptive (0.7555) |
| J2. Smart + rebuild d29 | 1 rebuild | 0.8152 | 0.7777 | ≈ G1 recommended (0.8147) |
| J3. Smart + rebuild 10d | 3 rebuilds | 0.8057 | 0.8044 | ≈ F3 (0.8031) |
| J4. Smart 5-day | Sanity check | 0.7909 | 0.7949 | Round-robin only |

**Key findings:**

1. **The bandit matches existing engines in steady state.** J1 achieves F1=0.7589, within the ±0.3 pp range of B1 (rule, 0.7581), B2 (GIM, 0.7559), and B3 (adaptive, 0.7555). Engine choice remains secondary to rebuild strategy.

2. **Rebuild dominates engine choice.** J2 (0.8152) matches G1 (0.8147) — the +5 pp rebuild gain overwhelms any engine difference, consistent with §7.5.

3. **Arms don't converge.** All 4 arms produce similar F1 (Louvain avg 0.7762, WCC avg 0.7799). The bimodal Sørensen-Dice distribution places only ~6.3% of true match pairs in the 0.85–0.90 threshold-sensitive range, leaving no signal for the bandit to exploit. Best arm: wcc_0.85 (posterior mean 0.35, not significant).

4. **The bandit's value requires non-stationary conditions** — tested in Group K.

### 7.11 Group K — Quality Shock & Reactive Rebuild

Group K tests the smart engine under non-stationary conditions. An employer-null shock at day 15 removes employer_id from 80% of post-shock records (810 records affected), forcing them from the permissive same-employer threshold (0.60) to the stricter name-only threshold (0.85/0.90).

| Run | Engine | Threshold | Rebuilds | Person F1 | AUC-F1 |
|---|---|---|---|---|---|
| K1. Smart no-rebuild | Smart | Adaptive | 0 (2 detected, suppressed) | 0.7018 | 0.7580 |
| K2. Rule 0.90 | Rule | 0.90 | 0 | 0.7080 | 0.7643 |
| K3. Rule 0.85 | Rule | 0.85 | 0 | 0.7003 | 0.7576 |
| K4. Smart + sched d29 | Smart | Adaptive | 1 (scheduled) | 0.7526 | 0.7727 |
| K5. Smart reactive | Smart | Adaptive | 1 (engine-triggered, day 21) | 0.7446 | 0.7709 |

**Key findings:**

1. **The quality shock produces a clear F1 inflection.** All experiments show F1 declining from ~0.78 (day 14) to ~0.70–0.74 (day 29) as degraded records accumulate. The shock effect is visible starting day 15–16.

2. **Threshold adaptation is ineffective.** K2 (0.90) and K3 (0.85) achieve nearly identical recall (±0.2 pp) because the bimodal similarity distribution means a missing employer_id drops pair similarity well below both thresholds. K2 slightly outperforms K3 due to better precision at the stricter threshold.

3. **Reactive rebuild recovers from shock.** K5 detects the quality degradation at day 21 (F1 dropped 2.00 pp over 5-day window) and triggers a full rebuild. The rebuild immediately recovers F1 from 0.7422 (day 19) to 0.7878 (day 20) — a +4.56 pp jump.

4. **Reactive matches scheduled rebuild.** K5 AUC-F1 (0.7709) is within 0.18 pp of K4 (0.7727), achieving comparable quality without a predefined rebuild schedule. K5 outperforms all no-rebuild configurations (K1: +1.29 pp AUC-F1, K2: +0.66 pp, K3: +1.33 pp).

5. **The smart engine's adaptive value is in rebuild timing, not threshold selection.** The Thompson Sampling arm selection provides no advantage (§7.10), but the quality monitoring and reactive rebuild trigger provides measurable value under distribution shift.

---

## 8. Analysis

### 8.1 The Rebuild Advantage

The central finding is that **rebuild strategy is the most impactful operational lever** in KG entity resolution. A single well-timed rebuild contributes +5.64 pp F1 (E4: 0.7682 → F5: 0.8246). Across 3 seeds, the rebuild gain is +5.07 ± 0.10 pp (§8.4). Rebuilds outpace cascading resolution (+3.25 pp in ablation), threshold tuning (~5.5 pp range), and algorithm choice (~0.3 pp between engines).

The rebuild frequency experiments reveal that the tradeoff is sharply nonlinear. One rebuild at the end captures the full gain (§7.6). The parallel rebuild experiments (§7.7, §7.8) refine this finding by quantifying the cost of realistic rebuild latency and deriving the planning rule for trigger timing (§8.7). The practical recommendation depends on the use case:

- **Batch processing** (periodic reports, compliance checks): Incremental daily + one final rebuild, triggered K days before the deadline. F1≈0.82, cost ≈ 1.0× incremental.
- **Live queries with quality SLA**: Incremental daily + periodic rebuilds (every 3–5 days). AUC-F1≈0.81 for sustained operational quality. Each day of rebuild latency costs approximately 0.0015–0.003 AUC-F1 per rebuild cycle.
- **Maximum quality regardless of cost**: Rebuild every day. F1≈0.82, AUC-F1≈0.81.

### 8.2 Why Rebuilds Help

Incremental updates re-cluster only the affected subgraph — records connected to newly imported records. Over time, this local re-clustering misses opportunities:

1. **Transitive connections through new records.** A new record might bridge two existing clusters that should merge, but incremental processing only re-clusters the new record's immediate neighborhood.
2. **Accumulated edge effects.** As similarity edges accumulate over days, the global community structure shifts, but incremental processing never re-evaluates old clusters in light of the new global structure.
3. **Full rebuilds re-create all similarity edges and re-cluster the entire graph**, discovering connections that were invisible to incremental local processing.

The recall gap (+8.50 pp) quantifies exactly how many true matches incremental processing misses. The precision stability (~0 pp difference) confirms that rebuilds do not introduce false positives — they find genuine matches that incremental updates overlooked.

The timing effect (§7.6) reinforces this: a day 29 rebuild re-clusters all 5,000 records at once, while intermediate rebuilds re-cluster partial data. Since 70% of records arrive on day 0, intermediate rebuilds after the bulk load have diminishing access to new evidence.

### 8.3 Algorithm Choice in Context

Algorithm isolation experiments (§7.4) demonstrate that when the algorithm is held constant and no rebuilds execute, Louvain ≈ WCC (±0.4 pp). Neither algorithm is consistently better in incremental-only mode.

With rebuilds (§7.5), all three configurations converge: Louvain (0.8178), WCC (0.8240), and natural L→WCC (0.8247) all produce F1 within ±0.69 pp. Full rebuilds re-cluster the entire graph each day, largely eliminating the accumulated effects of algorithm choice during incremental processing.

The engine comparison (§7.2) shows that all three engines achieve comparable incremental quality: rule (0.7581), GIM (0.7559), and adaptive (0.7555) are within ±0.3 pp. GDS clustering non-determinism (±1–2 pp, §7.3) exceeds the engine gap, confirming that engine choice is not the dominant factor in incremental mode. The adaptive engine's detrended learning identifies WCC as the preferred algorithm, while rule switches to WCC on day 1 based on its precision heuristic and GIM uses Louvain throughout.

### 8.4 Multi-Seed Robustness

Experiments across 3 seeds (42, 43, 44) confirm that key findings are stable:

| Finding | Mean ± Std | Interpretation |
|---|---|---|
| Rebuild gain (E1−E4) | +5.07 ± 0.10 pp | Very stable; dominant operational lever |
| Cascading contribution | +3.25 ± 0.61 pp | Stable; strongest per-signal effect |
| Contract contribution (org) | +1.75 pp | Fully deterministic |
| G1 recommended F1 | 0.8147 ± 0.0083 | Stable; high confidence |

**Rebuild experiments are highly consistent** (E1 std=0.0074) — rebuilds reduce data-order sensitivity. **Incremental-only experiments vary similarly** (E4 std=0.0079) — data ordering affects which transitive connections the incremental processor discovers. The rebuild recommendation is reinforced: rebuilds produce consistent, high-quality results regardless of data arrival order.

**Org F1 is fully deterministic** (0 variance across seeds). The org pipeline's resolution decisions do not depend on stochastic elements, only on the deterministic contract co-occurrence graph topology.

With daily rebuilds (Group E), all configurations converge to similar F1 (~0.82): E1 (Louvain)=0.8178, E2 (WCC)=0.8240, E3 (natural)=0.8247. Rebuilds reduce the algorithm selection gap by re-clustering the full graph. In incremental-only mode, all three engines achieve comparable quality (±0.3 pp), with GDS clustering non-determinism as the dominant source of run-to-run variation.

### 8.5 Adaptive Engine Behavior

The adaptive engine's three-level learning provides a principled framework for algorithm selection. Key design choices that enable valid learning:

- **Balanced exploration (L1):** Even alternation (L,W,L,W,L) ensures both algorithms are tested with comparable data volumes and at similar time points, preventing sampling bias.
- **Detrended comparison (L2):** F1 naturally declines as data accumulates (~0.6 pp/day). Raw mean comparison would favor whichever algorithm was tested on earlier, higher-F1 days. The engine removes this time trend and compares residuals, isolating the true algorithm effect.
- **Detrended correlations (L3):** Graph dimensions (singleton ratio, modularity, etc.) and F1 both decline over time. Without detrending, Pearson correlations are spuriously high (ρ ≈ 0.97) because both series are driven by time. Detrending reveals genuine, moderate correlations (ρ ≈ 0.4–0.7) that reflect actual algorithm–dimension relationships.

The engine identifies **WCC as the preferred algorithm** for this workload and achieves F1=0.7555 — comparable to GIM (0.7559) and rule (0.7581), with all three engines within ±0.3 pp. GDS clustering non-determinism (±1–2 pp across identical configurations, §7.3) exceeds the engine gap. The adaptive engine's value lies not in raw incremental F1 but in its ability to make evidence-based, interpretable algorithm selections and to adapt to different workload characteristics.

The adaptive engine's rebuild detection is designed for **degradation scenarios** — it monitors for quality decline, modularity collapse, and cluster churn. In a growing graph with monotonically improving F1, none of these signals fire. This is not a failure: the engine correctly identifies that the graph is not degrading. The missing capability is **proactive rebuild scheduling**, which the `--rebuild-every` mechanism provides independently of the engine's detection logic. The optimal configuration combines the engine's algorithm selection with scheduled rebuilds.

### 8.6 Threshold Effects

The threshold sweep only affects CASE 2 pairs (null employer). Since ~70% of records have employer information, most pairs are in CASE 1 (same employer, threshold 0.60) or CASE 3 (different employers, blocked). This limits the sweep's impact to a ~5.5 pp F1 range across [0.80, 0.95] for adaptive.

The **precision-recall asymmetry** is notable: adaptive F1 peaks at threshold 0.90 (0.7780) and decreases at 0.95 (0.7595). Going from 0.90 to 0.80 loses precision with minimal recall gain. This occurs because the dataset's high singleton ratio (~83%) means most records don't have a matchable pair — lowering the threshold can't find matches that don't exist.

### 8.7 Rebuild Latency and the Planning Rule

Groups A–G treat rebuilds as instantaneous (K=0). In production, a rebuild on the Chicago KG (358K person records, 50K organizations) takes hours. Groups H and I quantify how this latency affects the scheduling decision.

**The latency cost function.** Group H shows that the AUC-F1 degradation is approximately linear in K. For 3-day frequency: K=1 costs 0.0044, K=2 costs 0.0067, K=3 costs 0.0091. The slope is ≈0.0024 AUC-F1 per additional day of rebuild latency. This means a production rebuild taking 8 hours (K≈0.33 days) has negligible impact on operational quality, while a rebuild taking 3 days erodes the benefit meaningfully — especially for frequent rebuild strategies.

**The timing boundary.** Group I reveals a binary constraint: if a single rebuild completes after the maintenance window closes, the quality benefit is zero. One day of miscalculation in the trigger timing eliminates the entire +5 pp rebuild gain. This is the strongest operational finding: rebuild scheduling is not just about "when to rebuild" but "can the rebuild finish in time?"

**The planning rule.** For a maintenance window of W days and a rebuild taking K days:

```
optimal_trigger_day = W − 1 − K
```

| Rebuild Duration (K) | Trigger Day (W=30) | Safety Margin (1 day) |
|---|---|---|
| 1 day (fast rebuild) | Day 28 | Day 27 |
| 3 days (typical) | Day 26 | Day 25 |
| 5 days (large graph) | Day 24 | Day 23 |

For uncertain K, use K_max: `trigger_day = W − 1 − K_max`.

**Blue-green deployment for KG maintenance.** The dual-database pattern that enables K>0 simulation is itself a production architecture contribution. Unlike web services where blue-green deployment is standard (swap behind a load balancer), applying it to graph database maintenance — with snapshot import, backlog replay, and quality measurement during the stale window — addresses a gap in the literature. The typical KG maintenance approaches are either offline windows (downtime) or in-place rebuilds (inconsistent results during processing). The blue-green pattern provides zero-downtime rebuilds with atomic swap semantics and instant rollback capability.

### 8.8 Scalability and Operational Costs

The 10× scalability validation (§7.9) reveals that operational costs — not quality — become the primary planning constraint at production scale.

**Cost scaling is super-linear.** A 10× increase in data volume produces:
- Incremental processing (E4): 5.6× cost increase (64s → 361s). The sub-linear scaling reflects the incremental pipeline's efficiency: only affected records are re-processed each day.
- Daily rebuilds (E1): 11.2× cost increase (203s → 2,275s). Rebuild cost is dominated by similarity recomputation, which scales approximately O(n²) on the full graph. At 50K people, similarity computation accounts for ~45s per rebuild day (vs ~5s at 5K).
- Recommended config (G1): 6.3× cost increase (65s → 408s). With one rebuild at day 29, the cost is close to incremental-only with a single expensive day.

**Rebuild cost ratio grows with scale.** At 5K, daily rebuilds cost 3.2× more than incremental-only (203s vs 64s). At 50K, the ratio grows to 6.3× (2,275s vs 361s). This means that the quality-cost tradeoff in §7.6 shifts: at production scale, frequent rebuilds become a real budget item rather than a negligible overhead.

**Neo4j heap usage at scale.** Peak heap delta at 50K reaches ~570 MB (E4) vs ~560 MB at 5K. The modest increase suggests that Neo4j's memory footprint scales better than wall-clock time, consistent with the GDS library's streaming processing model. Production deployments at 50K+ should allocate at least 2 GB heap for the GDS plugin.

**Rebuild frequency cost scaling (F-group at 50K).** The F-group experiments at 50K confirm that the cost ratio grows with rebuild frequency:

| Strategy | 50K Time | 50K/5K Ratio |
|---|---|---|
| Incremental only (E4) | 361s | 5.6× |
| Day 29 only (F5) | 442s | 6.5× |
| Every 15d (F4) | 434s | 6.4× |
| Every 10d (F3) | 518s | 6.7× |
| Every 5d (F2) | 738s | 8.0× |
| Every 3d (F1) | 1,056s | 9.3× |
| Daily rebuild (E1) | 2,275s | 11.2× |

The cost ratio is super-linear in rebuild frequency: infrequent strategies (F4, F5) have ~6.5× cost ratio, while frequent rebuilds (F1, E1) have 9–11× ratio. This is because each rebuild at 50K involves similarity recomputation over the full graph, which is O(n²) in the number of records.

**Implications for production scheduling.** The 5K quality findings (rebuild gain, signal contributions, threshold sensitivity) transfer directly to 50K — the entity resolution pipeline produces the same quality outputs. However, the cost story changes materially:
- At 5K, rebuild every 3d costs 114s total (1.8× incremental). This is negligible.
- At 50K, rebuild every 3d costs 1,056s (2.9× incremental). This is operationally significant.
- At 50K, rebuild every 5d costs 738s (2.0× incremental) — a more cost-effective option achieving AUC-F1=0.7922 (vs 0.7956 for every 3d).
- For the production Chicago KG (~72× the 5K scale), the cost scaling suggests daily rebuilds may require dedicated compute windows. The recommended configuration (one end-of-cycle rebuild, 442s at 50K) remains the most cost-efficient strategy for batch processing, at only 1.2× the incremental cost.

### 8.9 Adaptive Rebuild Timing

Groups J and K reveal that the smart composite engine's value lies not in parameter selection (threshold, algorithm) but in **reactive rebuild timing** — detecting data quality degradation and triggering corrective action.

**Why threshold adaptation fails.** The Sørensen-Dice similarity distribution for same-entity record pairs is bimodal: ~52% of pairs score >0.95 (easy matches), ~31% score <0.85 (difficult mismatches), and only ~6.3% fall in the 0.85–0.90 threshold-sensitive range. This means that moving the threshold between 0.85 and 0.90 affects very few matching decisions, making the 4-arm bandit's threshold selection effectively neutral. This is a structural property of character-level similarity metrics on name data — small character changes (typos, missing names) tend to produce large similarity drops rather than marginal ones.

**Why reactive rebuild works.** Rebuilds are the dominant quality lever (+5 pp, §8.1), and quality degradation from data distribution shifts produces a detectable F1 signal. The smart engine's sliding window comparison (5-day lookback, 2 pp threshold) detects the shock-induced F1 drop within 6 days of onset (day 15 shock → day 21 rebuild trigger). The rebuild recomputes all similarity edges from scratch, recovering transitive connections that incremental processing lost when employer-null records failed to match at the name-only threshold.

**Comparison with scheduled rebuilds.** The reactive approach (K5, AUC-F1=0.7709) achieves comparable quality to a scheduled day-29 rebuild (K4, AUC-F1=0.7727) without requiring advance knowledge of when to rebuild. In production, scheduled rebuilds require capacity planning and fixed windows (§8.7); reactive rebuilds adapt to the actual data quality trajectory. The two approaches are complementary: scheduled rebuilds handle steady-state quality maintenance (§7.6), while reactive rebuilds handle unexpected distribution shifts.

**Limitations.** The reactive rebuild mechanism was tested with a single, abrupt quality shock. Gradual degradation, multiple shocks, or oscillating data quality may produce different behavior. The 2 pp threshold and 5-day cooldown were chosen for this scenario; production deployment would require tuning these parameters to the expected degradation patterns.

---

## 9. Graph Dimensions

The adaptive engine tracks 26 graph dimensions (14 person + 12 organization) captured daily via Cypher queries. The 7 person dimensions used for correlation-based prediction:

| Dimension | Description | Typical Range | Predictive Role |
|---|---|---|---|
| `modularity` | 1 − 2 × cross_cluster_edge_ratio | 0.3–0.8 | High → limited improvement room |
| `singleton_ratio` | Single-record clusters / total clusters | 0.6–0.9 | Tracks data accumulation; detrended correlation predicts algorithm performance |
| `edge_weight_std` | Similarity score variance across edges | 0.05–0.20 | High variance → weight-sensitive algorithms benefit |
| `cross_cluster_edge_ratio` | Boundary edges / total edges | 0.0–0.3 | More boundary → more optimization opportunity |
| `giant_component_ratio` | Largest cluster / total nodes | 0.001–0.01 | Large → over-merging risk |
| `edge_density` | Actual edges / possible edges | 0.0001–0.001 | Sparse → WCC safe; dense → Louvain needed |
| `modularity_delta` | Change in modularity from previous day | −0.1 to +0.1 | Negative → structure degrading |

The remaining 19 dimensions include organization-subgraph equivalents (org_modularity, org_singleton_ratio, etc.), node/edge counts, and temporal metrics (cluster_churn, edge_churn).

**Detrended correlations:**

The adaptive engine detrends both dimension values and F1 before computing Pearson correlations, removing the dominant time trend (both metrics decline as data accumulates). Without detrending, correlations are spuriously high (ρ ≈ 0.97) because both series are driven by data volume growth over time. Detrended correlations are moderate and reflect genuine algorithm–dimension relationships:

| Dimension × Algorithm | Detrended ρ | Interpretation |
|---|---|---|
| singleton_ratio × WCC | ρ ≈ 0.4–0.7 | Genuine moderate signal (after removing time confound) |
| modularity × Louvain | ρ ≈ 0.3–0.5 | Moderate; modularity fluctuations predict Louvain performance |
| edge_weight_std × WCC | ρ ≈ 0.4–0.6 | Moderate; weight variance affects WCC more than Louvain |

These moderate correlations are more trustworthy than the near-perfect values (ρ ≈ −0.99) that appeared before detrending — those reflected the time confound, not genuine structure–algorithm relationships.

---

## 10. Scalability Validation (10×)

The 5K-scale experiments (Groups A–I) establish the quality findings. To validate these findings at a scale closer to production, 13 experiments were run at 50K people / 10K organizations / 5K contracts — a 10× increase: 8 targeted experiments retesting signal robustness, rebuild impact, and the recommended configuration, plus 5 F-group experiments exploring rebuild frequency at scale.

The scalability results are reported in §7.9 (raw data) and §8.8 (analysis). The key takeaway is that **quality findings transfer directly** (G1 achieves F1=0.823 at 50K vs 0.821 at 5K), while **operational costs scale super-linearly** (rebuild cost grows 11.2× for a 10× data increase). This makes the cost dimension — not quality — the primary driver of production scheduling decisions at scale.

### 10.1 Experimental Setup

| Parameter | Standard (5K) | Scale-up (10×) |
|---|---|---|
| People | 5,000 | 50,000 |
| Organizations | 1,000 | 10,000 |
| Contracts | 500 | 5,000 |
| Departments | 20 | 50 |
| Simulation days | 30 | 30 |
| Seed | 42 | 42 |

Data generation:
```bash
python3 -m mlops_evaluation.integrated_synthetic_generator \
    --diagnostics diagnostics/graph_diagnostics.json \
    --output-dir data/synthetic_10x/ \
    --num-people 50000 --num-orgs 10000 \
    --num-departments 50 --num-contracts 5000 \
    --person-dept-rate 0.3 --seed 42 --num-days 30
```

### 10.2 Results Summary

See §7.9 for the full comparison table. The critical findings:

1. **Signals are essential at scale:** Without graph-structure signals, person F1 collapses to 0.399 at 50K (vs 0.762 at 5K). With all signals, F1 holds at 0.779.
2. **Rebuild gain amplifies:** +6.60 pp at 50K vs +4.96 pp at 5K. More records → more transitive connections missed by incremental processing.
3. **G1 is scale-robust:** F1=0.823 at 50K, virtually identical to 0.821 at 5K.
4. **Costs are the new constraint:** Incremental grows 5.6×, rebuilds grow 11.2×. See §8.8 for cost analysis.

### 10.3 Limitations

- Only seed 42 was tested at 50K (multi-seed validation is available at 5K only)
- The 50K scale is ~7× smaller than the production Chicago KG (358K people)
- A-group (signal ablation) ran for 5 days at 50K vs 30 days at 5K due to compute constraints

---

## 11. Contribution Mapping

### 11.1 Target Venue

**Journal:** Future Generation Computer Systems (FGCS), Elsevier — Q1 SJR, Impact Factor 8.95 (2024). Special Issue: "MLOps Advancements: Improving Development, Management, and Interpretability in AI and Machine Learning."

### 11.2 Primary Contributions

**Topic 7 — MLOps for Knowledge/Semantic Representation** (strongest match). The entire framework applies MLOps principles — automated pipelines, evaluation feedback loops, adaptive decision-making — to KG entity resolution. No existing literature addresses MLOps for KG entity resolution at this level of operational rigor. The contribution includes a 6-layer architecture purpose-built for KG maintenance, the concept of "graph dimensions" as the KG analog of model metrics in traditional MLOps, and cascading resolution as a KG-specific pipeline pattern where organization resolution feeds into person resolution.

**Topic 6 — Interpretability/Explainability.** The adaptive engine's detrended correlations are a concrete interpretability mechanism for operational decisions. Unlike traditional XAI (which explains model predictions to end users), this explains *operational* decisions to the engineering team: why a particular algorithm was selected, why a rebuild was or wasn't triggered, and what structural properties drove those choices. The detrended correlation matrix is not post-hoc — it is computed online and used to make the next decision. Every decision includes a human-readable explanation generated from the same dimensions that drove the prediction.

**Topic 5 — Model monitoring/observability.** The DimensionTracker introduces graph-aware monitoring — 26 dimensions captured daily via Cypher queries (modularity, singleton ratio, edge density, cluster churn, and their organization-subgraph equivalents). These are the KG analog of drift metrics in traditional ML monitoring. The rebuild frequency analysis demonstrates a key observability principle: pipeline behavior must be verified end-to-end, ensuring that operational decisions (rebuild vs incremental) are not just logged but executed — a general principle for any MLOps pipeline where the decision layer and execution layer are separated.

**Topic 3 — Reproducibility/traceability.** The experimental suite is designed for full reproducibility: fixed seed, same synthetic dataset, same Neo4j instance, configuration-driven experiments where each run is fully specified by CLI flags. The ablation design isolates each signal using a 2×2 factorial, and every day's decision, quality metrics, and dimension values are logged and exportable.

**Topic 2 — Pipeline orchestration.** The framework orchestrates a multi-stage pipeline with dependency management (organizations before persons), cross-entity coordination (cascading resolution), and adaptive control (decision engine as pipeline controller). The feedback loop creates a closed-loop orchestration pattern: decide → execute → evaluate → learn → decide. The blue-green dual-database pattern extends this with concurrent pipeline states: the live database serves queries while the shadow database undergoes a full rebuild, with snapshot import and backlog replay to maintain data consistency across the swap.

**Topic 4 — Architecture design patterns.** The blue-green deployment pattern for KG entity resolution is a concrete architecture contribution. Blue-green deployment is standard for web services (swap behind a load balancer) but has not been applied to graph database maintenance. The implementation addresses challenges specific to KGs: snapshot import to reconstruct a point-in-time graph state, backlog replay to catch up with changes during the rebuild window, and quality measurement during the stale period. The dual-database ping-pong (databases alternate roles after each swap) avoids repeated CREATE/DROP overhead.

### 11.3 What's Novel vs Existing

| Novel to this work | Existing/standard |
|---|---|
| Graph dimensions as operational observables | Pairwise P/R/F1 for ER evaluation |
| Adaptive algorithm selection for graph clustering | Louvain and WCC algorithms |
| Rebuild frequency cost-benefit analysis for KG maintenance | Sørensen-Dice similarity |
| Rebuild latency modeling with planning rule | Synthetic data generation |
| Blue-green dual-database deployment for KG maintenance | Blue-green for web services |
| Correlation-based interpretability for operational decisions | Record-to-entity resolution pattern |
| Cascading cross-entity resolution signals | Neo4j + GDS infrastructure |
| Production-grounded synthetic generation with ground truth | |
| Scalability validation with super-linear cost characterization | Synthetic data generation at scale |

### 11.4 Paper Framing

The contribution is not a better ER algorithm — it is an operational infrastructure for maintaining a KG in production. The key insight is that **rebuild scheduling is the dominant operational lever**: a single well-timed rebuild contributes +5.0 pp F1 (multi-seed: +5.07 ± 0.10 pp), more than any other factor. The cost-benefit curve is sharply nonlinear, with 98% of the maximum gain captured by one final rebuild at negligible additional cost.

The parallel rebuild experiments extend this insight from idealized (K=0) to production-realistic (K>0) conditions. The latency cost is approximately linear in K (e.g., for 3-day frequency: K=1 costs 0.0044, K=2 costs 0.0067, K=3 costs 0.0091 AUC-F1). For single-rebuild strategies, the critical constraint is timing: the rebuild must complete within the maintenance window, and missing the deadline by a single day eliminates the entire benefit. The planning rule (trigger_day ≤ window_end − K) provides actionable production guidance.

The adaptive engine contributes interpretable algorithm selection through detrended graph-dimension correlations. In incremental mode, all three engines achieve comparable quality — rule (0.7581), GIM (0.7559), and adaptive (0.7555) are within ±0.3 pp, with GDS clustering non-determinism (±1–2 pp) exceeding the engine gap. With daily rebuilds, all configurations converge to F1 ~0.82 (E1=0.8178, E2=0.8240, E3=0.8247). The recommended production configuration — adaptive engine + one periodic rebuild — achieves F1=0.8209 (seed 42) / 0.8147 ± 0.0083 (multi-seed), capturing 98% of the maximum gain at negligible additional cost over pure incremental processing.

The blue-green dual-database pattern bridges the gap between experimental evaluation and production deployment. It enables zero-downtime rebuilds through snapshot import, backlog replay, and atomic swap — addressing the infrastructure challenge that existing KG maintenance approaches (offline windows, in-place rebuilds) leave unsolved.

The framework enables precise measurement of operational tradeoffs through controlled experiments with known ground truth, including signal ablation, engine comparison, algorithm isolation, rebuild frequency analysis, and rebuild latency modeling. This operational rigor — applied specifically to KG entity resolution — fills a gap in the MLOps literature, where most work focuses on model retraining rather than graph maintenance.

The scalability validation (§10) strengthens the contribution by demonstrating that quality findings transfer to 10× larger graphs (50K people), while revealing that operational costs scale super-linearly (similarity recomputation grows ~O(n²)). This shifts the production narrative from "should we rebuild?" (answer: always yes) to "how often can we afford to rebuild?" — a distinctly MLOps question about resource allocation and scheduling under computational constraints.

External baseline comparisons against **I-BASE** (Gazzarri & Herschel, EDBT 2023 — greedy 1-best-match incremental ER) and **Senzing 4.2.0** (commercial AI-based ER engine used in the ERKG architecture pattern) are reported in [SENZING_COMPARISON.md](SENZING_COMPARISON.md) across three scales (500, 5K, 50K records) under identical fairness conditions: the generator bias is corrected (same-employer collision rate calibrated to 38.7% from real Chicago data), Senzing receives all record-level attributes (name, employer, title, department), the Senzing container is restarted between experiments, and the same G1 configuration is applied across all scales with three random seeds (42, 43, 44). The F1 gap between graph-native G1 and Senzing shifts monotonically with scale: **−2.36 ± 1.48 pp at 500 records**, **−1.70 ± 0.21 pp at 5K**, and **+1.38 ± 0.33 pp at 50K** (graph-native wins in all three 50K seeds; recall gap +17.9 pp). I-BASE collapses at 50K (F1=0.39, −22 pp vs both systems). The crossover reflects a regime change: at small scales (500–5K) performance is dominated by pairwise name matching, where Senzing's proprietary AI name matcher outperforms Sørensen-Dice; at larger scales (50K+), structural signals (cascading resolution, contract co-occurrence, community detection, periodic rebuilds) become essential and the graph-native advantage emerges. Beyond raw F1, the graph-native pipeline provides capabilities that are architecturally unavailable to record-level resolvers: full audit trail for every merge (similarity metric, score, threshold case, clustering algorithm, signal provenance), seven tunable parameters with ablation-quantified contributions, operational lifecycle management (rebuild scheduling, drift monitoring, adaptive decisions), and an open-source stack (Neo4j CE + GDS + APOC) without vendor dependency. Senzing's name-matching advantage is **improvable** within the graph-native architecture (learned similarity, phonetic matching); the graph-native pipeline's structural and interpretability advantages are **not replicable** within a record-level architecture.

### 11.5 Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Synthetic data limits generalizability | Architecture and patterns generalize; correlation stability across thresholds suggests robustness; 10× scalability validation confirms quality transfer |
| Only two clustering algorithms | Framework supports any number; adaptive correlation-based prediction generalizes to additional algorithms |
| 70/30 batch distribution affects rebuild timing results | The distribution reflects realistic bulk-load-then-incremental patterns; sensitivity analysis across distributions is a natural next step |
| Adaptive engine does not initiate rebuilds proactively | By design — the engine detects degradation, while scheduled rebuilds handle proactive quality recovery. Integrating dimension-based rebuild triggers is planned |
| 10× scale (50K) is still 7× smaller than production (358K) | Quality findings are stable from 5K to 50K; cost scaling follows predictable O(n²) pattern that enables extrapolation |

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
| Experiment runner | `experiment_runner_integrated.py` | `IntegratedExperimentRunner`, `ParallelRebuildState` |
| Profiling | `base.py`, `pipeline_profiler.py`, `system_profiler.py`, `neo4j_profiler.py` | `ProfiledImporterMixin` |
| Entity tracking | `entity_tracking.py` | Cluster composition monitoring |
| Metrics store | `metrics_store.py` | `MetricsStore` |
| Factory | `adaptive_decision_engine.py` (line 1346) | `create_decision_engine()` |