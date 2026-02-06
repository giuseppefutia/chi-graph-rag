# Decision Engines
## Architecture, Behavior, and Comparative Analysis

---

## 1. Overview

The framework includes three decision engines that answer the same daily question: **given the current state of the graph, what should we do?** Specifically, each engine decides three things:

1. **Action:** Should we process records incrementally, trigger a full rebuild, or skip this day?
2. **Algorithm:** Should we use Louvain or WCC for clustering?
3. **Confidence:** How sure are we that this is the right decision?

All three engines implement a common interface so the experiment runner (`experiment_runner_integrated.py`) can swap between them with a single `--decision-engine` flag. This section documents each engine's architecture, decision logic, integration points, and observed behavior.

---

## 2. Common Interface

Every engine is called once per simulated day by the experiment runner. The interaction follows this pattern:

```
Each day:
  1. Runner calls engine.decide()  (or engine.evaluate())
  2. Engine returns: { action, algorithm, reason, confidence }
  3. Runner uses algorithm to configure the importer
  4. Importer runs (import + cluster)
  5. Evaluator measures quality (precision, recall, F1)
  6. Runner calls engine.record_outcome(quality)    ← feedback loop
  7. Next day
```

The feedback loop (step 6) is critical: the adaptive engine uses it to learn; the GIM engine uses it to forecast degradation; the rule-based engine ignores it (no learning capability).

### 2.1 Decision Result Structure

All engines return a result containing:

| Field | Type | Description |
|---|---|---|
| `action` | enum | `skip`, `incremental`, `partial_rebuild`, or `full_rebuild` |
| `algorithm` | string | `"louvain"` or `"wcc"` |
| `reason` | string | Human-readable explanation of why this decision was made |
| `confidence` | float | 0.0 to 1.0 — how certain the engine is |

The adaptive engine extends this with additional fields: `level` (which learning phase), `graph_dimensions` (captured Neo4j metrics), `predictions` (predicted F1 for each algorithm), `key_dimensions` (which dimensions drove the decision), and `correlations` (learned dimension-to-F1 correlations).

### 2.2 Factory Function

`adaptive_decision_engine.py` (line 1346) provides a factory that creates the appropriate engine:

```python
def create_decision_engine(mode: str, driver, database: str, policies=None):
    if mode == 'adaptive':
        return AdaptiveDecisionEngine(driver, database)
    elif mode == 'gim':
        return GIMDecisionAdapter(driver, database)
    else:
        return UpdateDecisionEngine(create_default_policies())
```

### 2.3 How the Experiment Runner Integrates Each Engine

The experiment runner has three separate methods for calling each engine, because each engine has a slightly different API:

- **`_get_adaptive_decision()`** (line 704): Calls `engine.decide()` directly. After evaluation, calls `engine.record_outcome(quality)` for person metrics and `engine.record_org_outcome(quality)` for organization metrics.

- **`_get_gim_decision()`** (line 775): Calls `engine.initialize_baseline()` on day 0, then `engine.evaluate(subgraph, current_state, baseline_state, change_metrics, historical_precision)` on subsequent days. After evaluation, calls `engine.add_quality_observation(quality)`.

- **`_get_rule_based_decision()`** (line 879): Constructs `ExplainabilitySnapshot` and `DataChangeMetrics` objects, then calls `engine.evaluate(subgraph, current_state, baseline_state, change_metrics, historical_precision)`. No feedback method (the engine doesn't learn).

All three methods convert the engine-specific result into a common dict format: `{'update_decision': str, 'clustering_algorithm': str, 'reason': str, ...}`.

One important detail: the experiment runner converts `skip` decisions to `incremental` (line 725, 839). In the simulation, every day is processed regardless of what the engine suggests, because the experiment needs daily quality measurements. In a production deployment, skip decisions would actually skip processing.

---

## 3. Engine 1: Rule-Based (`update_decision_engine.py`, 753 lines)

### 3.1 Architecture

The rule-based engine is the simplest. It uses static thresholds defined in `SubgraphUpdatePolicy` dataclass (line 86) to make decisions based on volume changes, staleness, and data quality indicators.

**Key components:**

| Component | Line | Role |
|---|---|---|
| `SubgraphUpdatePolicy` | 86 | Configurable thresholds per subgraph |
| `ExplainabilitySnapshot` | 133 | Point-in-time graph health metrics |
| `DataChangeMetrics` | 170 | Volume change since last update |
| `DecisionResult` | 248 | Output with update + algorithm recommendation |
| `UpdateDecisionEngine` | 285 | Main class with `evaluate()` |

### 3.2 Update Decision Logic

The `_compute_decision()` method (line 451) applies rules in priority order:

**Rule 1 — Critical staleness (highest priority):**
```python
staleness = current_state.subgraph_staleness.get(policy.subgraph_name, 0)
if staleness > policy.critical_staleness_hours:  # default: 72 hours
    return FULL_REBUILD
```
If more than 72 hours have passed since the last full rebuild, force a rebuild regardless of data quality. In the simulation, the runner sets `staleness = day * 24.0`, so this triggers on day 4 (96 hours > 72 hours) and every 3 days thereafter.

**Rule 2 — Quality degradation:**
```python
modularity_delta = baseline_state.cluster_modularity - current_state.cluster_modularity
if modularity_delta > 0.1:
    return FULL_REBUILD

orphan_delta = current_state.orphan_ratio - baseline_state.orphan_ratio
if orphan_delta > policy.max_orphan_ratio:  # default: 0.05
    return FULL_REBUILD
```
If modularity drops by more than 0.1 or orphan ratio increases by more than 5%, force a rebuild.

**Rule 3 — Trivial changes:**
```python
if abs(changes.record_delta) < policy.min_record_delta:  # default: 100
    return SKIP
```
If fewer than 100 records changed, skip the update entirely.

**Rule 4 — Major volume change:**
```python
if abs(changes.record_change_rate) > policy.max_record_delta_ratio:  # default: 0.3
    return FULL_REBUILD
```
If more than 30% of the graph changed, do a full rebuild.

**Default:** If none of the above triggers, return `INCREMENTAL`.

### 3.3 Algorithm Selection Logic

The `_recommend_clustering()` method (line 398) selects the clustering algorithm:

**Check 1 — Precision-based (the problematic heuristic):**
```python
if historical_precision is not None:
    if historical_precision < policy.clustering_quality_threshold:  # 0.15
        return LOUVAIN, "Low precision indicates noisy edges"
    elif historical_precision > 0.8:
        return WCC, "High precision indicates clean edges"
```

This is the engine's fatal flaw. The logic assumes that high precision (> 80%) means the data is "clean" and WCC can safely merge aggressively. But in this dataset, precision is always > 80% because the 0.90 similarity threshold is conservative — not because the data is clean. Switching to WCC causes over-merging, degrading recall without justification.

**Check 2 — Modularity-based:**
```python
if current_state.cluster_modularity < policy.min_modularity:  # 0.3
    return LOUVAIN, "Poor cluster separation"
```

**Check 3 — Singleton ratio:**
```python
if current_state.singleton_ratio > 0.9:
    return WCC, "High singleton ratio — merge more aggressively"
```

**Default:** Use the policy's `preferred_clustering` (Louvain by default).

### 3.4 Configuration Defaults

`create_default_policies()` (at the end of update_decision_engine.py) creates a single policy:

| Parameter | Default | Effect |
|---|---|---|
| `min_record_delta` | 100 | Skip if < 100 records changed |
| `max_record_delta_ratio` | 0.3 | Rebuild if > 30% of graph changed |
| `max_orphan_ratio` | 0.05 | Rebuild if orphan ratio increases > 5% |
| `min_modularity` | 0.3 | Use Louvain if modularity < 0.3 |
| `max_staleness_hours` | 24 | Warn after 24 hours |
| `critical_staleness_hours` | 72 | Force rebuild after 72 hours |
| `clustering_quality_threshold` | 0.15 | Use Louvain if precision < 15% |
| `preferred_clustering` | Louvain | Default when no other rule fires |

### 3.5 Observed Behavior (30-Day Experiment)

```
Day 0:  Initial load. Precision = 0.88 > 0.80 → WCC selected.
Day 1:  Incremental. WCC. F1 drops (over-merging).
Day 2:  Incremental. WCC.
Day 3:  Incremental. WCC. Staleness = 72h.
Day 4:  FULL REBUILD (staleness > 72h). WCC. Memory spike.
Day 5:  Incremental. WCC.
Day 6:  Incremental. WCC.
Day 7:  FULL REBUILD. WCC.
...
Day 29: 26th rebuild. WCC. Person F1 = 76.11%.
```

**Two compounding failures:**
1. The precision → WCC heuristic fires on day 0 and every subsequent day (precision remains > 80%). WCC's greedy transitive merging creates large incorrect clusters in a dataset with 83% singletons.
2. The staleness trigger fires every 3 days (72h / 24h per day), causing 26 full rebuilds over 30 days. Each rebuild re-processes the entire graph at full memory cost, with no quality benefit — quality didn't degrade, the timer just ran out.

**Result:** Person F1 = 76.11%, 26 rebuilds, peak memory 251.8 MB.

### 3.6 Why the Rule-Based Engine Fails

The root cause is that the engine's rules conflate correlation with causation:

- **"High precision → clean data → WCC safe"** is wrong. High precision means the system is conservative (few false merges), not that the data has fewer challenges. The 0.90 threshold ensures high precision by design.
- **"72 hours → stale → rebuild needed"** is wrong. Staleness doesn't degrade quality in this system — quality only changes when new records arrive. The timer is arbitrary.

The engine has no way to discover these problems because it has no feedback loop. It never compares the actual effect of switching to WCC or the actual effect of rebuilds.

---

## 4. Engine 2: GIM (`gim_decision_adapter.py`, 364 lines + `graph_impact_analyzer.py`, 1,031 lines)

### 4.1 Architecture

The GIM (Graph Impact Metrics) engine uses structural analysis of the graph to make evidence-based decisions. It consists of two components:

1. **`GraphImpactAnalyzer`** (`graph_impact_analyzer.py`, 1,031 lines): Captures graph snapshots, computes impact metrics between snapshots, forecasts quality degradation, and performs Pareto analysis for algorithm selection.

2. **`GIMDecisionAdapter`** (`gim_decision_adapter.py`, 364 lines): Wraps the analyzer to match the common decision engine interface. Manages the baseline snapshot, quality history, and decision history.

**Key components:**

| Component | File | Line | Role |
|---|---|---|---|
| `GraphSnapshot` | `graph_impact_analyzer.py` | 76 | Point-in-time graph state (node/edge counts, cluster sizes) |
| `ImpactMetrics` | `graph_impact_analyzer.py` | ~200 | Structural change quantification between two snapshots |
| `GraphImpactAnalyzer` | `graph_impact_analyzer.py` | ~300 | Core analysis: snapshots, impact, degradation, Pareto |
| `GIMDecisionAdapter` | `gim_decision_adapter.py` | 66 | Interface adapter wrapping the analyzer |
| `GIMDecisionResult` | `gim_decision_adapter.py` | 30 | Extended result with impact severity and forecasts |

### 4.2 Decision Flow

Each day, the GIM engine follows this sequence:

```
1. Capture current graph snapshot (node counts, edge counts, cluster sizes)
2. Compare against baseline snapshot → compute ImpactMetrics
   - Impact severity: minimal / low / moderate / high / critical
   - Node deltas, edge deltas, cluster size changes
   - Locality analysis (how concentrated are changes)
3. Forecast quality degradation
   - Uses quality history trend (linear regression on F1)
   - Projects when F1 will cross a threshold
4. Get update recommendation
   - Pareto analysis: compare algorithm options on quality-cost frontier
   - Map GIM strategy to UpdateDecision enum
5. Update baseline snapshot for next comparison
```

### 4.3 Update Strategy Mapping

The GIM analyzer produces strategy strings that the adapter maps to UpdateDecision enums:

| GIM Strategy | Mapped To | When |
|---|---|---|
| `skip` | SKIP (→ forced to INCREMENTAL) | No significant changes detected |
| `incremental_fast` | INCREMENTAL | Changes are isolated, WCC is safe |
| `incremental_careful` | INCREMENTAL | Changes overlap existing clusters, use Louvain |
| `partial_rebuild` | PARTIAL_REBUILD | Affected subgraph needs rebuilding |
| `full_rebuild` | FULL_REBUILD | Quality degradation justifies full rebuild |

### 4.4 Algorithm Selection — Pareto Analysis

The GIM engine selects algorithms using a quality-cost Pareto analysis from the `GraphImpactAnalyzer.recommend_algorithm()` method. Unlike the rule-based engine, it considers:

- **Quality threshold:** `quality_threshold=0.05` — maximum acceptable F1 loss
- **Speed preference:** `prefer_speed=True` — prefer faster algorithm when quality is comparable
- **Impact locality:** If changes are concentrated in a few clusters, WCC is safer (isolated subgraph). If changes are distributed, Louvain is safer (prevents transitive chain merging).

**What this means concretely.** Pareto optimality is the idea that one option "dominates" another if it is better in at least one dimension and no worse in any other. Here, the two dimensions are quality (F1) and cost (speed/memory):

```
Algorithm    F1 (quality)    Speed (cost)
─────────    ────────────    ────────────
Louvain      76.45%          slower
WCC          63.01%          faster
```

The engine asks: "Is there an algorithm that's faster *and* produces acceptable quality?" If WCC's F1 were 75.5% — within the 5% quality threshold of Louvain's 76.45% — the engine would pick WCC because it's faster and "close enough." That would be the Pareto-optimal choice: the speed benefit without meaningful quality loss.

But WCC's F1 is 63.01%, which is 13 points worse — far beyond the 0.05 tolerance. WCC fails the quality threshold. Louvain is the only option that's acceptable on quality, so Louvain wins. The `prefer_speed=True` flag (prefer the faster algorithm when quality is comparable) never activates because the quality gap is too large. The impact locality heuristic also favors Louvain because daily changes are small (~2.3% of records) and spread across many clusters rather than concentrated.

In practice, GIM defaults to Louvain because the analyzer's Pareto analysis identifies Louvain as dominating WCC on this dataset. This is a hardcoded preference emerging from the analysis, not from learning. The Pareto comparison runs once on day 0, concludes "Louvain dominates," and then the engine uses Louvain every day for the remaining 29 days without re-evaluating. If the data changed and WCC became competitive, GIM would not notice — unlike the adaptive engine, which keeps exploring and re-testing.

### 4.5 Quality Observation and Degradation Forecasting

After each day's evaluation, the experiment runner calls `adapter.add_quality_observation(quality)`, which:

1. Stores the observation in `quality_history`
2. Passes it to `analyzer.add_quality_observation(quality)`
3. The analyzer uses the history for degradation forecasting (linear regression on recent F1 values)

The degradation forecast is used in the rebuild decision: if projected F1 will drop below 15% within the forecast horizon, GIM triggers a full rebuild. In practice, this never triggers because F1 stays in the 75-77% range.

### 4.6 Analysis Export

`GIMDecisionAdapter.get_analysis_export()` (line 269) exports:

```python
{
    'quality_history': [...],
    'decision_history': [...],
    'total_days': 30,
    'total_decisions': 30,
    'snapshot_count': 31,  # baseline + 30 daily
    'impact_count': 30,
    'summary': {
        'rebuilds': 0,
        'skips': 0,
        'avg_confidence': 0.65,
    }
}
```

### 4.7 Observed Behavior (30-Day Experiment)

```
Day 0:  Baseline captured. Incremental with Louvain.
Day 1:  Impact = minimal (2.3% new records). Incremental, Louvain. F1 = 76.4%.
Day 2:  Impact = minimal. Incremental, Louvain.
...
Day 29: Impact = minimal. Incremental, Louvain. F1 = 76.45%.
        No rebuilds triggered. No algorithm switches.
```

**Why it works:** GIM avoids both of the rule-based engine's mistakes:
1. It never switches to WCC because the Pareto analysis correctly identifies Louvain as dominating.
2. It never triggers unnecessary rebuilds because the F1 threshold (15%) is only hit in catastrophic scenarios, which never occur.

**Limitation:** GIM cannot adapt. If the data distribution changed to favor WCC, GIM would not discover it. The Louvain preference is hardcoded by the Pareto analysis, not learned from outcomes. The engine also cannot discover *why* Louvain is better — it has no concept of graph dimensions or correlations.

**Result:** Person F1 = 76.45%, 0 rebuilds, peak memory 213.0 MB.

---

## 5. Engine 3: Adaptive (`adaptive_decision_engine.py`, 1,417 lines)

### 5.1 Architecture

The adaptive engine is the most sophisticated. It learns from both outcomes (which algorithm produced better F1) and graph structure (which graph dimensions predict algorithm performance). It tracks both person and organization subgraphs and uses a multi-factor rebuild detection system.

**Key components:**

| Component | Line | Role |
|---|---|---|
| `GraphDimensions` | 76 | Dataclass with 25 dimensions (14 person + 11 org) |
| `DimensionTracker` | 254 | Captures dimensions from Neo4j via Cypher queries |
| `AdaptiveDecisionResult` | 218 | Extended result with dimensions, predictions, correlations |
| `AdaptiveDecisionEngine` | 633 | Main class — three-level progressive learning |
| `create_decision_engine()` | 1346 | Factory supporting all three engine types |

### 5.2 Graph Dimensions

The `DimensionTracker` captures 25 dimensions from Neo4j each day, organized into tiers:

**Person subgraph — Tier 1 (Algorithm Selection):**

| Dimension | Query | What It Measures |
|---|---|---|
| `modularity` | Estimated from cross-cluster edge ratio: `max(0, 1 − 2 × cross_ratio)` | Community structure clarity. High → Louvain can exploit structure |
| `edge_weight_mean` | `avg(score)` over IS_SIMILAR_TO edges | Average similarity. High → both algorithms perform similarly |
| `edge_weight_std` | `stdev(score)` over IS_SIMILAR_TO edges | Similarity variance. High → Louvain exploits weight differences |
| `cross_cluster_edge_ratio` | Edges between different Person clusters / total edges | Boundary noise. High → Louvain prevents false merges |
| `singleton_ratio` | Single-record Person clusters / total clusters | Under-merging level. This dataset: ~83% |

**Person subgraph — Tier 2 (Graph Health):**

| Dimension | Query | What It Measures |
|---|---|---|
| `avg_cluster_size` | Mean records per Person entity | Resolution aggressiveness |
| `giant_component_ratio` | Largest cluster size / total records | Over-merging detector. If → 1.0, WCC is creating mega-clusters |
| `edge_density` | Computed: `total_edges / (total_nodes × (total_nodes - 1) / 2)` | Graph sparsity. Sparse → WCC safe. Dense → Louvain needed |
| `total_nodes` | `count(PersonRecord)` | Scale |
| `total_edges` | `count(IS_SIMILAR_TO)` between PersonRecords | Connectivity |
| `total_clusters` | `count(Person)` | Resolution result |

**Person subgraph — Tier 3 (Temporal Indicators):**

| Dimension | Source | What It Measures |
|---|---|---|
| `modularity_delta` | `current.modularity - previous.modularity` | Structure degradation rate |
| `cluster_churn_rate` | Records that changed cluster / total records | Instability |
| `edge_churn_ratio` | `(added + removed edges) / total edges` | Edge volatility |

**Organization subgraph (11 dimensions):** Mirrors the person structure with `org_` prefixed versions: `org_modularity`, `org_edge_weight_mean`, `org_edge_weight_std`, `org_cross_cluster_edge_ratio`, `org_singleton_ratio`, `org_avg_cluster_size`, `org_giant_component_ratio`, `org_edge_density`, `org_total_nodes`, `org_total_edges`, `org_total_clusters`, `org_modularity_delta`.

### 5.3 Feature Vectors

The `GraphDimensions` dataclass provides three feature vector methods:

- `get_feature_vector()` → 7 person dimensions used for algorithm prediction (Tier 1 + `modularity_delta`)
- `get_org_feature_vector()` → 7 org dimensions (parallel to person)
- `get_unified_feature_vector()` → all 14 combined

Currently, only `get_feature_vector()` is used for algorithm selection. The org dimensions are captured for observability and rebuild detection but do not influence algorithm choice.

### 5.4 Three-Level Decision Framework

The engine progresses through three levels of increasing sophistication. Level transitions are based on day count and data availability:

```python
def _get_current_level(self):
    if self.day_count <= EXPLORATION_DAYS:        # 5
        return EXPLORATION
    if (self.day_count <= OUTCOME_BASED_DAYS or   # 15
        len(self.dimension_outcomes) < MIN_OBSERVATIONS_FOR_CONTEXT):  # 10
        return OUTCOME_BASED
    return CONTEXT_AWARE
```

### 5.5 Level 1 — Exploration (Days 0–5)

**Purpose:** Gather baseline data by alternating algorithms.

**Logic** (`_exploration_decision()`, line 881):
```python
if self.day_count % 3 == 0:
    algorithm = 'wcc'
else:
    algorithm = 'louvain'
```

This produces the pattern: Louvain, Louvain, **WCC**, Louvain, Louvain, **WCC** (if 6 days). Louvain gets 2× the observations because it's the safer default.

**Output characteristics:**
- Action: always `INCREMENTAL`
- Confidence: fixed at 0.50 (no evidence yet)
- Reason: `"Exploration phase (day X/5)"`

**Data collected:** After each day, `record_outcome()` stores:
1. F1 in `algorithm_outcomes['louvain']` or `algorithm_outcomes['wcc']`
2. `(GraphDimensions, algorithm, F1)` triple in `dimension_outcomes`

### 5.6 Level 2 — Outcome-Based (Days 5–15)

**Purpose:** Select the algorithm with the best historical performance, with a variance penalty.

**Logic** (`_outcome_based_decision()`, line 905):

```python
# Compare recent performance (last 5 observations)
louvain_recent = louvain_scores[-5:]
wcc_recent = wcc_scores[-5:]

louvain_avg = mean(louvain_recent)
wcc_avg = mean(wcc_recent)

# Penalize variance (prefer consistency)
louvain_std = stdev(louvain_recent)
wcc_std = stdev(wcc_recent)

louvain_score = louvain_avg - 0.3 * louvain_std
wcc_score = wcc_avg - 0.3 * wcc_std
```

The score formula is: `adjusted_score = mean_F1 − 0.3 × stdev_F1`. The 0.3 penalty factor means a highly variable algorithm needs a higher mean F1 to be selected over a consistent one.

**In this dataset:** Louvain avg F1 ≈ 75.15%, WCC avg F1 ≈ 63.01%. The gap (~12 pp) makes the choice unambiguous. WCC's variance doesn't matter because the mean gap is so large.

**Periodic exploration** (10% rate):
```python
if random.random() < EXPLORATION_RATE_L2:  # 0.10
    algorithm = 'wcc' if louvain_score > wcc_score else 'louvain'
```
10% of the time, the engine deliberately picks the worse algorithm to re-verify its conclusion. This prevents the engine from locking in too early if the data distribution shifts.

**Confidence calculation:**
```python
confidence = min(0.85, 0.5 + (winner_avg - loser_avg) * 2)
```
With a 12 pp gap: `0.5 + 0.12 × 2 = 0.74`. Confidence scales with the performance gap, capped at 85%.

### 5.7 Level 3 — Context-Aware (Days 15+)

**Purpose:** Predict which algorithm will perform better based on the current graph's structural properties, not just historical averages.

This is the most important level because it enables the engine to adapt to changing conditions. If the graph structure shifts (e.g., singleton ratio drops from 83% to 40%), the engine can predict that WCC might now be appropriate — even if Louvain has been better historically.

#### 5.7.1 What Pearson Correlation Measures

The Pearson correlation coefficient (ρ) measures the strength and direction of the linear relationship between two variables. It ranges from −1 to +1:

- ρ = +1.0: perfect positive linear relationship (as X increases, Y increases proportionally)
- ρ = 0.0: no linear relationship
- ρ = −1.0: perfect negative linear relationship (as X increases, Y decreases proportionally)

General thresholds: |ρ| < 0.3 is weak, 0.3–0.7 is moderate, > 0.7 is strong, > 0.9 is very strong. The engine filters out correlations with |ρ| < 0.1 as noise.

The formula (implemented at line 1240 of `adaptive_decision_engine.py`):

```
        Σ (xᵢ - x̄)(yᵢ - ȳ)
ρ = ─────────────────────────────
    √[Σ (xᵢ - x̄)²] × √[Σ (yᵢ - ȳ)²]
```

where xᵢ are the dimension values (e.g., singleton_ratio on each day) and yᵢ are the corresponding F1 scores. The numerator captures whether x and y tend to deviate from their means in the same direction (positive correlation) or opposite directions (negative). The denominator normalizes to the [−1, +1] range.

The implementation handles edge cases: it requires n ≥ 3 observations and returns 0.0 if either variable has zero variance (all identical values).

#### 5.7.2 How the Engine Computes Correlations

The `_update_correlations()` method (line 1070) runs whenever `dimension_outcomes` reaches 10+ entries. For each algorithm separately, it:

1. Filters `dimension_outcomes` to keep only observations where that algorithm was used
2. Requires at least 5 observations per algorithm (to avoid small-sample noise)
3. Computes ρ between each of the 7 person dimensions and F1

```python
for algo in ['louvain', 'wcc']:
    observations = [(dims, f1) for dims, a, f1 in dimension_outcomes if a == algo]
    if len(observations) < 5:
        continue
    
    for dim_name in ['modularity', 'edge_weight_std', 'singleton_ratio',
                     'cross_cluster_edge_ratio', 'giant_component_ratio',
                     'edge_density', 'modularity_delta']:
        dim_values = [getattr(d, dim_name) for d, _ in observations]
        f1_values = [f1 for _, f1 in observations]
        correlations[algo][dim_name] = pearson(dim_values, f1_values)
```

By day 15, the engine typically has ~10 Louvain observations and ~3–5 WCC observations (from exploration days + 10% exploration rate). Louvain correlations are more reliable due to more data points. WCC correlations are computed once 5 observations accumulate, which may happen by day 15–18 depending on the random exploration schedule.

#### 5.7.3 The Correlation Matrix — Results and Mechanistic Explanations

| Dimension | Louvain ρ | WCC ρ | Interpretation |
|---|---|---|---|
| `singleton_ratio` | +0.29 | **−0.997** | WCC fails catastrophically as singletons increase |
| `modularity` | **−0.89** | −0.76 | Ceiling effect on already well-structured graphs |
| `cross_cluster_edge_ratio` | **+0.89** | +0.76 | Both benefit from boundary edges |
| `edge_weight_std` | varies | **−0.96 to −0.99** | Edge weight variance strongly hurts WCC |
| `giant_component_ratio` | varies | varies | Over-merging indicator |
| `edge_density` | varies | varies | Graph sparsity |
| `modularity_delta` | varies | varies | Structure change rate |

**singleton_ratio × WCC (ρ = −0.997) — why WCC fails with many singletons.**

This near-perfect negative correlation is the single most important finding. The mechanism is structural:

WCC (Weakly Connected Components) merges all transitively connected nodes into one cluster. If record A is similar to B, and B is similar to C, then A, B, and C end up in the same cluster — even if A and C are not similar at all. In a graph with 83% singletons:

- Most records sit as isolated nodes with no similarity edges (true singletons)
- The 17% of records that do have similarity edges tend to form sparse chains: A↔B↔C↔D
- These chains often span multiple true entities. For example: "Michael Johnson" ↔ "Michael J. Johnson" ↔ "Michael J. Johnston" — where the first two are the same person but the third is different
- WCC follows the entire chain, merging all three records into one cluster
- Louvain evaluates each merge individually: it asks "does adding this record improve the cluster's modularity?" and may refuse the Johnson↔Johnston merge because it weakens community structure

The 83% singleton rate means the graph is dominated by isolated nodes, with the connected subgraph consisting of these fragile chains. WCC has nothing to work with except chains, and it follows them too aggressively. As singleton_ratio increases (more isolated nodes, sparser connected subgraph), WCC's chain-following behavior produces more errors.

Louvain's weak positive correlation (+0.29) means it is largely indifferent to singleton ratio. Singletons don't affect Louvain's behavior because they have no edges and contribute nothing to the modularity optimization. Louvain's quality comes entirely from how it handles the 17% of connected records.

**modularity × both algorithms (ρ = −0.89 Louvain, −0.76 WCC) — the ceiling effect.**

Both algorithms perform worse on graphs that already have high modularity. This seems counterintuitive — shouldn't a well-structured graph be easier to cluster? The explanation is a ceiling effect:

- Modularity measures how well the current clustering separates the graph into communities. High modularity means the previous day's clustering was already good.
- F1 measures the quality of *today's* clustering against ground truth. If yesterday's clustering was already good, and today's incremental update only processes ~2.3% of records, the incremental improvement is small.
- The correlation captures: "when the graph is already well-structured, the algorithm has less room to make visible improvements."

Louvain is more affected (−0.89 vs −0.76) because Louvain *is* a modularity optimizer. When modularity is already high, Louvain's objective function has a shallow gradient — it finds little to optimize. WCC is less affected because it doesn't optimize modularity at all; its behavior is the same regardless of current structure.

**cross_cluster_edge_ratio × both (ρ = +0.89 Louvain, +0.76 WCC) — boundary edges create opportunity.**

The cross-cluster edge ratio measures the fraction of similarity edges that connect records in different clusters. A high ratio means many edges cross cluster boundaries — indicating either (a) the current clustering is wrong and needs correction, or (b) new records have created connections between previously separate clusters.

Both algorithms benefit from having more boundary edges to work with, because boundary edges represent re-clustering opportunities. The correlation captures: "when there are more edges to re-evaluate, the algorithm has more opportunity to improve clustering."

Louvain benefits more (+0.89 vs +0.76) because it can selectively merge across boundaries while respecting edge weights. WCC benefits less because it merges *all* transitively connected nodes regardless of boundary structure — it can't selectively improve.

**edge_weight_std × WCC (ρ = −0.96 to −0.99) — WCC ignores the information in edge weights.**

This strong negative correlation reveals a fundamental limitation of WCC. The mechanism:

- Edge weights in this system are Sørensen-Dice similarity scores ranging from 0.60 (same-employer threshold) to 1.0 (near-identical names)
- An edge with weight 0.95 ("Michael Johnson" vs "Michael Johnsn") is much more likely to represent a true match than one with weight 0.62 ("Michael Johnson" vs "M. Johnson" at the same employer)
- Louvain uses edge weights in its modularity optimization: it prefers merges along high-weight edges
- WCC ignores edge weights entirely: an edge with weight 0.62 is treated identically to one with weight 0.95

When edge weights have high variance (high `edge_weight_std`), there is a large difference between strong and weak edges. An algorithm that respects this difference (Louvain) makes better decisions. An algorithm that ignores it (WCC) makes more mistakes — it follows weak edges just as eagerly as strong ones, leading to incorrect merges.

When edge weights have low variance (low `edge_weight_std`), all edges are approximately equally strong, so ignoring weights matters less. WCC's performance is less degraded.

#### 5.7.4 The Prediction Formula — From Correlations to Algorithm Selection

The `_predict_f1()` method (line 1028) uses the correlations to predict how well each algorithm will perform given the current graph dimensions. The prediction combines two signals:

**Signal 1 — Empirical average (what has worked recently):**
```python
empirical = mean(scores[-5:])  # Last 5 F1 scores for this algorithm
```

**Signal 2 — Dimension-based prediction (what the graph structure suggests):**
```python
# Keep only correlations with |ρ| > 0.1
meaningful_corrs = [(dim, corr) for dim, corr in correlations.items() 
                    if abs(corr) > 0.1 and dim in features]

# Weighted sum: dimension value × correlation, normalized
score = sum(dim_value * corr for dim_name, corr in meaningful_corrs)
weight = sum(abs(corr) for _, corr in meaningful_corrs)
predicted = score / weight
```

The dimension-based prediction is a correlation-weighted average of the current dimension values. Dimensions with stronger correlations get more influence. The normalization by `sum(|corr|)` keeps the prediction in a reasonable range.

**Blending the two signals:**
```python
blend_weight = min(0.5, len(meaningful_corrs) * 0.1)
final = (1 - blend_weight) * empirical + blend_weight * predicted
```

The blend weight increases with the number of meaningful correlations:

| Meaningful correlations | Blend weight | Empirical weight | Dimension weight |
|---|---|---|---|
| 1 | 0.10 | 90% | 10% |
| 2 | 0.20 | 80% | 20% |
| 3 | 0.30 | 70% | 30% |
| 4 | 0.40 | 60% | 40% |
| 5+ | 0.50 | 50% | 50% |

This gradual shift means the engine starts by trusting what has worked (empirical) and increasingly trusts structural predictions as more correlations become meaningful. If the correlations are noisy (few pass the |ρ| > 0.1 filter), the prediction stays close to the empirical average. If many strong correlations exist, the prediction becomes a genuine structural forecast.

#### 5.7.5 Worked Example — Day 20 Prediction

On day 20, the graph dimensions are:
```
singleton_ratio = 0.83, modularity = 0.71, cross_cluster_edge_ratio = 0.14
edge_weight_std = 0.12, giant_component_ratio = 0.008, edge_density = 0.0001
modularity_delta = +0.002
```

**WCC prediction:**

Correlations (5 meaningful, all |ρ| > 0.1):
```
singleton_ratio:         ρ = -0.997
modularity:              ρ = -0.76
cross_cluster_edge_ratio: ρ = +0.76
edge_weight_std:         ρ = -0.97
giant_component_ratio:   ρ = (varies, say -0.3)
```

Dimension-based score:
```
= (0.83 × -0.997) + (0.71 × -0.76) + (0.14 × +0.76) + (0.12 × -0.97) + (0.008 × -0.3)
= -0.828 + -0.540 + 0.106 + -0.116 + -0.002
= -1.380

weight = 0.997 + 0.76 + 0.76 + 0.97 + 0.3 = 3.787
predicted = -1.380 / 3.787 = -0.364
```

Empirical average (last 5 WCC F1): ~0.631

Blend (5 meaningful → weight = 0.50):
```
final = 0.50 × 0.631 + 0.50 × (-0.364) = 0.316 + (-0.182) = 0.134
```

Note: the dimension-based prediction can produce negative or out-of-range values because it's a linear combination of correlation × dimension, not a true probability. This is by design — the blend with empirical keeps the final prediction reasonable, and the absolute value matters less than the relative comparison between algorithms.

**Louvain prediction:**

Correlations (3 meaningful):
```
modularity:              ρ = -0.89
cross_cluster_edge_ratio: ρ = +0.89
singleton_ratio:         ρ = +0.29
```

Dimension-based score:
```
= (0.71 × -0.89) + (0.14 × +0.89) + (0.83 × +0.29)
= -0.632 + 0.125 + 0.241
= -0.266

weight = 0.89 + 0.89 + 0.29 = 2.07
predicted = -0.266 / 2.07 = -0.128
```

Empirical average (last 5 Louvain F1): ~0.754

Blend (3 meaningful → weight = 0.30):
```
final = 0.70 × 0.754 + 0.30 × (-0.128) = 0.528 + (-0.038) = 0.490
```

**Selection:**
```
Louvain predicted: 0.490
WCC predicted:     0.134

Louvain > WCC → select Louvain
confidence = min(0.9, 0.6 + |0.490 - 0.134|) = min(0.9, 0.6 + 0.356) = 0.9
```

The engine selects Louvain with 90% confidence. The WCC prediction is dragged down by the catastrophic singleton_ratio correlation (−0.997 × 0.83 = −0.828 dominates the sum). Even with conservative blending, the empirical WCC average (0.631) cannot overcome the structural prediction's penalty.

#### 5.7.6 What the Correlations Mean in Practice

The numerical machinery above — Pearson coefficients, blend weights, prediction formulas — serves a concrete purpose that is best understood by tracing the engine's daily behavior.

**What the engine does every day.** It measures the graph (one measurement is the singleton ratio, currently ~83%). It also records which algorithm ran and what F1 it got. After a few days of trying both algorithms, it has pairs like:

```
Day 0:  singleton_ratio = 0.83,  WCC     → F1 = 0.62
Day 1:  singleton_ratio = 0.83,  Louvain → F1 = 0.74
Day 2:  singleton_ratio = 0.83,  WCC     → F1 = 0.63
Day 3:  singleton_ratio = 0.83,  Louvain → F1 = 0.75
```

By day 15, it has enough pairs to compute the Pearson correlation between singleton_ratio and F1 for each algorithm separately. For WCC, it gets ρ = −0.997.

**What ρ = −0.997 tells the team in plain language:** "When the singleton ratio goes up, WCC's F1 goes down — and this relationship is almost perfectly linear." The more isolated records in the graph, the worse WCC performs.

**What the engine does with this knowledge.** On day 20, it looks at today's singleton ratio (still ~83%), multiplies it by the correlation (0.83 × −0.997 = −0.828), and that large negative term drags WCC's predicted F1 down. Louvain's correlation with singleton ratio is only +0.29, so the same measurement barely affects Louvain's prediction. The engine selects Louvain with high confidence.

**The practical payoff is adaptation.** The engine doesn't just know *that* Louvain is better — it knows *why* and *under what conditions*. If a different dataset had a singleton ratio of 20% instead of 83%, the correlation would predict that WCC might actually be viable. The engine would explore, verify, and potentially switch — automatically, without anyone changing the configuration. Conversely, if the singleton ratio gradually increased over time (e.g., due to data source changes adding many unique records), the engine would detect this through the DimensionTracker, the correlation would produce increasingly negative WCC predictions, and the engine would become even more confident in Louvain.

This transferability is the key difference from the GIM engine, which also selects Louvain but cannot explain why and cannot adapt if conditions change.

#### 5.7.7 Correlation Stability and Limitations

**Stability across thresholds.** The threshold sensitivity experiments (#8–#15) confirm that the learned correlations are remarkably stable. At every person threshold (0.80, 0.85, 0.90, 0.95), the adaptive engine discovers the same correlation structure: singleton_ratio strongly anti-correlated with WCC, modularity negatively correlated with both, edge_weight_std anti-correlated with WCC. This stability confirms that the correlations reflect genuine structural properties of the graph, not threshold-specific artifacts.

**Limitations of Pearson correlation:**

1. **Linearity assumption.** Pearson ρ only captures linear relationships. If the true relationship between a dimension and F1 is nonlinear (e.g., U-shaped), Pearson will underestimate it. The engine partially mitigates this by using multiple dimensions — a nonlinear effect in one dimension may be approximately captured by the linear combination of several dimensions.

2. **Small sample sizes.** With 5–15 observations per algorithm over a 30-day experiment, the correlation estimates have wide confidence intervals. The ρ = −0.997 for singleton_ratio × WCC is statistically strong even at n = 5, but weaker correlations (|ρ| < 0.5) may not be reliable at these sample sizes. The 0.1 threshold filter and the empirical-heavy blend both mitigate this.

3. **Observation independence.** Consecutive days are not independent — day 15's graph dimensions are similar to day 14's because only ~2.3% of records change each day. This serial correlation inflates the apparent number of independent observations. The engine does not adjust for this, so correlation strength may be somewhat overstated for slowly-changing dimensions.

4. **Causal direction.** Correlation does not imply causation. The singleton_ratio × WCC correlation (ρ = −0.997) has a clear causal mechanism (WCC's transitive merging fails with sparse chains), but other correlations may reflect confounding. For example, modularity and edge_density may both be driven by the same underlying factor (how many records arrived that day).

**Why the correlations are still valuable despite limitations.** The prediction formula does not need precise correlations to be useful — it only needs to correctly rank the algorithms (Louvain > WCC or WCC > Louvain). Since the F1 gap between algorithms is large (~12 pp), even noisy correlations with directional accuracy are sufficient. The blend with empirical averages provides a safety net: even if the dimension-based prediction is completely wrong, the final prediction stays close to observed reality.

#### 5.7.8 Algorithm Selection and Explanation

**Step 3 — Select algorithm and explain:**

```python
if louvain_pred >= wcc_pred:
    algorithm = 'louvain'
    confidence = min(0.9, 0.6 + abs(louvain_pred - wcc_pred))
    reason = f'Louvain predicted better ({key_dims})'
```

The `key_dims` string is generated by `_explain_dimensions()` (line 1103), which produces explanations like: `"many singletons (83%); high modularity (0.71); org well-grouped (45%)"`.

**Periodic exploration** (5% rate, lower than Level 2):
```python
if random.random() < EXPLORATION_RATE_L3:  # 0.05
    algorithm = 'wcc' if louvain_pred > wcc_pred else 'louvain'
```
Even at Level 3, the engine occasionally tests the non-preferred algorithm. This is how days 15–18 re-exploration works: the engine re-tests WCC using context-aware predictions, confirms it's still worse, and settles with rising confidence.

### 5.8 Rebuild Detection

The `_check_rebuild()` method (line 1141) uses a multi-factor severity scoring system that considers both subgraphs:

**Person subgraph checks:**

| Check | Threshold | Severity |
|---|---|---|
| F1 declining (slope over 5 days) | slope < −0.03 | +2 |
| F1 slightly declining | slope < −0.01 | +1 |
| Modularity collapsed | < 0.15 | +2 |
| Low modularity | < 0.25 | +1 |
| Rapid modularity decline | delta < −0.1/day | +2 |
| High cluster churn | > 20% records changed cluster | +1 |
| Giant component growing | > 50% of records in one cluster | +1 |

**Organization subgraph checks:**

| Check | Threshold | Severity |
|---|---|---|
| Org F1 declining | slope < −0.03 | +1 (lower weight) |
| Org giant component | > 50% in one group | +1 |
| Org modularity collapsed | < 0.15 (with edges present) | +1 |

**Historical effectiveness check:**
```python
if rebuild_history:
    recent = rebuild_history[-3:]
    helped = sum(1 for r in recent if r['helped'])
    if helped < len(recent) / 2:
        severity -= 1  # Rebuilds haven't been helping
```

If recent rebuilds didn't improve F1 by at least 1%, the severity score is reduced, making future rebuilds less likely.

**Trigger:** `should_rebuild = severity >= 3`

Three severity points are needed. A single issue (even a severe one at +2) is not enough — the system requires multiple converging signals before committing to an expensive rebuild. This is why the adaptive engine triggers 0 rebuilds in all experiments: the graph structure remains healthy, so individual checks contribute 0 severity.

### 5.9 Feedback Loop

The `record_outcome()` method (line 748) closes the feedback loop:

```python
def record_outcome(self, quality, did_rebuild=False):
    # 1. Store in quality_history
    self.quality_history.append({day, timestamp, precision, recall, f1})
    
    # 2. Store for Level 2 (algorithm outcomes)
    self.algorithm_outcomes[self.last_algorithm].append(f1)
    
    # 3. Store for Level 3 (dimension-outcome pairs)
    self.dimension_outcomes.append((self.last_dimensions, self.last_algorithm, f1))
    
    # 4. Record rebuild effectiveness
    if did_rebuild:
        self.rebuild_history.append({
            'day': day, 'f1_before': prev_f1, 'f1_after': f1,
            'delta': f1 - prev_f1, 'helped': f1 > prev_f1 + 0.01
        })
    
    # 5. Update correlations if enough data
    if len(dimension_outcomes) >= MIN_OBSERVATIONS_FOR_CONTEXT:  # 10
        self._update_correlations()
```

Organization outcomes are recorded separately via `record_org_outcome()` (line 793), stored in `org_quality_history` for observability and org-related rebuild checks.

### 5.10 Analysis Export

`get_analysis_export()` (line 1279) exports the complete learning state:

```python
{
    'metadata': {
        'database': 'synthetic',
        'total_days': 30,
        'current_level': 3,
        'version': '3.0-unified',
    },
    'quality_history': [{'day': 1, 'f1': 0.764, ...}, ...],
    'org_quality_history': [{'day': 1, 'f1': 0.862, ...}, ...],
    'algorithm_outcomes': {
        'louvain': [0.752, 0.764, 0.761, ...],
        'wcc': [0.631, 0.628, ...],
    },
    'dimension_history': [
        {'day': 1, 'modularity': 0.71, 'singleton_ratio': 0.83, ...},
        ...
    ],
    'correlations': {
        'louvain': {'modularity': -0.89, 'singleton_ratio': 0.29, ...},
        'wcc': {'modularity': -0.76, 'singleton_ratio': -0.997, ...},
    },
    'rebuild_history': [],
    'summary': {
        'louvain_avg_f1': 0.765,
        'wcc_avg_f1': 0.631,
        'total_rebuilds': 0,
        'helpful_rebuilds': 0,
        'org_final_f1': 0.862,
        'org_avg_f1': 0.862,
    }
}
```

### 5.11 Observed Behavior (30-Day Experiment)

| Phase | Days | Algorithm | Confidence | Key Event |
|---|---|---|---|---|
| Exploration | 0–4 | Louvain × 3, WCC × 2 | 50% | WCC tested on days 3, 6 |
| Outcome-Based | 5–14 | Louvain (10% WCC exploration) | 50–85% | Recognizes Louvain avg 75.15% vs WCC 63.01% |
| Context-Aware (re-exploration) | 15–18 | Mostly Louvain, WCC retested | 40–72% | Correlations computed; re-tests WCC |
| Context-Aware (settled) | 19–29 | Louvain | 72–90% | Confirms via correlations; confidence rises |

**The days 15–18 re-exploration is notable.** When the engine first enters Level 3, it doesn't simply trust its Level 2 conclusion. It re-tests WCC using context-aware predictions (correlations). The 5% exploration rate occasionally selects WCC, the engine observes the poor F1, and the correlations are reinforced. By day 19, the engine is confident at 72%+ and rising, eventually reaching 90%.

**The singleton_ratio correlation (ρ = −0.997) is the key finding.** This near-perfect negative correlation means that as the singleton ratio increases, WCC performance degrades monotonically. With ~83% singletons, WCC is fundamentally inappropriate because its greedy transitive merging creates large incorrect clusters from chains of weak similarity edges that should have been kept separate. Louvain's modularity optimization prevents this by evaluating whether merges actually improve community structure.

**Result:** Person F1 = 76.57%, 0 rebuilds, peak memory 190.4 MB.

---

## 6. Comparative Analysis

### 6.1 Decision Quality

| Criterion | Rule-Based | GIM | Adaptive |
|---|---|---|---|
| Algorithm choice | **Wrong** (WCC via precision heuristic) | Correct (Louvain, hardcoded) | **Correct** (Louvain, learned) |
| Rebuild policy | **Wrong** (26 time-based) | Correct (0, evidence-based) | **Correct** (0, multi-factor) |
| Adaptability | None | None | **Yes** (three levels) |
| Interpretability | Threshold explanations | Impact metrics | **Correlations + explanations** |
| Feedback loop | None | Quality observation only | **Full** (quality → learning) |

### 6.2 Computational Cost

| Metric | Rule-Based | GIM | Adaptive |
|---|---|---|---|
| Person F1 | 76.11% | 76.45% | **76.57%** |
| Peak memory | 251.8 MB | 213.0 MB | **190.4 MB** |
| Rebuilds | 26 | 0 | 0 |
| Decision overhead | ~0 ms | ~50 ms (snapshot + analysis) | ~100 ms (Cypher queries + correlations) |

The adaptive engine has the highest per-decision cost (~100 ms for 25 Cypher queries) but the lowest total cost because it never triggers expensive rebuilds. The rule-based engine has near-zero decision cost but 26 full rebuilds, each taking seconds to minutes.

### 6.3 Learning Capability

The three engines represent a spectrum of learning capability:

**Rule-based — no learning.** The same inputs always produce the same decision. Historical precision is observed but not learned from — it's just checked against a static threshold.

**GIM — observation without adaptation.** Quality observations are stored and used for degradation forecasting, but the algorithm preference (Louvain) is determined by structural analysis, not by outcomes. If the analyzer's initial assessment is wrong, GIM has no mechanism to correct it.

**Adaptive — progressive learning.** The engine starts with no assumptions (exploration), develops empirical preferences (outcome-based), and finally discovers structural explanations for those preferences (context-aware). Each level builds on the previous one's data. The feedback loop enables self-correction: if the data distribution changes and WCC becomes appropriate, the engine will discover this through declining Louvain performance and exploration.

### 6.4 When Each Engine Would Be Appropriate

**Rule-based:** When the data characteristics are well understood, changes are predictable, and the cost of over-rebuilding is acceptable. Suitable for batch processing pipelines where simplicity and predictability are valued over efficiency.

**GIM:** When structural analysis of the graph is sufficient to determine the right approach, and the data distribution is stable. Suitable when the team wants evidence-based decisions without the complexity of learning.

**Adaptive:** When the data distribution is unknown, may change over time, or when the team wants the engine to discover and explain the optimal strategy. Suitable for production systems that need to handle evolving data without manual reconfiguration.

---

## 7. Code Reference

| Class / Function | File | Line | Role |
|---|---|---|---|
| `UpdateDecisionEngine` | `update_decision_engine.py` | 285 | Rule-based engine |
| `SubgraphUpdatePolicy` | `update_decision_engine.py` | 86 | Configuration for rule-based |
| `_compute_decision()` | `update_decision_engine.py` | 451 | Core rule evaluation |
| `_recommend_clustering()` | `update_decision_engine.py` | 398 | Algorithm selection (precision heuristic) |
| `create_default_policies()` | `update_decision_engine.py` | end | Default threshold configuration |
| `GraphImpactAnalyzer` | `graph_impact_analyzer.py` | ~300 | GIM core: snapshots, impact, Pareto |
| `GraphSnapshot` | `graph_impact_analyzer.py` | 76 | Point-in-time graph state |
| `GIMDecisionAdapter` | `gim_decision_adapter.py` | 66 | Interface adapter for GIM |
| `GIMDecisionResult` | `gim_decision_adapter.py` | 30 | Extended result with impact metrics |
| `AdaptiveDecisionEngine` | `adaptive_decision_engine.py` | 633 | Three-level adaptive engine |
| `GraphDimensions` | `adaptive_decision_engine.py` | 76 | 25-dimension graph state |
| `DimensionTracker` | `adaptive_decision_engine.py` | 254 | Neo4j Cypher-based dimension capture |
| `AdaptiveDecisionResult` | `adaptive_decision_engine.py` | 218 | Extended result with learning state |
| `_exploration_decision()` | `adaptive_decision_engine.py` | 881 | Level 1 alternation logic |
| `_outcome_based_decision()` | `adaptive_decision_engine.py` | 905 | Level 2 empirical comparison |
| `_context_aware_decision()` | `adaptive_decision_engine.py` | 975 | Level 3 correlation-based prediction |
| `_predict_f1()` | `adaptive_decision_engine.py` | 1028 | Blended F1 prediction |
| `_update_correlations()` | `adaptive_decision_engine.py` | 1070 | Pearson correlation computation |
| `_check_rebuild()` | `adaptive_decision_engine.py` | 1141 | Multi-factor rebuild detection |
| `record_outcome()` | `adaptive_decision_engine.py` | 748 | Feedback loop entry |
| `get_analysis_export()` | `adaptive_decision_engine.py` | 1279 | Full learning state export |
| `create_decision_engine()` | `adaptive_decision_engine.py` | 1346 | Factory for all three engines |
| `_get_adaptive_decision()` | `experiment_runner_integrated.py` | 704 | Runner ↔ adaptive integration |
| `_get_gim_decision()` | `experiment_runner_integrated.py` | 775 | Runner ↔ GIM integration |
| `_get_rule_based_decision()` | `experiment_runner_integrated.py` | 879 | Runner ↔ rule-based integration |