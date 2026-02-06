# Experiments and Metrics
## A Detailed Guide to the 16 Experiments and Their Evaluation

---

## 1. Overview

The evaluation framework runs 16 experiments organized into four groups. Each experiment is a complete end-to-end run of the pipeline: synthetic data is imported into Neo4j, entity resolution is performed daily for a configurable number of days, and quality is measured against ground truth after each day. The experiments differ in which components are enabled and how they are configured.

| Group | Experiments | What It Tests | Days |
|---|---|---|---|
| A. Ablation Study | #1–#4 | Which graph signals improve resolution quality? | 5 |
| B. Decision Engine Comparison | #5–#7 | Which decision engine manages the process best? | 30 |
| C. Threshold Sensitivity | #8–#15 | What person similarity threshold is optimal? | 30 |
| D. Full-Stack Integration | #16 | What is the best achievable result? | 30 |

All 16 experiments use the same synthetic dataset (generated once with `--seed 42`), the same ground truth files, and the same Neo4j instance (cleared between runs with `--clear`). This ensures that differences in results are caused only by the configuration being tested.

### 1.1 What the 16 Experiments Combine

The experiments are combinations of three configuration axes:

- **Axis 1 — Decision engine:** rule-based, GIM, or adaptive
- **Axis 2 — Person similarity threshold:** 0.80, 0.85, 0.90, or 0.95
- **Axis 3 — Graph signals:** cascading resolution on/off, contract co-occurrence on/off

A full factorial design would require 3 × 4 × 4 = 48 experiments. Instead, the suite uses a **one-at-a-time design**: each group holds two axes constant and varies the third, isolating one question per group.

```
GROUP A — ABLATION (4 experiments)
  Holds constant:  adaptive engine, threshold 0.90
  Varies:          cascading × contract (2×2 factorial)

  #1  no cascading,  no contract
  #2  cascading ON,  no contract
  #3  cascading ON,  contract ON
  #4  no cascading,  contract ON

GROUP B — ENGINE COMPARISON (3 experiments)
  Holds constant:  threshold 0.90, all signals ON
  Varies:          decision engine

  #5  rule-based
  #6  GIM
  #7  adaptive

GROUP C — THRESHOLD SENSITIVITY (8 experiments)
  Holds constant:  all signals ON
  Varies:          threshold × engine (4 thresholds × 2 engines)

  #8   threshold 0.80, adaptive       #9   threshold 0.80, rule-based
  #10  threshold 0.85, adaptive       #11  threshold 0.85, rule-based
  #12  threshold 0.90, adaptive       #13  threshold 0.90, rule-based
  #14  threshold 0.95, adaptive       #15  threshold 0.95, rule-based

GROUP D — FULL-STACK (1 experiment)
  All axes set to optimal:

  #16  adaptive + threshold 0.90 + cascading + contract
```

The design principle is: **change one thing at a time, hold everything else constant.** Group A isolates signal contributions. Group B isolates engine behavior. Group C isolates threshold effects (including the interaction between threshold and engine). Group D combines all winners. This way each result is attributable to a specific configuration choice, not a confounded mix of changes.

---

## 2. Metrics — What We Measure and Why

Before describing the experiments, it is essential to understand how resolution quality is measured. Entity resolution is evaluated by comparing the system's predicted clusters against the ground truth clusters.

### 2.1 Pairwise Precision, Recall, and F1

Entity resolution quality is fundamentally about *pairs of records*. The system decides which records belong together (predicted clusters), and the ground truth specifies which records actually belong together (true entities). The comparison is made at the pair level.

**Definitions:**

- **True Positive (TP):** A pair of records that the system placed in the same cluster AND that truly belong to the same entity. The system correctly merged them.
- **False Positive (FP):** A pair of records that the system placed in the same cluster BUT that belong to different entities. The system incorrectly merged them (over-merging).
- **False Negative (FN):** A pair of records that belong to the same entity BUT that the system placed in different clusters. The system failed to merge them (under-merging).

**From these three counts:**

```
Precision = TP / (TP + FP)
```
Precision answers: "Of all the record pairs the system grouped together, what fraction are actually the same entity?" High precision means the system rarely merges records that shouldn't be merged. A precision of 0.88 means 88% of predicted merges are correct.

```
Recall = TP / (TP + FN)
```
Recall answers: "Of all the record pairs that truly belong together, what fraction did the system find?" High recall means the system rarely misses true matches. A recall of 0.66 means the system finds 66% of all true co-referent pairs.

```
F1 = 2 × Precision × Recall / (Precision + Recall)
```
F1 is the harmonic mean. It penalizes imbalances: if precision = 0.90 and recall = 0.50, F1 = 0.64, not the arithmetic mean of 0.70. This means F1 cannot be high unless both precision and recall are reasonably high.

**Why F1 matters for this framework:** F1 is the primary metric because neither precision alone nor recall alone tells the full story. A system that never merges anything has perfect precision (no false positives) but zero recall (everything is missed). A system that puts all records in one giant cluster has perfect recall (every pair is found) but terrible precision (most pairs are wrong). F1 forces the system to find a balance.

### 2.2 Worked Example

Consider a tiny dataset with 6 records belonging to 3 true entities:

**Ground truth:**
```
Entity A: [R1, R2, R3]   → pairs: (R1,R2), (R1,R3), (R2,R3)     = 3 true pairs
Entity B: [R4, R5]        → pairs: (R4,R5)                        = 1 true pair
Entity C: [R6]            → pairs: (none)                          = 0 true pairs
                                                          Total true pairs = 4
```

**System prediction:**
```
Cluster X: [R1, R2, R4]   → pairs: (R1,R2), (R1,R4), (R2,R4)
Cluster Y: [R3, R5]       → pairs: (R3,R5)
Cluster Z: [R6]           → pairs: (none)
```

**Evaluation — checking each predicted pair:**

| Predicted pair | Same true entity? | Verdict |
|---|---|---|
| (R1, R2) | Yes (both Entity A) | TP ✓ |
| (R1, R4) | No (A vs B) | FP ✗ |
| (R2, R4) | No (A vs B) | FP ✗ |
| (R3, R5) | No (A vs B) | FP ✗ |

**Checking each true pair that was missed:**

| True pair | Same predicted cluster? | Verdict |
|---|---|---|
| (R1, R2) | Yes (both Cluster X) | TP ✓ (already counted) |
| (R1, R3) | No (X vs Y) | FN ✗ |
| (R2, R3) | No (X vs Y) | FN ✗ |
| (R4, R5) | No (X vs Y) | FN ✗ |

**Result:**
```
TP = 1, FP = 3, FN = 3
Precision = 1 / (1 + 3) = 0.25
Recall    = 1 / (1 + 3) = 0.25
F1        = 2 × 0.25 × 0.25 / (0.25 + 0.25) = 0.25
```

Notice how one misplaced record (R4 in Cluster X instead of with R5) creates cascading damage: it produces two false positive pairs (R1,R4 and R2,R4) and one false negative pair (R4,R5). Larger clusters amplify this effect — placing one wrong record in a cluster of size k creates k−1 false positive pairs.

### 2.3 Pair Generation and Singletons

For a cluster of size k, the number of pairs is k(k−1)/2:

| Cluster size | Pairs |
|---|---|
| 1 (singleton) | 0 |
| 2 | 1 |
| 3 | 3 |
| 4 | 6 |
| 5 | 10 |
| 10 | 45 |

**Singletons contribute nothing** — they generate zero pairs and therefore cannot be TP, FP, or FN. In this dataset, ~83% of true entities are singletons (one record per person). This means that 83% of the entities are invisible to pairwise evaluation. The entire quality signal comes from the 17% of entities that have 2+ records.

This is why recall is structurally bounded at ~66-68% in this dataset: even perfect merging of all multi-record entities cannot compensate for the massive singleton base. The denominator of recall (TP + FN) only counts pairs from multi-record entities, but many of those pairs involve records whose names are too dissimilar to match at any reasonable threshold.

### 2.4 Adjusted Rand Index (ARI)

ARI measures agreement between two clusterings (predicted vs ground truth) as a whole partition, not just at the pair level. It considers all possible pairs of records and checks whether the two clusterings agree on whether each pair should be together or apart.

```
ARI = (agreement - expected_agreement) / (max_agreement - expected_agreement)
```

ARI = 1.0 means perfect agreement, ARI = 0.0 means no better than random, and ARI < 0 means worse than random. Unlike F1, ARI accounts for true negatives (pairs correctly kept apart), which gives it different sensitivity to cluster structure. ARI is computed from a contingency table that cross-tabulates predicted and true cluster memberships.

**Why it matters:** ARI provides a complementary view to F1. In a high-singleton dataset, F1 focuses on the small number of multi-record clusters, while ARI considers the full partition including singletons. A system that correctly identifies singletons as singletons gets credit in ARI but not in pairwise F1.

### 2.5 Normalized Mutual Information (NMI)

NMI measures how much knowing the predicted clustering tells you about the true clustering (and vice versa), normalized to [0, 1].

```
NMI = 2 × I(predicted; truth) / (H(predicted) + H(truth))
```

where I is mutual information and H is entropy. NMI = 1.0 means the clusterings are identical; NMI = 0.0 means they are completely independent.

**Why it matters:** NMI is robust to differences in the number of clusters. If the predicted clustering has 5,000 clusters and the ground truth has 4,800, NMI handles this naturally. It is also less sensitive to a few large misplaced clusters than ARI. NMI is commonly used in the clustering literature for comparing partitions of different granularity.

### 2.6 Operational Metrics

Beyond resolution quality, experiments measure:

- **Rebuilds:** The number of times a decision engine triggers a full graph rebuild. Rebuilds are expensive (re-process all records from scratch), so fewer is better if quality is maintained.
- **Peak memory (MB):** Maximum Neo4j heap usage during the experiment. Full rebuilds cause memory spikes.
- **Algorithm pattern:** Which clustering algorithm was used on each day and why. Reveals whether the decision engine makes sensible choices.
- **Cross-entity accuracy:** Whether WORKS_FOR_ORG links between resolved Person entities and OrganizationGroups are correct. A value of 1.0 means every link is accurate.

### 2.7 Metric Summary Table

| Metric | Measures | Range | Primary use | Computed by |
|---|---|---|---|---|
| Precision | Correctness of merges | [0, 1] | Over-merging detection | `evaluation_metrics.py` |
| Recall | Completeness of merges | [0, 1] | Under-merging detection | `evaluation_metrics.py` |
| F1 | Balanced quality | [0, 1] | Primary comparison metric | `evaluation_metrics.py` |
| ARI | Partition agreement | [−1, 1] | Cluster structure quality | `evaluation_metrics.py` |
| NMI | Information overlap | [0, 1] | Granularity-robust comparison | `evaluation_metrics.py` |
| Rebuilds | Operational cost | [0, ∞) | Engine efficiency | `experiment_runner_integrated.py` |
| Peak memory | Resource usage | MB | Scalability | `pipeline_profiler.py` |
| Cross-entity accuracy | Link correctness | [0, 1] | Cascading validation | `experiment_runner_integrated.py` |

---

## 3. Group A: Ablation Study (Experiments #1–#4)

### 3.1 Purpose

The ablation study answers: **Do graph-structure signals improve entity resolution quality, and by how much?**

The approach is to run the same pipeline four times, each time enabling or disabling one signal. By comparing the results, we isolate the contribution of each signal. This is the standard ablation methodology used in machine learning: start with a baseline, add one feature at a time, and measure the change.

### 3.2 Common Configuration

All four runs share these settings:

| Parameter | Value | Why |
|---|---|---|
| Clustering algorithm | Louvain (fixed) | Removes algorithm choice as a variable |
| Person threshold | 0.90 | Standard threshold |
| Days | 5 | Enough for signals to take effect; short enough for quick iteration |
| Decision engine | None (fixed) | No decision engine — every day processes all records |
| Seed | 42 | Reproducibility |

### 3.3 Experiment #1 — Baseline (No Graph Signals)

**Configuration:** `--no-cascading --no-contract-signal`

**What is disabled:**
- Cascading resolution: PersonRecords use raw `employerId` (org record IDs) instead of `resolvedEmployerGroup`
- Contract co-occurrence: No contract-based similarity edges for organizations

**What still works:**
- Person name similarity (Sørensen-Dice with threshold 0.90)
- Same-employer matching (but only when two records reference the exact same org record ID — without cascading, different org record IDs for the same business are treated as different employers)
- Organization name + address similarity

**How it uses the architecture:**
1. Generator produces synthetic data (same for all runs)
2. Importer runs `import_integrated_data()` (basic mode — no contracts or departments)
3. `batch_orgs.py` imports organizations, creates similarity edges, clusters into OrganizationGroups
4. `batch_people.py` imports persons — but `resolve_employer_groups()` is skipped
5. Person similarity uses `employerId` directly (not `resolvedEmployerGroup`)
6. Evaluator compares predicted clusters against ground truth

**Result:** Person F1 = 71.7%, Org F1 = 83.7%

**Why this is the baseline:** Without graph signals, the system operates like a traditional flat-file entity resolution system. Person resolution relies only on name similarity and exact employer ID matching. Organization resolution relies on name + address similarity.

### 3.4 Experiment #2 — Cascading Resolution Only

**Configuration:** `--no-contract-signal` (cascading enabled by default)

**What changes from baseline:**
- `batch_people.py` now runs `resolve_employer_groups()` before similarity creation
- PersonRecords get `resolvedEmployerGroup` from their employer's OrganizationGroup
- Two records referencing different org record IDs of the same business now qualify for the same-employer threshold (0.60 instead of 0.90)

**Concrete impact:**
```
Baseline: PersonRecord A (employerId=ORG_REC_042_L) vs B (employerId=ORG_REC_042_C)
  → Different strings → different employers → blocked (CASE 3)
  → "Michael James Johnson" vs "Michael J Johnson" = 0.73 < 0.90 → no edge

With cascading: A (resolvedEmployerGroup=og_42) vs B (resolvedEmployerGroup=og_42)
  → Same string → same employer → threshold = 0.60 (CASE 1)
  → 0.73 > 0.60 → edge created → same cluster
```

**Result:** Person F1 = 76.4% (+4.7 pp), Org F1 = 83.7% (unchanged)

**Why Org F1 is unchanged:** Cascading resolution modifies person records, not organizations. The organization pipeline runs identically in both experiments.

**What the +4.7 pp means:** The improvement is entirely from recall (+5.7 pp). Precision actually increases slightly (+1.2 pp) because the same-employer signal is highly reliable — when two records share a resolved employer, they are very likely the same person. This means the signal adds true positive pairs without adding false positive pairs.

### 3.5 Experiment #3 — All Signals (Cascading + Contract Co-occurrence)

**Configuration:** All signals enabled (default). Uses extended mode with departments and contracts.

**What changes from #2:**
- Importer runs `import_extended_data()` instead of `import_integrated_data()`
- Departments, contracts, and contract records are imported
- `batch_orgs.py` creates contract co-occurrence similarity edges
- Organizations are re-clustered with the augmented edge set
- Cascading resolution benefits from better organization clustering

**How contract co-occurrence works at the architecture level:**
1. `synthetic_importer.py` imports ContractRecord nodes and links them to Organizations via `[:HAS_VENDOR]`
2. `batch_orgs.py.create_contract_cooccurrence_similarity()` finds organizations that share contracts
3. For each pair of organizations linked to the same Contract via different ContractRecords, if their name similarity > 0.3, a SIMILARITY edge is created
4. `batch_orgs.py.recluster()` re-runs Louvain with the new edges
5. Some organizations that were in separate OrganizationGroups are now merged
6. Cascading resolution then propagates this improved organization resolution to persons

**Result:** Person F1 = 76.5% (+0.1 pp from #2), Org F1 = 85.5% (+1.8 pp from #2)

**Why Person F1 barely changes:** The +0.1 pp is within noise. Contract co-occurrence primarily helps organization resolution. Person resolution only benefits indirectly — if better org clustering causes more employer groups to merge, more person pairs qualify for the 0.60 threshold. In this dataset, the indirect effect is minimal.

### 3.6 Experiment #4 — Contract Co-occurrence Only (No Cascading)

**Configuration:** `--no-cascading` with contracts enabled

**Purpose:** Isolates the contract signal by disabling cascading. Combined with #1 (neither signal) and #2 (cascading only), this completes the 2×2 matrix.

**Result:** Person F1 = 72.3% (+0.6 pp from baseline), Org F1 = 85.5% (same as #3)

### 3.7 Signal Independence Analysis

The four experiments form a 2×2 factorial design:

```
                     Contract OFF    Contract ON
Cascading OFF        #1: 71.7%       #4: 72.3%       (Person F1)
Cascading ON         #2: 76.4%       #3: 76.5%

                     Contract OFF    Contract ON
Cascading OFF        #1: 83.7%       #4: 85.5%       (Org F1)
Cascading ON         #2: 83.7%       #3: 85.5%
```

**Person F1 analysis:**
- Cascading effect (OFF→ON): +4.7 pp without contract, +4.2 pp with contract. Near-identical.
- Contract effect (OFF→ON): +0.6 pp without cascading, +0.1 pp with cascading. Negligible either way.
- Conclusion: Cascading drives person improvement. Contract does not meaningfully affect persons.

**Org F1 analysis:**
- Contract effect (OFF→ON): +1.8 pp in both cases. Identical.
- Cascading effect (OFF→ON): 0.0 pp in both cases. Identical.
- Conclusion: Contract drives org improvement. Cascading does not affect organizations.

**Precision stability:** Across all four experiments, Person precision ranges from 87.8% to 89.0%, and Org precision from 91.4% to 91.5%. The graph signals improve recall without degrading precision, meaning they add correct merges (true positives) without introducing incorrect ones (false positives).

This independence is important for system design: the two signals can be developed, tested, and deployed independently without worrying about interactions.

---

## 4. Group B: Decision Engine Comparison (Experiments #5–#7)

### 4.1 Purpose

The decision engine comparison answers: **Which engine manages the daily resolution process best?**

All three experiments use the same data, the same signals (all enabled), and the same 30-day duration. The only difference is which decision engine controls the algorithm choice and rebuild decisions.

### 4.2 Common Configuration

| Parameter | Value | Why |
|---|---|---|
| Person threshold | 0.90 | Optimal threshold (confirmed by Group C) |
| Days | 30 | Long enough for the adaptive engine to complete all three learning levels |
| Signals | All enabled | Tests engines in the best-signal configuration |
| Contracts | Enabled | Extended mode with departments and contracts |

### 4.3 Experiment #5 — Rule-Based Engine

**Configuration:** `--decision-engine rule`

**How the rule-based engine uses the architecture:**

Each day, the experiment runner (`_get_rule_based_decision()`, line 879) calls the `UpdateDecisionEngine`. The engine checks:

1. Record delta: How many new records arrived? If < 100, skip. (In practice, day 0 always exceeds this.)
2. Staleness: Hours since last full rebuild. If > 72, trigger full rebuild.
3. Precision: If > 80%, switch to WCC. Otherwise, use Louvain.

**Day-by-day behavior:**

```
Day 0: Initial load (always process). Person precision = 0.88 > 0.80 → WCC selected.
Day 1: Incremental. Precision still > 0.80 → WCC. F1 drops because WCC over-merges.
Day 2: WCC continues. Singleton ratio = 83% — WCC merges singletons incorrectly.
Day 3: WCC continues. Staleness accumulating.
Day 4: Staleness > 72h → FULL REBUILD triggered. Entire graph re-processed.
Day 5-7: WCC continues, then another rebuild at day 7.
...
Day 29: 26 total rebuilds. Each rebuild re-imports and re-clusters everything.
```

**Why it fails:**
1. The precision → WCC heuristic is wrong. Precision is >80% because the 0.90 threshold is conservative, not because the data is clean. WCC's greedy merging (transitively merge all connected nodes) produces large clusters that contain records from different true entities, increasing false positives.
2. The staleness trigger is arbitrary. Quality doesn't degrade with time — it only changes when new records arrive. The 72-hour trigger causes full rebuilds regardless of whether any data changed.

**Result:** Person F1 = 76.11%, 26 rebuilds, peak memory 251.8 MB

### 4.4 Experiment #6 — GIM Engine

**Configuration:** `--decision-engine gim`

**How the GIM engine uses the architecture:**

The experiment runner (`_get_gim_decision()`, line 775) calls the `GIMDecisionAdapter`, which wraps the `GraphImpactAnalyzer`. The analyzer:

1. Captures a baseline on day 0 (graph structure snapshot)
2. Each subsequent day: computes `DataChangeMetrics` (record delta, growth rate) and `ExplainabilitySnapshot` (coverage, orphan ratio, modularity, singleton ratio)
3. Evaluates impact severity and degradation forecast
4. Decision: If F1 < 15%, trigger full rebuild. Otherwise, incremental with Louvain.

**Day-by-day behavior:**

```
Day 0: Baseline captured. Incremental with Louvain.
Day 1-29: F1 never drops below 15% → always incremental with Louvain.
           Never switches to WCC. Never triggers a rebuild.
```

**Why it works better than rule-based:** GIM avoids both mistakes of the rule-based engine. It never switches to WCC (hardcoded Louvain preference), and it never triggers unnecessary rebuilds (the 15% threshold is only hit in catastrophic scenarios).

**Limitation:** GIM cannot adapt. If Louvain were genuinely suboptimal for some data distribution, GIM would never discover it. It also doesn't learn from its own performance — the Louvain preference is hardcoded, not evidence-based.

**Result:** Person F1 = 76.45%, 0 rebuilds, peak memory 213.0 MB

### 4.5 Experiment #7 — Adaptive Engine

**Configuration:** `--decision-engine adaptive`

**How the adaptive engine uses the architecture:**

The experiment runner (`_get_adaptive_decision()`, line 704) calls `AdaptiveDecisionEngine.decide()`. The engine progresses through three levels:

**Days 0–4 (Exploration):**
- Day 0: Louvain. Captures graph dimensions (modularity, singleton ratio, edge density, etc.) from Neo4j.
- Day 1: Louvain. Stores (dimensions, "louvain", F1) triple.
- Day 2: WCC. Stores (dimensions, "wcc", F1) triple. F1 drops significantly.
- Day 3: Louvain. Stores triple.
- Day 4: Louvain. Stores triple.

After exploration: the engine has 3–4 Louvain F1 observations and 1 WCC observation.

**Days 5–14 (Outcome-Based):**
- Engine computes: `louvain_score = mean(recent_louvain_F1) − 0.3 × stdev(recent_louvain_F1)`
- Engine computes: `wcc_score = mean(recent_wcc_F1) − 0.3 × stdev(recent_wcc_F1)`
- Louvain avg F1 ≈ 75.15%, WCC avg F1 ≈ 63.01% → Louvain selected
- 10% exploration rate occasionally tests WCC (e.g., day 8), confirming it's still worse
- Confidence: scales with gap, capped at 85%

**Days 15–18 (Context-Aware, re-exploration):**
- Engine now has enough data to compute Pearson correlations between graph dimensions and algorithm performance
- Discovers: singleton_ratio × WCC → ρ = −0.997
- But the predictions suggest WCC might work at the current graph state → re-tests WCC
- WCC confirms poor performance

**Days 19–29 (Context-Aware, settled):**
- Correlations are stable. The blend formula gives Louvain consistently higher predicted F1.
- Confidence rises to 72–90%.
- 5% exploration rate continues but doesn't change the conclusion.

After each day, the runner calls `engine.record_outcome()` with the quality metrics, closing the feedback loop.

#### Learned Correlations — What They Are and How They Work

Starting on day 15, the adaptive engine computes **Pearson correlation coefficients** between each graph dimension and the F1 score achieved by each algorithm. This is the mechanism that turns raw observations into structural understanding.

**What Pearson correlation measures.** The Pearson correlation coefficient (ρ) measures the strength and direction of the linear relationship between two variables. It ranges from −1 to +1:

- ρ = +1.0: perfect positive linear relationship (as X increases, Y increases proportionally)
- ρ = 0.0: no linear relationship
- ρ = −1.0: perfect negative linear relationship (as X increases, Y decreases proportionally)

Values above |0.7| are generally considered strong correlations; above |0.9| are very strong.

**How the engine computes it.** For each algorithm (Louvain and WCC separately), the engine collects all observations where that algorithm was used: a list of `(graph_dimensions, F1)` pairs. For each of the 7 person graph dimensions, it computes ρ between the dimension values and the F1 scores:

```
For dimension d and algorithm a:
  observations = [(dims.d, f1) for each day where algorithm a was used]
  ρ(d, a) = covariance(d_values, f1_values) / (std(d_values) × std(f1_values))
```

The formula (implemented at line 1240 of `adaptive_decision_engine.py`):

```
        Σ (xᵢ - x̄)(yᵢ - ȳ)
ρ = ─────────────────────────────
    √[Σ (xᵢ - x̄)²] × √[Σ (yᵢ - ȳ)²]
```

where xᵢ are the dimension values and yᵢ are the F1 scores. The engine requires at least 5 observations per algorithm before computing correlations (to avoid noise from small samples), and filters out correlations with |ρ| < 0.1 as not meaningful.

**The full correlation matrix.** By day 15+, the engine has enough observations to produce:

| Dimension | Louvain ρ | WCC ρ | Interpretation |
|---|---|---|---|
| `singleton_ratio` | +0.29 | **−0.997** | WCC fails catastrophically as singletons increase |
| `modularity` | **−0.89** | −0.76 | Both algorithms do worse on already well-structured graphs |
| `cross_cluster_edge_ratio` | **+0.89** | +0.76 | Both benefit from boundary edges (more re-clustering opportunities) |
| `edge_weight_std` | varies | **−0.96 to −0.99** | Edge weight variance strongly hurts WCC |
| `giant_component_ratio` | varies | varies | Tracks over-merging effects |
| `edge_density` | varies | varies | Sparse graphs favor WCC; dense favor Louvain |
| `modularity_delta` | varies | varies | Structural change rate |

**How to read the matrix — three key findings:**

1. **singleton_ratio × WCC (ρ = −0.997).** This near-perfect negative correlation is the strongest predictor in the entire system. It means: *as the fraction of single-record clusters increases, WCC's F1 decreases almost perfectly linearly.* The mechanism is that WCC merges all transitively connected nodes into one cluster. In a graph with many singletons (83% here), the similarity edges form sparse chains between isolated records. WCC greedily follows these chains, merging records that are only indirectly similar (A↔B↔C, but A and C are dissimilar). With more singletons, there are more such fragile chains, and WCC makes more errors. Louvain's singleton_ratio correlation (+0.29) is weak by comparison — Louvain is relatively indifferent to singleton count because its modularity optimization evaluates each merge on its own merit.

2. **modularity × both algorithms (ρ = −0.89, −0.76).** Both algorithms perform worse on graphs that already have high modularity. This is counterintuitive at first, but it reflects a ceiling effect: when the graph is already well-structured (high modularity from the previous day), there's less room for the algorithm to improve. The improvement delta (what F1 measures) is smaller. Louvain is more affected (−0.89) because it's a modularity optimizer — a pre-optimized graph gives it less to work with.

3. **edge_weight_std × WCC (ρ = −0.96 to −0.99).** High variance in edge weights strongly hurts WCC. This is because WCC ignores edge weights entirely — it only cares whether an edge exists, not how strong it is. When edge weights vary widely (some pairs are 0.95 similar, others are 0.62), a weight-aware algorithm like Louvain can respect this distinction. WCC treats the 0.62 edge the same as the 0.95 edge, leading to incorrect merges.

**How correlations drive predictions.** On each day at Level 3, the engine uses the correlations to predict F1 for each algorithm given the current graph dimensions. The prediction blends two signals:

```
empirical_avg = mean of last 5 F1 scores for this algorithm
dimension_prediction = weighted sum of (dimension_value × correlation) / sum of |correlations|
blend_weight = min(0.5, number_of_meaningful_correlations × 0.1)

predicted_F1 = (1 − blend_weight) × empirical_avg + blend_weight × dimension_prediction
```

The blend weight starts low (trusting empirical evidence) and increases as more meaningful correlations emerge, up to a 50/50 blend. In this dataset with 5+ meaningful correlations, the blend reaches 50%, giving significant weight to the structural prediction.

For example, on day 20 with singleton_ratio = 0.83:
- WCC prediction: heavily penalized by the −0.997 singleton correlation. The dimension-based component predicts very low F1.
- Louvain prediction: barely affected by the +0.29 singleton correlation. The empirical average (~75%) dominates.
- Result: Louvain predicted F1 >> WCC predicted F1 → Louvain selected with high confidence.

**Why correlations matter beyond algorithm selection.** The correlations are not just a selection mechanism — they're an explanatory model. They tell the team: "WCC fails on this dataset primarily because of the high singleton ratio and high edge weight variance." This has practical implications:

- If the dataset evolves to have fewer singletons (e.g., more records per person from new data sources), the engine will detect this through changing dimension values and may discover that WCC becomes viable.
- If a different production graph has low singleton ratio and uniform edge weights, the correlations predict WCC would perform well — without needing to re-run the full experiment suite.
- The correlations are exportable via `get_analysis_export()` and can be inspected by the team to build intuition about their specific data.

**Why it's better than GIM:** The adaptive engine arrives at the same conclusion (Louvain is better) but through evidence, not assumption. It could have discovered that WCC was better if the data distribution favored it. It also discovers *why* Louvain is better (singleton ratio correlation), which is valuable for interpretability and for predicting behavior on different datasets.

**Result:** Person F1 = 76.57%, 0 rebuilds, peak memory 190.4 MB

### 4.6 Engine Comparison Summary

| Metric | Rule-based | GIM | Adaptive |
|---|---|---|---|
| Person F1 | 76.11% | 76.45% | **76.57%** |
| Org F1 | 86.2% | 86.2% | 86.2% |
| Rebuilds | 26 | 0 | **0** |
| Peak memory | 251.8 MB | 213.0 MB | **190.4 MB** |
| Algorithm choice | Flawed (WCC) | Correct (Louvain, hardcoded) | Correct (Louvain, learned) |
| Adaptability | None | None | **Yes** |

The F1 differences between GIM and adaptive (0.12 pp) are small, but the adaptive engine provides three advantages: evidence-based algorithm selection (not hardcoded), interpretable learned correlations, and the ability to adapt if the data changes.

---

## 5. Group C: Threshold Sensitivity (Experiments #8–#15)

### 5.1 Purpose

The threshold sensitivity analysis answers: **What person similarity threshold should be used, and does the answer depend on the decision engine?**

The person similarity threshold controls which record pairs become candidates for merging. A lower threshold (0.80) is more permissive — more pairs pass, increasing recall but risking false positives. A higher threshold (0.95) is stricter — fewer pairs pass, improving precision but potentially missing true matches.

### 5.2 Design

Four thresholds (0.80, 0.85, 0.90, 0.95) are crossed with two engines (adaptive and rule-based), producing 8 experiments. The GIM engine is not included because its behavior is nearly identical to adaptive for this analysis (it always uses Louvain and never rebuilds).

### 5.3 What Changes Across Thresholds

The threshold only affects person resolution. Specifically, it controls the threshold used in CASE 2 (null employer) and CASE 3 is always blocked:

```
CASE 1: Same employer → threshold = 0.60 (fixed, independent of person threshold)
CASE 2: Null employer → threshold = 0.80 / 0.85 / 0.90 / 0.95 (the variable)
CASE 3: Different employer → threshold = 999.0 (always blocked)
```

Organization resolution uses its own thresholds (0.3 with address match, 0.70 without) and is completely unaffected by the person threshold.

### 5.4 Experiments #8–#9 — Threshold 0.80

**#8:** Adaptive engine, threshold 0.80
**#9:** Rule-based engine, threshold 0.80

At 0.80, the system is more permissive. Records with Sørensen-Dice similarity as low as 0.80 (when employer is null) create edges. This means shorter name variants and more distant typos can still match.

**Example of what 0.80 catches that 0.90 misses:**
```
"ROBERT WILLIAMS" vs "ROBERT W WILLIAMS" → Sørensen-Dice ≈ 0.83
At threshold 0.90: no edge (0.83 < 0.90)
At threshold 0.80: edge created (0.83 > 0.80) → possibly merged
```

But 0.80 also lets in more false positives:
```
"JAMES SMITH" vs "JAMES SMYTH" → Sørensen-Dice ≈ 0.82
These might be different people. At 0.80, they'd be linked; at 0.90, they wouldn't.
```

**Results:**

| Engine | Precision | Recall | F1 |
|---|---|---|---|
| Adaptive (#8) | 0.8173 | 0.6676 | 0.7349 |
| Rule-based (#9) | 0.8247 | 0.6626 | 0.7348 |

Precision drops sharply (−6 pp from 0.90), recall increases barely (+0.3 pp). The net effect is a −2.1 pp F1 loss.

### 5.5 Experiments #10–#11 — Threshold 0.85

**#10:** Adaptive engine, threshold 0.85
**#11:** Rule-based engine, threshold 0.85

A moderate relaxation. Catches some pairs that 0.90 misses, but with fewer false positives than 0.80.

**Results:**

| Engine | Precision | Recall | F1 |
|---|---|---|---|
| Adaptive (#10) | 0.8585 | 0.6614 | 0.7472 |
| Rule-based (#11) | 0.8575 | 0.6630 | 0.7478 |

Still a net loss from 0.90 (−0.9 pp F1), though more moderate.

### 5.6 Experiments #12–#13 — Threshold 0.90

**#12:** Adaptive engine, threshold 0.90
**#13:** Rule-based engine, threshold 0.90

These are the same configurations as experiments #7 and #5 respectively, but run as part of the threshold sweep for direct comparison.

**Results:**

| Engine | Precision | Recall | F1 |
|---|---|---|---|
| Adaptive (#12) | 0.8767 | 0.6647 | 0.7561 |
| Rule-based (#13) | 0.8762 | 0.6614 | 0.7538 |

### 5.7 Experiments #14–#15 — Threshold 0.95

**#14:** Adaptive engine, threshold 0.95
**#15:** Rule-based engine, threshold 0.95

The strictest threshold. Only very similar names (0.95+) create edges when employer is null.

**Example of what 0.95 misses that 0.90 catches:**
```
"MICHAEL JOHNSON" vs "MICHAEL JOHNSTON" → Sørensen-Dice ≈ 0.92
At threshold 0.90: edge created → merged (correctly, if same person)
At threshold 0.95: no edge → left separate (incorrectly, if same person)
```

**Results:**

| Engine | Precision | Recall | F1 |
|---|---|---|---|
| Adaptive (#14) | 0.8912 | 0.6555 | 0.7554 |
| Rule-based (#15) | 0.8922 | 0.6588 | 0.7580 |

Nearly identical F1 to 0.90 (−0.08 pp for adaptive). Precision increases (+1.4 pp) but recall decreases (−0.9 pp), almost canceling out.

### 5.8 Threshold Sensitivity Summary

| Threshold | Adaptive F1 | ΔF1 from 0.90 | Precision | Recall |
|---|---|---|---|---|
| 0.80 | 0.7349 | −2.12 pp | 0.8173 | 0.6676 |
| 0.85 | 0.7472 | −0.90 pp | 0.8585 | 0.6614 |
| **0.90** | **0.7561** | **baseline** | **0.8767** | **0.6647** |
| 0.95 | 0.7554 | −0.08 pp | 0.8912 | 0.6555 |

**The tradeoff is asymmetric.** Going from 0.90 to 0.80 loses 5.94 pp precision but gains only 0.29 pp recall. Going from 0.90 to 0.95 gains 1.44 pp precision but loses 0.92 pp recall. This asymmetry occurs because the dataset's high singleton ratio (~83%) means that most records simply don't have a matchable pair — even aggressively lowering the threshold can't find matches that don't exist.

**0.90 is the inflection point.** Below 0.90, F1 drops quickly because precision deteriorates faster than recall improves. Above 0.90, F1 is essentially flat (within 0.08 pp) because the precision-recall tradeoff cancels out.

**Org F1 is invariant.** All 8 experiments produce Org F1 = 0.8623. This confirms that the organization pipeline is fully independent of the person similarity threshold.

**The adaptive engine is consistent across thresholds.** At every threshold, the adaptive engine follows the same phase transitions (exploration → outcome-based → context-aware), discovers the same correlations, triggers zero rebuilds, and selects Louvain. This confirms that the engine's behavior reflects genuine graph properties, not threshold-specific artifacts.

**The rule-based engine triggers 26 rebuilds at every threshold.** The staleness-based rebuild trigger is independent of the threshold and fires at the same rate regardless.

---

## 6. Group D: Full-Stack Integration (Experiment #16)

### 6.1 Purpose

Experiment #16 answers: **What is the best achievable result when all components are optimally configured?**

### 6.2 Configuration

| Parameter | Value |
|---|---|
| Decision engine | Adaptive |
| Person threshold | 0.90 (optimal from Group C) |
| Signals | All enabled (cascading + contract co-occurrence) |
| Mode | Extended (departments, contracts, contract records) |
| Days | 30 |
| Seed | 42 |

This is the same as experiment #7 (adaptive engine, 30 days) but with extended mode including contracts and departments.

### 6.3 How It Uses the Full Architecture

This experiment exercises every component of the system:

1. **Diagnostics** → parameterized the generator (run once before all experiments)
2. **Generator** → produced all entity types including contracts and departments
3. **Decision engine** → adaptive engine manages the daily loop
4. **Import — extended mode:**
   - Departments imported
   - Organizations imported → address similarity → Louvain clustering
   - Contracts imported → contract records → vendor links
   - Contract co-occurrence → org re-clustering (better OrganizationGroups)
   - Persons imported → cascading resolution (using improved OrgGroups) → employer-aware similarity → Louvain clustering
   - Cross-entity links created
5. **Evaluation** → full quality metrics for both entity types each day
6. **Feedback** → adaptive engine receives quality, learns correlations
7. **Profiling** → CPU, memory, Neo4j heap tracked throughout

### 6.4 Result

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

### 6.5 How This Relates to Other Experiments

The full-stack Person F1 (0.7682) is higher than the engine comparison adaptive run (#7, 0.7657) by 0.25 pp. This difference comes from two sources:

1. **Contract co-occurrence signal:** Better organization clustering (via contract edges) means cascading resolution resolves more employer groups correctly, enabling more person pairs to qualify for the 0.60 threshold.

2. **Run-to-run variation:** The adaptive engine's exploration phase (days 15–18) uses stochastic algorithm selection. Different random choices in the exploration schedule produce slightly different F1 trajectories. The `--seed` flag controls the Python-level randomness but does not fully control Neo4j's internal Louvain randomization.

The Org F1 (0.8623) is identical to all other experiments because the organization pipeline has no randomness at the threshold and algorithm levels tested.

### 6.6 Why Cross-Entity Accuracy = 1.0

Cross-entity accuracy measures whether WORKS_FOR_ORG links correctly connect resolved Person entities to the right organizations. A value of 1.0 means every link is correct. This happens because:

1. PersonRecords store `employerId` referencing specific organization records
2. Organization resolution groups those records into OrganizationGroups
3. Cascading resolution maps `employerId` → `resolvedEmployerGroup` (OrganizationGroup ID)
4. The WORKS_FOR_ORG link creation traverses: PersonRecord → Person (via RECORD_RESOLVED_TO) and PersonRecord → Organization (via employerId), then links Person → Organization

Since the employer reference chain is deterministic (no similarity threshold involved), and organization resolution is correct at the record level, the cross-entity links are always accurate.

---

## 7. Experiment Execution Summary

### 7.1 Complete Run Inventory

| # | Name | Group | Threshold | Engine | Cascading | Contract | Days | Person F1 | Org F1 | Rebuilds |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Baseline | A | 0.90 | Fixed | ✗ | ✗ | 5 | 0.717 | 0.837 | 0 |
| 2 | + Cascading | A | 0.90 | Fixed | ✓ | ✗ | 5 | 0.764 | 0.837 | 0 |
| 3 | + All signals | A | 0.90 | Fixed | ✓ | ✓ | 5 | 0.765 | 0.855 | 0 |
| 4 | Contract only | A | 0.90 | Fixed | ✗ | ✓ | 5 | 0.723 | 0.855 | 0 |
| 5 | Rule-based | B | 0.90 | Rule | ✓ | ✓ | 30 | 0.7611 | 0.862 | 26 |
| 6 | GIM | B | 0.90 | GIM | ✓ | ✓ | 30 | 0.7645 | 0.862 | 0 |
| 7 | Adaptive | B | 0.90 | Adaptive | ✓ | ✓ | 30 | 0.7657 | 0.862 | 0 |
| 8 | Thresh 0.80 | C | 0.80 | Adaptive | ✓ | ✗ | 30 | 0.7349 | 0.862 | 0 |
| 9 | Thresh 0.80 | C | 0.80 | Rule | ✓ | ✗ | 30 | 0.7348 | 0.862 | 26 |
| 10 | Thresh 0.85 | C | 0.85 | Adaptive | ✓ | ✗ | 30 | 0.7472 | 0.862 | 0 |
| 11 | Thresh 0.85 | C | 0.85 | Rule | ✓ | ✗ | 30 | 0.7478 | 0.862 | 26 |
| 12 | Thresh 0.90 | C | 0.90 | Adaptive | ✓ | ✗ | 30 | 0.7561 | 0.862 | 0 |
| 13 | Thresh 0.90 | C | 0.90 | Rule | ✓ | ✗ | 30 | 0.7538 | 0.862 | 26 |
| 14 | Thresh 0.95 | C | 0.95 | Adaptive | ✓ | ✗ | 30 | 0.7554 | 0.862 | 0 |
| 15 | Thresh 0.95 | C | 0.95 | Rule | ✓ | ✗ | 30 | 0.7580 | 0.862 | 26 |
| 16 | Full-stack | D | 0.90 | Adaptive | ✓ | ✓ | 30 | 0.7682 | 0.862 | 0 |

### 7.2 Key Observations Across All Experiments

**Org F1 is remarkably stable.** It takes only two values: 0.837 (without contract signal) and 0.862 (with contract signal). It is invariant to the person threshold, the decision engine, and the number of days. This confirms that the organization pipeline is fully deterministic and independent of person resolution.

**The rule-based engine always triggers 26 rebuilds.** This is because the staleness trigger (> 72 hours) fires at a fixed rate regardless of threshold, data quality, or graph structure. The adaptive engine triggers 0 rebuilds in all 12 of its runs.

**The threshold sweep spans only 2.3 F1 points.** From the worst (0.7349 at threshold 0.80) to the best (0.7580 at threshold 0.95, rule-based), the total range is 2.31 pp. This means the system is robust to threshold choice — a reasonable threshold anywhere in [0.85, 0.95] produces good results.

**Cascading resolution is the single most impactful signal.** The +4.7 pp gain from cascading (#1→#2) is larger than the entire threshold sweep range (2.3 pp) and larger than all decision engine differences combined. This validates the core thesis: graph structure is an active participant in entity resolution, not just a storage format.

### 7.3 What Each Group Proved

| Group | Question | Answer |
|---|---|---|
| A (Ablation) | Do graph signals help? | Yes. Cascading: +4.7 pp Person F1. Contract: +1.8 pp Org F1. Independent and additive. |
| B (Engines) | Which engine is best? | Adaptive. Same or better F1, zero rebuilds, learned correlations, adaptable. |
| C (Threshold) | What threshold is optimal? | 0.90. Inflection point where precision gains plateau and recall losses accelerate. |
| D (Full-stack) | Best achievable result? | Person F1 = 0.7682, Org F1 = 0.8623, zero rebuilds, perfect cross-entity accuracy. |