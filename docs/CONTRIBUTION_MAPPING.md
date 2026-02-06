# FGCS Special Issue — Contribution Mapping
## "MLOps Advancements: Improving Development, Management, and Interpretability in AI and Machine Learning"

---

## 1. Target Venue

**Journal:** Future Generation Computer Systems (FGCS), Elsevier — Q1 in SJR, Impact Factor 8.95 (2024)

**Special Issue:** "MLOps Advancements: Improving Development, Management, and Interpretability in AI and Machine Learning"

**Linked Workshop:** MLOps'25 at ECAI 2025 (Bologna, Italy, October 25–30, 2025). Authors of accepted workshop papers are invited to submit extended versions to the special issue.

**Submission:** Open since January 7, 2026 via Editorial Manager. Article type: VSI: MLOps. Minimum two independent reviewers.

**Review Criteria:** Originality and novelty, research and industrial relevance, technical quality and soundness, clarity of presentation.

---

## 2. Special Issue Topics and Framework Alignment

The FGCS call for papers lists 17 topics. The framework makes primary contributions to 7 of them and secondary contributions to 3 more.

### 2.1 Primary Contributions (Strong, Direct Alignment)

#### Topic 7 — "Application of MLOps principles to Knowledge and Semantic Representation"

**This is the single strongest match.** The entire framework applies MLOps principles — automated pipelines, evaluation feedback loops, adaptive decision-making — to the construction and maintenance of a Knowledge Graph. No existing literature (to our knowledge) addresses MLOps for KG entity resolution with the level of operational rigor presented here.

**What we contribute:**
- A 6-layer MLOps architecture (diagnostics → generation → decision → import → evaluation → profiling) purpose-built for KG entity resolution
- Automated daily pipeline that ingests records, resolves entities (persons and organizations), creates cross-entity relationships, and evaluates quality — all without human intervention
- The concept of "graph dimensions" as the operational analog of "model metrics" in traditional MLOps — measurable structural properties (modularity, singleton ratio, edge density) that guide operational decisions
- Cascading resolution as a KG-specific MLOps pattern: organization resolution feeds into person resolution, creating a dependency chain that must be managed operationally

**Evidence from experiments:** The 16-experiment suite demonstrates that MLOps principles (automated evaluation, feedback loops, adaptive control) produce measurably better outcomes for KG maintenance than static rules: same or better F1, zero unnecessary rebuilds, 24% lower peak memory.

---

#### Topic 6 — "MLOps practices to ensure Interpretability and Explainability in AI systems"

**The adaptive decision engine's learned correlations are a concrete interpretability mechanism for operational decisions.** Unlike traditional XAI (which explains model predictions to end users), this framework explains *operational* decisions to the engineering team: why Louvain was selected over WCC, why a rebuild was or wasn't triggered, and what structural properties of the graph drove those choices.

**What we contribute:**
- **Learned dimension-to-outcome correlations.** The engine computes Pearson correlations between 7 graph dimensions and algorithm F1, producing an interpretable matrix. The singleton_ratio × WCC correlation (ρ = −0.997) tells the team: "WCC fails on this data primarily because of the high singleton ratio." This is not a post-hoc explanation — it is computed online and used to make the next decision.
- **Human-readable decision reasons.** Every decision includes a natural-language explanation: `"Louvain predicted better (many singletons 83%; high modularity 0.71)"`. These reasons are generated from the same dimensions that drove the prediction.
- **Three-level transparency.** The engine reports which level it is operating at (exploration, outcome-based, context-aware), what data it has collected, and how confident it is. A team can inspect the engine's state at any point and understand why it is making the decisions it makes.
- **Exportable analysis.** The `get_analysis_export()` method produces a complete snapshot of the engine's learned state: quality history, dimension history, algorithm outcomes, correlation matrix, rebuild history. This enables offline audit and visualization.

**Evidence from experiments:** The correlation matrix is stable across all 8 threshold experiments (ρ values vary by < 0.03), demonstrating that the interpretability output reflects genuine structural properties, not artifacts of a specific configuration.

---

#### Topic 5 — "ML model monitoring and observability"

**The framework introduces graph-aware monitoring — a specialized form of model monitoring where the "model" is a KG resolution pipeline and the observables are graph structural dimensions.**

**What we contribute:**
- **DimensionTracker** (25 dimensions captured daily via Cypher queries): modularity, singleton ratio, edge density, giant component ratio, cluster churn, edge churn, and their organization-subgraph equivalents. These are the KG analog of drift metrics in traditional ML monitoring.
- **Multi-factor rebuild detection** (8 checks across both subgraphs with severity scoring). The system monitors for quality degradation (F1 trend slope), structural collapse (modularity < 0.15), instability (cluster churn > 20%), and over-merging (giant component > 50%). A rebuild is triggered only when multiple signals converge (severity ≥ 3), avoiding false alarms.
- **Degradation forecasting.** The GIM engine's `DegradationForecast` uses linear regression on F1 history to predict when quality will cross a minimum threshold. This is analogous to concept drift detection in traditional MLOps but applied to graph structure.
- **Dual-subgraph health tracking.** Person and organization subgraphs are monitored independently, with separate quality histories, dimension histories, and rebuild checks. This enables the team to identify which subgraph is degrading and why.

**Evidence from experiments:** In 30-day simulations, the monitoring system correctly identifies that no rebuild is needed (severity stays at 0 across all experiments), while the rule-based engine's staleness timer triggers 26 unnecessary rebuilds.

---

#### Topic 3 — "ML model reproducibility, traceability, and explainability"

**The 16-experiment suite is designed for full reproducibility: fixed seed, same synthetic dataset, same Neo4j instance, controlled configuration changes.**

**What we contribute:**
- **Synthetic data generation with ground truth.** The `IntegratedSyntheticGenerator` creates 5,000 person entities, 1,000 organizations, ~15,000 records with known identity links. Ground truth is built into the data, enabling automated evaluation without manual labeling.
- **Configuration-driven experiments.** Each experiment is fully specified by CLI flags: `--decision-engine`, `--person-threshold`, `--no-cascading`, `--no-contract-signal`, `--seed`. No code changes between experiments.
- **Ablation design.** The 4-experiment ablation group isolates each signal (cascading resolution, contract co-occurrence) using a 2×2 factorial design. Signal contributions are additive and independently measurable.
- **Full traceability.** Every day's decision, algorithm choice, quality metrics, dimension values, and profiler measurements are logged and exportable. The `MetricsStore` provides persistence and historical querying.

**Evidence from experiments:** Organization F1 = 0.8623 is identical across all 8 threshold experiments and both engines, confirming that the experimental isolation is working — threshold changes affect only the person pipeline.

---

#### Topic 2 — "ML pipelines orchestration"

**The framework orchestrates a multi-stage pipeline with dependency management, cross-entity coordination, and adaptive control — applied to KG maintenance rather than traditional model training.**

**What we contribute:**
- **7-step extended import sequence** (per entity type, per day): record import → similarity computation → graph projection → clustering → entity resolution → relationship creation → (for persons) cascading employer resolution. Each step depends on the previous one's output.
- **Cross-entity pipeline ordering.** Organizations are resolved before persons. Person resolution uses organization results (`resolvedEmployerGroup`) for employer-aware matching. This ordering is a KG-specific pipeline pattern.
- **Decision engine as pipeline controller.** The engine sits at the head of the pipeline and determines what the pipeline does each day: which algorithm, whether to rebuild, at what confidence level. This is analogous to a CI/CD controller that decides whether to promote or roll back a deployment.
- **Feedback loop closure.** After the pipeline runs, evaluation metrics are fed back to the decision engine, which updates its model for the next cycle. This creates a closed-loop orchestration pattern: decide → execute → evaluate → learn → decide.

---

#### Topic 9 — "ML-specific architecture design and patterns"

**The framework contributes several KG-specific architectural patterns that generalize beyond this particular dataset.**

**What we contribute:**
- **The three-case employer-aware matching pattern.** Same employer → low threshold (0.60); null employer → configurable threshold (0.80–0.95); different employer → blocked (999.0). This pattern applies to any entity resolution problem where a secondary signal (employer, address, date of birth) provides independent confirmation.
- **The cascading resolution pattern.** Organization resolution → employer group mapping → person threshold adjustment. This pattern applies whenever one entity type's resolution improves another's matching. The key architectural insight is that the pipeline must be ordered by dependency, and the second entity type must dynamically consume the first's output.
- **The adaptive engine's three-level progression pattern.** Exploration → outcome-based → context-aware. This pattern applies to any online learning problem where the system must (a) gather initial data, (b) exploit the best option, and (c) discover structural explanations for performance differences.
- **The multi-factor rebuild detection pattern.** Multiple independent health checks with severity scoring, modulated by historical effectiveness. This pattern avoids both false negatives (single-threshold approaches) and false positives (arbitrary timers).

---

#### Topic 1 — "MLOps Frameworks and Best Practices"

**The framework is itself an MLOps framework for a non-traditional ML workload (KG entity resolution), demonstrating that MLOps principles are applicable beyond model training and serving.**

**What we contribute:**
- **Demonstration that MLOps principles generalize to KG maintenance.** Automated pipelines, quality monitoring, adaptive decision-making, and reproducible experiments are not specific to neural network training — they apply equally to graph-based entity resolution.
- **Evidence that adaptive control outperforms static rules.** The comparison of three decision engines (rule-based, GIM, adaptive) provides empirical evidence for a best practice: operational decisions should be data-driven and adaptive, not hardcoded.
- **Evidence that the precision → WCC heuristic is a harmful pattern.** The rule-based engine's failure (26 unnecessary rebuilds, wrong algorithm) serves as a documented anti-pattern: confusing high precision (conservative threshold) with clean data (WCC-safe structure).

---

### 2.2 Secondary Contributions (Partial Alignment)

#### Topic 4 — "Continuous integration/continuous delivery (CI/CD) practices for ML models"

The framework's daily pipeline cycle (ingest → resolve → evaluate → feedback) is structurally analogous to CI/CD: each day is a "deployment" of an updated KG, evaluated against ground truth, with automatic rollback (rebuild) if quality degrades. The adaptive engine's three-level learning is analogous to canary deployments: exploration (canary), outcome-based (gradual rollout), context-aware (full confidence).

#### Topic 13 — "AutoML applications in MLOps"

The adaptive engine automates hyperparameter selection (algorithm choice) and pipeline configuration (rebuild timing) through online learning. This is a form of AutoML applied to operational decisions rather than model architecture.

#### Topic 11 — "Challenges in applying MLOps to specific domains"

The framework addresses KG entity resolution as a specific domain with unique challenges: pairwise evaluation metrics, cross-entity dependencies, singleton-dominated distributions, and graph-structural observables that differ from traditional ML metrics (accuracy, loss).

---

### 2.3 Non-Aligned Topics

The following special issue topics are not addressed by the framework: LLMOps (Topic 8), Ethics and Accountability (Topic 12), Collaboration and team dynamics (Topic 14), Regulatory and policy aspects (Topic 15), Green AI (Topic 16), Security and data privacy (Topic 17).

---

## 3. Positioning — What Is Novel

### 3.1 The Gap in Existing Literature

MLOps research overwhelmingly focuses on the **model training → deployment → monitoring** lifecycle for supervised ML models (classifiers, regressors, LLMs). The dominant concerns are: data drift detection, model versioning, A/B testing, feature stores, and CI/CD for model artifacts.

**Knowledge Graph maintenance is largely absent from this literature.** KG entity resolution pipelines have their own operational challenges — graph-structural health indicators, cross-entity dependency chains, algorithm selection based on graph topology — but these are not addressed by existing MLOps frameworks (MLflow, Kubeflow, Vertex AI, SageMaker).

### 3.2 What We Contribute That Is New

**Contribution 1 — Graph-aware decision engine.** An adaptive system that learns which clustering algorithm performs better from both outcomes (F1 scores) and graph structure (25 dimensions captured via Cypher queries). No existing work combines online algorithm selection with graph-structural feature learning for KG maintenance.

**Contribution 2 — Graph dimensions as operational observables.** The concept of tracking modularity, singleton ratio, edge density, and cluster churn as operational metrics for a KG pipeline — analogous to accuracy, latency, and throughput in traditional ML monitoring. These dimensions are captured daily, correlated with quality outcomes, and used for both algorithm selection and rebuild detection.

**Contribution 3 — Interpretable operational correlations.** The Pearson correlation matrix (dimension × algorithm → F1) provides a human-readable explanation of why the engine makes its decisions. The singleton_ratio × WCC correlation (ρ = −0.997) is a finding with practical implications: it tells practitioners that WCC is inappropriate for high-singleton graphs, without requiring them to run the full experiment suite on their own data.

**Contribution 4 — Cascading resolution as an MLOps pattern.** The dependency between organization resolution and person resolution (org groups → employer-aware threshold → person matching) is a KG-specific pipeline pattern that has not been formalized in MLOps terms. The experimental suite quantifies its impact (+4.7 pp F1) and validates its interaction with other signals.

**Contribution 5 — Rigorous comparative evaluation of decision strategies.** The three-engine comparison (rule-based, GIM, adaptive) over 16 experiments with controlled ablation provides empirical evidence for which decision strategy works best for KG maintenance — something that has not been systematically studied.

### 3.3 The Narrative Arc

The paper's narrative should follow this arc:

1. **Problem:** KG entity resolution pipelines need operational management (when to rebuild, which algorithm, how to monitor quality), but existing MLOps tools don't address graph-structural concerns.

2. **Solution:** A 6-layer architecture with an adaptive decision engine that learns from both quality outcomes and graph dimensions.

3. **Evaluation:** 16 controlled experiments comparing three decision strategies across 4 thresholds, with full ablation of graph signals.

4. **Findings:** (a) The adaptive engine matches or exceeds static approaches while eliminating unnecessary rebuilds. (b) Graph dimensions (especially singleton ratio) are strong predictors of algorithm performance. (c) The learned correlations are stable across configurations and provide interpretable explanations. (d) Cascading resolution is the most impactful single signal, larger than the entire threshold sweep range.

5. **Implication:** MLOps principles generalize to KG maintenance. Graph-aware monitoring and adaptive control are viable and beneficial for production KG pipelines.

---

## 4. Mapping Framework Components to Paper Sections

A suggested paper structure, mapping framework components to each section:

| Paper Section | Framework Component | Key Evidence |
|---|---|---|
| **1. Introduction** | Problem statement: MLOps for KG maintenance is underexplored | Gap analysis vs existing MLOps literature |
| **2. Related Work** | Position vs: entity resolution surveys, MLOps frameworks, graph monitoring | — |
| **3. Architecture** | 6-layer architecture, 7-step import, cross-entity dependencies | Architecture document |
| **4. Adaptive Decision Engine** | Three-level learning, 25 dimensions, Pearson correlations, rebuild detection | Decision Engines document, Sections 5.4–5.11 |
| **5. Experimental Setup** | Synthetic generator, 16 experiments, 4 groups (ablation, engines, threshold, full-stack) | Experiments and Metrics document, Sections 1–2 |
| **6. Results — Ablation** | Cascading +4.7pp, contract +1.8pp, independent and additive | Experiments #1–#4 |
| **7. Results — Decision Engines** | Rule-based (26 rebuilds, wrong algorithm), GIM (0 rebuilds, correct but rigid), Adaptive (0 rebuilds, learned, interpretable) | Experiments #5–#7 |
| **8. Results — Threshold Sensitivity** | 0.90 optimal, 2.3pp total range, asymmetric tradeoff, recall ceiling | Experiments #8–#15, Threshold Sensitivity document |
| **9. Results — Full-Stack** | Person F1 = 0.7682, Org F1 = 0.8623, 0 rebuilds, cross-entity accuracy = 1.0 | Experiment #16 |
| **10. Interpretability Analysis** | Correlation matrix, worked prediction example, stability across thresholds, limitations | Decision Engines document, Sections 5.7.1–5.7.6 |
| **11. Discussion** | Why graph dimensions matter, when adaptive > static, the recall ceiling, limitations | Threshold Sensitivity document, Section 8 |
| **12. Conclusion** | MLOps for KG is viable; adaptive engine as production recommendation | — |

---

## 5. Key Figures and Tables for the Paper

### 5.1 Architecture Diagram
- The 6-layer stack with data flow arrows
- Cross-entity dependency: Org resolution → Person threshold adjustment

### 5.2 Three-Level Decision Engine Progression
- Timeline diagram: Days 0–5 (exploration, alternating algorithms), Days 5–15 (outcome-based, Louvain dominates), Days 15–18 (re-exploration with correlations), Days 19–29 (settled, rising confidence)
- Y-axis: F1 by algorithm; annotations: level transitions, correlation computation

### 5.3 Ablation Results (2×2 Factorial)
- Table: 4 experiments × {Person F1, Org F1, ΔPerson F1}
- Key visual: cascading drives person improvement, contract drives org improvement, signals are independent

### 5.4 Decision Engine Comparison
- Table: 3 engines × {F1, Rebuilds, Peak Memory, Algorithm Choice}
- Bar chart emphasizing: same F1, dramatically different rebuild counts

### 5.5 Correlation Matrix Heatmap
- 7 dimensions × 2 algorithms
- Color scale: red (strong negative) to blue (strong positive)
- Annotations on singleton_ratio × WCC (−0.997) and edge_weight_std × WCC (−0.97)

### 5.6 Threshold Sensitivity Curve
- X-axis: threshold (0.80, 0.85, 0.90, 0.95)
- Two Y-axes: Precision (rising) and Recall (nearly flat)
- Inflection point annotation at 0.90

### 5.7 Precision-Recall Asymmetry Table
- ΔPrecision vs ΔRecall from 0.90 baseline
- The 20:1 ratio at 0.80

### 5.8 Org F1 Invariance
- Horizontal line at 0.8623 across all 8 threshold experiments
- Demonstrates architectural independence

---

## 6. Framing for FGCS Audience

### 6.1 Why FGCS (Not a KG-Specific Venue)

FGCS targets distributed systems, Big Data infrastructure, and next-generation computing systems. The framework's contribution is not a better entity resolution algorithm — it is an **operational infrastructure** for maintaining a KG in production. The contribution is closer to systems engineering than to NLP or information extraction. Specifically:

- The adaptive decision engine is a **distributed control system** that monitors graph health and adapts pipeline behavior
- The 25-dimension DimensionTracker performs **real-time observability** of a graph database (Neo4j) via Cypher queries
- The feedback loop is a **closed-loop control pattern** applied to a data pipeline
- The experimental suite evaluates **operational efficiency** (rebuilds, memory, time) alongside quality (F1)

### 6.2 Why This Special Issue (Not a General FGCS Submission)

The special issue's scope explicitly includes:
- "Application of MLOps principles to Knowledge and Semantic Representation" — our exact contribution
- "MLOps practices to ensure Interpretability and Explainability" — the correlation-based decision explanations
- "ML model monitoring and observability" — the DimensionTracker and multi-factor rebuild detection
- "ML-specific architecture design and patterns" — the three-case matching, cascading resolution, and adaptive engine patterns

The framework sits at the intersection of MLOps and Knowledge Graphs, which is precisely what the special issue aims to cover under Topic 7.

### 6.3 How to Emphasize Novelty in the Submission

The paper should clearly state, early in the introduction, that:

1. **MLOps for KG maintenance is an open problem.** Existing MLOps frameworks address model training/deployment but not graph-structural operations like entity resolution, similarity computation, and community detection.

2. **Graph dimensions are a new class of operational observables.** Traditional MLOps monitors accuracy, latency, and data drift. This work introduces modularity, singleton ratio, and cross-cluster edge ratio as equally important observables for graph-based systems.

3. **Adaptive algorithm selection for graph operations is new.** Existing work on algorithm selection (AutoML portfolio solvers, meta-learning) focuses on classification/regression. This work applies the same principle to graph clustering algorithms, using graph-structural features as the meta-features.

4. **Interpretable operational decisions are a practical contribution.** The correlation matrix is not just a diagnostic tool — it actively drives algorithm selection and provides human-readable explanations. This bridges the gap between "the system works" and "the team understands why it works."

---

## 7. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| **"Too applied / not enough novelty"** | Emphasize the novel contributions: graph dimensions as observables, adaptive algorithm selection for graph operations, interpretable correlations. Frame as the first systematic application of MLOps to KG entity resolution. |
| **"Synthetic data limits generalizability"** | Acknowledge explicitly. Argue that: (a) synthetic data enables ground-truth evaluation that real data cannot provide; (b) the architecture and patterns generalize beyond this dataset; (c) the stability of correlations across thresholds suggests robustness. Discuss plans for real-data validation. |
| **"Small F1 differences between engines"** | Reframe: the F1 similarity (76.11% vs 76.57%) is the point — the adaptive engine achieves the same quality with zero rebuilds, lower memory, and full interpretability. The contribution is operational, not quality improvement. |
| **"Only two algorithms compared (Louvain vs WCC)"** | Acknowledge. The framework's architecture supports additional algorithms — the adaptive engine's correlation-based prediction generalizes to any number of alternatives. Future work: Label Propagation, Leiden, spectral methods. |
| **"Entity resolution is well-studied"** | Distinguish: the contribution is not a new ER algorithm but an MLOps framework for managing ER in production. The ER algorithm is the workload; the contribution is the operational infrastructure around it. |