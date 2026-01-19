"""
MLOps Evaluation Framework for Knowledge Graph Research

This package provides tools for evaluating MLOps strategies
for evolving Knowledge Graphs, including:

- Synthetic data generation with ground truth
- Update decision engine with configurable policies  
- Entity resolution evaluation metrics
- 30-day incremental simulation runner
- Clustering algorithm selection (WCC vs Louvain)

Modules:
    synthetic_data_generator: Generate synthetic data preserving real data statistics
    update_decision_engine: Decide when/how to update graph subgraphs
    evaluation_metrics: Measure entity resolution quality against ground truth
    experiment_runner: Orchestrate 30-day simulation experiments

Key Findings (from experiments):
    - WCC: 94% F1 on clean data, 6% F1 on noisy data (fast but aggressive)
    - Louvain: 86% F1 on clean data, 19% F1 on noisy data (slower but robust)
    - Use Louvain for name-based matching, WCC for unique identifier matching

Example:
    from mlops_evaluation import (
        SyntheticDataGenerator,
        UpdateDecisionEngine,
        EntityResolutionEvaluator,
        ExperimentRunner,
        ClusteringAlgorithm,
        create_default_policies,
    )
    
    # Get update decision with clustering recommendation
    engine = UpdateDecisionEngine(create_default_policies())
    result = engine.evaluate(subgraph, current_state, baseline, changes)
    print(f"Use {result.clustering_algorithm.value} clustering")
"""

from .synthetic_data_generator import (
    SyntheticDataGenerator,
    TrueEntity,
    SyntheticRecord,
    NameVariationGenerator,
    sorensen_dice_similarity,
)

from .update_decision_engine import (
    UpdateDecisionEngine,
    UpdateDecision,
    DecisionResult,
    ClusteringAlgorithm,
    SubgraphUpdatePolicy,
    ExplainabilitySnapshot,
    DataChangeMetrics,
    SemanticRole,
    create_default_policies,
    create_high_quality_policies,
    create_fast_policies,
)

from .synthetic_importer import (
    synthetic_importer_factory,
    create_standalone_importer,
)

from .graph_diagnostics import (
    SyntheticDataDiagnostics,
    collect_after_import,
)

from .evaluation_metrics import (
    EntityResolutionEvaluator,
    FullTextSearchEvaluator,
    ExplainabilityMetricsCollector,
    ClusteringMetrics,
    EdgePredictionMetrics,
    SearchComparisonResult,
)

from .experiment_runner import (
    ExperimentRunner,
    ExperimentConfig,
    ExperimentReport,
    DayResult,
    run_both_strategies,
    run_both_clustering_algorithms,
)

__version__ = "0.2.0"  # Updated for clustering algorithm support
__author__ = "MLOps KG Research"

__all__ = [
    # Synthetic data generation
    'SyntheticDataGenerator',
    'TrueEntity', 
    'SyntheticRecord',
    'NameVariationGenerator',
    'sorensen_dice_similarity',
    
    # Synthetic data import
    'synthetic_importer_factory',
    'create_standalone_importer',
    
    # Graph diagnostics (extends your import_profiler.py)
    'SyntheticDataDiagnostics',
    'collect_after_import',
    
    # Decision engine
    'UpdateDecisionEngine',
    'UpdateDecision',
    'DecisionResult',
    'ClusteringAlgorithm',
    'SubgraphUpdatePolicy',
    'ExplainabilitySnapshot',
    'DataChangeMetrics',
    'SemanticRole',
    'create_default_policies',
    'create_high_quality_policies',
    'create_fast_policies',
    
    # Evaluation
    'EntityResolutionEvaluator',
    'FullTextSearchEvaluator',
    'ExplainabilityMetricsCollector',
    'ClusteringMetrics',
    'EdgePredictionMetrics',
    'SearchComparisonResult',
    
    # Experiment
    'ExperimentRunner',
    'ExperimentConfig',
    'ExperimentReport',
    'DayResult',
    'run_both_strategies',
    'run_both_clustering_algorithms',
]
