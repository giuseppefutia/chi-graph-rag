"""
MLOps Evaluation Framework for Knowledge Graph Research

This package provides tools for evaluating MLOps strategies
for evolving Knowledge Graphs, including:

- Synthetic data generation with ground truth
- Update decision engine with configurable policies  
- Entity resolution evaluation metrics
- 30-day incremental simulation runner

Modules:
    synthetic_data_generator: Generate synthetic data preserving real data statistics
    update_decision_engine: Decide when/how to update graph subgraphs
    evaluation_metrics: Measure entity resolution quality against ground truth
    experiment_runner: Orchestrate 30-day simulation experiments

Example:
    from mlops_evaluation import (
        SyntheticDataGenerator,
        UpdateDecisionEngine,
        EntityResolutionEvaluator,
        ExperimentRunner
    )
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
    SubgraphUpdatePolicy,
    ExplainabilitySnapshot,
    DataChangeMetrics,
    SemanticRole,
    create_default_policies,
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
)

__version__ = "0.1.0"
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
    'SubgraphUpdatePolicy',
    'ExplainabilitySnapshot',
    'DataChangeMetrics',
    'SemanticRole',
    'create_default_policies',
    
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
]
