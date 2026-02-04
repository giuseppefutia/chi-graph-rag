"""
GIM Decision Adapter for MLOps Experiments

Wraps GraphImpactAnalyzer to provide a decision interface compatible
with the existing UpdateDecisionEngine, enabling drop-in replacement
for comparative experiments.

Usage:
    from gim_decision_adapter import GIMDecisionAdapter
    
    adapter = GIMDecisionAdapter(driver, database="synthetic")
    adapter.initialize_baseline()
    
    # Each day, add quality observation and get decision
    adapter.add_quality_observation({'precision': 0.88, 'recall': 0.67, 'f1': 0.76})
    result = adapter.evaluate(subgraph='person', ...)
    
    print(result.update_decision)  # UpdateDecision enum
    print(result.clustering_algorithm)  # 'louvain' or 'wcc'
"""

import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional, Any

logging.basicConfig(level=logging.INFO)


@dataclass
class GIMDecisionResult:
    """
    Result from GIM-based decision engine.
    
    Compatible with DecisionResult from update_decision_engine.py
    """
    
    update_decision: Any  # UpdateDecision enum
    clustering_algorithm: str = "louvain"
    update_reason: str = ""
    clustering_reason: str = ""
    confidence: float = 0.0
    record_delta: int = 0
    
    # GIM-specific fields (for analysis)
    impact_severity: str = "minimal"
    impact_metrics: Dict[str, Any] = field(default_factory=dict)
    degradation_forecast: Dict[str, Any] = field(default_factory=dict)
    algorithm_comparison: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'update_decision': self.update_decision.value if hasattr(self.update_decision, 'value') else str(self.update_decision),
            'clustering_algorithm': self.clustering_algorithm,
            'update_reason': self.update_reason,
            'clustering_reason': self.clustering_reason,
            'confidence': self.confidence,
            'record_delta': self.record_delta,
            'impact_severity': self.impact_severity,
            'impact_metrics': self.impact_metrics,
            'degradation_forecast': self.degradation_forecast,
            'algorithm_comparison': self.algorithm_comparison,
        }


class GIMDecisionAdapter:
    """
    Adapter that wraps GraphImpactAnalyzer to match UpdateDecisionEngine interface.
    
    This enables comparative experiments between rule-based and GIM-based decisions.
    
    Key Features:
    1. Captures graph snapshots before/after updates
    2. Computes impact metrics (GIM)
    3. Forecasts quality degradation
    4. Recommends algorithm based on Pareto analysis
    5. Provides confidence-weighted decisions
    """
    
    def __init__(self, driver, database: str = "neo4j"):
        """
        Initialize GIM adapter.
        
        Args:
            driver: Neo4j driver instance
            database: Database name
        """
        self.driver = driver
        self.database = database
        
        # Import GraphImpactAnalyzer
        try:
            from graph_impact_analyzer import GraphImpactAnalyzer
            self.analyzer = GraphImpactAnalyzer(driver, database)
            logging.info(f"GIMDecisionAdapter initialized for database: {database}")
        except ImportError as e:
            logging.error(f"Could not import GraphImpactAnalyzer: {e}")
            logging.error("Ensure graph_impact_analyzer.py is in your mlops_evaluation directory")
            raise
        
        # State tracking
        self.baseline_snapshot = None
        self.quality_history: List[Dict[str, float]] = []
        self.decision_history: List[Dict[str, Any]] = []
        self.day_count = 0
        
        # Import UpdateDecision enum for compatibility
        try:
            from update_decision_engine import UpdateDecision, ClusteringAlgorithm
            self.UpdateDecision = UpdateDecision
            self.ClusteringAlgorithm = ClusteringAlgorithm
        except ImportError:
            # Fallback if update_decision_engine not available
            from enum import Enum
            class UpdateDecision(Enum):
                SKIP = "skip"
                INCREMENTAL = "incremental"
                PARTIAL_REBUILD = "partial_rebuild"
                FULL_REBUILD = "full_rebuild"
            self.UpdateDecision = UpdateDecision
            self.ClusteringAlgorithm = None
    
    def initialize_baseline(self):
        """
        Capture initial graph state before any updates.
        
        Call this ONCE at the start of the experiment, after initial data load.
        """
        self.baseline_snapshot = self.analyzer.capture_snapshot()
        self.day_count = 0
        
        logging.info(f"GIM: Captured baseline snapshot")
        logging.info(f"  Nodes: {self.baseline_snapshot.total_nodes:,}")
        logging.info(f"  Edges: {self.baseline_snapshot.total_edges:,}")
        logging.info(f"  Person clusters: {self.baseline_snapshot.person_cluster_count:,}")
        logging.info(f"  Org clusters: {self.baseline_snapshot.org_cluster_count:,}")
    
    def add_quality_observation(self, quality: Dict[str, float]):
        """
        Record quality metrics for degradation forecasting.
        
        Call this AFTER each day's evaluation with the quality metrics.
        
        Args:
            quality: Dict with 'precision', 'recall', 'f1' keys
        """
        observation = {
            'timestamp': datetime.now().isoformat(),
            'day': self.day_count,
            **quality
        }
        self.quality_history.append(observation)
        self.analyzer.add_quality_observation(quality)
        
        logging.info(f"GIM: Added quality observation for day {self.day_count}")
        logging.info(f"  F1: {quality.get('f1', 0):.4f}")
    
    def evaluate(
        self,
        subgraph: str,
        current_state: Any,  # ExplainabilitySnapshot (for interface compatibility)
        baseline_state: Any,
        change_metrics: Any,
        historical_precision: float = 0.5
    ) -> GIMDecisionResult:
        """
        Evaluate using GIM-based decision logic.
        
        This is the main entry point, matching UpdateDecisionEngine.evaluate() signature.
        
        Args:
            subgraph: Entity type ('person' or 'organization')
            current_state: ExplainabilitySnapshot (used for compatibility, may be ignored)
            baseline_state: Previous state (used for compatibility)
            change_metrics: DataChangeMetrics (used for record_delta)
            historical_precision: Last known precision
            
        Returns:
            GIMDecisionResult with decision and supporting metrics
        """
        self.day_count += 1
        
        # Handle day 0 specially
        if self.baseline_snapshot is None:
            logging.info("GIM: No baseline snapshot - initializing now")
            self.initialize_baseline()
            return GIMDecisionResult(
                update_decision=self.UpdateDecision.INCREMENTAL,
                clustering_algorithm='louvain',
                update_reason='Day 0 - Initial load (baseline captured)',
                confidence=1.0,
            )
        
        # Get comprehensive GIM recommendation
        try:
            recommendation = self.analyzer.get_update_recommendation(
                baseline=self.baseline_snapshot,
                quality_history=self.quality_history,
                quality_threshold=0.05,  # 5% F1 tolerance for algorithm selection
                prefer_speed=True  # Prefer faster algorithm when quality is comparable
            )
        except Exception as e:
            logging.warning(f"GIM recommendation failed: {e}, using fallback")
            return self._fallback_decision(change_metrics)
        
        # Map GIM strategy to UpdateDecision enum
        update_decision = self._map_strategy(recommendation['update_strategy'])
        
        # Extract metrics
        impact_metrics = recommendation.get('impact_metrics', {})
        degradation = recommendation.get('degradation_forecast', {})
        algorithm_comparison = recommendation.get('algorithm_comparison', {})
        
        # Build result
        result = GIMDecisionResult(
            update_decision=update_decision,
            clustering_algorithm=recommendation.get('clustering_algorithm', 'louvain'),
            update_reason=recommendation.get('reasoning', ''),
            clustering_reason=algorithm_comparison.get('recommendation_reason', ''),
            confidence=recommendation.get('confidence', 0.5),
            record_delta=impact_metrics.get('new_person_records', 0) + impact_metrics.get('new_org_records', 0),
            impact_severity=impact_metrics.get('overall_severity', 'minimal'),
            impact_metrics=impact_metrics,
            degradation_forecast=degradation,
            algorithm_comparison=algorithm_comparison,
        )
        
        # Store decision for analysis
        self.decision_history.append({
            'timestamp': datetime.now().isoformat(),
            'day': self.day_count,
            'subgraph': subgraph,
            'decision': result.to_dict(),
        })
        
        # Update baseline for next comparison
        self.baseline_snapshot = self.analyzer.capture_snapshot()
        
        # Log decision
        logging.info(f"GIM Decision (Day {self.day_count}, {subgraph}):")
        logging.info(f"  Update: {result.update_decision.value}")
        logging.info(f"  Algorithm: {result.clustering_algorithm}")
        logging.info(f"  Confidence: {result.confidence:.1%}")
        logging.info(f"  Impact: {result.impact_severity}")
        logging.info(f"  Reason: {result.update_reason}")
        
        return result
    
    def _map_strategy(self, gim_strategy: str) -> 'UpdateDecision':
        """Map GIM strategy string to UpdateDecision enum."""
        mapping = {
            'skip': self.UpdateDecision.SKIP,
            'incremental_fast': self.UpdateDecision.INCREMENTAL,
            'incremental_careful': self.UpdateDecision.INCREMENTAL,
            'partial_rebuild': self.UpdateDecision.PARTIAL_REBUILD,
            'full_rebuild': self.UpdateDecision.FULL_REBUILD,
        }
        return mapping.get(gim_strategy, self.UpdateDecision.INCREMENTAL)
    
    def _fallback_decision(self, change_metrics: Any) -> GIMDecisionResult:
        """Provide fallback decision if GIM analysis fails."""
        return GIMDecisionResult(
            update_decision=self.UpdateDecision.INCREMENTAL,
            clustering_algorithm='louvain',
            update_reason='GIM fallback - using safe defaults',
            confidence=0.3,
        )
    
    def get_analysis_export(self) -> Dict[str, Any]:
        """
        Export all GIM analysis data for paper/visualization.
        
        Returns:
            Dict with quality history, decision history, and summary stats
        """
        return {
            'quality_history': self.quality_history,
            'decision_history': self.decision_history,
            'total_days': self.day_count,
            'total_decisions': len(self.decision_history),
            'snapshot_count': len(self.analyzer.snapshot_history),
            'impact_count': len(self.analyzer.impact_history),
            'summary': {
                'rebuilds': sum(
                    1 for d in self.decision_history 
                    if d['decision']['update_decision'] in ['full_rebuild', 'partial_rebuild']
                ),
                'skips': sum(
                    1 for d in self.decision_history 
                    if d['decision']['update_decision'] == 'skip'
                ),
                'avg_confidence': (
                    sum(d['decision']['confidence'] for d in self.decision_history) 
                    / len(self.decision_history)
                ) if self.decision_history else 0,
            }
        }
    
    def reset(self):
        """Reset adapter state for a new experiment run."""
        self.baseline_snapshot = None
        self.quality_history = []
        self.decision_history = []
        self.day_count = 0
        
        # Reset analyzer history too
        self.analyzer.snapshot_history = []
        self.analyzer.impact_history = []
        self.analyzer.quality_history = []
        
        logging.info("GIM: Adapter reset for new experiment")


# =============================================================================
# FACTORY FUNCTION
# =============================================================================

def create_decision_engine(
    mode: str,
    driver,
    database: str,
    policies: Optional[Any] = None
):
    """
    Factory function to create the appropriate decision engine.
    
    Args:
        mode: 'rule' for UpdateDecisionEngine, 'gim' for GIMDecisionAdapter
        driver: Neo4j driver
        database: Database name
        policies: Policies for rule-based engine (ignored for GIM)
        
    Returns:
        Decision engine instance
    """
    if mode == 'gim':
        logging.info("Creating GIM-based decision engine")
        return GIMDecisionAdapter(driver, database)
    else:
        logging.info("Creating rule-based decision engine")
        from update_decision_engine import UpdateDecisionEngine, create_default_policies
        if policies is None:
            policies = create_default_policies()
        return UpdateDecisionEngine(policies)


# =============================================================================
# CLI TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("GIM DECISION ADAPTER - TEST")
    print("=" * 60)
    print("\nThis module provides GIMDecisionAdapter for experiments.")
    print("\nUsage in experiment_runner_integrated.py:")
    print("  1. Import: from gim_decision_adapter import GIMDecisionAdapter")
    print("  2. Create: adapter = GIMDecisionAdapter(driver, database)")
    print("  3. Initialize: adapter.initialize_baseline()")
    print("  4. Each day: result = adapter.evaluate(...)")
    print("  5. After eval: adapter.add_quality_observation(quality)")
    print("\nThe adapter matches UpdateDecisionEngine.evaluate() interface,")
    print("enabling drop-in replacement for comparative experiments.")
    print("=" * 60)