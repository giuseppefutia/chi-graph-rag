"""
Update Decision Engine for Knowledge Graph MLOps

This module determines when and how to update Knowledge Graph subgraphs
based on profiling metrics, data features, and explainability constraints.

Usage:
    from mlops_evaluation.update_decision_engine import (
        UpdateDecisionEngine, SubgraphUpdatePolicy, UpdateDecision
    )
    
    # Configure policies per subgraph
    policies = {
        'owners': SubgraphUpdatePolicy(
            subgraph_name='owners',
            min_record_delta=50,
            max_staleness_hours=24,
        ),
        'employees': SubgraphUpdatePolicy(
            subgraph_name='employees',
            min_record_delta=100,
            max_staleness_hours=168,
        ),
    }
    
    engine = UpdateDecisionEngine(policies)
    decision = engine.evaluate('owners', current_state, baseline_state, changes)
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Any
import json
import logging

logging.basicConfig(level=logging.INFO)


# =============================================================================
# ENUMS AND CONSTANTS
# =============================================================================

class UpdateDecision(Enum):
    """Possible update decisions."""
    SKIP = "skip"                       # No update needed
    INCREMENTAL = "incremental"         # Process only new/changed records
    PARTIAL_REBUILD = "partial_rebuild" # Rebuild affected subgraph
    FULL_REBUILD = "full_rebuild"       # Rebuild entire graph


class SemanticRole(Enum):
    """Semantic role of a subgraph."""
    ENTITY_SOURCE = "entity_source"           # Creates PersonRecord nodes
    RELATIONSHIP_SOURCE = "relationship_source"  # Creates edges
    DERIVED_STRUCTURE = "derived_structure"   # Computed (clusters, similarity)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class SubgraphUpdatePolicy:
    """Configuration for update decisions per subgraph type."""
    
    subgraph_name: str
    semantic_role: SemanticRole = SemanticRole.ENTITY_SOURCE
    
    # Volume thresholds
    min_record_delta: int = 100           # Skip if fewer changes
    max_record_delta_ratio: float = 0.3   # Full rebuild if >30% change
    
    # Quality thresholds
    max_orphan_ratio: float = 0.05        # Rebuild if >5% orphans
    min_modularity: float = 0.3           # Re-cluster if modularity drops
    
    # Cost thresholds
    max_incremental_time_sec: float = 300  # Switch to batch if incremental exceeds
    max_heap_utilization: float = 0.85     # Defer if heap too high
    
    # Staleness thresholds
    max_staleness_hours: float = 24        # Force update after N hours
    critical_staleness_hours: float = 72   # Alert/force rebuild if exceeded
    
    # Distribution drift thresholds
    max_distribution_drift: float = 0.1    # KL divergence threshold
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'subgraph_name': self.subgraph_name,
            'semantic_role': self.semantic_role.value,
            'min_record_delta': self.min_record_delta,
            'max_record_delta_ratio': self.max_record_delta_ratio,
            'max_orphan_ratio': self.max_orphan_ratio,
            'min_modularity': self.min_modularity,
            'max_staleness_hours': self.max_staleness_hours,
            'critical_staleness_hours': self.critical_staleness_hours,
        }


@dataclass
class ExplainabilitySnapshot:
    """Metrics to quantify KG explainability state."""
    
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Structural explainability
    entity_coverage: float = 0.0         # resolved_entities / total_records
    relationship_density: float = 0.0    # relationships / potential_relationships
    orphan_ratio: float = 0.0            # unresolved_records / total_records
    
    # Resolution coherence
    cluster_modularity: float = 0.0      # from Louvain
    singleton_ratio: float = 0.0         # single-record clusters / total_clusters
    avg_cluster_size: float = 0.0
    
    # Temporal coherence
    subgraph_staleness: Dict[str, float] = field(default_factory=dict)  # hours
    
    # Provenance completeness
    records_with_source: float = 0.0
    resolution_completeness: float = 0.0
    
    def compute_composite_score(self) -> float:
        """Compute composite explainability score (0-1)."""
        return (
            0.4 * self.entity_coverage +
            0.3 * min(1.0, self.cluster_modularity) +
            0.2 * (1.0 - self.orphan_ratio) +
            0.1 * self.resolution_completeness
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp.isoformat(),
            'entity_coverage': round(self.entity_coverage, 4),
            'orphan_ratio': round(self.orphan_ratio, 4),
            'cluster_modularity': round(self.cluster_modularity, 4),
            'singleton_ratio': round(self.singleton_ratio, 4),
            'avg_cluster_size': round(self.avg_cluster_size, 2),
            'subgraph_staleness': self.subgraph_staleness,
            'composite_score': round(self.compute_composite_score(), 4),
        }


@dataclass
class DataChangeMetrics:
    """Metrics about data changes since last update."""
    
    total_records_current: int = 0
    total_records_baseline: int = 0
    record_delta: int = 0
    record_change_rate: float = 0.0      # (new - baseline) / baseline
    
    # Per-attribute changes
    null_rate_changes: Dict[str, float] = field(default_factory=dict)
    distribution_drift: Dict[str, float] = field(default_factory=dict)  # KL divergence
    
    # Structural changes (for derived subgraphs)
    new_edges: int = 0
    deleted_edges: int = 0
    affected_clusters: int = 0
    
    @classmethod
    def compute(cls, current_count: int, baseline_count: int) -> 'DataChangeMetrics':
        delta = current_count - baseline_count
        rate = delta / baseline_count if baseline_count > 0 else 1.0
        
        return cls(
            total_records_current=current_count,
            total_records_baseline=baseline_count,
            record_delta=delta,
            record_change_rate=rate,
        )


@dataclass
class DecisionRecord:
    """Record of an update decision for audit trail."""
    
    timestamp: datetime
    subgraph: str
    decision: UpdateDecision
    decision_reason: str
    
    # Input metrics
    record_delta: int
    staleness_hours: float
    orphan_ratio: float
    modularity: float
    
    # Policy applied
    policy_name: str
    policy_thresholds: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp.isoformat(),
            'subgraph': self.subgraph,
            'decision': self.decision.value,
            'decision_reason': self.decision_reason,
            'record_delta': self.record_delta,
            'staleness_hours': self.staleness_hours,
            'orphan_ratio': self.orphan_ratio,
            'modularity': self.modularity,
            'policy_name': self.policy_name,
        }


# =============================================================================
# UPDATE DECISION ENGINE
# =============================================================================

class UpdateDecisionEngine:
    """
    Orchestrates update decisions across subgraphs.
    
    The engine applies configurable policies to determine:
    - When to skip updates (trivial changes)
    - When to perform incremental updates (small changes)
    - When to rebuild subgraphs (moderate changes)
    - When to rebuild the entire graph (major changes or quality degradation)
    """
    
    def __init__(self, policies: Dict[str, SubgraphUpdatePolicy]):
        """
        Initialize engine with policies per subgraph.
        
        Args:
            policies: Dict mapping subgraph name to its update policy
        """
        self.policies = policies
        self.decision_history: List[DecisionRecord] = []
        
        logging.info(f"UpdateDecisionEngine initialized with {len(policies)} policies")
    
    def evaluate(
        self,
        subgraph: str,
        current_state: ExplainabilitySnapshot,
        baseline_state: Optional[ExplainabilitySnapshot],
        change_metrics: DataChangeMetrics,
    ) -> UpdateDecision:
        """
        Compute update decision for a specific subgraph.
        
        Args:
            subgraph: Name of the subgraph to evaluate
            current_state: Current explainability snapshot
            baseline_state: Previous explainability snapshot (optional)
            change_metrics: Metrics about data changes
            
        Returns:
            UpdateDecision enum value
        """
        if subgraph not in self.policies:
            logging.warning(f"No policy for subgraph '{subgraph}', using defaults")
            policy = SubgraphUpdatePolicy(subgraph_name=subgraph)
        else:
            policy = self.policies[subgraph]
        
        decision, reason = self._compute_decision(
            policy, current_state, baseline_state, change_metrics
        )
        
        # Record decision
        self._record_decision(
            subgraph=subgraph,
            decision=decision,
            reason=reason,
            current_state=current_state,
            change_metrics=change_metrics,
            policy=policy,
        )
        
        logging.info(f"Decision for '{subgraph}': {decision.value} - {reason}")
        return decision
    
    def _compute_decision(
        self,
        policy: SubgraphUpdatePolicy,
        current_state: ExplainabilitySnapshot,
        baseline_state: Optional[ExplainabilitySnapshot],
        changes: DataChangeMetrics,
    ) -> tuple[UpdateDecision, str]:
        """
        Core decision algorithm.
        
        Returns:
            Tuple of (decision, reason_string)
        """
        # Rule 1: Critical staleness -> force full rebuild
        staleness = current_state.subgraph_staleness.get(policy.subgraph_name, 0)
        if staleness > policy.critical_staleness_hours:
            return (
                UpdateDecision.FULL_REBUILD,
                f"Critical staleness exceeded: {staleness:.1f}h > {policy.critical_staleness_hours}h"
            )
        
        # Rule 2: Quality degradation -> full rebuild
        if baseline_state:
            modularity_delta = baseline_state.cluster_modularity - current_state.cluster_modularity
            if modularity_delta > 0.1:
                return (
                    UpdateDecision.FULL_REBUILD,
                    f"Modularity degradation: {modularity_delta:.3f}"
                )
            
            orphan_delta = current_state.orphan_ratio - baseline_state.orphan_ratio
            if orphan_delta > policy.max_orphan_ratio:
                return (
                    UpdateDecision.FULL_REBUILD,
                    f"Orphan ratio increased: {orphan_delta:.3f} > {policy.max_orphan_ratio}"
                )
        
        # Rule 3: Trivial changes -> skip
        if abs(changes.record_delta) < policy.min_record_delta:
            return (
                UpdateDecision.SKIP,
                f"Trivial change: {changes.record_delta} records < {policy.min_record_delta} threshold"
            )
        
        # Rule 4: Major volume change -> full rebuild
        if abs(changes.record_change_rate) > policy.max_record_delta_ratio:
            return (
                UpdateDecision.FULL_REBUILD,
                f"Major volume change: {changes.record_change_rate:.1%} > {policy.max_record_delta_ratio:.1%}"
            )
        
        # Rule 5: Distribution drift -> partial rebuild
        if changes.distribution_drift:
            max_drift = max(changes.distribution_drift.values())
            if max_drift > policy.max_distribution_drift:
                return (
                    UpdateDecision.PARTIAL_REBUILD,
                    f"Distribution drift detected: {max_drift:.3f}"
                )
        
        # Rule 6: Moderate change or staleness -> incremental
        if staleness > policy.max_staleness_hours:
            return (
                UpdateDecision.INCREMENTAL,
                f"Staleness threshold: {staleness:.1f}h > {policy.max_staleness_hours}h"
            )
        
        if abs(changes.record_change_rate) > 0.05:  # 5% change
            return (
                UpdateDecision.INCREMENTAL,
                f"Moderate change: {changes.record_change_rate:.1%}"
            )
        
        # Default: skip
        return (UpdateDecision.SKIP, "No significant changes detected")
    
    def _record_decision(
        self,
        subgraph: str,
        decision: UpdateDecision,
        reason: str,
        current_state: ExplainabilitySnapshot,
        change_metrics: DataChangeMetrics,
        policy: SubgraphUpdatePolicy,
    ):
        """Record decision for audit trail."""
        record = DecisionRecord(
            timestamp=datetime.now(),
            subgraph=subgraph,
            decision=decision,
            decision_reason=reason,
            record_delta=change_metrics.record_delta,
            staleness_hours=current_state.subgraph_staleness.get(subgraph, 0),
            orphan_ratio=current_state.orphan_ratio,
            modularity=current_state.cluster_modularity,
            policy_name=policy.subgraph_name,
            policy_thresholds=policy.to_dict(),
        )
        self.decision_history.append(record)
    
    def get_decision_history(self) -> List[Dict[str, Any]]:
        """Get decision history as list of dicts."""
        return [r.to_dict() for r in self.decision_history]
    
    def save_decision_history(self, filepath: str):
        """Save decision history to JSON."""
        with open(filepath, 'w') as f:
            json.dump(self.get_decision_history(), f, indent=2)
        logging.info(f"Decision history saved to {filepath}")
    
    def get_decision_summary(self) -> Dict[str, Any]:
        """Get summary statistics of decisions made."""
        if not self.decision_history:
            return {'total_decisions': 0}
        
        decision_counts = {}
        for record in self.decision_history:
            d = record.decision.value
            decision_counts[d] = decision_counts.get(d, 0) + 1
        
        return {
            'total_decisions': len(self.decision_history),
            'decision_counts': decision_counts,
            'subgraphs_evaluated': list(set(r.subgraph for r in self.decision_history)),
        }


# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================

def create_default_policies() -> Dict[str, SubgraphUpdatePolicy]:
    """Create default policies for Chicago KG subgraphs."""
    return {
        'owners': SubgraphUpdatePolicy(
            subgraph_name='owners',
            semantic_role=SemanticRole.ENTITY_SOURCE,
            min_record_delta=50,
            max_record_delta_ratio=0.2,
            max_staleness_hours=24,
            critical_staleness_hours=72,
        ),
        'employees': SubgraphUpdatePolicy(
            subgraph_name='employees',
            semantic_role=SemanticRole.ENTITY_SOURCE,
            min_record_delta=100,
            max_record_delta_ratio=0.1,
            max_staleness_hours=168,  # Weekly
            critical_staleness_hours=336,  # Bi-weekly
        ),
        'entity_resolution': SubgraphUpdatePolicy(
            subgraph_name='entity_resolution',
            semantic_role=SemanticRole.DERIVED_STRUCTURE,
            min_record_delta=0,  # Triggered by upstream
            max_staleness_hours=72,
            min_modularity=0.3,
            max_orphan_ratio=0.05,
        ),
    }


# =============================================================================
# MAIN / EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    # Example usage
    policies = create_default_policies()
    engine = UpdateDecisionEngine(policies)
    
    # Simulate current state
    current = ExplainabilitySnapshot(
        entity_coverage=0.85,
        orphan_ratio=0.03,
        cluster_modularity=0.42,
        subgraph_staleness={'owners': 26.0, 'employees': 100.0},
    )
    
    # Simulate baseline
    baseline = ExplainabilitySnapshot(
        entity_coverage=0.84,
        orphan_ratio=0.02,
        cluster_modularity=0.45,
    )
    
    # Simulate changes
    changes = DataChangeMetrics.compute(current_count=330000, baseline_count=326000)
    
    # Get decision
    decision = engine.evaluate('owners', current, baseline, changes)
    print(f"Decision: {decision.value}")
    
    # Print summary
    print("\nDecision Summary:")
    print(json.dumps(engine.get_decision_summary(), indent=2))
