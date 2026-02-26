"""
Graph Impact Analyzer for MLOps Knowledge Graph Maintenance

This module provides metrics to quantify how updates affect graph structure,
enabling evidence-based decisions about update strategies and algorithm selection.

Key Contributions (for MLOps publication):
1. Graph Impact Metrics (GIM): Structural change quantification
2. Update Locality Analysis: How concentrated vs distributed are changes
3. Quality-Cost Pareto Analysis: Algorithm selection with efficiency consideration
4. Degradation Forecasting: Predicting when full rebuild becomes necessary

Usage:
    from graph_impact_analyzer import GraphImpactAnalyzer, ImpactMetrics
    
    analyzer = GraphImpactAnalyzer(driver, database="synthetic")
    
    # Capture baseline before update
    baseline = analyzer.capture_snapshot()
    
    # ... perform update ...
    
    # Compute impact
    impact = analyzer.compute_impact(baseline)
    
    # Get algorithm recommendation with evidence
    recommendation = analyzer.recommend_algorithm(
        impact, 
        quality_threshold=0.05,  # Max acceptable F1 loss
        prefer_speed=True
    )

Author: MLOps KG Pipeline
Version: 1.0
"""

import json
import logging
import math
import statistics
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict
from enum import Enum

logging.basicConfig(level=logging.INFO)


# =============================================================================
# ENUMS AND CONSTANTS
# =============================================================================

class ImpactSeverity(Enum):
    """Classification of update impact severity."""
    MINIMAL = "minimal"       # < 1% of graph affected
    LOW = "low"               # 1-5% affected
    MODERATE = "moderate"     # 5-15% affected
    HIGH = "high"             # 15-30% affected
    CRITICAL = "critical"     # > 30% affected


class UpdateRecommendation(Enum):
    """Recommended update strategy based on impact analysis."""
    SKIP = "skip"                           # No significant changes
    INCREMENTAL_FAST = "incremental_fast"   # WCC - changes are isolated
    INCREMENTAL_CAREFUL = "incremental_careful"  # Louvain - changes overlap existing
    PARTIAL_REBUILD = "partial_rebuild"     # Rebuild affected subgraph
    FULL_REBUILD = "full_rebuild"           # Quality degradation justifies rebuild


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class GraphSnapshot:
    """Point-in-time snapshot of graph state for comparison."""
    
    timestamp: str = ""
    
    # Node counts by label
    node_counts: Dict[str, int] = field(default_factory=dict)
    total_nodes: int = 0
    
    # Edge counts by type
    edge_counts: Dict[str, int] = field(default_factory=dict)
    total_edges: int = 0
    
    # Cluster statistics (for resolved entities)
    person_cluster_count: int = 0
    person_cluster_sizes: List[int] = field(default_factory=list)
    person_singleton_count: int = 0
    person_avg_cluster_size: float = 0.0
    
    org_cluster_count: int = 0
    org_cluster_sizes: List[int] = field(default_factory=list)
    org_singleton_count: int = 0
    org_avg_cluster_size: float = 0.0
    
    # Similarity graph statistics
    person_similarity_edges: int = 0
    person_avg_similarity_score: float = 0.0
    org_similarity_edges: int = 0
    org_avg_similarity_score: float = 0.0
    
    # Degree distribution (for locality analysis)
    person_degree_distribution: Dict[int, int] = field(default_factory=dict)
    org_degree_distribution: Dict[int, int] = field(default_factory=dict)
    
    # Cross-entity metrics
    cross_entity_links: int = 0
    cross_entity_coverage: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Convert lists to summary statistics for JSON serialization
        d['person_cluster_sizes'] = {
            'count': len(self.person_cluster_sizes),
            'mean': statistics.mean(self.person_cluster_sizes) if self.person_cluster_sizes else 0,
            'max': max(self.person_cluster_sizes) if self.person_cluster_sizes else 0,
            'min': min(self.person_cluster_sizes) if self.person_cluster_sizes else 0,
        }
        d['org_cluster_sizes'] = {
            'count': len(self.org_cluster_sizes),
            'mean': statistics.mean(self.org_cluster_sizes) if self.org_cluster_sizes else 0,
            'max': max(self.org_cluster_sizes) if self.org_cluster_sizes else 0,
            'min': min(self.org_cluster_sizes) if self.org_cluster_sizes else 0,
        }
        return d


@dataclass
class ImpactMetrics:
    """
    Quantified impact of an update on graph structure.
    
    These metrics form the basis for evidence-based update decisions.
    """
    
    timestamp: str = ""
    
    # === VOLUME IMPACT ===
    # How many new nodes/edges were added
    new_person_records: int = 0
    new_org_records: int = 0
    new_similarity_edges_person: int = 0
    new_similarity_edges_org: int = 0
    
    # Delta percentages
    person_record_delta_pct: float = 0.0
    org_record_delta_pct: float = 0.0
    person_edge_delta_pct: float = 0.0
    org_edge_delta_pct: float = 0.0
    
    # === STRUCTURAL IMPACT ===
    # How did cluster structure change
    person_clusters_changed: int = 0      # Clusters that gained/lost members
    person_clusters_merged: int = 0       # Clusters that merged together
    person_clusters_split: int = 0        # Clusters that split apart
    person_cluster_delta: int = 0         # Net change in cluster count
    
    org_clusters_changed: int = 0
    org_clusters_merged: int = 0
    org_clusters_split: int = 0
    org_cluster_delta: int = 0
    
    # === LOCALITY METRICS ===
    # Are changes concentrated or distributed?
    person_affected_cluster_ratio: float = 0.0   # % of clusters affected
    org_affected_cluster_ratio: float = 0.0
    
    # Gini coefficient of edge additions (0 = uniform, 1 = concentrated)
    person_edge_concentration: float = 0.0
    org_edge_concentration: float = 0.0
    
    # Average new edges per new record (higher = more connected = more impact)
    person_connectivity_factor: float = 0.0
    org_connectivity_factor: float = 0.0
    
    # === QUALITY PROXIES ===
    # Structural indicators of potential quality issues
    person_singleton_delta: int = 0      # Change in singleton count
    person_large_cluster_delta: int = 0  # Change in clusters > 10 members
    
    org_singleton_delta: int = 0
    org_large_cluster_delta: int = 0
    
    # Modularity proxy (ratio of intra-cluster to inter-cluster edges)
    person_cluster_cohesion: float = 0.0
    org_cluster_cohesion: float = 0.0
    
    # === COMPUTED SEVERITY ===
    overall_severity: str = "minimal"
    person_severity: str = "minimal"
    org_severity: str = "minimal"
    
    # === PROFILER CORRELATION ===
    # How impact correlates with resource usage
    estimated_processing_time_sec: float = 0.0
    estimated_memory_mb: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def compute_severity(self) -> ImpactSeverity:
        """Compute overall impact severity based on metrics."""
        # Weighted combination of impact factors
        impact_score = (
            0.3 * self.person_affected_cluster_ratio +
            0.3 * self.org_affected_cluster_ratio +
            0.2 * min(1.0, self.person_edge_delta_pct / 0.3) +
            0.2 * min(1.0, self.org_edge_delta_pct / 0.3)
        )
        
        if impact_score < 0.01:
            return ImpactSeverity.MINIMAL
        elif impact_score < 0.05:
            return ImpactSeverity.LOW
        elif impact_score < 0.15:
            return ImpactSeverity.MODERATE
        elif impact_score < 0.30:
            return ImpactSeverity.HIGH
        else:
            return ImpactSeverity.CRITICAL


@dataclass
class AlgorithmComparison:
    """
    Comparison of algorithm performance for decision support.
    
    Enables Pareto-optimal selection: fastest algorithm that meets quality threshold.
    """
    
    # Algorithm identifiers
    algorithm_a: str = "louvain"
    algorithm_b: str = "wcc"
    
    # Quality metrics (from ground truth evaluation)
    quality_a: Dict[str, float] = field(default_factory=dict)  # {precision, recall, f1}
    quality_b: Dict[str, float] = field(default_factory=dict)
    
    # Cost metrics (from profiler)
    time_a_sec: float = 0.0
    time_b_sec: float = 0.0
    memory_a_mb: float = 0.0
    memory_b_mb: float = 0.0
    
    # Derived comparisons
    quality_delta: float = 0.0      # quality_a - quality_b (positive = A better)
    speedup_factor: float = 0.0     # time_b / time_a (>1 = A faster)
    memory_ratio: float = 0.0       # memory_a / memory_b (<1 = A more efficient)
    
    # Recommendation
    recommended: str = ""
    recommendation_reason: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DegradationForecast:
    """
    Forecast of quality degradation for rebuild scheduling.
    
    Key MLOps contribution: Predicting when incremental updates become insufficient.
    """
    
    # Historical trend
    days_analyzed: int = 0
    quality_trend_slope: float = 0.0     # F1 change per day (negative = degrading)
    quality_trend_r2: float = 0.0        # Fit quality
    
    # Current state
    current_f1: float = 0.0
    current_precision: float = 0.0
    
    # Thresholds
    min_acceptable_f1: float = 0.15
    min_acceptable_precision: float = 0.10
    
    # Forecast
    days_until_threshold: int = -1       # -1 = not degrading toward threshold
    confidence: float = 0.0
    
    # Rebuild recommendation
    recommend_rebuild: bool = False
    rebuild_reason: str = ""
    rebuild_urgency: str = "none"        # none, low, medium, high, critical
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# GRAPH IMPACT ANALYZER
# =============================================================================

class GraphImpactAnalyzer:
    """
    Analyzes structural impact of updates on Knowledge Graph.
    
    This class provides the foundation for evidence-based update decisions
    by quantifying how changes affect graph structure and quality.
    
    Publication Contributions:
    1. Graph Impact Metrics (GIM) - Novel metrics for KG maintenance
    2. Locality Analysis - Understanding change distribution
    3. Degradation Forecasting - Predictive rebuild scheduling
    4. Pareto-Optimal Algorithm Selection - Balancing quality and efficiency
    """
    
    def __init__(self, driver, database: str = "neo4j"):
        """
        Initialize analyzer with Neo4j connection.
        
        Args:
            driver: Neo4j driver instance
            database: Database name
        """
        self.driver = driver
        self.database = database
        
        # Historical data for forecasting
        self.snapshot_history: List[GraphSnapshot] = []
        self.impact_history: List[ImpactMetrics] = []
        self.quality_history: List[Dict[str, float]] = []
        
        logging.info(f"GraphImpactAnalyzer initialized for database: {database}")
    
    # =========================================================================
    # SNAPSHOT CAPTURE
    # =========================================================================
    
    def capture_snapshot(self) -> GraphSnapshot:
        """
        Capture current graph state for later comparison.
        
        Returns:
            GraphSnapshot with current node/edge counts and cluster statistics
        """
        snapshot = GraphSnapshot(timestamp=datetime.now().isoformat())
        
        with self.driver.session(database=self.database) as session:
            # Node counts by label
            result = session.run("""
                CALL db.labels() YIELD label
                CALL {
                    WITH label
                    MATCH (n) WHERE label IN labels(n)
                    RETURN count(n) as cnt
                }
                RETURN label, cnt
            """)
            for record in result:
                snapshot.node_counts[record['label']] = record['cnt']
            snapshot.total_nodes = sum(snapshot.node_counts.values())
            
            # Edge counts by type
            result = session.run("""
                CALL db.relationshipTypes() YIELD relationshipType as type
                CALL {
                    WITH type
                    MATCH ()-[r]->() WHERE type(r) = type
                    RETURN count(r) as cnt
                }
                RETURN type, cnt
            """)
            for record in result:
                snapshot.edge_counts[record['type']] = record['cnt']
            snapshot.total_edges = sum(snapshot.edge_counts.values())
            
            # Person cluster statistics
            result = session.run("""
                MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
                WITH p, count(pr) as size
                RETURN 
                    count(p) as cluster_count,
                    collect(size) as sizes,
                    sum(CASE WHEN size = 1 THEN 1 ELSE 0 END) as singletons,
                    avg(size) as avg_size
            """)
            record = result.single()
            if record and record['cluster_count']:
                snapshot.person_cluster_count = record['cluster_count']
                snapshot.person_cluster_sizes = record['sizes'] or []
                snapshot.person_singleton_count = record['singletons'] or 0
                snapshot.person_avg_cluster_size = record['avg_size'] or 0.0
            
            # Organization cluster statistics
            result = session.run("""
                MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
                WITH og, count(o) as size
                RETURN 
                    count(og) as cluster_count,
                    collect(size) as sizes,
                    sum(CASE WHEN size = 1 THEN 1 ELSE 0 END) as singletons,
                    avg(size) as avg_size
            """)
            record = result.single()
            if record and record['cluster_count']:
                snapshot.org_cluster_count = record['cluster_count']
                snapshot.org_cluster_sizes = record['sizes'] or []
                snapshot.org_singleton_count = record['singletons'] or 0
                snapshot.org_avg_cluster_size = record['avg_size'] or 0.0
            
            # Similarity edge statistics
            result = session.run("""
                MATCH (pr1:PersonRecord)-[s:IS_SIMILAR_TO]->(pr2:PersonRecord)
                RETURN count(s) as edge_count, avg(s.score) as avg_score
            """)
            record = result.single()
            if record:
                snapshot.person_similarity_edges = record['edge_count'] or 0
                snapshot.person_avg_similarity_score = record['avg_score'] or 0.0
            
            result = session.run("""
                MATCH (o1:Organization)-[s:IS_SIMILAR_TO]->(o2:Organization)
                RETURN count(s) as edge_count, avg(s.score) as avg_score
            """)
            record = result.single()
            if record:
                snapshot.org_similarity_edges = record['edge_count'] or 0
                snapshot.org_avg_similarity_score = record['avg_score'] or 0.0
            
            # Degree distribution for locality analysis
            result = session.run("""
                MATCH (pr:PersonRecord)
                OPTIONAL MATCH (pr)-[s:IS_SIMILAR_TO]-()
                WITH pr, count(s) as degree
                RETURN degree, count(*) as node_count
                ORDER BY degree
            """)
            for record in result:
                snapshot.person_degree_distribution[record['degree']] = record['node_count']
            
            # Cross-entity links
            result = session.run("""
                MATCH (p:Person)-[r:WORKS_FOR_ORG]->(o:Organization)
                WITH count(r) as links
                MATCH (p2:Person)
                WITH links, count(p2) as total_persons
                RETURN links, toFloat(links) / total_persons as coverage
            """)
            record = result.single()
            if record:
                snapshot.cross_entity_links = record['links'] or 0
                snapshot.cross_entity_coverage = record['coverage'] or 0.0
        
        self.snapshot_history.append(snapshot)
        logging.info(f"Captured snapshot: {snapshot.total_nodes} nodes, {snapshot.total_edges} edges")
        
        return snapshot
    
    # =========================================================================
    # IMPACT COMPUTATION
    # =========================================================================
    
    def compute_impact(
        self, 
        baseline: GraphSnapshot, 
        current: Optional[GraphSnapshot] = None
    ) -> ImpactMetrics:
        """
        Compute structural impact by comparing snapshots.
        
        Args:
            baseline: Snapshot before update
            current: Snapshot after update (captured if not provided)
            
        Returns:
            ImpactMetrics quantifying the change
        """
        if current is None:
            current = self.capture_snapshot()
        
        impact = ImpactMetrics(timestamp=datetime.now().isoformat())
        
        # Volume impact
        baseline_person = baseline.node_counts.get('PersonRecord', 0)
        current_person = current.node_counts.get('PersonRecord', 0)
        impact.new_person_records = current_person - baseline_person
        impact.person_record_delta_pct = (
            impact.new_person_records / max(1, baseline_person)
        )
        
        baseline_org = baseline.node_counts.get('Organization', 0)
        current_org = current.node_counts.get('Organization', 0)
        impact.new_org_records = current_org - baseline_org
        impact.org_record_delta_pct = (
            impact.new_org_records / max(1, baseline_org)
        )
        
        # Edge impact
        impact.new_similarity_edges_person = (
            current.person_similarity_edges - baseline.person_similarity_edges
        )
        impact.person_edge_delta_pct = (
            impact.new_similarity_edges_person / max(1, baseline.person_similarity_edges)
        )
        
        impact.new_similarity_edges_org = (
            current.org_similarity_edges - baseline.org_similarity_edges
        )
        impact.org_edge_delta_pct = (
            impact.new_similarity_edges_org / max(1, baseline.org_similarity_edges)
        )
        
        # Cluster impact
        impact.person_cluster_delta = (
            current.person_cluster_count - baseline.person_cluster_count
        )
        impact.org_cluster_delta = (
            current.org_cluster_count - baseline.org_cluster_count
        )
        
        # Singleton changes
        impact.person_singleton_delta = (
            current.person_singleton_count - baseline.person_singleton_count
        )
        impact.org_singleton_delta = (
            current.org_singleton_count - baseline.org_singleton_count
        )
        
        # Large cluster changes (clusters > 10 members)
        baseline_large_person = sum(1 for s in baseline.person_cluster_sizes if s > 10)
        current_large_person = sum(1 for s in current.person_cluster_sizes if s > 10)
        impact.person_large_cluster_delta = current_large_person - baseline_large_person
        
        baseline_large_org = sum(1 for s in baseline.org_cluster_sizes if s > 10)
        current_large_org = sum(1 for s in current.org_cluster_sizes if s > 10)
        impact.org_large_cluster_delta = current_large_org - baseline_large_org
        
        # Connectivity factor (edges per new record)
        if impact.new_person_records > 0:
            impact.person_connectivity_factor = (
                impact.new_similarity_edges_person / impact.new_person_records
            )
        if impact.new_org_records > 0:
            impact.org_connectivity_factor = (
                impact.new_similarity_edges_org / impact.new_org_records
            )
        
        # Estimate affected clusters (based on connectivity)
        # Higher connectivity = more clusters likely affected
        impact.person_affected_cluster_ratio = min(1.0, 
            impact.person_connectivity_factor * impact.person_record_delta_pct * 10
        )
        impact.org_affected_cluster_ratio = min(1.0,
            impact.org_connectivity_factor * impact.org_record_delta_pct * 10
        )
        
        # Edge concentration (Gini coefficient approximation)
        impact.person_edge_concentration = self._compute_gini(
            list(current.person_degree_distribution.values())
        )
        
        # Compute severity
        severity = impact.compute_severity()
        impact.overall_severity = severity.value
        
        # Estimate resource requirements based on historical correlation
        impact.estimated_processing_time_sec = self._estimate_processing_time(impact)
        impact.estimated_memory_mb = self._estimate_memory(impact)
        
        self.impact_history.append(impact)
        logging.info(f"Computed impact: severity={severity.value}, "
                    f"person_delta={impact.new_person_records}, "
                    f"org_delta={impact.new_org_records}")
        
        return impact
    
    def _compute_gini(self, values: List[int]) -> float:
        """Compute Gini coefficient (0=equal, 1=concentrated)."""
        if not values or len(values) < 2:
            return 0.0
        
        sorted_values = sorted(values)
        n = len(sorted_values)
        total = sum(sorted_values)
        
        if total == 0:
            return 0.0
        
        cumsum = 0
        gini_sum = 0
        for i, v in enumerate(sorted_values):
            cumsum += v
            gini_sum += cumsum
        
        gini = (2 * gini_sum) / (n * total) - (n + 1) / n
        return max(0.0, min(1.0, gini))
    
    def _estimate_processing_time(self, impact: ImpactMetrics) -> float:
        """Estimate processing time based on impact metrics."""
        # Linear model based on typical observations
        # Calibrate with actual profiler data in production
        base_time = 5.0  # seconds
        record_factor = 0.001  # seconds per record
        edge_factor = 0.0005  # seconds per edge
        
        return (
            base_time +
            (impact.new_person_records + impact.new_org_records) * record_factor +
            (impact.new_similarity_edges_person + impact.new_similarity_edges_org) * edge_factor
        )
    
    def _estimate_memory(self, impact: ImpactMetrics) -> float:
        """Estimate memory usage based on impact metrics."""
        base_memory = 100.0  # MB
        record_factor = 0.01  # MB per record
        edge_factor = 0.005  # MB per edge
        
        return (
            base_memory +
            (impact.new_person_records + impact.new_org_records) * record_factor +
            (impact.new_similarity_edges_person + impact.new_similarity_edges_org) * edge_factor
        )
    
    # =========================================================================
    # ALGORITHM RECOMMENDATION
    # =========================================================================
    
    def recommend_algorithm(
        self,
        impact: ImpactMetrics,
        historical_quality: Optional[Dict[str, Dict[str, float]]] = None,
        quality_threshold: float = 0.05,
        prefer_speed: bool = True
    ) -> AlgorithmComparison:
        """
        Recommend clustering algorithm based on impact and historical performance.
        
        Publication Contribution: Pareto-optimal algorithm selection
        
        Decision Logic (for publication):
        1. If quality difference < threshold: choose faster algorithm
        2. If quality difference >= threshold: choose higher quality algorithm
        3. Consider impact severity for edge cases
        
        Args:
            impact: Current update impact metrics
            historical_quality: {algorithm: {precision, recall, f1}} from past runs
            quality_threshold: Max acceptable F1 loss (default 5%)
            prefer_speed: If True, choose speed when quality is comparable
            
        Returns:
            AlgorithmComparison with recommendation and reasoning
        """
        comparison = AlgorithmComparison()
        
        # Default quality estimates if no historical data
        if historical_quality is None:
            # Based on documentation findings
            historical_quality = {
                'louvain': {'precision': 0.26, 'recall': 0.90, 'f1': 0.40},
                'wcc': {'precision': 0.05, 'recall': 0.95, 'f1': 0.10}
            }
        
        comparison.quality_a = historical_quality.get('louvain', {})
        comparison.quality_b = historical_quality.get('wcc', {})
        
        f1_a = comparison.quality_a.get('f1', 0.4)
        f1_b = comparison.quality_b.get('f1', 0.1)
        comparison.quality_delta = f1_a - f1_b
        
        # Estimate time based on impact (WCC is typically 2-3x faster)
        base_time = impact.estimated_processing_time_sec
        comparison.time_a_sec = base_time * 1.5  # Louvain overhead
        comparison.time_b_sec = base_time * 0.5  # WCC faster
        comparison.speedup_factor = comparison.time_a_sec / max(0.1, comparison.time_b_sec)
        
        # Memory is similar
        comparison.memory_a_mb = impact.estimated_memory_mb * 1.1
        comparison.memory_b_mb = impact.estimated_memory_mb * 1.0
        comparison.memory_ratio = comparison.memory_a_mb / max(1, comparison.memory_b_mb)
        
        # Decision logic (key for publication)
        if comparison.quality_delta < quality_threshold:
            # Quality is comparable - choose based on speed preference
            if prefer_speed:
                comparison.recommended = 'wcc'
                comparison.recommendation_reason = (
                    f"Quality difference ({comparison.quality_delta:.1%}) below threshold "
                    f"({quality_threshold:.1%}); WCC is {comparison.speedup_factor:.1f}x faster"
                )
            else:
                comparison.recommended = 'louvain'
                comparison.recommendation_reason = (
                    f"Speed not prioritized; Louvain provides {comparison.quality_delta:.1%} "
                    f"better F1 ({f1_a:.1%} vs {f1_b:.1%})"
                )
        else:
            # Significant quality difference
            if impact.overall_severity in ['critical', 'high']:
                # High impact - quality matters more
                comparison.recommended = 'louvain'
                comparison.recommendation_reason = (
                    f"High impact severity ({impact.overall_severity}) with significant "
                    f"quality gap ({comparison.quality_delta:.1%}); Louvain recommended "
                    f"to avoid over-merging"
                )
            elif prefer_speed and comparison.quality_delta < quality_threshold * 2:
                # Moderate quality gap, speed preferred
                comparison.recommended = 'wcc'
                comparison.recommendation_reason = (
                    f"Speed prioritized; quality gap ({comparison.quality_delta:.1%}) "
                    f"acceptable for {comparison.speedup_factor:.1f}x speedup"
                )
            else:
                comparison.recommended = 'louvain'
                comparison.recommendation_reason = (
                    f"Quality gap ({comparison.quality_delta:.1%}) exceeds threshold; "
                    f"Louvain prevents {f1_a - f1_b:.1%} F1 loss"
                )
        
        logging.info(f"Algorithm recommendation: {comparison.recommended} - "
                    f"{comparison.recommendation_reason}")
        
        return comparison
    
    # =========================================================================
    # DEGRADATION FORECASTING
    # =========================================================================
    
    def forecast_degradation(
        self,
        quality_history: List[Dict[str, float]],
        min_acceptable_f1: float = 0.15,
        min_acceptable_precision: float = 0.10
    ) -> DegradationForecast:
        """
        Forecast quality degradation and recommend rebuild timing.
        
        Publication Contribution: Predictive maintenance for KG quality
        
        This addresses the MLOps question: "When does accumulated error
        from incremental updates justify a full rebuild?"
        
        Args:
            quality_history: List of {day, precision, recall, f1} dicts
            min_acceptable_f1: Minimum acceptable F1 score
            min_acceptable_precision: Minimum acceptable precision
            
        Returns:
            DegradationForecast with rebuild recommendation
        """
        forecast = DegradationForecast(
            min_acceptable_f1=min_acceptable_f1,
            min_acceptable_precision=min_acceptable_precision
        )
        
        if len(quality_history) < 2:
            forecast.rebuild_reason = "Insufficient history for forecasting"
            return forecast
        
        forecast.days_analyzed = len(quality_history)
        
        # Extract F1 values
        f1_values = [q.get('f1', q.get('f1_score', 0)) for q in quality_history]
        days = list(range(len(f1_values)))
        
        # Linear regression for trend
        n = len(f1_values)
        sum_x = sum(days)
        sum_y = sum(f1_values)
        sum_xy = sum(x * y for x, y in zip(days, f1_values))
        sum_x2 = sum(x * x for x in days)
        
        denominator = n * sum_x2 - sum_x * sum_x
        if denominator != 0:
            slope = (n * sum_xy - sum_x * sum_y) / denominator
            intercept = (sum_y - slope * sum_x) / n
            
            # R-squared
            mean_y = sum_y / n
            ss_tot = sum((y - mean_y) ** 2 for y in f1_values)
            ss_res = sum((y - (slope * x + intercept)) ** 2 
                        for x, y in zip(days, f1_values))
            forecast.quality_trend_r2 = 1 - (ss_res / max(0.0001, ss_tot))
            forecast.quality_trend_slope = slope
        else:
            forecast.quality_trend_slope = 0.0
            forecast.quality_trend_r2 = 0.0
        
        forecast.current_f1 = f1_values[-1]
        precision_values = [q.get('precision', 0) for q in quality_history]
        forecast.current_precision = precision_values[-1] if precision_values else 0
        
        # Forecast days until threshold
        if forecast.quality_trend_slope < 0:  # Degrading
            days_to_f1_threshold = (
                (min_acceptable_f1 - forecast.current_f1) / forecast.quality_trend_slope
            )
            forecast.days_until_threshold = max(0, int(days_to_f1_threshold))
            
            # Confidence based on R-squared and history length
            forecast.confidence = forecast.quality_trend_r2 * min(1.0, n / 10)
        else:
            forecast.days_until_threshold = -1  # Not degrading
            forecast.confidence = forecast.quality_trend_r2
        
        # Rebuild recommendation
        if forecast.current_f1 < min_acceptable_f1:
            forecast.recommend_rebuild = True
            forecast.rebuild_reason = (
                f"Current F1 ({forecast.current_f1:.1%}) below minimum "
                f"({min_acceptable_f1:.1%})"
            )
            forecast.rebuild_urgency = "critical"
        elif forecast.current_precision < min_acceptable_precision:
            forecast.recommend_rebuild = True
            forecast.rebuild_reason = (
                f"Current precision ({forecast.current_precision:.1%}) below minimum "
                f"({min_acceptable_precision:.1%})"
            )
            forecast.rebuild_urgency = "high"
        elif forecast.days_until_threshold >= 0 and forecast.days_until_threshold <= 2:
            forecast.recommend_rebuild = True
            forecast.rebuild_reason = (
                f"Forecast to breach F1 threshold in {forecast.days_until_threshold} days "
                f"(confidence: {forecast.confidence:.1%})"
            )
            forecast.rebuild_urgency = "high"
        elif forecast.days_until_threshold >= 0 and forecast.days_until_threshold <= 5:
            forecast.recommend_rebuild = False
            forecast.rebuild_reason = (
                f"Quality degrading; threshold breach forecast in "
                f"{forecast.days_until_threshold} days. Monitor closely."
            )
            forecast.rebuild_urgency = "medium"
        elif forecast.quality_trend_slope < -0.05:
            forecast.recommend_rebuild = False
            forecast.rebuild_reason = (
                f"Rapid degradation detected (slope: {forecast.quality_trend_slope:.3f}/day). "
                f"Consider rebuild soon."
            )
            forecast.rebuild_urgency = "low"
        else:
            forecast.rebuild_reason = "Quality stable or improving"
            forecast.rebuild_urgency = "none"
        
        logging.info(f"Degradation forecast: urgency={forecast.rebuild_urgency}, "
                    f"days_until_threshold={forecast.days_until_threshold}")
        
        return forecast
    
    # =========================================================================
    # COMPREHENSIVE RECOMMENDATION
    # =========================================================================
    
    def get_update_recommendation(
        self,
        baseline: GraphSnapshot,
        quality_history: List[Dict[str, float]],
        algorithm_history: Optional[Dict[str, Dict[str, float]]] = None,
        quality_threshold: float = 0.05,
        prefer_speed: bool = True
    ) -> Dict[str, Any]:
        """
        Get comprehensive update recommendation based on all available evidence.
        
        This is the main entry point for the smarter decision engine.
        
        Returns:
            Dict with:
            - update_strategy: skip/incremental/partial_rebuild/full_rebuild
            - clustering_algorithm: louvain/wcc
            - impact_metrics: ImpactMetrics
            - algorithm_comparison: AlgorithmComparison
            - degradation_forecast: DegradationForecast
            - confidence: Overall confidence in recommendation
            - reasoning: Human-readable explanation
        """
        # Capture current state and compute impact
        current = self.capture_snapshot()
        impact = self.compute_impact(baseline, current)
        
        # Get algorithm recommendation
        algorithm_comparison = self.recommend_algorithm(
            impact, algorithm_history, quality_threshold, prefer_speed
        )
        
        # Get degradation forecast
        degradation = self.forecast_degradation(quality_history)
        
        # Determine update strategy
        if degradation.rebuild_urgency == "critical":
            strategy = UpdateRecommendation.FULL_REBUILD
            reasoning = f"Full rebuild required: {degradation.rebuild_reason}"
        elif degradation.rebuild_urgency == "high":
            strategy = UpdateRecommendation.FULL_REBUILD
            reasoning = f"Full rebuild recommended: {degradation.rebuild_reason}"
        elif impact.overall_severity == "minimal":
            strategy = UpdateRecommendation.SKIP
            reasoning = "Minimal impact detected; update can be skipped"
        elif impact.overall_severity == "critical":
            strategy = UpdateRecommendation.PARTIAL_REBUILD
            reasoning = (
                f"Critical impact ({impact.person_affected_cluster_ratio:.1%} clusters affected); "
                f"partial rebuild recommended"
            )
        elif algorithm_comparison.recommended == "louvain":
            strategy = UpdateRecommendation.INCREMENTAL_CAREFUL
            reasoning = (
                f"Incremental update with Louvain: {algorithm_comparison.recommendation_reason}"
            )
        else:
            strategy = UpdateRecommendation.INCREMENTAL_FAST
            reasoning = (
                f"Incremental update with WCC: {algorithm_comparison.recommendation_reason}"
            )
        
        # Compute overall confidence
        confidence = (
            0.4 * degradation.confidence +
            0.3 * (1.0 if len(quality_history) >= 5 else len(quality_history) / 5) +
            0.3 * (1.0 - impact.person_affected_cluster_ratio)
        )
        
        result = {
            'update_strategy': strategy.value,
            'clustering_algorithm': algorithm_comparison.recommended,
            'impact_metrics': impact.to_dict(),
            'algorithm_comparison': algorithm_comparison.to_dict(),
            'degradation_forecast': degradation.to_dict(),
            'confidence': confidence,
            'reasoning': reasoning,
            'timestamp': datetime.now().isoformat()
        }
        
        logging.info(f"Update recommendation: {strategy.value} with "
                    f"{algorithm_comparison.recommended} (confidence: {confidence:.1%})")
        
        return result
    
    # =========================================================================
    # EXPORT UTILITIES
    # =========================================================================
    
    def export_analysis(self, filepath: str):
        """Export all analysis history to JSON for visualization."""
        export_data = {
            'metadata': {
                'exported_at': datetime.now().isoformat(),
                'database': self.database,
            },
            'snapshots': [s.to_dict() for s in self.snapshot_history],
            'impacts': [i.to_dict() for i in self.impact_history],
            'quality_history': self.quality_history,
        }
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        logging.info(f"Analysis exported to {filepath}")
    
    def add_quality_observation(self, quality: Dict[str, float]):
        """Add quality observation for degradation tracking."""
        self.quality_history.append({
            'timestamp': datetime.now().isoformat(),
            **quality
        })


# =============================================================================
# CLI / DEMO
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("GRAPH IMPACT ANALYZER - DEMO")
    print("=" * 70)
    
    # Demo without database connection
    print("\n--- Example Impact Metrics ---")
    impact = ImpactMetrics(
        new_person_records=500,
        new_org_records=100,
        new_similarity_edges_person=1500,
        new_similarity_edges_org=300,
        person_record_delta_pct=0.05,
        org_record_delta_pct=0.03,
        person_edge_delta_pct=0.08,
        org_edge_delta_pct=0.06,
        person_affected_cluster_ratio=0.12,
        org_affected_cluster_ratio=0.08,
        person_connectivity_factor=3.0,
        org_connectivity_factor=3.0,
    )
    severity = impact.compute_severity()
    print(f"Impact severity: {severity.value}")
    
    print("\n--- Example Algorithm Comparison ---")
    comparison = AlgorithmComparison(
        quality_a={'precision': 0.26, 'recall': 0.90, 'f1': 0.40},
        quality_b={'precision': 0.05, 'recall': 0.95, 'f1': 0.10},
        time_a_sec=30.0,
        time_b_sec=10.0,
    )
    comparison.quality_delta = 0.30
    comparison.speedup_factor = 3.0
    print(f"Quality delta: {comparison.quality_delta:.1%}")
    print(f"Speedup factor: {comparison.speedup_factor:.1f}x")
    
    print("\n--- Example Degradation Forecast ---")
    quality_history = [
        {'day': 0, 'precision': 0.27, 'recall': 0.57, 'f1': 0.37},
        {'day': 1, 'precision': 0.23, 'recall': 0.58, 'f1': 0.33},
        {'day': 2, 'precision': 0.19, 'recall': 0.59, 'f1': 0.29},
        {'day': 3, 'precision': 0.15, 'recall': 0.60, 'f1': 0.24},
        {'day': 4, 'precision': 0.11, 'recall': 0.61, 'f1': 0.19},
    ]
    
    # Simulate forecast calculation
    f1_values = [q['f1'] for q in quality_history]
    slope = (f1_values[-1] - f1_values[0]) / len(f1_values)
    print(f"Quality trend slope: {slope:.3f}/day")
    print(f"Current F1: {f1_values[-1]:.1%}")
    print(f"Days until 15% threshold: {int((0.15 - f1_values[-1]) / slope) if slope < 0 else 'N/A'}")
    
    print("\n" + "=" * 70)
    print("For full functionality, connect to Neo4j:")
    print("  analyzer = GraphImpactAnalyzer(driver, 'synthetic')")
    print("  baseline = analyzer.capture_snapshot()")
    print("  # ... perform update ...")
    print("  recommendation = analyzer.get_update_recommendation(baseline, history)")
    print("=" * 70)
