"""
Adaptive Decision Engine for Knowledge Graph MLOps — UNIFIED (Person + Org)

A unified decision engine with progressive sophistication that learns from
both outcomes and graph structure to make evidence-based decisions.

Architecture:
    Level 1 (Days 0-4):   Exploration - alternate algorithms to gather data
    Level 2 (Days 5-14):  Outcome-Based - use algorithm with best average F1
    Level 3 (Days 15+):   Context-Aware - predict best algorithm from graph dimensions

Note on day numbering: day_count is incremented at the start of decide(),
so the first call runs as day_count=1. EXPLORATION_DAYS=5 means
day_count <= 5 covers 5 calls (experiment days 0-4).

Key Features:
    1. Tracks actual algorithm performance (not hardcoded assumptions)
    2. Learns correlation between graph dimensions and algorithm success
    3. Explores alternatives periodically (avoids getting stuck)
    4. Detects rebuild needs from structural indicators
    5. Provides explainable decisions with confidence scores
    6. Captures Organization subgraph dimensions alongside Person

Usage:
    from adaptive_decision_engine import AdaptiveDecisionEngine
    
    engine = AdaptiveDecisionEngine(driver, database="synthetic")
    
    # Each day:
    decision = engine.decide()
    # ... run resolution with decision['algorithm'] ...
    engine.record_outcome({'precision': 0.88, 'recall': 0.67, 'f1': 0.76})
    engine.record_org_outcome({'precision': 0.90, 'recall': 0.82, 'f1': 0.86})
"""

import logging
import random
import statistics
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum

logging.basicConfig(level=logging.INFO)


# =============================================================================
# ENUMS
# =============================================================================

class DecisionLevel(Enum):
    """Decision sophistication level."""
    EXPLORATION = 1
    OUTCOME_BASED = 2
    CONTEXT_AWARE = 3


class UpdateAction(Enum):
    """Possible update actions."""
    SKIP = "skip"
    INCREMENTAL = "incremental"
    PARTIAL_REBUILD = "partial_rebuild"
    FULL_REBUILD = "full_rebuild"


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class GraphDimensions:
    """
    Captured graph dimensions at a point in time — BOTH subgraphs.
    
    These dimensions are used to:
    1. Predict which algorithm will perform better
    2. Detect when rebuild is needed
    3. Explain decisions in terms of measurable properties
    
    Person dimensions (primary used for algorithm prediction):
        modularity, edge_weight_mean/std, cross_cluster_edge_ratio,
        singleton_ratio, avg_cluster_size, giant_component_ratio,
        edge_density, total_nodes/edges/clusters
    
    Organization dimensions (tracked for joint decision-making):
        org_modularity, org_singleton_ratio, org_avg_cluster_size,
        org_giant_component_ratio, org_edge_density,
        org_total_nodes/edges/clusters
    """
    timestamp: str = ""
    day: int = 0
    
    # ===== PERSON SUBGRAPH — Tier 1: Algorithm Selection =====
    
    modularity: float = 0.0
    """Graph modularity (0-1). High = clear community structure, favors Louvain."""
    
    edge_weight_mean: float = 0.0
    """Average similarity score on edges."""
    
    edge_weight_std: float = 0.0
    """Std dev of edge weights. High variance = Louvain can exploit weight differences."""
    
    cross_cluster_edge_ratio: float = 0.0
    """Ratio of edges between clusters vs within. High = noisy edges, favors Louvain."""
    
    singleton_ratio: float = 0.0
    """Ratio of single-record clusters. High = under-merging, WCC might help."""
    
    # ===== PERSON SUBGRAPH — Tier 2: Graph Health =====
    
    avg_cluster_size: float = 0.0
    """Average records per cluster. Tracks resolution aggressiveness."""
    
    giant_component_ratio: float = 0.0
    """Largest component / total nodes. If approaching 1.0, WCC is over-merging."""
    
    edge_density: float = 0.0
    """Actual edges / possible edges. Sparse = WCC safe, Dense = Louvain needed."""
    
    total_nodes: int = 0
    """Total person record nodes in graph."""
    
    total_edges: int = 0
    """Total person similarity edges in graph."""
    
    total_clusters: int = 0
    """Total person entity clusters."""
    
    # ===== PERSON SUBGRAPH — Tier 3: Temporal Indicators =====
    
    modularity_delta: float = 0.0
    """Change in modularity from previous day. Negative = structure degrading."""
    
    cluster_churn_rate: float = 0.0
    """Fraction of records that changed cluster assignment."""
    
    edge_churn_ratio: float = 0.0
    """(added + removed edges) / total edges. High = volatile structure."""
    
    # ===== ORGANIZATION SUBGRAPH =====
    
    org_modularity: float = 0.0
    """Org subgraph modularity. Proxy from cross-cluster edge ratio."""
    
    org_edge_weight_mean: float = 0.0
    """Average org similarity score."""
    
    org_edge_weight_std: float = 0.0
    """Std dev of org similarity scores."""
    
    org_cross_cluster_edge_ratio: float = 0.0
    """Org cross-group edge ratio."""
    
    org_singleton_ratio: float = 0.0
    """Ratio of single-org groups. High = under-merging for orgs."""
    
    org_avg_cluster_size: float = 0.0
    """Average orgs per OrganizationGroup."""
    
    org_giant_component_ratio: float = 0.0
    """Largest org group / total org nodes."""
    
    org_edge_density: float = 0.0
    """Org edge density."""
    
    org_total_nodes: int = 0
    """Total Organization nodes."""
    
    org_total_edges: int = 0
    """Total org similarity edges."""
    
    org_total_clusters: int = 0
    """Total OrganizationGroup nodes."""
    
    org_modularity_delta: float = 0.0
    """Change in org modularity from previous day."""
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def get_feature_vector(self) -> Dict[str, float]:
        """Get normalized feature vector for prediction (Person dimensions)."""
        return {
            'modularity': self.modularity,
            'edge_weight_std': self.edge_weight_std,
            'cross_cluster_edge_ratio': self.cross_cluster_edge_ratio,
            'singleton_ratio': self.singleton_ratio,
            'giant_component_ratio': self.giant_component_ratio,
            'edge_density': self.edge_density,
            'modularity_delta': self.modularity_delta,
        }
    
    def get_org_feature_vector(self) -> Dict[str, float]:
        """Get normalized feature vector for org subgraph."""
        return {
            'org_modularity': self.org_modularity,
            'org_edge_weight_std': self.org_edge_weight_std,
            'org_cross_cluster_edge_ratio': self.org_cross_cluster_edge_ratio,
            'org_singleton_ratio': self.org_singleton_ratio,
            'org_giant_component_ratio': self.org_giant_component_ratio,
            'org_edge_density': self.org_edge_density,
            'org_modularity_delta': self.org_modularity_delta,
        }
    
    def get_unified_feature_vector(self) -> Dict[str, float]:
        """Get feature vector combining both subgraphs."""
        features = self.get_feature_vector()
        features.update(self.get_org_feature_vector())
        return features


@dataclass
class AdaptiveDecisionResult:
    """
    Result from adaptive decision engine.
    
    Compatible with GIMDecisionResult for drop-in replacement.
    """
    action: UpdateAction = UpdateAction.INCREMENTAL
    algorithm: str = "louvain"
    reason: str = ""
    confidence: float = 0.5
    level: DecisionLevel = DecisionLevel.EXPLORATION
    
    # Detailed metrics
    graph_dimensions: Optional[GraphDimensions] = None
    predictions: Dict[str, float] = field(default_factory=dict)
    key_dimensions: str = ""
    correlations: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'action': self.action.value,
            'algorithm': self.algorithm,
            'reason': self.reason,
            'confidence': self.confidence,
            'level': self.level.value,
            'graph_dimensions': self.graph_dimensions.to_dict() if self.graph_dimensions else {},
            'predictions': self.predictions,
            'key_dimensions': self.key_dimensions,
        }


# =============================================================================
# DIMENSION TRACKER — UNIFIED (Person + Org)
# =============================================================================

class DimensionTracker:
    """
    Captures graph dimensions from Neo4j for BOTH Person and Organization subgraphs.
    
    Person subgraph:
        PersonRecord -[:IS_SIMILAR_TO]-> PersonRecord
        PersonRecord -[:RECORD_RESOLVED_TO]-> Person
    
    Organization subgraph:
        Organization -[:IS_SIMILAR_TO]-> Organization
        Organization -[:BELONGS_TO_ORG_GROUP]-> OrganizationGroup
    """
    
    def __init__(self, driver, database: str):
        self.driver = driver
        self.database = database
        self.history: List[GraphDimensions] = []
        self.previous_person_clusters: Dict[str, str] = {}  # record_id → cluster_id
    
    def capture(self, day: int) -> GraphDimensions:
        """
        Capture current graph dimensions from Neo4j — BOTH subgraphs.
        
        Args:
            day: Current day number
            
        Returns:
            GraphDimensions with all metrics populated (person + org)
        """
        dims = GraphDimensions(
            timestamp=datetime.now().isoformat(),
            day=day
        )
        
        try:
            # ===== PERSON SUBGRAPH =====
            dims.total_nodes, dims.total_edges = self._query_person_graph_size()
            dims.total_clusters, dims.avg_cluster_size, dims.singleton_ratio = self._query_person_cluster_stats()
            dims.edge_weight_mean, dims.edge_weight_std = self._query_person_edge_weights()
            dims.modularity = self._query_person_modularity()
            dims.cross_cluster_edge_ratio = self._query_person_cross_cluster_edges()
            dims.giant_component_ratio = self._query_person_giant_component()
            dims.edge_density = self._compute_edge_density(dims.total_nodes, dims.total_edges)
            
            # Person temporal dimensions
            if self.history:
                prev = self.history[-1]
                dims.modularity_delta = dims.modularity - prev.modularity
                dims.edge_churn_ratio = self._compute_edge_churn(prev, 'person')
            
            dims.cluster_churn_rate = self._compute_person_cluster_churn()
            
            # ===== ORGANIZATION SUBGRAPH =====
            dims.org_total_nodes, dims.org_total_edges = self._query_org_graph_size()
            dims.org_total_clusters, dims.org_avg_cluster_size, dims.org_singleton_ratio = self._query_org_cluster_stats()
            dims.org_edge_weight_mean, dims.org_edge_weight_std = self._query_org_edge_weights()
            dims.org_modularity = self._query_org_modularity()
            dims.org_cross_cluster_edge_ratio = self._query_org_cross_cluster_edges()
            dims.org_giant_component_ratio = self._query_org_giant_component()
            dims.org_edge_density = self._compute_edge_density(dims.org_total_nodes, dims.org_total_edges)
            
            # Org temporal dimensions
            if self.history:
                prev = self.history[-1]
                dims.org_modularity_delta = dims.org_modularity - prev.org_modularity
            
        except Exception as e:
            logging.warning(f"DimensionTracker: Error capturing dimensions: {e}")
        
        self.history.append(dims)
        
        logging.info(f"DimensionTracker: Captured day {day}")
        logging.info(f"  Person:  modularity={dims.modularity:.3f}, singletons={dims.singleton_ratio:.1%}, "
                     f"nodes={dims.total_nodes}, edges={dims.total_edges}, clusters={dims.total_clusters}")
        logging.info(f"  Org:     modularity={dims.org_modularity:.3f}, singletons={dims.org_singleton_ratio:.1%}, "
                     f"nodes={dims.org_total_nodes}, edges={dims.org_total_edges}, clusters={dims.org_total_clusters}")
        
        return dims
    
    # =========================================================================
    # PERSON SUBGRAPH QUERIES
    # =========================================================================
    
    def _query_person_graph_size(self) -> Tuple[int, int]:
        """Query total person record nodes and similarity edges."""
        query = """
        MATCH (n:PersonRecord)
        WITH count(n) as nodes
        OPTIONAL MATCH (:PersonRecord)-[r:IS_SIMILAR_TO]->(:PersonRecord)
        RETURN nodes, count(r) as edges
        """
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(query).single()
                if result:
                    return result['nodes'] or 0, result['edges'] or 0
        except Exception as e:
            logging.warning(f"Query failed (person_graph_size): {e}")
        return 0, 0
    
    def _query_person_cluster_stats(self) -> Tuple[int, float, float]:
        """Query person cluster count, average size, and singleton ratio."""
        query = """
        MATCH (p:Person)
        WITH p, COUNT { (p)<-[:RECORD_RESOLVED_TO]-() } as cluster_size
        WITH count(p) as total_clusters,
             avg(cluster_size) as avg_size,
             sum(CASE WHEN cluster_size = 1 THEN 1 ELSE 0 END) as singletons
        RETURN total_clusters, avg_size, 
               CASE WHEN total_clusters > 0 
                    THEN toFloat(singletons) / total_clusters 
                    ELSE 0.0 END as singleton_ratio
        """
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(query).single()
                if result:
                    return (
                        result['total_clusters'] or 0,
                        result['avg_size'] or 1.0,
                        result['singleton_ratio'] or 0.0
                    )
        except Exception as e:
            logging.warning(f"Query failed (person_cluster_stats): {e}")
        return 0, 1.0, 0.0
    
    def _query_person_edge_weights(self) -> Tuple[float, float]:
        """Query mean and std of person similarity edge weights."""
        query = """
        MATCH (:PersonRecord)-[r:IS_SIMILAR_TO]->(:PersonRecord)
        WITH r.score as score
        WHERE score IS NOT NULL
        RETURN avg(score) as mean_weight,
               stdev(score) as std_weight
        """
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(query).single()
                if result:
                    return (
                        result['mean_weight'] or 0.0,
                        result['std_weight'] or 0.0
                    )
        except Exception as e:
            logging.warning(f"Query failed (person_edge_weights): {e}")
        return 0.0, 0.0
    
    def _query_person_modularity(self) -> float:
        """Estimate person subgraph modularity from cross-cluster ratio."""
        cross_ratio = self._query_person_cross_cluster_edges()
        return max(0.0, 1.0 - cross_ratio * 2)
    
    def _query_person_cross_cluster_edges(self) -> float:
        """Query ratio of person edges connecting different clusters."""
        query = """
        MATCH (a:PersonRecord)-[r:IS_SIMILAR_TO]->(b:PersonRecord)
        OPTIONAL MATCH (a)-[:RECORD_RESOLVED_TO]->(pa:Person)
        OPTIONAL MATCH (b)-[:RECORD_RESOLVED_TO]->(pb:Person)
        WITH count(r) as total_edges,
             sum(CASE WHEN pa <> pb OR pa IS NULL OR pb IS NULL THEN 1 ELSE 0 END) as cross_edges
        RETURN CASE WHEN total_edges > 0 
                    THEN toFloat(cross_edges) / total_edges 
                    ELSE 0.0 END as cross_ratio
        """
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(query).single()
                if result:
                    return result['cross_ratio'] or 0.0
        except Exception as e:
            logging.warning(f"Query failed (person_cross_cluster): {e}")
        return 0.0
    
    def _query_person_giant_component(self) -> float:
        """Query ratio of person records in largest cluster."""
        query = """
        MATCH (p:Person)
        WITH p, COUNT { (p)<-[:RECORD_RESOLVED_TO]-() } as cluster_size
        ORDER BY cluster_size DESC
        LIMIT 1
        WITH cluster_size as largest
        MATCH (n:PersonRecord)
        WITH largest, count(n) as total
        RETURN CASE WHEN total > 0 
                    THEN toFloat(largest) / total 
                    ELSE 0.0 END as giant_ratio
        """
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(query).single()
                if result:
                    return result['giant_ratio'] or 0.0
        except Exception as e:
            logging.warning(f"Query failed (person_giant_component): {e}")
        return 0.0
    
    def _compute_person_cluster_churn(self) -> float:
        """Compute fraction of person records that changed cluster."""
        query = """
        MATCH (r:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
        RETURN r.id as record_id, p.clusterId as cluster_id
        """
        try:
            with self.driver.session(database=self.database) as session:
                results = session.run(query)
                current_clusters = {r['record_id']: r['cluster_id'] for r in results}
                
                if not self.previous_person_clusters:
                    self.previous_person_clusters = current_clusters
                    return 0.0
                
                changed = 0
                total = 0
                for record_id, cluster_id in current_clusters.items():
                    if record_id in self.previous_person_clusters:
                        total += 1
                        if self.previous_person_clusters[record_id] != cluster_id:
                            changed += 1
                
                self.previous_person_clusters = current_clusters
                return changed / max(total, 1)
                
        except Exception as e:
            logging.warning(f"Query failed (person_cluster_churn): {e}")
        return 0.0
    
    # =========================================================================
    # ORGANIZATION SUBGRAPH QUERIES (NEW)
    # =========================================================================
    
    def _query_org_graph_size(self) -> Tuple[int, int]:
        """Query total Organization nodes and similarity edges."""
        query = """
        MATCH (n:Organization)
        WITH count(n) as nodes
        OPTIONAL MATCH (:Organization)-[r:IS_SIMILAR_TO]->(:Organization)
        RETURN nodes, count(r) as edges
        """
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(query).single()
                if result:
                    return result['nodes'] or 0, result['edges'] or 0
        except Exception as e:
            logging.warning(f"Query failed (org_graph_size): {e}")
        return 0, 0
    
    def _query_org_cluster_stats(self) -> Tuple[int, float, float]:
        """Query org group count, average size, and singleton ratio."""
        query = """
        MATCH (og:OrganizationGroup)
        WITH og, COUNT { (og)<-[:BELONGS_TO_ORG_GROUP]-() } as group_size
        WITH count(og) as total_groups,
             avg(group_size) as avg_size,
             sum(CASE WHEN group_size = 1 THEN 1 ELSE 0 END) as singletons
        RETURN total_groups, avg_size,
               CASE WHEN total_groups > 0
                    THEN toFloat(singletons) / total_groups
                    ELSE 0.0 END as singleton_ratio
        """
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(query).single()
                if result:
                    return (
                        result['total_groups'] or 0,
                        result['avg_size'] or 1.0,
                        result['singleton_ratio'] or 0.0
                    )
        except Exception as e:
            logging.warning(f"Query failed (org_cluster_stats): {e}")
        return 0, 1.0, 0.0
    
    def _query_org_edge_weights(self) -> Tuple[float, float]:
        """Query mean and std of org similarity edge weights."""
        query = """
        MATCH (:Organization)-[r:IS_SIMILAR_TO]->(:Organization)
        WITH r.score as score
        WHERE score IS NOT NULL
        RETURN avg(score) as mean_weight,
               stdev(score) as std_weight
        """
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(query).single()
                if result:
                    return (
                        result['mean_weight'] or 0.0,
                        result['std_weight'] or 0.0
                    )
        except Exception as e:
            logging.warning(f"Query failed (org_edge_weights): {e}")
        return 0.0, 0.0
    
    def _query_org_modularity(self) -> float:
        """Estimate org subgraph modularity from cross-group edge ratio."""
        cross_ratio = self._query_org_cross_cluster_edges()
        return max(0.0, 1.0 - cross_ratio * 2)
    
    def _query_org_cross_cluster_edges(self) -> float:
        """Query ratio of org edges connecting different OrganizationGroups."""
        query = """
        MATCH (a:Organization)-[r:IS_SIMILAR_TO]->(b:Organization)
        OPTIONAL MATCH (a)-[:BELONGS_TO_ORG_GROUP]->(ga:OrganizationGroup)
        OPTIONAL MATCH (b)-[:BELONGS_TO_ORG_GROUP]->(gb:OrganizationGroup)
        WITH count(r) as total_edges,
             sum(CASE WHEN ga <> gb OR ga IS NULL OR gb IS NULL THEN 1 ELSE 0 END) as cross_edges
        RETURN CASE WHEN total_edges > 0
                    THEN toFloat(cross_edges) / total_edges
                    ELSE 0.0 END as cross_ratio
        """
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(query).single()
                if result:
                    return result['cross_ratio'] or 0.0
        except Exception as e:
            logging.warning(f"Query failed (org_cross_cluster): {e}")
        return 0.0
    
    def _query_org_giant_component(self) -> float:
        """Query ratio of org records in largest OrganizationGroup."""
        query = """
        MATCH (og:OrganizationGroup)
        WITH og, COUNT { (og)<-[:BELONGS_TO_ORG_GROUP]-() } as group_size
        ORDER BY group_size DESC
        LIMIT 1
        WITH group_size as largest
        MATCH (n:Organization)
        WITH largest, count(n) as total
        RETURN CASE WHEN total > 0
                    THEN toFloat(largest) / total
                    ELSE 0.0 END as giant_ratio
        """
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(query).single()
                if result:
                    return result['giant_ratio'] or 0.0
        except Exception as e:
            logging.warning(f"Query failed (org_giant_component): {e}")
        return 0.0
    
    # =========================================================================
    # SHARED UTILITIES
    # =========================================================================
    
    @staticmethod
    def _compute_edge_density(nodes: int, edges: int) -> float:
        """Compute edge density: actual / possible edges."""
        if nodes < 2:
            return 0.0
        possible = nodes * (nodes - 1) / 2
        return edges / possible if possible > 0 else 0.0
    
    def _compute_edge_churn(self, prev: GraphDimensions, subgraph: str = 'person') -> float:
        """Estimate edge churn from edge count changes."""
        if subgraph == 'person':
            prev_edges = prev.total_edges
            curr_edges = self.history[-1].total_edges if self.history else 0
        else:
            prev_edges = prev.org_total_edges
            curr_edges = self.history[-1].org_total_edges if self.history else 0
        
        if prev_edges == 0:
            return 0.0
        change = abs(curr_edges - prev_edges)
        return change / max(prev_edges, 1)
    
    def reset(self):
        """Reset tracker state."""
        self.history = []
        self.previous_person_clusters = {}


# =============================================================================
# ADAPTIVE DECISION ENGINE — UNIFIED
# =============================================================================

class AdaptiveDecisionEngine:
    """
    Unified decision engine with progressive sophistication.
    
    Learns from both outcomes and graph structure to make evidence-based
    decisions about algorithm selection and rebuild timing.
    
    Levels:
        1. Exploration (Days 0-5): Alternate algorithms to gather data
        2. Outcome-Based (Days 5-15): Use algorithm with best average F1
        3. Context-Aware (Days 15+): Predict based on graph dimensions
    """
    
    # Configuration
    EXPLORATION_DAYS = 5
    OUTCOME_BASED_DAYS = 15
    MIN_OBSERVATIONS_FOR_CONTEXT = 10
    EXPLORATION_RATE_L2 = 0.10  # 10% exploration at Level 2
    EXPLORATION_RATE_L3 = 0.05  # 5% exploration at Level 3
    
    def __init__(self, driver, database: str = "neo4j", seed: int = None):
        """
        Initialize adaptive decision engine.
        
        Args:
            driver: Neo4j driver instance
            database: Database name
            seed: Random seed for reproducible exploration decisions
        """
        self.driver = driver
        self.database = database
        
        # Dedicated RNG for exploration decisions (isolated from global random state)
        self._rng = random.Random(seed)
        
        # Day counter
        self.day_count = 0
        
        # Quality tracking — Person (primary, drives algorithm selection)
        self.quality_history: List[Dict[str, float]] = []
        
        # Quality tracking — Organization
        self.org_quality_history: List[Dict[str, float]] = []
        
        # Level 2: Outcome tracking (Person-based algorithm selection)
        self.algorithm_outcomes = {
            'louvain': [],  # List of F1 scores
            'wcc': []
        }
        
        # Level 3: Dimension tracking (uses unified dimensions)
        self.dimension_tracker = DimensionTracker(driver, database)
        self.dimension_outcomes: List[Tuple[GraphDimensions, str, float]] = []
        self.correlations: Dict[str, Dict[str, float]] = {}
        
        # Rebuild tracking
        self.rebuild_history: List[Dict[str, Any]] = []
        
        # State for recording outcomes
        self.last_algorithm: Optional[str] = None
        self.last_dimensions: Optional[GraphDimensions] = None
        self.last_action: Optional[UpdateAction] = None
        
        # Import UpdateDecision for compatibility
        try:
            from update_decision_engine import UpdateDecision
            self.UpdateDecision = UpdateDecision
        except ImportError:
            self.UpdateDecision = UpdateAction
        
        logging.info(f"AdaptiveDecisionEngine v3.0 (Unified) initialized for database: {database}")
    
    # =========================================================================
    # MAIN INTERFACE
    # =========================================================================
    
    def decide(self) -> AdaptiveDecisionResult:
        """
        Make decision using appropriate sophistication level.
        
        Returns:
            AdaptiveDecisionResult with action, algorithm, and explanation
        """
        self.day_count += 1
        
        # Capture current graph dimensions (BOTH subgraphs)
        dims = self.dimension_tracker.capture(self.day_count)
        self.last_dimensions = dims
        
        # Check rebuild first (works at all levels, considers both subgraphs)
        should_rebuild, rebuild_reason = self._check_rebuild(dims)
        if should_rebuild:
            return self._rebuild_decision(rebuild_reason, dims)
        
        # Select decision level
        level = self._get_current_level()
        
        if level == DecisionLevel.EXPLORATION:
            result = self._exploration_decision(dims)
        elif level == DecisionLevel.OUTCOME_BASED:
            result = self._outcome_based_decision(dims)
        else:
            result = self._context_aware_decision(dims)
        
        # Store state for outcome recording
        self.last_algorithm = result.algorithm
        self.last_action = result.action
        
        logging.info(f"Decision (Day {self.day_count}, Level {result.level.value}): "
                    f"{result.algorithm} - {result.reason}")
        
        return result
    
    def record_outcome(self, quality: Dict[str, float], did_rebuild: bool = False):
        """
        Record PERSON outcome for learning. Call AFTER evaluation.
        
        Args:
            quality: Dict with 'precision', 'recall', 'f1' keys
            did_rebuild: Whether a rebuild was performed
        """
        f1 = quality.get('f1', 0)
        
        # Update quality history
        observation = {
            'timestamp': datetime.now().isoformat(),
            'day': self.day_count,
            **quality
        }
        self.quality_history.append(observation)
        
        # Record for Level 2 (outcome-based)
        if self.last_algorithm:
            self.algorithm_outcomes[self.last_algorithm].append(f1)
            logging.info(f"Recorded (person): {self.last_algorithm} → F1={f1:.4f}")
        
        # Record for Level 3 (context-aware)
        if self.last_algorithm and self.last_dimensions:
            self.dimension_outcomes.append(
                (self.last_dimensions, self.last_algorithm, f1)
            )
        
        # Record rebuild impact
        if did_rebuild and len(self.quality_history) >= 2:
            prev_f1 = self.quality_history[-2].get('f1', 0)
            self.rebuild_history.append({
                'day': self.day_count,
                'f1_before': prev_f1,
                'f1_after': f1,
                'delta': f1 - prev_f1,
                'helped': f1 > prev_f1 + 0.01
            })
            logging.info(f"Rebuild impact: {prev_f1:.4f} → {f1:.4f} (Δ={f1-prev_f1:+.4f})")
        
        # Update correlations if we have enough data
        if len(self.dimension_outcomes) >= self.MIN_OBSERVATIONS_FOR_CONTEXT:
            self._update_correlations()
    
    def record_org_outcome(self, quality: Dict[str, float]):
        """
        Record ORGANIZATION outcome for observability.
        
        Args:
            quality: Dict with 'precision', 'recall', 'f1' keys
        """
        observation = {
            'timestamp': datetime.now().isoformat(),
            'day': self.day_count,
            **quality
        }
        self.org_quality_history.append(observation)
        logging.info(f"Recorded (org): F1={quality.get('f1', 0):.4f}")
    
    def evaluate(self, subgraph: str, current_state: Any, baseline_state: Any,
                 change_metrics: Any, historical_precision: float = 0.5) -> Any:
        """
        Compatibility interface matching UpdateDecisionEngine.evaluate().
        
        Wraps decide() to provide the expected interface.
        """
        result = self.decide()
        
        # Create compatible result object
        try:
            from update_decision_engine import UpdateDecision
            
            action_mapping = {
                UpdateAction.SKIP: UpdateDecision.SKIP,
                UpdateAction.INCREMENTAL: UpdateDecision.INCREMENTAL,
                UpdateAction.PARTIAL_REBUILD: UpdateDecision.PARTIAL_REBUILD,
                UpdateAction.FULL_REBUILD: UpdateDecision.FULL_REBUILD,
            }
            update_decision = action_mapping.get(result.action, UpdateDecision.INCREMENTAL)
        except ImportError:
            update_decision = result.action
        
        # Return a duck-typed result with expected attributes
        class CompatibleResult:
            pass
        
        compat = CompatibleResult()
        compat.update_decision = update_decision
        compat.clustering_algorithm = result.algorithm
        compat.update_reason = result.reason
        compat.clustering_reason = result.key_dimensions
        compat.confidence = result.confidence
        compat.record_delta = 0
        
        return compat
    
    def add_quality_observation(self, quality: Dict[str, float]):
        """
        Compatibility interface for adding PERSON quality observations.
        
        Wraps record_outcome().
        """
        did_rebuild = self.last_action == UpdateAction.FULL_REBUILD
        self.record_outcome(quality, did_rebuild)
    
    def add_org_quality_observation(self, quality: Dict[str, float]):
        """
        Add ORGANIZATION quality observation.
        
        Called by experiment runner after org evaluation each day.
        """
        self.record_org_outcome(quality)
    
    # =========================================================================
    # LEVEL SELECTION
    # =========================================================================
    
    def _get_current_level(self) -> DecisionLevel:
        """Determine current decision sophistication level."""
        if self.day_count <= self.EXPLORATION_DAYS:
            return DecisionLevel.EXPLORATION
        
        if (self.day_count <= self.OUTCOME_BASED_DAYS or 
            len(self.dimension_outcomes) < self.MIN_OBSERVATIONS_FOR_CONTEXT):
            return DecisionLevel.OUTCOME_BASED
        
        return DecisionLevel.CONTEXT_AWARE
    
    # =========================================================================
    # LEVEL 1: EXPLORATION
    # =========================================================================
    
    def _exploration_decision(self, dims: GraphDimensions) -> AdaptiveDecisionResult:
        """
        Alternate algorithms to gather data.
        
        Strategy: 2 Louvain, 1 WCC pattern (Louvain is safer default)
        """
        if self.day_count % 3 == 0:
            algorithm = 'wcc'
        else:
            algorithm = 'louvain'
        
        return AdaptiveDecisionResult(
            action=UpdateAction.INCREMENTAL,
            algorithm=algorithm,
            reason=f'Exploration phase (day {self.day_count}/{self.EXPLORATION_DAYS})',
            confidence=0.5,
            level=DecisionLevel.EXPLORATION,
            graph_dimensions=dims,
        )
    
    # =========================================================================
    # LEVEL 2: OUTCOME-BASED
    # =========================================================================
    
    def _outcome_based_decision(self, dims: GraphDimensions) -> AdaptiveDecisionResult:
        """
        Select algorithm with best historical performance.
        
        Uses average F1 with variance penalty.
        """
        louvain_scores = self.algorithm_outcomes['louvain']
        wcc_scores = self.algorithm_outcomes['wcc']
        
        # Need at least 2 observations each
        if len(louvain_scores) < 2 or len(wcc_scores) < 2:
            return AdaptiveDecisionResult(
                action=UpdateAction.INCREMENTAL,
                algorithm='louvain',
                reason='Insufficient data, using safe default',
                confidence=0.5,
                level=DecisionLevel.OUTCOME_BASED,
                graph_dimensions=dims,
            )
        
        # Compare recent performance (last 5)
        louvain_recent = louvain_scores[-5:]
        wcc_recent = wcc_scores[-5:]
        
        louvain_avg = statistics.mean(louvain_recent)
        wcc_avg = statistics.mean(wcc_recent)
        
        # Penalize variance (prefer consistency)
        louvain_std = statistics.stdev(louvain_recent) if len(louvain_recent) >= 2 else 0
        wcc_std = statistics.stdev(wcc_recent) if len(wcc_recent) >= 2 else 0
        
        louvain_score = louvain_avg - 0.3 * louvain_std
        wcc_score = wcc_avg - 0.3 * wcc_std
        
        # Periodic exploration (uses dedicated RNG for reproducibility)
        if self._rng.random() < self.EXPLORATION_RATE_L2:
            algorithm = 'wcc' if louvain_score > wcc_score else 'louvain'
            return AdaptiveDecisionResult(
                action=UpdateAction.INCREMENTAL,
                algorithm=algorithm,
                reason='Exploration: testing alternative',
                confidence=0.4,
                level=DecisionLevel.OUTCOME_BASED,
                graph_dimensions=dims,
            )
        
        # Exploit best
        if louvain_score >= wcc_score:
            algorithm = 'louvain'
            confidence = min(0.85, 0.5 + (louvain_avg - wcc_avg) * 2)
            reason = f'Louvain outperforming (F1: {louvain_avg:.1%} vs {wcc_avg:.1%})'
        else:
            algorithm = 'wcc'
            confidence = min(0.85, 0.5 + (wcc_avg - louvain_avg) * 2)
            reason = f'WCC outperforming (F1: {wcc_avg:.1%} vs {louvain_avg:.1%})'
        
        return AdaptiveDecisionResult(
            action=UpdateAction.INCREMENTAL,
            algorithm=algorithm,
            reason=reason,
            confidence=confidence,
            level=DecisionLevel.OUTCOME_BASED,
            graph_dimensions=dims,
            predictions={'louvain': louvain_avg, 'wcc': wcc_avg},
        )
    
    # =========================================================================
    # LEVEL 3: CONTEXT-AWARE
    # =========================================================================
    
    def _context_aware_decision(self, dims: GraphDimensions) -> AdaptiveDecisionResult:
        """
        Select algorithm based on current graph dimensions.
        
        Uses learned correlations to predict best algorithm.
        """
        # Ensure correlations are up to date
        self._update_correlations()
        
        # Predict F1 for each algorithm
        louvain_pred = self._predict_f1('louvain', dims)
        wcc_pred = self._predict_f1('wcc', dims)
        
        # Get explanation
        key_dims = self._explain_dimensions(dims)
        
        # Periodic exploration — less frequent at Level 3 (uses dedicated RNG)
        if self._rng.random() < self.EXPLORATION_RATE_L3:
            algorithm = 'wcc' if louvain_pred > wcc_pred else 'louvain'
            return AdaptiveDecisionResult(
                action=UpdateAction.INCREMENTAL,
                algorithm=algorithm,
                reason='Exploration: validating predictions',
                confidence=0.4,
                level=DecisionLevel.CONTEXT_AWARE,
                graph_dimensions=dims,
                predictions={'louvain': louvain_pred, 'wcc': wcc_pred},
                key_dimensions=key_dims,
                correlations=self.correlations,
            )
        
        # Select based on prediction
        if louvain_pred >= wcc_pred:
            algorithm = 'louvain'
            confidence = min(0.9, 0.6 + abs(louvain_pred - wcc_pred))
            reason = f'Louvain predicted better ({key_dims})'
        else:
            algorithm = 'wcc'
            confidence = min(0.9, 0.6 + abs(wcc_pred - louvain_pred))
            reason = f'WCC predicted better ({key_dims})'
        
        return AdaptiveDecisionResult(
            action=UpdateAction.INCREMENTAL,
            algorithm=algorithm,
            reason=reason,
            confidence=confidence,
            level=DecisionLevel.CONTEXT_AWARE,
            graph_dimensions=dims,
            predictions={'louvain': louvain_pred, 'wcc': wcc_pred},
            key_dimensions=key_dims,
            correlations=self.correlations,
        )
    
    def _predict_f1(self, algorithm: str, dims: GraphDimensions) -> float:
        """
        Predict F1 based on learned correlations.
        
        Uses weighted combination of dimension values and correlations.
        Falls back to empirical average if correlations are not meaningful.
        """
        # Get empirical average (always needed as baseline or fallback)
        scores = self.algorithm_outcomes.get(algorithm, [])
        empirical = statistics.mean(scores[-5:]) if len(scores) >= 1 else 0.5
        
        # If no correlations learned for this algorithm, use pure empirical
        if algorithm not in self.correlations or not self.correlations[algorithm]:
            return empirical
        
        corrs = self.correlations[algorithm]
        features = dims.get_feature_vector()
        
        # Count meaningful correlations (|corr| > 0.1)
        meaningful_corrs = [(dim, corr) for dim, corr in corrs.items() 
                           if abs(corr) > 0.1 and dim in features]
        
        # If no meaningful correlations, fall back to pure empirical
        if not meaningful_corrs:
            return empirical
        
        # Compute dimension-based prediction
        score = 0.0
        weight = 0.0
        
        for dim_name, corr in meaningful_corrs:
            dim_value = features[dim_name]
            score += dim_value * corr
            weight += abs(corr)
        
        predicted = score / max(weight, 0.001)
        
        # Blend: more weight on empirical when we have few correlations
        blend_weight = min(0.5, len(meaningful_corrs) * 0.1)
        
        return (1 - blend_weight) * empirical + blend_weight * predicted
    
    def _update_correlations(self):
        """
        Update dimension → F1 correlations for each algorithm.
        
        Computes Pearson correlation between each dimension and F1 score.
        """
        for algo in ['louvain', 'wcc']:
            obs = [(d, f1) for d, a, f1 in self.dimension_outcomes if a == algo]
            
            if len(obs) < 5:
                continue
            
            self.correlations[algo] = {}
            
            for dim_name in ['modularity', 'edge_weight_std', 'singleton_ratio',
                            'cross_cluster_edge_ratio', 'giant_component_ratio',
                            'edge_density', 'modularity_delta']:
                try:
                    dim_values = [getattr(d, dim_name, 0) for d, _ in obs]
                    f1_values = [f1 for _, f1 in obs]
                    
                    # Detect constant dimensions (zero variance → Pearson undefined → returns 0.0)
                    if len(set(dim_values)) <= 1:
                        logging.debug(
                            f"Dimension '{dim_name}' is constant ({dim_values[0]:.4f}) for {algo} "
                            f"across {len(obs)} observations — correlation is undefined, treating as 0.0"
                        )
                    
                    corr = self._pearson(dim_values, f1_values)
                    self.correlations[algo][dim_name] = corr
                except Exception:
                    pass
            
            # Log top correlations
            if self.correlations[algo]:
                sorted_corrs = sorted(self.correlations[algo].items(), 
                                     key=lambda x: abs(x[1]), reverse=True)
                top_3 = sorted_corrs[:3]
                logging.info(f"Correlations for {algo}: {top_3}")
    
    def _explain_dimensions(self, dims: GraphDimensions) -> str:
        """Generate human-readable explanation of key dimensions (both subgraphs)."""
        explanations = []
        
        # Person dimensions
        if dims.modularity < 0.3:
            explanations.append(f"low modularity ({dims.modularity:.2f})")
        elif dims.modularity > 0.5:
            explanations.append(f"high modularity ({dims.modularity:.2f})")
        
        if dims.edge_weight_std > 0.2:
            explanations.append(f"high edge variance ({dims.edge_weight_std:.2f})")
        elif dims.edge_weight_std < 0.05:
            explanations.append(f"uniform edges ({dims.edge_weight_std:.2f})")
        
        if dims.singleton_ratio > 0.8:
            explanations.append(f"many singletons ({dims.singleton_ratio:.0%})")
        elif dims.singleton_ratio < 0.3:
            explanations.append(f"few singletons ({dims.singleton_ratio:.0%})")
        
        if dims.giant_component_ratio > 0.3:
            explanations.append(f"large component ({dims.giant_component_ratio:.0%})")
        
        if dims.org_singleton_ratio > 0.8:
            explanations.append(f"org singletons high ({dims.org_singleton_ratio:.0%})")
        elif dims.org_singleton_ratio < 0.3:
            explanations.append(f"org well-grouped ({dims.org_singleton_ratio:.0%})")
        
        if dims.org_giant_component_ratio > 0.3:
            explanations.append(f"org giant component ({dims.org_giant_component_ratio:.0%})")
        
        return "; ".join(explanations) if explanations else "normal structure"
    
    # =========================================================================
    # REBUILD DETECTION — CONSIDERS BOTH SUBGRAPHS
    # =========================================================================
    
    def _check_rebuild(self, dims: GraphDimensions) -> Tuple[bool, str]:
        """
        Check if rebuild is warranted based on multiple indicators.
        
        Returns:
            Tuple of (should_rebuild, reason)
        """
        reasons = []
        severity = 0
        
        # ----- Person subgraph checks -----
        
        # Check 1: Quality trend declining
        if len(self.quality_history) >= 5:
            recent_f1 = [q.get('f1', 0) for q in self.quality_history[-5:]]
            slope = self._compute_slope(recent_f1)
            
            if slope < -0.03:
                reasons.append(f"Person quality declining (slope={slope:.3f})")
                severity += 2
            elif slope < -0.01:
                reasons.append(f"Person quality slightly declining (slope={slope:.3f})")
                severity += 1
        
        # Check 2: Modularity collapse
        if dims.modularity < 0.15:
            reasons.append(f"Person modularity collapsed ({dims.modularity:.3f})")
            severity += 2
        elif dims.modularity < 0.25:
            reasons.append(f"Low person modularity ({dims.modularity:.3f})")
            severity += 1
        
        # Check 3: Rapid modularity decline
        if dims.modularity_delta < -0.1:
            reasons.append(f"Person modularity dropping ({dims.modularity_delta:.3f}/day)")
            severity += 2
        
        # Check 4: High cluster churn
        if dims.cluster_churn_rate > 0.2:
            reasons.append(f"High person cluster churn ({dims.cluster_churn_rate:.0%})")
            severity += 1
        
        # Check 5: Giant component growing (over-merging)
        if dims.giant_component_ratio > 0.5:
            reasons.append(f"Person giant component ({dims.giant_component_ratio:.0%})")
            severity += 1
        
        # Check 6: Org quality declining
        if len(self.org_quality_history) >= 5:
            recent_org_f1 = [q.get('f1', 0) for q in self.org_quality_history[-5:]]
            org_slope = self._compute_slope(recent_org_f1)
            
            if org_slope < -0.03:
                reasons.append(f"Org quality declining (slope={org_slope:.3f})")
                severity += 1  # Lower weight than person — org is more stable
        
        # Check 7: Org giant component (over-merging orgs)
        if dims.org_giant_component_ratio > 0.5:
            reasons.append(f"Org giant component ({dims.org_giant_component_ratio:.0%})")
            severity += 1
        
        # Check 8: Org modularity collapse
        if dims.org_modularity < 0.15 and dims.org_total_edges > 0:
            reasons.append(f"Org modularity collapsed ({dims.org_modularity:.3f})")
            severity += 1
        
        # ----- Historical rebuild effectiveness -----
        
        if self.rebuild_history:
            recent_rebuilds = self.rebuild_history[-3:]
            helped_count = sum(1 for r in recent_rebuilds if r.get('helped', False))
            if helped_count < len(recent_rebuilds) / 2:
                severity -= 1
                reasons.append("(rebuilds historically unhelpful)")
        
        should_rebuild = severity >= 3
        reason = "; ".join(reasons) if reasons else "Structure healthy"
        
        return (should_rebuild, reason)
    
    def _rebuild_decision(self, reason: str, dims: GraphDimensions) -> AdaptiveDecisionResult:
        """Create rebuild decision result."""
        return AdaptiveDecisionResult(
            action=UpdateAction.FULL_REBUILD,
            algorithm='louvain',  # Safe choice for rebuilds
            reason=f'Rebuild triggered: {reason}',
            confidence=0.8,
            level=DecisionLevel.EXPLORATION,  # Rebuilds transcend levels
            graph_dimensions=dims,
        )
    
    # =========================================================================
    # UTILITIES
    # =========================================================================
    
    @staticmethod
    def _pearson(x: List[float], y: List[float]) -> float:
        """Compute Pearson correlation coefficient."""
        n = len(x)
        if n < 3:
            return 0.0
        
        mean_x = sum(x) / n
        mean_y = sum(y) / n
        
        num = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
        den_x = sum((xi - mean_x) ** 2 for xi in x) ** 0.5
        den_y = sum((yi - mean_y) ** 2 for yi in y) ** 0.5
        
        if den_x * den_y == 0:
            return 0.0
        
        return num / (den_x * den_y)
    
    @staticmethod
    def _compute_slope(values: List[float]) -> float:
        """Compute linear regression slope."""
        n = len(values)
        if n < 2:
            return 0.0
        
        x = list(range(n))
        mean_x = sum(x) / n
        mean_y = sum(values) / n
        
        num = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, values))
        den = sum((xi - mean_x) ** 2 for xi in x)
        
        return num / den if den != 0 else 0.0
    
    # =========================================================================
    # EXPORT & ANALYSIS — NOW INCLUDES ORG DATA
    # =========================================================================
    
    def get_analysis_export(self) -> Dict[str, Any]:
        """
        Export all data for analysis/visualization.
        
        Returns:
            Dict with complete history and learned correlations
        """
        return {
            'metadata': {
                'database': self.database,
                'total_days': self.day_count,
                'current_level': self._get_current_level().value,
                'version': '3.0-unified',
            },
            'quality_history': self.quality_history,
            'org_quality_history': self.org_quality_history,
            'algorithm_outcomes': {
                'louvain': self.algorithm_outcomes['louvain'],
                'wcc': self.algorithm_outcomes['wcc'],
            },
            'dimension_history': [d.to_dict() for d in self.dimension_tracker.history],
            'correlations': self.correlations,
            'rebuild_history': self.rebuild_history,
            'summary': {
                'louvain_avg_f1': (
                    statistics.mean(self.algorithm_outcomes['louvain'][-5:])
                    if self.algorithm_outcomes['louvain'] else 0
                ),
                'wcc_avg_f1': (
                    statistics.mean(self.algorithm_outcomes['wcc'][-5:])
                    if self.algorithm_outcomes['wcc'] else 0
                ),
                'total_rebuilds': len(self.rebuild_history),
                'helpful_rebuilds': sum(1 for r in self.rebuild_history if r.get('helped', False)),
                'org_final_f1': (
                    self.org_quality_history[-1].get('f1', 0)
                    if self.org_quality_history else 0
                ),
                'org_avg_f1': (
                    statistics.mean([q.get('f1', 0) for q in self.org_quality_history[-5:]])
                    if self.org_quality_history else 0
                ),
            }
        }
    
    def reset(self):
        """Reset engine state for new experiment."""
        self.day_count = 0
        self.quality_history = []
        self.org_quality_history = []
        self.algorithm_outcomes = {'louvain': [], 'wcc': []}
        self.dimension_tracker.reset()
        self.dimension_outcomes = []
        self.correlations = {}
        self.rebuild_history = []
        self.last_algorithm = None
        self.last_dimensions = None
        self.last_action = None
        
        logging.info("AdaptiveDecisionEngine state reset.")


# =============================================================================
# FACTORY FUNCTION
# =============================================================================

def create_decision_engine(
    mode: str,
    driver,
    database: str,
    policies: Optional[Any] = None
) -> Any:
    """
    Factory function to create the appropriate decision engine.
    
    Args:
        mode: 'rule', 'gim', or 'adaptive'
        driver: Neo4j driver
        database: Database name
        policies: Policies for rule-based engine
        
    Returns:
        Decision engine instance
    """
    if mode == 'adaptive':
        logging.info("Creating Adaptive decision engine v3.0 — unified Person+Org")
        return AdaptiveDecisionEngine(driver, database)
    elif mode == 'gim':
        logging.info("Creating GIM decision engine")
        from gim_decision_adapter import GIMDecisionAdapter
        return GIMDecisionAdapter(driver, database)
    else:
        logging.info("Creating Rule-based decision engine")
        from update_decision_engine import UpdateDecisionEngine, create_default_policies
        if policies is None:
            policies = create_default_policies()
        return UpdateDecisionEngine(policies)


# =============================================================================
# CLI TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("ADAPTIVE DECISION ENGINE — UNIFIED (Person + Org)")
    print("=" * 70)
    
    print("\n--- Decision Levels ---")
    print("Level 1 (Days 0-5):   Exploration - alternate algorithms")
    print("Level 2 (Days 5-15):  Outcome-Based - use best average F1")
    print("Level 3 (Days 15+):   Context-Aware - predict from graph dimensions")
    
    print("\n--- Person Dimensions Tracked ---")
    dims = GraphDimensions()
    for field_name in dims.get_feature_vector().keys():
        print(f"  • {field_name}")
    
    print("\n--- Organization Dimensions Tracked ---")
    for field_name in dims.get_org_feature_vector().keys():
        print(f"  • {field_name}")
    
    print("\n--- Usage ---")
    print("  from adaptive_decision_engine import AdaptiveDecisionEngine")
    print("  ")
    print("  engine = AdaptiveDecisionEngine(driver, database='synthetic')")
    print("  ")
    print("  # Each day:")
    print("  decision = engine.decide()")
    print("  print(decision.algorithm)  # 'louvain' or 'wcc'")
    print("  ")
    print("  # After person evaluation:")
    print("  engine.record_outcome({'f1': 0.76, 'precision': 0.88, 'recall': 0.67})")
    print("  ")
    print("  # After org evaluation:")
    print("  engine.record_org_outcome({'f1': 0.86, 'precision': 0.90, 'recall': 0.82})")
    
    print("\n" + "=" * 70)