"""
Evaluation Metrics for Entity Resolution and Graph Quality

This module provides metrics for evaluating:
1. Entity resolution quality against ground truth
2. Full-text search vs brute-force comparison
3. Graph explainability and freshness

Usage:
    from mlops_evaluation.evaluation_metrics import (
        EntityResolutionEvaluator,
        FullTextSearchEvaluator,
        ExplainabilityMetricsCollector
    )
    
    evaluator = EntityResolutionEvaluator(ground_truth_path='ground_truth.json')
    results = evaluator.evaluate_clusters(predicted_clusters)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Any, Optional
from collections import defaultdict
import csv
import json
import logging
import time

logging.basicConfig(level=logging.INFO)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class ClusteringMetrics:
    """Metrics for clustering/entity resolution quality."""
    
    # Standard metrics
    precision: float = 0.0      # TP / (TP + FP)
    recall: float = 0.0         # TP / (TP + FN)
    f1_score: float = 0.0       # 2 * P * R / (P + R)
    
    # Cluster-level metrics
    adjusted_rand_index: float = 0.0
    normalized_mutual_info: float = 0.0
    
    # Counts
    true_positives: int = 0     # Correctly linked pairs
    false_positives: int = 0    # Incorrectly linked pairs
    false_negatives: int = 0    # Missed links
    
    # Cluster statistics
    num_predicted_clusters: int = 0
    num_ground_truth_clusters: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'precision': round(self.precision, 4),
            'recall': round(self.recall, 4),
            'f1_score': round(self.f1_score, 4),
            'adjusted_rand_index': round(self.adjusted_rand_index, 4),
            'true_positives': self.true_positives,
            'false_positives': self.false_positives,
            'false_negatives': self.false_negatives,
            'num_predicted_clusters': self.num_predicted_clusters,
            'num_ground_truth_clusters': self.num_ground_truth_clusters,
        }


@dataclass
class EdgePredictionMetrics:
    """Metrics for similarity edge prediction."""
    
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    
    # Timing
    execution_time_sec: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'precision': round(self.precision, 4),
            'recall': round(self.recall, 4),
            'f1_score': round(self.f1_score, 4),
            'true_positives': self.true_positives,
            'false_positives': self.false_positives,
            'false_negatives': self.false_negatives,
            'execution_time_sec': round(self.execution_time_sec, 3),
        }


@dataclass
class SearchComparisonResult:
    """Results from comparing full-text search vs brute-force."""
    
    fulltext_metrics: EdgePredictionMetrics = field(default_factory=EdgePredictionMetrics)
    bruteforce_metrics: EdgePredictionMetrics = field(default_factory=EdgePredictionMetrics)
    
    # Comparison
    speedup_factor: float = 0.0       # BF_time / FT_time
    recall_loss: float = 0.0          # BF_recall - FT_recall
    precision_gain: float = 0.0       # FT_precision - BF_precision
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'fulltext': self.fulltext_metrics.to_dict(),
            'bruteforce': self.bruteforce_metrics.to_dict(),
            'speedup_factor': round(self.speedup_factor, 2),
            'recall_loss': round(self.recall_loss, 4),
            'precision_gain': round(self.precision_gain, 4),
        }


# =============================================================================
# ENTITY RESOLUTION EVALUATOR
# =============================================================================

class EntityResolutionEvaluator:
    """
    Evaluates entity resolution quality against ground truth.
    
    Supports two evaluation modes:
    1. Pairwise: Compare predicted pairs to ground truth pairs
    2. Cluster: Compare predicted clusters to ground truth clusters
    """
    
    def __init__(self, ground_truth_path: Optional[str] = None):
        """
        Initialize evaluator.

        Args:
            ground_truth_path: Path to ground_truth.json from synthetic generator
        """
        self.ground_truth = None
        self.ground_truth_clusters = {}
        self.expected_pairs: Set[Tuple[str, str]] = set()
        self.record_to_entity: Dict[str, str] = {}

        # Per-day ground truth slicing support
        self._full_expected_pairs: Set[Tuple[str, str]] = set()
        self._full_record_to_entity: Dict[str, str] = {}
        self._record_batch_days: Dict[str, int] = {}
        self._current_day_filter: Optional[int] = None

        if ground_truth_path:
            self.load_ground_truth(ground_truth_path)
    
    def load_ground_truth(self, filepath: str):
        """Load ground truth from JSON file.
        
        Supports two formats:
        1. Old format: {"expected_clusters": {"entity_id": ["rec1", "rec2"]}}
        2. New format: {"entities": {"entity_id": {"record_ids": ["rec1", "rec2"]}}}
        """
        with open(filepath) as f:
            self.ground_truth = json.load(f)
        
        # Build expected pairs (all pairs within same true entity)
        self.expected_pairs = set()
        self.record_to_entity = {}
        
        # Handle both formats
        if 'expected_clusters' in self.ground_truth:
            # Old format: direct mapping
            clusters = self.ground_truth['expected_clusters']
        elif 'entities' in self.ground_truth:
            # New format from integrated_synthetic_generator
            clusters = {
                entity_id: entity_data['record_ids']
                for entity_id, entity_data in self.ground_truth['entities'].items()
            }
        elif 'clusters' in self.ground_truth:
            # Alternative format
            clusters = self.ground_truth['clusters']
        else:
            raise ValueError("Ground truth must have 'expected_clusters', 'entities', or 'clusters' key")
        
        for entity_id, record_ids in clusters.items():
            for rid in record_ids:
                self.record_to_entity[rid] = entity_id
            
            # All pairs within cluster
            for i, r1 in enumerate(record_ids):
                for r2 in record_ids[i+1:]:
                    pair = tuple(sorted([r1, r2]))
                    self.expected_pairs.add(pair)
        
        logging.info(f"Loaded ground truth: {len(self.record_to_entity)} records, "
                     f"{len(self.expected_pairs)} expected pairs")

        # Store full pairs for day-filter reset
        self._full_expected_pairs = set(self.expected_pairs)
        self._full_record_to_entity = dict(self.record_to_entity)

        # Store clusters for later reference
        self.ground_truth_clusters = clusters
    
    def load_record_batch_days(self, csv_path: str, record_id_col: str = 'RECORD_ID',
                               batch_day_col: str = 'BATCH_DAY'):
        """Load BATCH_DAY mapping from a synthetic records CSV.

        This enables per-day ground truth slicing: at each evaluation day t,
        only records with BATCH_DAY <= t are included in the expected pairs,
        so early days are not penalized for records that haven't arrived yet.

        Args:
            csv_path: Path to the synthetic records CSV (person or org).
            record_id_col: Column name for record IDs (default: RECORD_ID).
            batch_day_col: Column name for batch day (default: BATCH_DAY).
        """
        self._record_batch_days = {}
        with open(csv_path, encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                rid = row[record_id_col]
                bd = int(row[batch_day_col])
                self._record_batch_days[rid] = bd
        logging.info(f"Loaded batch days for {len(self._record_batch_days)} records from {csv_path}")

    def set_day_filter(self, day: int):
        """Filter expected pairs to only include records with BATCH_DAY <= day.

        This implements per-day ground truth slicing: entities whose records
        haven't arrived by day t are excluded, and multi-record entities are
        evaluated only on the subset of records that have arrived.

        Args:
            day: The current simulation day. Only records with BATCH_DAY <= day
                 are included in the ground truth for this evaluation.
        """
        if not self._record_batch_days:
            return  # No batch day info loaded — use full ground truth

        self._current_day_filter = day
        arrived_records = {rid for rid, bd in self._record_batch_days.items() if bd <= day}

        # Rebuild expected pairs and record_to_entity using only arrived records
        self.expected_pairs = set()
        self.record_to_entity = {}

        for entity_id, record_ids in self.ground_truth_clusters.items():
            arrived_for_entity = [rid for rid in record_ids if rid in arrived_records]
            if not arrived_for_entity:
                continue
            for rid in arrived_for_entity:
                self.record_to_entity[rid] = entity_id
            # Generate pairs only among arrived records
            for i, r1 in enumerate(arrived_for_entity):
                for r2 in arrived_for_entity[i + 1:]:
                    pair = tuple(sorted([r1, r2]))
                    self.expected_pairs.add(pair)

        logging.debug(f"Day {day} filter: {len(arrived_records)} arrived records, "
                      f"{len(self.expected_pairs)} expected pairs "
                      f"(full: {len(self._full_expected_pairs)})")

    def reset_day_filter(self):
        """Restore full expected pairs (undo set_day_filter)."""
        self.expected_pairs = set(self._full_expected_pairs)
        self.record_to_entity = dict(self._full_record_to_entity)
        self._current_day_filter = None

    def evaluate_clusters(
        self,
        predicted_clusters: Dict[str, List[str]]
    ) -> ClusteringMetrics:
        """
        Evaluate predicted clusters against ground truth.
        
        Args:
            predicted_clusters: Dict mapping cluster_id to list of record_ids
            
        Returns:
            ClusteringMetrics with precision, recall, F1, etc.
        """
        if not self.ground_truth:
            raise ValueError("Ground truth not loaded. Call load_ground_truth() first.")
        
        # Convert predicted clusters to pairs
        predicted_pairs: Set[Tuple[str, str]] = set()
        for cluster_id, record_ids in predicted_clusters.items():
            for i, r1 in enumerate(record_ids):
                for r2 in record_ids[i+1:]:
                    pair = tuple(sorted([r1, r2]))
                    predicted_pairs.add(pair)
        
        # Compute metrics
        true_positives = len(predicted_pairs & self.expected_pairs)
        false_positives = len(predicted_pairs - self.expected_pairs)
        false_negatives = len(self.expected_pairs - predicted_pairs)
        
        precision = true_positives / max(1, true_positives + false_positives)
        recall = true_positives / max(1, true_positives + false_negatives)
        f1 = 2 * precision * recall / max(0.001, precision + recall)
        
        # Compute ARI (Adjusted Rand Index)
        ari = self._compute_adjusted_rand_index(predicted_clusters)
        
        return ClusteringMetrics(
            precision=precision,
            recall=recall,
            f1_score=f1,
            adjusted_rand_index=ari,
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
            num_predicted_clusters=len(predicted_clusters),
            num_ground_truth_clusters=len(self.ground_truth_clusters),
        )
    
    def evaluate_edges(
        self,
        predicted_edges: List[Tuple[str, str, float]]
    ) -> EdgePredictionMetrics:
        """
        Evaluate predicted similarity edges against ground truth.
        
        Args:
            predicted_edges: List of (record1, record2, similarity_score) tuples
            
        Returns:
            EdgePredictionMetrics
        """
        if not self.ground_truth:
            raise ValueError("Ground truth not loaded.")
        
        # Get expected edges (true positive edges from same entity)
        expected_edge_set = set()
        for edge in self.ground_truth['expected_edges']:
            if edge['same_entity']:
                pair = tuple(sorted([edge['source'], edge['target']]))
                expected_edge_set.add(pair)
        
        # Convert predicted to set
        predicted_set = set()
        for r1, r2, score in predicted_edges:
            pair = tuple(sorted([r1, r2]))
            predicted_set.add(pair)
        
        true_positives = len(predicted_set & expected_edge_set)
        false_positives = len(predicted_set - expected_edge_set)
        false_negatives = len(expected_edge_set - predicted_set)
        
        precision = true_positives / max(1, true_positives + false_positives)
        recall = true_positives / max(1, true_positives + false_negatives)
        f1 = 2 * precision * recall / max(0.001, precision + recall)
        
        return EdgePredictionMetrics(
            precision=precision,
            recall=recall,
            f1_score=f1,
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
        )
    
    def _compute_adjusted_rand_index(
        self, 
        predicted_clusters: Dict[str, List[str]]
    ) -> float:
        """
        Compute Adjusted Rand Index between predicted and ground truth clustering.
        """
        # Build record -> predicted cluster mapping
        record_to_predicted = {}
        for cid, records in predicted_clusters.items():
            for r in records:
                record_to_predicted[r] = cid
        
        # Get common records
        common_records = set(record_to_predicted.keys()) & set(self.record_to_entity.keys())
        
        if len(common_records) < 2:
            return 0.0
        
        # Compute contingency table
        contingency = defaultdict(lambda: defaultdict(int))
        for r in common_records:
            pred_cluster = record_to_predicted[r]
            true_cluster = self.record_to_entity[r]
            contingency[pred_cluster][true_cluster] += 1
        
        # Compute ARI using contingency table
        n = len(common_records)
        
        # Row sums (predicted cluster sizes)
        a = defaultdict(int)
        for pred_c, true_counts in contingency.items():
            a[pred_c] = sum(true_counts.values())
        
        # Column sums (true cluster sizes)
        b = defaultdict(int)
        for pred_c, true_counts in contingency.items():
            for true_c, count in true_counts.items():
                b[true_c] += count
        
        # Compute index
        index = sum(
            self._comb2(count)
            for true_counts in contingency.values()
            for count in true_counts.values()
        )
        
        sum_a = sum(self._comb2(v) for v in a.values())
        sum_b = sum(self._comb2(v) for v in b.values())
        
        expected_index = sum_a * sum_b / max(1, self._comb2(n))
        max_index = (sum_a + sum_b) / 2
        
        if max_index == expected_index:
            return 1.0 if index == expected_index else 0.0
        
        ari = (index - expected_index) / (max_index - expected_index)
        return max(0.0, min(1.0, ari))
    
    @staticmethod
    def _comb2(n: int) -> int:
        """Compute C(n, 2) = n*(n-1)/2"""
        return n * (n - 1) // 2 if n >= 2 else 0


# =============================================================================
# FULL-TEXT SEARCH EVALUATOR
# =============================================================================

class FullTextSearchEvaluator:
    """
    Compare full-text search approach to brute-force for entity resolution.
    
    This evaluates the trade-off between:
    - Speed: How much faster is full-text search?
    - Quality: How much recall is lost by not checking all pairs?
    """
    
    SIMILARITY_THRESHOLD = 0.695  # Production threshold (from people_cluster.py). Not used in the experiment pipeline; the experiment runner uses --person-threshold (default 0.90).
    
    def __init__(self, records: List[Dict[str, Any]], ground_truth: Dict[str, Any]):
        """
        Initialize evaluator.
        
        Args:
            records: List of record dicts with 'record_id' and 'full_name'
            ground_truth: Ground truth dict from synthetic generator
        """
        self.records = [r for r in records if r.get('full_name')]
        self.ground_truth = ground_truth
        
        # Build expected edges
        self.expected_edges = set()
        for edge in ground_truth['expected_edges']:
            if edge['same_entity']:
                pair = tuple(sorted([edge['source'], edge['target']]))
                self.expected_edges.add(pair)
    
    def evaluate_bruteforce(self) -> EdgePredictionMetrics:
        """
        Evaluate brute-force pairwise comparison.
        
        Computes similarity for ALL pairs - O(n²) complexity.
        """
        start_time = time.time()
        
        found_edges = set()
        n = len(self.records)
        
        for i in range(n):
            for j in range(i + 1, n):
                r1, r2 = self.records[i], self.records[j]
                score = self._sorensen_dice(r1['full_name'], r2['full_name'])
                
                if score > self.SIMILARITY_THRESHOLD:
                    pair = tuple(sorted([r1['record_id'], r2['record_id']]))
                    found_edges.add(pair)
        
        execution_time = time.time() - start_time
        
        return self._compute_metrics(found_edges, execution_time)
    
    def evaluate_fulltext_simulation(
        self, 
        candidate_limit: int = 100,
        fuzzy_threshold: float = 0.65
    ) -> EdgePredictionMetrics:
        """
        Simulate full-text search approach.
        
        For each record, only compare to "candidates" (simulated by name similarity).
        This is O(n * k) where k << n.
        
        Args:
            candidate_limit: Max candidates to consider per record
            fuzzy_threshold: Threshold for candidate selection
        """
        start_time = time.time()
        
        found_edges = set()
        
        # Build name index for candidate retrieval
        # In real system, this is Lucene full-text index
        name_to_records = defaultdict(list)
        for r in self.records:
            # Index by name tokens (simplified simulation)
            tokens = r['full_name'].lower().split()
            for token in tokens:
                name_to_records[token].append(r)
        
        # For each record, find candidates and compute similarity
        for record in self.records:
            candidates = self._get_candidates(record, name_to_records, candidate_limit)
            
            for candidate in candidates:
                if candidate['record_id'] >= record['record_id']:
                    continue  # Avoid duplicates
                
                score = self._sorensen_dice(record['full_name'], candidate['full_name'])
                
                if score > self.SIMILARITY_THRESHOLD:
                    pair = tuple(sorted([record['record_id'], candidate['record_id']]))
                    found_edges.add(pair)
        
        execution_time = time.time() - start_time
        
        return self._compute_metrics(found_edges, execution_time)
    
    def _get_candidates(
        self, 
        record: Dict, 
        name_index: Dict[str, List[Dict]],
        limit: int
    ) -> List[Dict]:
        """Get candidate records for comparison (simulates full-text search)."""
        candidates = set()
        tokens = record['full_name'].lower().split()
        
        for token in tokens:
            # Get records that share this token
            for candidate in name_index.get(token, []):
                if candidate['record_id'] != record['record_id']:
                    candidates.add(candidate['record_id'])
                
                if len(candidates) >= limit:
                    break
            
            if len(candidates) >= limit:
                break
        
        # Return actual record objects
        id_to_record = {r['record_id']: r for r in self.records}
        return [id_to_record[rid] for rid in candidates if rid in id_to_record]
    
    def _compute_metrics(
        self, 
        found_edges: Set[Tuple[str, str]], 
        execution_time: float
    ) -> EdgePredictionMetrics:
        """Compute metrics for found edges."""
        true_positives = len(found_edges & self.expected_edges)
        false_positives = len(found_edges - self.expected_edges)
        false_negatives = len(self.expected_edges - found_edges)
        
        precision = true_positives / max(1, true_positives + false_positives)
        recall = true_positives / max(1, true_positives + false_negatives)
        f1 = 2 * precision * recall / max(0.001, precision + recall)
        
        return EdgePredictionMetrics(
            precision=precision,
            recall=recall,
            f1_score=f1,
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
            execution_time_sec=execution_time,
        )
    
    def compare(self, candidate_limit: int = 100) -> SearchComparisonResult:
        """
        Run both approaches and compare.
        
        Returns:
            SearchComparisonResult with metrics for both approaches
        """
        logging.info("Running full-text search simulation...")
        ft_metrics = self.evaluate_fulltext_simulation(candidate_limit)
        
        logging.info("Running brute-force comparison...")
        bf_metrics = self.evaluate_bruteforce()
        
        speedup = bf_metrics.execution_time_sec / max(0.001, ft_metrics.execution_time_sec)
        recall_loss = bf_metrics.recall - ft_metrics.recall
        precision_gain = ft_metrics.precision - bf_metrics.precision
        
        return SearchComparisonResult(
            fulltext_metrics=ft_metrics,
            bruteforce_metrics=bf_metrics,
            speedup_factor=speedup,
            recall_loss=recall_loss,
            precision_gain=precision_gain,
        )
    
    @staticmethod
    def _sorensen_dice(s1: str, s2: str) -> float:
        """Compute Sørensen-Dice similarity."""
        if not s1 or not s2:
            return 0.0
        
        def bigrams(s):
            s = s.lower()
            return set(s[i:i+2] for i in range(len(s)-1))
        
        b1, b2 = bigrams(s1), bigrams(s2)
        if not b1 or not b2:
            return 0.0
        
        intersection = len(b1 & b2)
        return (2.0 * intersection) / (len(b1) + len(b2))


# =============================================================================
# EXPLAINABILITY METRICS COLLECTOR
# =============================================================================

class ExplainabilityMetricsCollector:
    """
    Collect explainability metrics from Neo4j graph.
    
    Queries the graph to compute:
    - Entity coverage
    - Orphan ratio
    - Cluster coherence (modularity)
    - Resolution completeness
    """
    
    def __init__(self, driver, database: str = "neo4j"):
        """
        Initialize collector.
        
        Args:
            driver: Neo4j driver instance
            database: Database name
        """
        self.driver = driver
        self.database = database
    
    def collect(self) -> Dict[str, Any]:
        """Collect all explainability metrics."""
        with self.driver.session(database=self.database) as session:
            metrics = {}
            
            # Entity coverage and orphan ratio
            coverage_query = """
            MATCH (pr:PersonRecord)
            WITH count(pr) as total_records
            MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(:Person)
            WITH total_records, count(pr) as resolved_records
            RETURN 
                total_records,
                resolved_records,
                toFloat(resolved_records) / total_records as entity_coverage,
                toFloat(total_records - resolved_records) / total_records as orphan_ratio
            """
            result = session.run(coverage_query).single()
            if result:
                metrics['total_records'] = result['total_records']
                metrics['resolved_records'] = result['resolved_records']
                metrics['entity_coverage'] = result['entity_coverage'] or 0.0
                metrics['orphan_ratio'] = result['orphan_ratio'] or 0.0
            
            # Cluster statistics
            cluster_query = """
            MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
            WITH p, count(pr) as cluster_size
            RETURN 
                count(p) as total_clusters,
                avg(cluster_size) as avg_cluster_size,
                sum(CASE WHEN cluster_size = 1 THEN 1 ELSE 0 END) as singleton_clusters
            """
            result = session.run(cluster_query).single()
            if result:
                metrics['total_clusters'] = result['total_clusters'] or 0
                metrics['avg_cluster_size'] = result['avg_cluster_size'] or 0.0
                metrics['singleton_clusters'] = result['singleton_clusters'] or 0
                metrics['singleton_ratio'] = (
                    result['singleton_clusters'] / max(1, result['total_clusters'])
                )
            
            # Modularity (if Louvain was run)
            modularity_query = """
            MATCH (pr:PersonRecord)
            WHERE pr.louvain IS NOT NULL
            RETURN count(pr) as records_with_louvain
            """
            result = session.run(modularity_query).single()
            metrics['records_with_louvain'] = result['records_with_louvain'] if result else 0
            
            # Relationship density
            density_query = """
            MATCH (pr:PersonRecord)
            WITH count(pr) as n
            MATCH ()-[r:IS_SIMILAR_TO]->()
            WITH n, count(r) as edges
            RETURN 
                n,
                edges,
                toFloat(edges) / (n * (n - 1) / 2) as density
            """
            result = session.run(density_query).single()
            if result:
                metrics['similarity_edges'] = result['edges'] or 0
                metrics['relationship_density'] = result['density'] or 0.0
            
            return metrics
    
    def compute_composite_score(self, metrics: Dict[str, Any]) -> float:
        """Compute composite explainability score from metrics."""
        return (
            0.4 * metrics.get('entity_coverage', 0) +
            0.3 * (1 - metrics.get('singleton_ratio', 1)) +
            0.2 * (1 - metrics.get('orphan_ratio', 1)) +
            0.1 * min(1.0, metrics.get('avg_cluster_size', 1) / 5)
        )


# =============================================================================
# MAIN / CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate entity resolution against ground truth")
    parser.add_argument('--ground-truth', required=True, help='Path to ground_truth.json')
    
    # Option 1: From file
    parser.add_argument('--predicted', help='Path to predicted_clusters.json')
    
    # Option 2: From database
    parser.add_argument('--uri', default='bolt://localhost:7687', help='Neo4j URI')
    parser.add_argument('--user', default='neo4j', help='Neo4j username')
    parser.add_argument('--password', help='Neo4j password')
    parser.add_argument('--database', default='synthetic', help='Neo4j database')
    parser.add_argument('--entity-type', default='person', choices=['person', 'organization'], 
                        help='Entity type to evaluate')
    
    args = parser.parse_args()
    
    # Get predicted clusters
    if args.predicted:
        # Load from file
        with open(args.predicted) as f:
            predicted = json.load(f)
        print(f"Loaded {len(predicted)} predicted clusters from file")
    elif args.password:
        # Load from database
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
        
        predicted = {}
        with driver.session(database=args.database) as session:
            if args.entity_type == 'person':
                result = session.run('''
                    MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
                    RETURN p.clusterId as cluster_id, collect(pr.id) as record_ids
                ''')
            else:
                result = session.run('''
                    MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
                    RETURN og.clusterId as cluster_id, collect(o.id) as record_ids
                ''')
            
            for record in result:
                predicted[record['cluster_id']] = record['record_ids']
        
        driver.close()
        print(f"Loaded {len(predicted)} predicted clusters from database")
    else:
        parser.error("Either --predicted or --password (for database) is required")
    
    # Load ground truth
    evaluator = EntityResolutionEvaluator(args.ground_truth)
    
    # Evaluate
    metrics = evaluator.evaluate_clusters(predicted)
    
    print("\n" + "=" * 60)
    print(f"ENTITY RESOLUTION EVALUATION ({args.entity_type.upper()})")
    print("=" * 60)
    print(json.dumps(metrics.to_dict(), indent=2))
    print("=" * 60)