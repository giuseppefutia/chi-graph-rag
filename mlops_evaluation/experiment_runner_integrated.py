"""
Integrated Experiment Runner for Knowledge Graph MLOps - UPDATED

This module orchestrates the complete experimental workflow WITH profiling integration.
Now supports BOTH Person and Organization entity resolution.

UPDATES from original:
- Supports Person + Organization experiments
- Uses integrated synthetic data format (separate person/org CSVs)
- Evaluates both entity types against ground truth
- Tracks cross-entity relationship quality
- Includes heap profiling fix
- UPDATED: Uses consolidated profilers package

Workflow:
1. Load synthetic data (PersonRecords + OrgRecords)
2. Query Decision Engine with historical metrics
3. Run profiled importers (captures timing, memory, heap)
4. Evaluate against ground truth (both entity types)
5. Store all metrics in MetricsStore
6. Feed back to Decision Engine for adaptive thresholds
7. Generate comprehensive reports

Usage:
    from mlops_evaluation.experiment_runner_integrated import (
        IntegratedExperimentRunner, IntegratedExperimentConfig
    )
    
    config = IntegratedExperimentConfig(
        experiment_name="integrated_experiment",
        person_data_path="data/synthetic/synthetic_person_records.csv",
        org_data_path="data/synthetic/synthetic_org_records.csv",
        ground_truth_path="data/synthetic/ground_truth.json",
        output_dir="results/",
        neo4j_password="password",
    )
    
    runner = IntegratedExperimentRunner(config)
    report = runner.run()
"""

import json
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Suppress Neo4j deprecation warnings
logging.getLogger('neo4j.notifications').setLevel(logging.ERROR)
logging.getLogger('neo4j').setLevel(logging.WARNING)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class EntityDayResult:
    """Results from a single day's update for ONE entity type."""
    
    entity_type: str  # "person" or "organization"
    day: int
    timestamp: str = ""
    
    # Processing stats
    records_processed: int = 0
    skipped: bool = False
    
    # Profiler metrics
    duration_sec: float = 0.0
    peak_memory_mb: float = 0.0
    step_count: int = 0
    failed_steps: int = 0
    
    # Neo4j metrics
    heap_used_initial_mb: float = 0.0
    heap_used_peak_mb: float = 0.0
    heap_used_delta_mb: float = 0.0
    
    # Step timings
    step_timings: Dict[str, float] = field(default_factory=dict)
    
    # Entity metrics
    similarity_relationships: int = 0
    clusters_created: int = 0
    wcc_component_count: int = 0
    affected_records: int = 0
    
    # Quality metrics (vs ground truth)
    resolution_precision: float = 0.0
    resolution_recall: float = 0.0
    resolution_f1: float = 0.0
    
    # Explainability
    explainability_score: float = 0.0
    orphan_ratio: float = 0.0
    singleton_ratio: float = 0.0
    
    # Graph state
    total_records: int = 0
    total_clusters: int = 0
    
    # Decision metrics
    update_decision: str = ""
    clustering_algorithm: str = ""
    decision_reason: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IntegratedDayResult:
    """Results from a single day's update - BOTH entity types."""
    
    day: int
    timestamp: str = ""
    
    # Decision engine results
    skipped: bool = False
    skip_reason: str = ""
    update_decision: str = ""
    clustering_algorithm: str = ""
    decision_reason: str = ""
    
    # Per-entity results
    person_result: Optional[EntityDayResult] = None
    org_result: Optional[EntityDayResult] = None
    
    # Cross-entity metrics
    cross_entity_links_created: int = 0
    cross_entity_links_updated: int = 0
    
    # Combined metrics
    total_duration_sec: float = 0.0
    total_records_processed: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        d = {
            'day': self.day,
            'timestamp': self.timestamp,
            'skipped': self.skipped,
            'skip_reason': self.skip_reason,
            'update_decision': self.update_decision,
            'clustering_algorithm': self.clustering_algorithm,
            'decision_reason': self.decision_reason,
            'person_result': self.person_result.to_dict() if self.person_result else None,
            'org_result': self.org_result.to_dict() if self.org_result else None,
            'cross_entity_links_created': self.cross_entity_links_created,
            'cross_entity_links_updated': self.cross_entity_links_updated,
            'total_duration_sec': self.total_duration_sec,
            'total_records_processed': self.total_records_processed,
        }
        return d


@dataclass
class IntegratedExperimentConfig:
    """Configuration for an integrated experiment run."""
    
    experiment_name: str
    
    # Data paths - now separate for person and org
    person_data_path: str
    org_data_path: Optional[str] = None  # Optional - can run person-only
    ground_truth_path: str = ""  # Legacy: single combined file
    person_ground_truth_path: str = ""  # NEW: separate person ground truth
    org_ground_truth_path: str = ""  # NEW: separate org ground truth
    output_dir: str = "./results"
    
    # Legacy support: single file path
    synthetic_data_path: Optional[str] = None  # For backward compatibility
    
    # Database management
    clear_database: bool = False  # Clear database before running
    
    # Simulation parameters
    num_days: int = 30
    initial_load_day: int = 0
    
    # Entity types to process
    process_persons: bool = True
    process_orgs: bool = True
    process_cross_entity: bool = True
    
    # Update strategy
    update_strategy: str = "incremental"  # "incremental", "full_rebuild", "adaptive"
    
    # Clustering algorithm
    clustering_algorithm: str = "adaptive"  # "louvain", "wcc", "adaptive"
    
    # Metrics store
    metrics_store_path: str = "./metrics_store"
    
    # Decision engine
    use_decision_engine: bool = True
    
    # Policy thresholds
    min_record_delta: int = 50
    max_staleness_hours: float = 24
    
    # Neo4j connection
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_database: str = "synthetic"
    
    # W&B integration
    enable_wandb: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['neo4j_password'] = '***'
        return d


@dataclass
class IntegratedExperimentReport:
    """Complete report from an integrated experiment run."""
    
    config: IntegratedExperimentConfig = None
    strategy: str = ""
    clustering_algorithm: str = ""
    start_time: str = ""
    end_time: str = ""
    
    # Summary
    total_duration_sec: float = 0.0
    total_person_records: int = 0
    total_org_records: int = 0
    days_processed: int = 0
    days_skipped: int = 0
    
    # Person metrics
    person_final_precision: float = 0.0
    person_final_recall: float = 0.0
    person_final_f1: float = 0.0
    person_clusters: int = 0
    
    # Organization metrics
    org_final_precision: float = 0.0
    org_final_recall: float = 0.0
    org_final_f1: float = 0.0
    org_clusters: int = 0
    
    # Cross-entity metrics
    total_cross_entity_links: int = 0
    cross_entity_accuracy: float = 0.0
    
    # Profiler aggregates
    total_import_time_sec: float = 0.0
    max_heap_delta_mb: float = 0.0
    total_failed_steps: int = 0
    
    # Trends
    daily_results: List[IntegratedDayResult] = field(default_factory=list)
    
    # Decision engine
    decisions_made: int = 0
    algorithm_switches: int = 0
    
    # Anomalies
    anomalies: List[Dict[str, Any]] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'config': self.config.to_dict() if self.config else {},
            'strategy': self.strategy,
            'clustering_algorithm': self.clustering_algorithm,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'summary': {
                'total_duration_sec': round(self.total_duration_sec, 2),
                'total_person_records': self.total_person_records,
                'total_org_records': self.total_org_records,
                'days_processed': self.days_processed,
                'days_skipped': self.days_skipped,
            },
            'person_quality': {
                'precision': self.person_final_precision,
                'recall': self.person_final_recall,
                'f1': self.person_final_f1,
                'clusters': self.person_clusters,
            },
            'org_quality': {
                'precision': self.org_final_precision,
                'recall': self.org_final_recall,
                'f1': self.org_final_f1,
                'clusters': self.org_clusters,
            },
            'cross_entity': {
                'total_links': self.total_cross_entity_links,
                'accuracy': self.cross_entity_accuracy,
            },
            'profiler': {
                'total_import_time_sec': self.total_import_time_sec,
                'max_heap_delta_mb': self.max_heap_delta_mb,
                'total_failed_steps': self.total_failed_steps,
            },
            'daily_results': [d.to_dict() for d in self.daily_results],
            'decisions_made': self.decisions_made,
            'algorithm_switches': self.algorithm_switches,
            'anomalies': self.anomalies,
        }


# =============================================================================
# MAIN RUNNER CLASS
# =============================================================================

class IntegratedExperimentRunner:
    """
    Orchestrates integrated experiments with Person + Organization support.
    """
    
    def __init__(self, config: IntegratedExperimentConfig):
        self.config = config
        self.driver = None
        self.metrics_store = None
        self.decision_engine = None
        self.person_evaluator = None
        self.org_evaluator = None
        self.ground_truth = None
        
        self.report = IntegratedExperimentReport(config=config)
        self.report.strategy = config.update_strategy
        self.report.clustering_algorithm = config.clustering_algorithm
        
        # Track current algorithm for adaptive switching
        self.current_clustering_algorithm = config.clustering_algorithm
        if self.current_clustering_algorithm == "adaptive":
            self.current_clustering_algorithm = "louvain"  # Default
        self.previous_clustering_algorithm = self.current_clustering_algorithm
    
    # =========================================================================
    # SETUP / TEARDOWN
    # =========================================================================
    
    def setup(self):
        """Initialize connections and components."""
        from neo4j import GraphDatabase
        
        logging.info("Setting up experiment runner...")
        
        # Neo4j connection
        self.driver = GraphDatabase.driver(
            self.config.neo4j_uri,
            auth=(self.config.neo4j_user, self.config.neo4j_password)
        )
        
        # Test connection
        with self.driver.session(database=self.config.neo4j_database) as session:
            session.run("RETURN 1")
        logging.info(f"Connected to Neo4j: {self.config.neo4j_database}")
        
        # Clear database if requested
        if self.config.clear_database:
            logging.info("Clearing database...")
            with self.driver.session(database=self.config.neo4j_database) as session:
                session.run("MATCH (n) DETACH DELETE n")
            logging.info("Database cleared")
        
        # Metrics store
        try:
            try:
                from .metrics_store import MetricsStore
            except ImportError:
                from metrics_store import MetricsStore
            self.metrics_store = MetricsStore(self.config.metrics_store_path)
            logging.info("MetricsStore initialized")
        except ImportError:
            logging.warning("MetricsStore not available")
            self.metrics_store = None
        
        # Decision engine
        if self.config.use_decision_engine:
            try:
                try:
                    from .update_decision_engine import UpdateDecisionEngine, SubgraphUpdatePolicy
                except ImportError:
                    from update_decision_engine import UpdateDecisionEngine, SubgraphUpdatePolicy
                
                # Create default policies for person and organization subgraphs
                default_policies = {
                    'person': SubgraphUpdatePolicy(subgraph_name='person'),
                    'organization': SubgraphUpdatePolicy(subgraph_name='organization'),
                }
                self.decision_engine = UpdateDecisionEngine(policies=default_policies)
                logging.info("DecisionEngine initialized")
            except ImportError as e:
                logging.warning(f"DecisionEngine not available: {e}")
                self.decision_engine = None
            except Exception as e:
                logging.warning(f"DecisionEngine initialization failed: {e}")
                self.decision_engine = None
        
        # Load ground truth - supports both separate files and combined format
        try:
            try:
                from .evaluation_metrics import EntityResolutionEvaluator
            except ImportError:
                from evaluation_metrics import EntityResolutionEvaluator
            
            # Option 1: Separate ground truth files (new format)
            if self.config.person_ground_truth_path and os.path.exists(self.config.person_ground_truth_path):
                self.person_evaluator = EntityResolutionEvaluator(self.config.person_ground_truth_path)
                logging.info(f"Loaded person ground truth from {self.config.person_ground_truth_path}")
            
            if self.config.org_ground_truth_path and os.path.exists(self.config.org_ground_truth_path):
                self.org_evaluator = EntityResolutionEvaluator(self.config.org_ground_truth_path)
                logging.info(f"Loaded org ground truth from {self.config.org_ground_truth_path}")
            
            # Option 2: Combined ground truth file (legacy format)
            if self.config.ground_truth_path and os.path.exists(self.config.ground_truth_path):
                with open(self.config.ground_truth_path, 'r') as f:
                    self.ground_truth = json.load(f)
                logging.info(f"Loaded combined ground truth from {self.config.ground_truth_path}")
                
                if not self.person_evaluator:
                    if 'person_clusters' in self.ground_truth:
                        self.person_evaluator = EntityResolutionEvaluator(None)
                        self.person_evaluator.ground_truth = {'entities': self.ground_truth['person_clusters']}
                        self.person_evaluator.load_ground_truth_from_dict(self.ground_truth['person_clusters'])
                    elif 'clusters' in self.ground_truth:
                        self.person_evaluator = EntityResolutionEvaluator(None)
                        self.person_evaluator.load_ground_truth_from_dict(self.ground_truth['clusters'])
                
                if not self.org_evaluator and 'org_clusters' in self.ground_truth:
                    self.org_evaluator = EntityResolutionEvaluator(None)
                    self.org_evaluator.load_ground_truth_from_dict(self.ground_truth['org_clusters'])
                    
        except ImportError:
            logging.warning("EntityResolutionEvaluator not available")
        
        logging.info("Setup complete")
    
    def teardown(self):
        """Clean up connections."""
        if self.driver:
            self.driver.close()
            logging.info("Neo4j connection closed")
    
    # =========================================================================
    # IMPORTER CREATION
    # =========================================================================
    
    def _create_profiled_importer(self, use_louvain: bool = True):
        """
        Create importer instance with profiling.
        """
        try:
            from .synthetic_importer import synthetic_importer_factory, MinimalBaseImporter
        except ImportError:
            from synthetic_importer import synthetic_importer_factory, MinimalBaseImporter
        
        BaseSyntheticImporter = synthetic_importer_factory(MinimalBaseImporter, "neo4j")
        
        driver_ref = self.driver
        database_ref = self.config.neo4j_database
        enable_wandb_ref = self.config.enable_wandb
        
        # UPDATED: Import profiler from consolidated profilers package
        from profilers import ProfiledImporterMixin as ProfiledChicagoImporter
        
        class ProfiledSyntheticImporter(ProfiledChicagoImporter, BaseSyntheticImporter):
            """Synthetic importer with full profiling capabilities."""
            
            def __init__(self, use_louvain: bool):
                BaseSyntheticImporter.__init__(
                    self, 
                    database=database_ref, 
                    use_louvain=use_louvain
                )
                self._driver = driver_ref
                self._init_profiler(
                    script_name=f"SyntheticImporter_{'louvain' if use_louvain else 'wcc'}",
                    enable_wandb=enable_wandb_ref,
                    entity_type="person",
                    tags=["synthetic", "experiment", "integrated"]
                )
        
        return ProfiledSyntheticImporter(use_louvain=use_louvain)
    
    # =========================================================================
    # PROCESSING
    # =========================================================================
    
    def _extract_profiler_metrics(self, day_result: IntegratedDayResult):
        """Extract profiler metrics from importer and populate day_result.
        
        Splits metrics by entity type based on step name prefixes:
        - Steps containing 'org' -> org_result
        - Steps containing 'person' -> person_result
        - Cross-entity steps are included in both totals
        
        Also copies decision fields from parent to entity results.
        """
        
        # === COPY DECISION FIELDS TO ENTITY RESULTS ===
        if day_result.org_result:
            day_result.org_result.update_decision = day_result.update_decision
            day_result.org_result.clustering_algorithm = day_result.clustering_algorithm
            day_result.org_result.decision_reason = day_result.decision_reason
        
        if day_result.person_result:
            day_result.person_result.update_decision = day_result.update_decision
            day_result.person_result.clustering_algorithm = day_result.clustering_algorithm
            day_result.person_result.decision_reason = day_result.decision_reason
        
        # === EXTRACT PROFILER METRICS ===
        if not (hasattr(self.importer, 'profiler') and self.importer.profiler):
            return
        
        try:
            report = self.importer.profiler.get_report()
            all_steps = report.steps
            
            # Separate steps by entity type
            org_steps = [s for s in all_steps if 'org' in s.step_name.lower()]
            person_steps = [s for s in all_steps if 'person' in s.step_name.lower()]
            cross_entity_steps = [s for s in all_steps if 'cross_entity' in s.step_name.lower()]
            
            # Helper function to compute metrics for a set of steps
            def compute_metrics_for_steps(steps):
                if not steps:
                    return {
                        'duration_sec': 0,
                        'peak_memory_mb': 0,
                        'step_count': 0,
                        'failed_steps': 0,
                        'step_timings': {},
                        'heap_used_initial_mb': 0,
                        'heap_used_peak_mb': 0,
                        'heap_used_delta_mb': 0,
                    }
                
                return {
                    'duration_sec': sum(s.duration_sec for s in steps),
                    'peak_memory_mb': max(s.memory.memory_rss_peak_mb for s in steps),
                    'step_count': len(steps),
                    'failed_steps': sum(1 for s in steps if not s.success),
                    'step_timings': {s.step_name: s.duration_sec for s in steps},
                    # Neo4j metrics: initial from first step, peak from max, delta computed
                    'heap_used_initial_mb': steps[0].neo4j.heap_used_start_mb if steps[0].neo4j.heap_used_start_mb > 0 else 0,
                    'heap_used_peak_mb': max((s.neo4j.heap_used_peak_mb for s in steps), default=0),
                    'heap_used_delta_mb': (
                        steps[-1].neo4j.heap_used_end_mb - steps[0].neo4j.heap_used_start_mb
                        if steps[0].neo4j.heap_used_start_mb > 0 else 0
                    ),
                }
            
            # Compute metrics for each entity type (include cross-entity in both)
            org_metrics = compute_metrics_for_steps(org_steps + cross_entity_steps)
            person_metrics = compute_metrics_for_steps(person_steps + cross_entity_steps)
            
            # Apply to org result
            if day_result.org_result:
                day_result.org_result.duration_sec = org_metrics['duration_sec']
                day_result.org_result.peak_memory_mb = org_metrics['peak_memory_mb']
                day_result.org_result.step_count = org_metrics['step_count']
                day_result.org_result.failed_steps = org_metrics['failed_steps']
                day_result.org_result.step_timings = org_metrics['step_timings']
                day_result.org_result.heap_used_initial_mb = org_metrics['heap_used_initial_mb']
                day_result.org_result.heap_used_peak_mb = org_metrics['heap_used_peak_mb']
                day_result.org_result.heap_used_delta_mb = org_metrics['heap_used_delta_mb']
            
            # Apply to person result
            if day_result.person_result:
                day_result.person_result.duration_sec = person_metrics['duration_sec']
                day_result.person_result.peak_memory_mb = person_metrics['peak_memory_mb']
                day_result.person_result.step_count = person_metrics['step_count']
                day_result.person_result.failed_steps = person_metrics['failed_steps']
                day_result.person_result.step_timings = person_metrics['step_timings']
                day_result.person_result.heap_used_initial_mb = person_metrics['heap_used_initial_mb']
                day_result.person_result.heap_used_peak_mb = person_metrics['heap_used_peak_mb']
                day_result.person_result.heap_used_delta_mb = person_metrics['heap_used_delta_mb']
            
            # Log extracted metrics
            logging.info(f"  Profiler (org): duration={org_metrics['duration_sec']:.2f}s, "
                        f"steps={org_metrics['step_count']}, "
                        f"peak_memory={org_metrics['peak_memory_mb']:.1f}MB")
            logging.info(f"  Profiler (person): duration={person_metrics['duration_sec']:.2f}s, "
                        f"steps={person_metrics['step_count']}, "
                        f"peak_memory={person_metrics['peak_memory_mb']:.1f}MB")
            
        except Exception as e:
            logging.warning(f"Could not extract profiler metrics: {e}")
            import traceback
            traceback.print_exc()
    
    def _process_day(
        self,
        day: int,
        last_person_quality: Dict[str, float],
        last_org_quality: Dict[str, float],
    ) -> IntegratedDayResult:
        """Process a single day with both entity types."""
        
        logging.info(f"\n{'='*60}")
        logging.info(f"PROCESSING DAY {day}")
        logging.info(f"{'='*60}")
        
        day_start = time.time()
        day_result = IntegratedDayResult(
            day=day,
            timestamp=datetime.now().isoformat()
        )
        
        # Determine data paths
        person_path = self.config.person_data_path or self.config.synthetic_data_path
        org_path = self.config.org_data_path
        
        # === GET DECISION FROM ENGINE ===
        logging.info(f"\n--- Decision Engine (Day {day}) ---")
        decision = self._get_decision(day, "person", last_person_quality)
        
        # Check if decision engine recommends different clustering
        recommended_clustering = decision.get('clustering_algorithm', self.current_clustering_algorithm)
        if recommended_clustering != self.current_clustering_algorithm:
            logging.info(f"  Switching clustering: {self.current_clustering_algorithm} -> {recommended_clustering}")
            logging.info(f"    Reason: {decision.get('clustering_reason', 'N/A')}")
            self.current_clustering_algorithm = recommended_clustering
            # Recreate importer with new clustering algorithm
            self.importer = self._create_profiled_importer(
                use_louvain=(recommended_clustering == "louvain")
            )
        
        # Store decision info in result
        day_result.update_decision = decision.get('update_decision', '')
        day_result.clustering_algorithm = recommended_clustering
        day_result.decision_reason = decision.get('reason', '')
        
        # === IMPORT ALL DATA FOR THIS DAY ===
        logging.info(f"\n--- Importing Data (Day {day}) ---")
        try:
            stats = self.importer.import_integrated_data(
                person_file=person_path,
                org_file=org_path,
                batch_day=day
            )
            logging.info(f"  Imported: {stats.get('person_records_imported', 0)} persons, "
                        f"{stats.get('org_records_imported', 0)} orgs")
        except Exception as e:
            logging.error(f"Import failed: {e}")
            import traceback
            traceback.print_exc()
            return day_result
        
        # === EVALUATE ORGANIZATIONS ===
        if self.config.process_orgs and org_path:
            logging.info(f"\n--- Organization Evaluation (Day {day}) ---")
            try:
                org_result = EntityDayResult(
                    entity_type="organization",
                    day=day,
                    timestamp=datetime.now().isoformat()
                )
                org_result.records_processed = stats.get('org_records_imported', 0)
                org_result.similarity_relationships = stats.get('org_similarity_relationships', 0)
                org_result.clusters_created = stats.get('org_clusters_created', 0)
                org_result.total_records = self._get_record_count("organization")
                org_result.total_clusters = self._get_cluster_count("organization")
                
                # Evaluate quality
                quality = self._evaluate_entity_quality("organization")
                org_result.resolution_precision = quality.get('precision', 0)
                org_result.resolution_recall = quality.get('recall', 0)
                org_result.resolution_f1 = quality.get('f1', 0)
                
                logging.info(f"  Organizations: F1={org_result.resolution_f1:.4f}, "
                            f"clusters={org_result.total_clusters}")
                day_result.org_result = org_result
            except Exception as e:
                logging.error(f"Organization evaluation failed: {e}")
                import traceback
                traceback.print_exc()
        
        # === EVALUATE PERSONS ===
        if self.config.process_persons and person_path:
            logging.info(f"\n--- Person Evaluation (Day {day}) ---")
            try:
                person_result = EntityDayResult(
                    entity_type="person",
                    day=day,
                    timestamp=datetime.now().isoformat()
                )
                person_result.records_processed = stats.get('person_records_imported', 0)
                person_result.similarity_relationships = stats.get('person_similarity_relationships', 0)
                person_result.clusters_created = stats.get('person_clusters_created', 0)
                person_result.total_records = self._get_record_count("person")
                person_result.total_clusters = self._get_cluster_count("person")
                
                # Evaluate quality
                quality = self._evaluate_entity_quality("person")
                person_result.resolution_precision = quality.get('precision', 0)
                person_result.resolution_recall = quality.get('recall', 0)
                person_result.resolution_f1 = quality.get('f1', 0)
                
                logging.info(f"  Persons: F1={person_result.resolution_f1:.4f}, "
                            f"clusters={person_result.total_clusters}")
                day_result.person_result = person_result
            except Exception as e:
                logging.error(f"Person evaluation failed: {e}")
                import traceback
                traceback.print_exc()
        
        # === EXTRACT PROFILER METRICS ===
        self._extract_profiler_metrics(day_result)
        
        # === CROSS-ENTITY LINKS ===
        if self.config.process_cross_entity and stats.get('cross_entity_links', 0) > 0:
            day_result.cross_entity_links_created = stats.get('cross_entity_links', 0)
        
        # Compute totals
        day_result.total_duration_sec = time.time() - day_start
        day_result.total_records_processed = (
            (day_result.person_result.records_processed if day_result.person_result else 0) +
            (day_result.org_result.records_processed if day_result.org_result else 0)
        )
        
        logging.info(f"\nDay {day} complete: {day_result.total_duration_sec:.2f}s, "
                    f"{day_result.total_records_processed} records")
        
        return day_result
    
    def _process_entity_day(
        self,
        day: int,
        entity_type: str,
        data_path: str,
        importer,
        last_quality: Dict[str, float]
    ) -> EntityDayResult:
        """Process a single entity type for a day."""
        
        result = EntityDayResult(
            entity_type=entity_type,
            day=day,
            timestamp=datetime.now().isoformat()
        )
        
        # Get decision from engine
        decision = self._get_decision(day, entity_type, last_quality)
        result.update_decision = decision.get('update_decision', '')
        result.clustering_algorithm = decision.get('clustering_algorithm', '')
        result.decision_reason = decision.get('reason', '')
        
        # Run import using integrated method
        # Note: This processes both entities together, so we track what entity type we're on
        if entity_type == "organization":
            # Organizations are processed first - import both
            person_path = self.config.person_data_path
            org_path = data_path
            stats = self.importer.import_integrated_data(
                person_file=person_path,
                org_file=org_path,
                batch_day=day if day >= 0 else None
            )
            result.records_processed = stats.get('org_records_imported', 0)
            result.similarity_relationships = stats.get('org_similarity_relationships', 0)
            result.clusters_created = stats.get('org_clusters_created', 0)
        else:
            # Person - data already imported with org, just record stats
            stats = self.importer.import_stats
            result.records_processed = stats.get('person_records_imported', 0)
            result.similarity_relationships = stats.get('person_similarity_relationships', 0)
            result.clusters_created = stats.get('person_clusters_created', 0)
        
        result.affected_records = result.records_processed
        
        # Extract profiler metrics
        if hasattr(self.importer, 'profiler') and self.importer.profiler:
            report = self.importer.profiler.get_report()
            result.duration_sec = report.total_duration
            result.peak_memory_mb = report.total_memory_peak
            result.step_count = len(report.steps)
            result.failed_steps = sum(1 for s in report.steps if not s.success)
            result.step_timings = {s.step_name: s.duration_sec for s in report.steps}
        
        if hasattr(self.importer, 'neo4j_profiler') and self.importer.neo4j_profiler:
            neo4j_report = self.importer.neo4j_profiler.get_report()
            summary = neo4j_report.to_dict().get('summary', {})
            result.heap_used_initial_mb = summary.get('heap_used_initial_mb', 0)
            result.heap_used_peak_mb = summary.get('heap_used_peak_mb', 0)
            result.heap_used_delta_mb = summary.get('heap_used_delta_mb', 0)
        
        # Evaluate quality
        quality = self._evaluate_entity_quality(entity_type)
        result.resolution_precision = quality.get('precision', 0)
        result.resolution_recall = quality.get('recall', 0)
        result.resolution_f1 = quality.get('f1', 0)
        result.explainability_score = quality.get('explainability', 0)
        result.orphan_ratio = quality.get('orphan_ratio', 0)
        
        # Get graph state
        result.total_records = self._get_record_count(entity_type)
        result.total_clusters = self._get_cluster_count(entity_type)
        
        logging.info(f"  {entity_type}: F1={result.resolution_f1:.4f}, "
                    f"clusters={result.total_clusters}")
        
        return result
    
    def _get_decision(
        self,
        day: int,
        entity_type: str,
        last_quality: Dict[str, float]
    ) -> Dict[str, Any]:
        """Query decision engine for update strategy."""
        
        if not self.config.use_decision_engine or not self.decision_engine:
            return {
                'update_decision': self.config.update_strategy,
                'clustering_algorithm': self.current_clustering_algorithm,
                'reason': 'Decision engine disabled',
            }
        
        try:
            # Import required classes
            try:
                from .update_decision_engine import ExplainabilitySnapshot, DataChangeMetrics, UpdateDecision
            except ImportError:
                from update_decision_engine import ExplainabilitySnapshot, DataChangeMetrics, UpdateDecision
            
            # Day 0 is ALWAYS a full rebuild (initial load)
            if day == 0:
                logging.info(f"  Decision Engine: incremental (clustering: {self.current_clustering_algorithm})")
                logging.info(f"    Reason: Day 0 - Initial load")
                return {
                    'update_decision': 'incremental',
                    'clustering_algorithm': self.current_clustering_algorithm,
                    'reason': 'Day 0 - Initial load (always process)',
                }
            
            # Get current record count
            current_records = self._get_record_count(entity_type)
            
            # Get baseline from previous day
            baseline_records = 0
            if self.report.daily_results:
                last_day = self.report.daily_results[-1]
                if entity_type == "person" and last_day.person_result:
                    baseline_records = last_day.person_result.total_records
                elif entity_type == "organization" and last_day.org_result:
                    baseline_records = last_day.org_result.total_records
            
            # Build DataChangeMetrics
            change_metrics = DataChangeMetrics.compute(
                current_count=current_records,
                baseline_count=baseline_records
            )
            
            # Build ExplainabilitySnapshot
            total_records = max(1, current_records)
            resolved = self._get_resolved_count(entity_type)
            clusters = self._get_cluster_count(entity_type)
            
            current_state = ExplainabilitySnapshot(
                entity_coverage=resolved / total_records,
                orphan_ratio=last_quality.get('orphan_ratio', 0.5),
                cluster_modularity=0.5,
                singleton_ratio=0.3,
                avg_cluster_size=resolved / max(1, clusters),
                subgraph_staleness={entity_type: day * 24.0},
                resolution_completeness=resolved / total_records,
            )
            
            baseline_state = ExplainabilitySnapshot(
                entity_coverage=1 - last_quality.get('orphan_ratio', 0.5),
                orphan_ratio=last_quality.get('orphan_ratio', 0.5),
            ) if day > 0 else None
            
            # Call decision engine
            result = self.decision_engine.evaluate(
                subgraph=entity_type,
                current_state=current_state,
                baseline_state=baseline_state,
                change_metrics=change_metrics,
                historical_precision=last_quality.get('precision', 0.5),
            )
            
            # OVERRIDE: Never skip - always process, but use the recommended strategy
            update_decision = result.update_decision.value
            if update_decision == 'skip':
                update_decision = 'incremental'
                reason = f"Processing (engine suggested skip: {result.update_reason})"
            else:
                reason = result.update_reason
            
            # Log the decision
            logging.info(f"  Decision Engine: {update_decision} "
                        f"(clustering: {result.clustering_algorithm.value})")
            logging.info(f"    Reason: {reason}")
            if result.clustering_reason:
                logging.info(f"    Clustering: {result.clustering_reason}")
            
            return {
                'update_decision': update_decision,
                'clustering_algorithm': result.clustering_algorithm.value,
                'reason': reason,
                'clustering_reason': result.clustering_reason,
                'record_delta': result.record_delta,
            }
            
        except Exception as e:
            logging.warning(f"Decision engine error: {e}, using defaults")
            return {
                'update_decision': self.config.update_strategy,
                'clustering_algorithm': self.current_clustering_algorithm,
                'reason': f'Fallback due to error: {e}',
            }
    
    def _evaluate_entity_quality(
        self,
        entity_type: str,
        importer=None
    ) -> Dict[str, float]:
        """Evaluate clustering quality against ground truth."""
        
        evaluator = self.person_evaluator if entity_type == "person" else self.org_evaluator
        
        if not evaluator:
            return {'precision': 0, 'recall': 0, 'f1': 0, 'explainability': 0, 'orphan_ratio': 1}
        
        # Get current clusters from database
        clusters = {}
        with self.driver.session(database=self.config.neo4j_database) as session:
            if entity_type == "person":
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
                clusters[record['cluster_id']] = record['record_ids']
        
        if not clusters:
            return {'precision': 0, 'recall': 0, 'f1': 0, 'explainability': 0, 'orphan_ratio': 1}
        
        metrics = evaluator.evaluate_clusters(clusters)
        
        # Compute explainability
        total_records = self._get_record_count(entity_type)
        resolved = self._get_resolved_count(entity_type)
        orphan_ratio = (total_records - resolved) / max(1, total_records)
        explainability = (1 - orphan_ratio) * 0.7 + min(1.0, metrics.f1_score) * 0.3
        
        return {
            'precision': metrics.precision,
            'recall': metrics.recall,
            'f1': metrics.f1_score,
            'explainability': explainability,
            'orphan_ratio': orphan_ratio,
        }
    
    def _create_cross_entity_links(self, importer) -> Dict[str, int]:
        """Create Person -> Organization relationships."""
        
        if hasattr(self.importer, '_create_cross_entity_links'):
            return self.importer._create_cross_entity_links()
        
        # Manual implementation - aligned with production schema
        query = """
        MATCH (pr:PersonRecord)
        WHERE pr.employerId IS NOT NULL
        MATCH (o:Organization)
        WHERE o.trueEntityId = pr.employerId OR o.id = pr.employerId
        MATCH (pr)-[:RECORD_RESOLVED_TO]->(person:Person)
        MERGE (person)-[r:WORKS_FOR_ORG]->(o)
        RETURN count(r) as created
        """
        
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run(query).single()
            created = result['created'] if result else 0
        
        return {'created': created, 'updated': 0}
    
    # =========================================================================
    # HELPERS
    # =========================================================================
    
    def _get_record_count(self, entity_type: str) -> int:
        """Get total record count for entity type."""
        label = "PersonRecord" if entity_type == "person" else "Organization"
        query = f"MATCH (n:{label}) RETURN count(n) as c"
        
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run(query).single()
            return result['c'] if result else 0
    
    def _get_cluster_count(self, entity_type: str) -> int:
        """Get total cluster count for entity type."""
        label = "Person" if entity_type == "person" else "OrganizationGroup"
        query = f"MATCH (n:{label}) RETURN count(n) as c"
        
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run(query).single()
            return result['c'] if result else 0
    
    def _get_resolved_count(self, entity_type: str) -> int:
        """Get count of resolved records."""
        if entity_type == "person":
            query = """
            MATCH (r:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
            RETURN count(r) as c
            """
        else:
            query = """
            MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
            RETURN count(o) as c
            """
        
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run(query).single()
            return result['c'] if result else 0
    
    # =========================================================================
    # MAIN RUN
    # =========================================================================
    
    def run(self) -> IntegratedExperimentReport:
        """Run the complete experiment."""
        
        logging.info("=" * 70)
        logging.info("STARTING INTEGRATED EXPERIMENT")
        logging.info(f"Experiment: {self.config.experiment_name}")
        logging.info(f"Strategy: {self.config.update_strategy}")
        logging.info(f"Days: {self.config.num_days}")
        logging.info("=" * 70)
        
        self.report.start_time = datetime.now().isoformat()
        experiment_start = time.time()
        
        try:
            self.setup()
            
            # Create importer as instance variable so it can be replaced
            self.importer = self._create_profiled_importer(
                use_louvain=(self.current_clustering_algorithm == "louvain")
            )
            
            last_person_quality = {'precision': 0.5, 'recall': 0.5, 'f1': 0.5, 'orphan_ratio': 0.5}
            last_org_quality = {'precision': 0.5, 'recall': 0.5, 'f1': 0.5, 'orphan_ratio': 0.5}
            
            for day in range(self.config.num_days):
                try:
                    day_result = self._process_day(
                        day=day,
                        last_person_quality=last_person_quality,
                        last_org_quality=last_org_quality,
                    )
                    
                    self.report.daily_results.append(day_result)
                    
                    # Track skipped days
                    if day_result.skipped:
                        self.report.days_skipped += 1
                    else:
                        self.report.days_processed += 1
                    
                    # Update quality trackers
                    if day_result.person_result:
                        last_person_quality = {
                            'precision': day_result.person_result.resolution_precision,
                            'recall': day_result.person_result.resolution_recall,
                            'f1': day_result.person_result.resolution_f1,
                            'orphan_ratio': day_result.person_result.orphan_ratio,
                        }
                        self.report.total_person_records += day_result.person_result.records_processed
                    
                    if day_result.org_result:
                        last_org_quality = {
                            'precision': day_result.org_result.resolution_precision,
                            'recall': day_result.org_result.resolution_recall,
                            'f1': day_result.org_result.resolution_f1,
                            'orphan_ratio': day_result.org_result.orphan_ratio,
                        }
                        self.report.total_org_records += day_result.org_result.records_processed
                    
                except Exception as e:
                    logging.error(f"Day {day} failed: {e}")
                    import traceback
                    traceback.print_exc()
                    self.report.days_skipped += 1
            
            # Finalize report
            self.report.end_time = datetime.now().isoformat()
            self.report.total_duration_sec = time.time() - experiment_start
            self._compute_final_metrics()
            
        finally:
            self.teardown()
        
        return self.report
    
    def _compute_final_metrics(self):
        """Compute summary metrics from daily results."""
        
        if not self.report.daily_results:
            return
        
        last_day = self.report.daily_results[-1]
        
        # Person final metrics
        if last_day.person_result:
            self.report.person_final_precision = last_day.person_result.resolution_precision
            self.report.person_final_recall = last_day.person_result.resolution_recall
            self.report.person_final_f1 = last_day.person_result.resolution_f1
            self.report.person_clusters = last_day.person_result.total_clusters
        
        # Org final metrics
        if last_day.org_result:
            self.report.org_final_precision = last_day.org_result.resolution_precision
            self.report.org_final_recall = last_day.org_result.resolution_recall
            self.report.org_final_f1 = last_day.org_result.resolution_f1
            self.report.org_clusters = last_day.org_result.total_clusters
        
        # Cross-entity
        self.report.total_cross_entity_links = sum(
            d.cross_entity_links_created for d in self.report.daily_results
        )
        
        # Profiler aggregates
        self.report.total_import_time_sec = sum(
            d.total_duration_sec for d in self.report.daily_results
        )
        
        heap_deltas = []
        for d in self.report.daily_results:
            if d.person_result:
                heap_deltas.append(d.person_result.heap_used_delta_mb)
            if d.org_result:
                heap_deltas.append(d.org_result.heap_used_delta_mb)
        self.report.max_heap_delta_mb = max(heap_deltas) if heap_deltas else 0
    
    # =========================================================================
    # REPORTING
    # =========================================================================
    
    def save_report(self, suffix: str = "") -> str:
        """Save report to JSON file."""
        
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        filename = f"integrated_report_{self.config.experiment_name}"
        if suffix:
            filename += f"_{suffix}"
        filename += f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        filepath = os.path.join(self.config.output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(self.report.to_dict(), f, indent=2, default=str)
        
        logging.info(f"Report saved to {filepath}")
        return filepath
    
    def print_summary(self):
        """Print experiment summary."""
        
        print("\n" + "=" * 70)
        print("INTEGRATED EXPERIMENT COMPLETE")
        print("=" * 70)
        print(f"Experiment: {self.config.experiment_name}")
        print(f"Strategy: {self.report.strategy}")
        print(f"Duration: {self.report.total_duration_sec:.2f} seconds")
        
        print(f"\n--- Person Entity Resolution ---")
        print(f"Records: {self.report.total_person_records:,}")
        print(f"Clusters: {self.report.person_clusters:,}")
        print(f"Precision: {self.report.person_final_precision:.4f}")
        print(f"Recall: {self.report.person_final_recall:.4f}")
        print(f"F1: {self.report.person_final_f1:.4f}")
        
        print(f"\n--- Organization Entity Resolution ---")
        print(f"Records: {self.report.total_org_records:,}")
        print(f"Clusters: {self.report.org_clusters:,}")
        print(f"Precision: {self.report.org_final_precision:.4f}")
        print(f"Recall: {self.report.org_final_recall:.4f}")
        print(f"F1: {self.report.org_final_f1:.4f}")
        
        print(f"\n--- Cross-Entity ---")
        print(f"WORKS_FOR_ORG links: {self.report.total_cross_entity_links:,}")
        
        print(f"\n--- Decision Engine ---")
        print(f"Days processed: {self.report.days_processed}")
        print(f"Days skipped: {self.report.days_skipped}")
        
        # Show per-day decisions
        for day_result in self.report.daily_results:
            if day_result.skipped:
                print(f"  Day {day_result.day}: SKIPPED - {day_result.skip_reason}")
            else:
                print(f"  Day {day_result.day}: {day_result.update_decision} "
                      f"(clustering: {day_result.clustering_algorithm})")
        
        print(f"\n--- Performance ---")
        print(f"Max heap delta: {self.report.max_heap_delta_mb:.1f} MB")
        
        print("=" * 70 + "\n")


# =============================================================================
# CLI
# =============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run integrated experiment with Person + Organization support"
    )
    
    # Data paths
    parser.add_argument('--person-data', required=True,
                        help='Path to person records CSV')
    parser.add_argument('--org-data', default=None,
                        help='Path to org records CSV (optional)')
    parser.add_argument('--person-ground-truth', required=True,
                        help='Path to person_ground_truth.json')
    parser.add_argument('--org-ground-truth', default=None,
                        help='Path to org_ground_truth.json (optional)')
    parser.add_argument('--output-dir', default='./results',
                        help='Output directory')
    
    # Processing options
    parser.add_argument('--strategy', choices=['incremental', 'full_rebuild', 'adaptive'],
                        default='incremental')
    parser.add_argument('--clustering', choices=['wcc', 'louvain', 'adaptive'],
                        default='louvain')
    parser.add_argument('--num-days', type=int, default=30)
    
    # Entity options
    parser.add_argument('--persons-only', action='store_true',
                        help='Process only persons')
    parser.add_argument('--orgs-only', action='store_true',
                        help='Process only organizations')
    parser.add_argument('--no-cross-entity', action='store_true',
                        help='Skip cross-entity linking')
    
    # Neo4j
    parser.add_argument('--uri', default='bolt://localhost:7687')
    parser.add_argument('--user', default='neo4j')
    parser.add_argument('--password', required=True)
    parser.add_argument('--database', default='synthetic')
    parser.add_argument('--clear', action='store_true',
                        help='Clear database before running')
    
    # Other
    parser.add_argument('--experiment-name', default=None)
    parser.add_argument('--enable-wandb', action='store_true')
    
    args = parser.parse_args()
    
    experiment_name = args.experiment_name or f"integrated_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    config = IntegratedExperimentConfig(
        experiment_name=experiment_name,
        person_data_path=args.person_data,
        org_data_path=args.org_data,
        person_ground_truth_path=args.person_ground_truth,
        org_ground_truth_path=args.org_ground_truth or "",
        output_dir=args.output_dir,
        clear_database=args.clear,
        num_days=args.num_days,
        update_strategy=args.strategy,
        clustering_algorithm=args.clustering,
        process_persons=not args.orgs_only,
        process_orgs=not args.persons_only and args.org_data is not None,
        process_cross_entity=not args.no_cross_entity,
        neo4j_uri=args.uri,
        neo4j_user=args.user,
        neo4j_password=args.password,
        neo4j_database=args.database,
        enable_wandb=args.enable_wandb,
    )
    
    runner = IntegratedExperimentRunner(config)
    report = runner.run()
    
    runner.save_report()
    runner.print_summary()


if __name__ == "__main__":
    main()