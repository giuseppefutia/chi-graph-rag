"""
Integrated Experiment Runner for Knowledge Graph MLOps.

This module orchestrates the complete experimental workflow WITH profiling integration.

Workflow:
1. Load synthetic data (PersonRecords + OrgRecords)
2. Query Decision Engine with historical metrics
3. Run profiled importers (captures timing, memory, heap)
4. Evaluate against ground truth (both entity types)
5. Store all metrics in MetricsStore
6. Feed back to Decision Engine for adaptive thresholds
7. Generate comprehensive reports

Decision Engine Modes:
- rule: Static threshold-based decisions (original)
- gim: Graph Impact Metrics with evidence-based decisions
- adaptive: Graph-contextual learning with progressive sophistication (NEW)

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
        decision_engine_mode="adaptive",  # NEW: Use adaptive decisions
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
    
    # === PROFILER METRICS - TIMING ===
    duration_sec: float = 0.0
    step_count: int = 0
    failed_steps: int = 0
    step_timings: Dict[str, float] = field(default_factory=dict)
    
    # === PROFILER METRICS - CPU ===
    cpu_time_total_sec: float = 0.0
    cpu_time_user_sec: float = 0.0
    cpu_time_system_sec: float = 0.0
    cpu_percent_avg: float = 0.0
    cpu_percent_max: float = 0.0
    
    # === PROFILER METRICS - MEMORY ===
    peak_memory_mb: float = 0.0
    memory_start_mb: float = 0.0
    memory_end_mb: float = 0.0
    memory_delta_mb: float = 0.0
    
    # === PROFILER METRICS - I/O ===
    io_read_mb: float = 0.0
    io_write_mb: float = 0.0
    
    # === PROFILER METRICS - NEO4J HEAP ===
    heap_used_initial_mb: float = 0.0
    heap_used_peak_mb: float = 0.0
    heap_used_delta_mb: float = 0.0
    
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
    decision_level: int = 0  # NEW: For adaptive engine (1=exploration, 2=outcome, 3=context)
    
    # Per-entity results
    person_result: Optional[EntityDayResult] = None
    org_result: Optional[EntityDayResult] = None
    
    # Cross-entity metrics
    cross_entity_links_created: int = 0
    cross_entity_links_updated: int = 0
    
    # Extended entity metrics
    departments_imported: int = 0
    contracts_imported: int = 0
    contract_records_imported: int = 0
    person_dept_links_created: int = 0
    contract_vendor_links_created: int = 0
    dept_contract_links_created: int = 0
    
    # Combined metrics
    total_duration_sec: float = 0.0
    total_records_processed: int = 0
    
    # GIM/Adaptive-specific metrics
    gim_metrics: Dict[str, Any] = field(default_factory=dict)

    # Marginal F1 gain per rebuild (populated only on rebuild days)
    is_rebuild: bool = False
    person_f1_before_rebuild: float = 0.0
    person_f1_after_rebuild: float = 0.0
    person_marginal_f1_gain: float = 0.0
    rebuild_duration_sec: float = 0.0
    rebuild_roi: float = 0.0  # marginal_gain / duration

    # Parallel rebuild tracking
    parallel_rebuild_in_progress: bool = False
    parallel_rebuild_days_remaining: int = 0
    parallel_swap_occurred: bool = False
    pre_swap_live_f1: float = 0.0
    post_swap_rebuilt_f1: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = {
            'day': self.day,
            'timestamp': self.timestamp,
            'skipped': self.skipped,
            'skip_reason': self.skip_reason,
            'update_decision': self.update_decision,
            'clustering_algorithm': self.clustering_algorithm,
            'decision_reason': self.decision_reason,
            'decision_level': self.decision_level,
            'person_result': self.person_result.to_dict() if self.person_result else None,
            'org_result': self.org_result.to_dict() if self.org_result else None,
            'cross_entity_links_created': self.cross_entity_links_created,
            'cross_entity_links_updated': self.cross_entity_links_updated,
            'departments_imported': self.departments_imported,
            'contracts_imported': self.contracts_imported,
            'contract_records_imported': self.contract_records_imported,
            'person_dept_links_created': self.person_dept_links_created,
            'contract_vendor_links_created': self.contract_vendor_links_created,
            'dept_contract_links_created': self.dept_contract_links_created,
            'total_duration_sec': self.total_duration_sec,
            'total_records_processed': self.total_records_processed,
            'gim_metrics': self.gim_metrics,
        }
        if self.is_rebuild:
            d['rebuild_analysis'] = {
                'person_f1_before': self.person_f1_before_rebuild,
                'person_f1_after': self.person_f1_after_rebuild,
                'person_marginal_f1_gain': self.person_marginal_f1_gain,
                'rebuild_duration_sec': self.rebuild_duration_sec,
                'rebuild_roi': self.rebuild_roi,
            }
        if self.parallel_rebuild_in_progress or self.parallel_swap_occurred:
            d['parallel_rebuild'] = {
                'in_progress': self.parallel_rebuild_in_progress,
                'days_remaining': self.parallel_rebuild_days_remaining,
                'swap_occurred': self.parallel_swap_occurred,
                'pre_swap_live_f1': self.pre_swap_live_f1,
                'post_swap_rebuilt_f1': self.post_swap_rebuilt_f1,
            }
        return d


@dataclass
class ParallelRebuildState:
    """Tracks an in-progress background rebuild for the parallel-rebuild simulation."""
    snapshot_day: int
    duration: int
    completion_day: int  # snapshot_day + duration
    backlog_days: List[int] = field(default_factory=list)

    def is_complete(self, current_day: int) -> bool:
        return current_day >= self.completion_day

    def add_to_backlog(self, day: int):
        self.backlog_days.append(day)


@dataclass
class IntegratedExperimentConfig:
    """Configuration for an integrated experiment run."""
    
    experiment_name: str
    person_data_path: str
    org_data_path: Optional[str] = None
    ground_truth_path: str = ""
    person_ground_truth_path: str = ""
    org_ground_truth_path: str = ""
    output_dir: str = "./results"
    synthetic_data_path: Optional[str] = None
    department_data_path: Optional[str] = None
    contract_data_path: Optional[str] = None
    contract_records_data_path: Optional[str] = None
    person_dept_assignments_path: Optional[str] = None
    department_ground_truth_path: Optional[str] = None
    contract_ground_truth_path: Optional[str] = None
    clear_database: bool = False
    num_days: int = 30
    initial_load_day: int = 0
    process_persons: bool = True
    process_orgs: bool = True
    process_cross_entity: bool = True
    process_departments: bool = True
    process_contracts: bool = True
    use_department_blocking: bool = False
    validate_with_contracts: bool = False
    update_strategy: str = "incremental"
    clustering_algorithm: str = "adaptive"
    metrics_store_path: str = "./metrics_store"
    use_decision_engine: bool = True
    min_record_delta: int = 50
    max_staleness_hours: float = 24
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_database: str = "synthetic"
    enable_wandb: bool = False
    person_similarity_threshold: float = 0.90
    enable_cascading_resolution: bool = True   # Orgâ†'Person cascading employer groups
    enable_contract_signal: bool = True         # Contract co-occurrence for orgs
    decision_engine_mode: str = "rule"          # "rule", "gim", or "adaptive"
    seed: Optional[int] = None                   # Random seed for reproducibility
    force_clustering_algorithm: Optional[str] = None  # "louvain" or "wcc" — overrides engine selection
    rebuild_every_n_days: Optional[int] = None         # Scheduled rebuilds every N days (overrides engine)
    suppress_engine_rebuilds: bool = False              # Ignore engine rebuild requests (--no-rebuilds)
    enable_parallel_rebuild: bool = False               # Simulate realistic rebuild latency (blue-green)
    parallel_rebuild_duration: int = 3                  # K: simulated days per rebuild
    similarity_method: str = "dice"                    # "dice", "jaro_winkler", or "levenshtein"
    nickname_expansion: bool = False                   # Normalize names with nickname dictionary
    diff_employer_threshold: float = 999.0             # Threshold for different employers (999.0=blocked, 0.95=strict)
    first_last_retrieval: bool = False                 # Use first+last name only for fulltext candidate retrieval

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
    total_duration_sec: float = 0.0
    total_person_records: int = 0
    total_org_records: int = 0
    days_processed: int = 0
    days_skipped: int = 0
    person_final_precision: float = 0.0
    person_final_recall: float = 0.0
    person_final_f1: float = 0.0
    person_auc_f1: float = 0.0  # Area Under the F1 Curve (mean daily F1)
    person_clusters: int = 0
    org_final_precision: float = 0.0
    org_final_recall: float = 0.0
    org_final_f1: float = 0.0
    org_auc_f1: float = 0.0  # Area Under the F1 Curve (mean daily F1)
    org_clusters: int = 0
    # Normalized final comparison: F1 after a final full rebuild for all strategies
    person_normalized_f1: float = 0.0
    org_normalized_f1: float = 0.0
    total_rebuilds: int = 0
    rebuild_marginal_gains: List[Dict[str, Any]] = field(default_factory=list)
    total_cross_entity_links: int = 0
    cross_entity_accuracy: float = 0.0
    total_departments: int = 0
    total_contracts: int = 0
    total_contract_records: int = 0
    total_import_time_sec: float = 0.0
    max_heap_delta_mb: float = 0.0
    total_failed_steps: int = 0
    daily_results: List[IntegratedDayResult] = field(default_factory=list)
    decisions_made: int = 0
    algorithm_switches: int = 0
    anomalies: List[Dict[str, Any]] = field(default_factory=list)
    # Parallel rebuild summary
    parallel_rebuild_swaps: int = 0
    parallel_rebuild_duration_k: int = 0
    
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
                'auc_f1': self.person_auc_f1,
                'normalized_f1': self.person_normalized_f1,
                'clusters': self.person_clusters,
            },
            'org_quality': {
                'precision': self.org_final_precision,
                'recall': self.org_final_recall,
                'f1': self.org_final_f1,
                'auc_f1': self.org_auc_f1,
                'normalized_f1': self.org_normalized_f1,
                'clusters': self.org_clusters,
            },
            'rebuild_analysis': {
                'total_rebuilds': self.total_rebuilds,
                'marginal_gains': self.rebuild_marginal_gains,
                'parallel_rebuild_swaps': self.parallel_rebuild_swaps,
                'parallel_rebuild_duration_k': self.parallel_rebuild_duration_k,
            },
            'cross_entity': {
                'total_links': self.total_cross_entity_links,
                'accuracy': self.cross_entity_accuracy,
            },
            'extended': {
                'departments': self.total_departments,
                'contracts': self.total_contracts,
                'contract_records': self.total_contract_records,
                'person_dept_links': sum(d.person_dept_links_created for d in self.daily_results),
                'contract_vendor_links': sum(d.contract_vendor_links_created for d in self.daily_results),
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
    """Orchestrates integrated experiments with Person + Organization support."""
    
    def __init__(self, config: IntegratedExperimentConfig):
        self.config = config
        self.driver = None
        self.metrics_store = None
        self.decision_engine = None
        self.gim_adapter = None  # GIM or Adaptive decision adapter
        self.person_evaluator = None
        self.org_evaluator = None
        self.ground_truth = None
        self.report = IntegratedExperimentReport(config=config)
        self.report.strategy = config.update_strategy
        self.report.clustering_algorithm = config.clustering_algorithm
        self.current_clustering_algorithm = config.clustering_algorithm
        if self.current_clustering_algorithm == "adaptive":
            self.current_clustering_algorithm = "louvain"
        # Force algorithm override (for isolation experiments)
        if config.force_clustering_algorithm:
            self.current_clustering_algorithm = config.force_clustering_algorithm
            self.report.clustering_algorithm = config.force_clustering_algorithm
            logging.info(f"FORCE ALGORITHM OVERRIDE: {config.force_clustering_algorithm} "
                        f"(engine decisions for rebuild/incremental still apply)")
        if config.rebuild_every_n_days:
            logging.info(f"SCHEDULED REBUILDS: every {config.rebuild_every_n_days} days "
                        f"(overrides engine rebuild decisions)")
        if config.suppress_engine_rebuilds:
            logging.info("ENGINE REBUILDS SUPPRESSED: engine rebuild requests will be logged but not executed")
        self.previous_clustering_algorithm = self.current_clustering_algorithm

        # Parallel rebuild state
        self.active_rebuild: Optional[ParallelRebuildState] = None
        self.live_database: str = config.neo4j_database
        self.shadow_database: str = f"{config.neo4j_database}rebuild"
        if config.enable_parallel_rebuild:
            logging.info(f"PARALLEL REBUILD ENABLED: K={config.parallel_rebuild_duration} days, "
                        f"databases: {self.live_database} / {self.shadow_database}")

    # =====================================================================
    # DATABASE MANAGEMENT (for parallel rebuild)
    # =====================================================================

    def _create_database(self, name: str):
        """Create a Neo4j database via the system database."""
        with self.driver.session(database="system") as session:
            session.run(f"CREATE DATABASE `{name}` IF NOT EXISTS")
        time.sleep(2)  # wait for DB to become available
        logging.info(f"Database '{name}' created/verified")

    def _drop_database(self, name: str):
        """Drop a Neo4j database via the system database."""
        with self.driver.session(database="system") as session:
            session.run(f"DROP DATABASE `{name}` IF EXISTS")
        logging.info(f"Database '{name}' dropped")

    def _clear_target_database(self, name: str):
        """Clear a target database by dropping and recreating it."""
        self._drop_database(name)
        self._create_database(name)
        logging.info(f"Database '{name}' cleared (drop+recreate)")

    def _switch_database(self, new_database: str):
        """Switch all components (importer, engines, config) to target database."""
        old_db = self.live_database
        self.live_database = new_database
        self.config.neo4j_database = new_database
        # Importer + sub-importers
        if hasattr(self, 'importer') and self.importer:
            self.importer._database = new_database
            if hasattr(self.importer, '_people_importer') and self.importer._people_importer:
                self.importer._people_importer._database = new_database
            if hasattr(self.importer, '_orgs_importer') and self.importer._orgs_importer:
                self.importer._orgs_importer._database = new_database
        # Decision engines
        if self.gim_adapter:
            self.gim_adapter.database = new_database
            if hasattr(self.gim_adapter, 'dimension_tracker'):
                self.gim_adapter.dimension_tracker.database = new_database
            if hasattr(self.gim_adapter, 'analyzer'):
                self.gim_adapter.analyzer.database = new_database
        logging.info(f"Switched database: {old_db} -> {new_database}")

    def setup(self):
        """Initialize connections and components."""
        import random
        from neo4j import GraphDatabase
        
        # Apply random seed for reproducibility
        if self.config.seed is not None:
            random.seed(self.config.seed)
            try:
                import numpy as np
                np.random.seed(self.config.seed)
            except ImportError:
                pass
            logging.info(f"Random seed set to {self.config.seed}")
        
        logging.info("Setting up experiment runner...")
        self.driver = GraphDatabase.driver(
            self.config.neo4j_uri,
            auth=(self.config.neo4j_user, self.config.neo4j_password)
        )
        with self.driver.session(database=self.config.neo4j_database) as session:
            session.run("RETURN 1")
        logging.info(f"Connected to Neo4j: {self.config.neo4j_database}")
        
        if self.config.clear_database:
            logging.info("Clearing database...")
            with self.driver.session(database=self.config.neo4j_database) as session:
                session.run("MATCH (n) DETACH DELETE n")
            logging.info("Database cleared")

        # Parallel rebuild: create shadow database
        if self.config.enable_parallel_rebuild:
            self._create_database(self.shadow_database)
            if self.config.clear_database:
                self._clear_target_database(self.shadow_database)
        
        try:
            try:
                from .metrics_store import MetricsStore
            except ImportError:
                from metrics_store import MetricsStore
            self.metrics_store = MetricsStore(self.config.metrics_store_path)
            logging.info("MetricsStore initialized")
        except ImportError:
            self.metrics_store = None
        
        # =====================================================================
        # DECISION ENGINE INITIALIZATION - SUPPORTS RULE, GIM, AND ADAPTIVE
        # =====================================================================
        if self.config.use_decision_engine:
            try:
                if self.config.decision_engine_mode == 'adaptive':
                    # Use Adaptive decision engine (graph-contextual learning)
                    try:
                        from .adaptive_decision_engine import AdaptiveDecisionEngine
                    except ImportError:
                        from adaptive_decision_engine import AdaptiveDecisionEngine
                    self.gim_adapter = AdaptiveDecisionEngine(self.driver, self.config.neo4j_database, seed=self.config.seed)
                    self.decision_engine = None  # Not using rule-based engine
                    logging.info("Adaptive DecisionEngine initialized (graph-contextual)")
                elif self.config.decision_engine_mode == 'smart':
                    # Use Smart Composite engine (Thompson Sampling over algo+threshold)
                    try:
                        from .smart_composite_engine import SmartCompositeEngine
                    except ImportError:
                        from smart_composite_engine import SmartCompositeEngine
                    self.gim_adapter = SmartCompositeEngine(
                        self.driver, self.config.neo4j_database, seed=self.config.seed,
                        drift_threshold=getattr(self.config, 'drift_threshold', None),
                        drift_lookback=getattr(self.config, 'drift_lookback', None),
                        drift_cooldown=getattr(self.config, 'drift_cooldown', None),
                        drift_min_day=getattr(self.config, 'drift_min_day', None),
                    )
                    self.decision_engine = None
                    logging.info("SmartCompositeEngine initialized (Thompson Sampling)")
                elif self.config.decision_engine_mode == 'gim':
                    # Use GIM-based decision engine
                    try:
                        from .gim_decision_adapter import GIMDecisionAdapter
                    except ImportError:
                        from gim_decision_adapter import GIMDecisionAdapter
                    self.gim_adapter = GIMDecisionAdapter(self.driver, self.config.neo4j_database)
                    self.decision_engine = None  # Not using rule-based engine
                    logging.info("GIM DecisionAdapter initialized")
                else:
                    # Use rule-based decision engine (original behavior)
                    try:
                        from .update_decision_engine import UpdateDecisionEngine, SubgraphUpdatePolicy
                    except ImportError:
                        from update_decision_engine import UpdateDecisionEngine, SubgraphUpdatePolicy
                    default_policies = {
                        'person': SubgraphUpdatePolicy(subgraph_name='person'),
                        'organization': SubgraphUpdatePolicy(subgraph_name='organization'),
                    }
                    self.decision_engine = UpdateDecisionEngine(policies=default_policies)
                    logging.info("Rule-based DecisionEngine initialized")
            except Exception as e:
                logging.warning(f"DecisionEngine not available: {e}")
                import traceback
                traceback.print_exc()
                self.decision_engine = None
                self.gim_adapter = None
        
        try:
            try:
                from .evaluation_metrics import EntityResolutionEvaluator
            except ImportError:
                from evaluation_metrics import EntityResolutionEvaluator
            
            if self.config.person_ground_truth_path and os.path.exists(self.config.person_ground_truth_path):
                self.person_evaluator = EntityResolutionEvaluator(self.config.person_ground_truth_path)
                logging.info(f"Loaded person ground truth from {self.config.person_ground_truth_path}")
                # Load batch day mapping for per-day ground truth slicing
                if self.config.person_data_path and os.path.exists(self.config.person_data_path):
                    self.person_evaluator.load_record_batch_days(self.config.person_data_path)

            if self.config.org_ground_truth_path and os.path.exists(self.config.org_ground_truth_path):
                self.org_evaluator = EntityResolutionEvaluator(self.config.org_ground_truth_path)
                logging.info(f"Loaded org ground truth from {self.config.org_ground_truth_path}")
                # Load batch day mapping for per-day ground truth slicing
                if self.config.org_data_path and os.path.exists(self.config.org_data_path):
                    self.org_evaluator.load_record_batch_days(self.config.org_data_path)
        except ImportError:
            logging.warning("EntityResolutionEvaluator not available")
        
        logging.info("Setup complete")
    
    def teardown(self):
        """Clean up connections."""
        if self.driver:
            self.driver.close()
            logging.info("Neo4j connection closed")
    
    def _create_profiled_importer(self, use_louvain: bool = True):
        """Create importer instance."""
        try:
            from .synthetic_importer import synthetic_importer_factory, MinimalBaseImporter
        except ImportError:
            from synthetic_importer import synthetic_importer_factory, MinimalBaseImporter
        
        SyntheticImporter = synthetic_importer_factory(MinimalBaseImporter, "neo4j")
        importer = SyntheticImporter(
            database=self.config.neo4j_database,
            use_louvain=use_louvain,
            person_similarity_threshold=self.config.person_similarity_threshold,
            enable_cascading_resolution=self.config.enable_cascading_resolution,
            enable_contract_signal=self.config.enable_contract_signal,
            similarity_method=self.config.similarity_method,
            nickname_expansion=self.config.nickname_expansion,
            diff_employer_threshold=self.config.diff_employer_threshold,
            first_last_retrieval=self.config.first_last_retrieval,
        )
        importer._driver = self.driver
        importer._database = self.config.neo4j_database
        importer._init_batch_importers()
        logging.info(f"  Person similarity threshold: {self.config.person_similarity_threshold}")
        logging.info(f"  Similarity method: {self.config.similarity_method}")
        logging.info(f"  Nickname expansion: {'ON' if self.config.nickname_expansion else 'OFF'}")
        logging.info(f"  Cascading resolution: {'ON' if self.config.enable_cascading_resolution else 'OFF'}")
        logging.info(f"  Contract co-occurrence: {'ON' if self.config.enable_contract_signal else 'OFF'}")
        return importer
    
    def _extract_profiler_metrics(self, day_result):
        """Extract comprehensive profiler metrics and apply to day result."""
        if not hasattr(self.importer, 'profiler') or not self.importer.profiler:
            return
        
        try:
            report = self.importer.profiler.get_report()
            all_steps = report.steps if hasattr(report, 'steps') else []
            org_steps = [s for s in all_steps if s.step_name.startswith('org_')]
            person_steps = [s for s in all_steps if s.step_name.startswith('person_')]
            
            if day_result.org_result and org_steps:
                self._apply_step_metrics_to_result(day_result.org_result, org_steps, 'org')
            if day_result.person_result and person_steps:
                self._apply_step_metrics_to_result(day_result.person_result, person_steps, 'person')
            
            if day_result.org_result:
                day_result.org_result.update_decision = day_result.update_decision
                day_result.org_result.clustering_algorithm = day_result.clustering_algorithm
                day_result.org_result.decision_reason = day_result.decision_reason
            if day_result.person_result:
                day_result.person_result.update_decision = day_result.update_decision
                day_result.person_result.clustering_algorithm = day_result.clustering_algorithm
                day_result.person_result.decision_reason = day_result.decision_reason
            
            logging.info(f"  Profiler: org_steps={len(org_steps)}, person_steps={len(person_steps)}")
        except Exception as e:
            logging.warning(f"Could not extract profiler metrics: {e}")
    
    def _apply_step_metrics_to_result(self, result, steps, entity_prefix: str):
        """Apply aggregated step metrics to an EntityDayResult."""
        if not steps:
            return
        result.duration_sec = sum(s.duration_sec for s in steps)
        result.step_count = len(steps)
        result.failed_steps = sum(1 for s in steps if not s.success)
        result.step_timings = {s.step_name: s.duration_sec for s in steps}
        result.cpu_time_total_sec = sum(s.cpu.cpu_time_total_sec for s in steps)
        result.cpu_time_user_sec = sum(s.cpu.cpu_time_user_sec for s in steps)
        result.cpu_time_system_sec = sum(s.cpu.cpu_time_system_sec for s in steps)
        if result.duration_sec > 0:
            result.cpu_percent_avg = sum(s.cpu.cpu_percent_avg * s.duration_sec for s in steps) / result.duration_sec
        result.cpu_percent_max = max((s.cpu.cpu_percent_max for s in steps), default=0)
        result.memory_start_mb = steps[0].memory.memory_rss_start_mb if steps else 0
        result.memory_end_mb = steps[-1].memory.memory_rss_end_mb if steps else 0
        result.memory_delta_mb = result.memory_end_mb - result.memory_start_mb
        result.peak_memory_mb = max((s.memory.memory_rss_peak_mb for s in steps), default=0)
        result.io_read_mb = sum(s.io.io_read_mb for s in steps)
        result.io_write_mb = sum(s.io.io_write_mb for s in steps)
        neo4j_steps = [s for s in steps if s.neo4j.heap_used_start_mb > 0]
        if neo4j_steps:
            result.heap_used_initial_mb = neo4j_steps[0].neo4j.heap_used_start_mb
            result.heap_used_peak_mb = max(s.neo4j.heap_used_peak_mb for s in neo4j_steps)
            result.heap_used_delta_mb = neo4j_steps[-1].neo4j.heap_used_end_mb - neo4j_steps[0].neo4j.heap_used_start_mb
        if hasattr(self.importer, 'import_stats'):
            result.affected_records = self.importer.import_stats.get(f'{entity_prefix}_affected_records', 0)
    
    def _process_day(self, day: int, last_person_quality: Dict[str, float], last_org_quality: Dict[str, float]) -> IntegratedDayResult:
        """Process a single day with both entity types."""
        logging.info(f"\n{'='*60}")
        logging.info(f"PROCESSING DAY {day}")
        logging.info(f"{'='*60}")
        
        day_start = time.time()
        day_result = IntegratedDayResult(day=day, timestamp=datetime.now().isoformat())
        person_path = self.config.person_data_path or self.config.synthetic_data_path
        org_path = self.config.org_data_path
        
        logging.info(f"\n--- Decision Engine (Day {day}) ---")
        decision = self._get_decision(day, "person", last_person_quality)
        
        recommended_clustering = decision.get('clustering_algorithm', self.current_clustering_algorithm)
        
        # Force algorithm override (for algorithm-isolation experiments)
        if self.config.force_clustering_algorithm:
            recommended_clustering = self.config.force_clustering_algorithm
            decision['clustering_algorithm'] = recommended_clustering
        
        need_importer_recreate = False
        if recommended_clustering != self.current_clustering_algorithm:
            logging.info(f"  Switching clustering: {self.current_clustering_algorithm} -> {recommended_clustering}")
            self.current_clustering_algorithm = recommended_clustering
            need_importer_recreate = True

        # Propagate per-day threshold from decision (SmartCompositeEngine)
        recommended_threshold = decision.get('threshold')
        if recommended_threshold is not None and recommended_threshold != self.config.person_similarity_threshold:
            logging.info(f"  Switching threshold: {self.config.person_similarity_threshold} -> {recommended_threshold}")
            self.config.person_similarity_threshold = recommended_threshold
            need_importer_recreate = True

        if need_importer_recreate:
            self.importer = self._create_profiled_importer(use_louvain=(self.current_clustering_algorithm == "louvain"))

        day_result.update_decision = decision.get('update_decision', '')
        day_result.clustering_algorithm = recommended_clustering
        day_result.decision_reason = decision.get('reason', '')
        day_result.decision_level = decision.get('level', 0)  # For adaptive engine
        day_result.gim_metrics = decision.get('gim_metrics', {})
        
        # Determine import mode from decision engine
        update_decision = decision.get('update_decision', 'incremental')
        if update_decision == 'full_rebuild' and day > 0:
            if self.config.suppress_engine_rebuilds:
                import_mode = None  # Suppress: log but don't execute
                logging.info(f"  Import mode: INCREMENTAL (engine requested full_rebuild, suppressed by --no-rebuilds)")
            else:
                import_mode = 'rebuild'
                logging.info(f"  Import mode: REBUILD (decision engine requested full_rebuild)")
        elif day == 0:
            import_mode = None  # Let importer auto-detect (initial)
        else:
            import_mode = None  # Let importer auto-detect (incremental)

        # Scheduled rebuild override (--rebuild-every N)
        if self.config.rebuild_every_n_days and day > 0:
            if day % self.config.rebuild_every_n_days == 0:
                import_mode = 'rebuild'
                day_result.update_decision = 'full_rebuild'
                logging.info(f"  Import mode: SCHEDULED REBUILD (every {self.config.rebuild_every_n_days} days)")

        # === PARALLEL REBUILD: intercept rebuild triggers ===
        if self.config.enable_parallel_rebuild and day > 0:
            # Check if a rebuild completes today (before processing new data)
            if self.active_rebuild and self.active_rebuild.is_complete(day):
                logging.info(f"  PARALLEL REBUILD COMPLETING: snapshot day {self.active_rebuild.snapshot_day}, "
                            f"backlog days {self.active_rebuild.backlog_days}")
                pre_swap_f1 = last_person_quality.get('f1', 0)
                try:
                    post_swap_f1 = self._execute_parallel_swap(day, person_path, org_path)
                    day_result.parallel_swap_occurred = True
                    day_result.pre_swap_live_f1 = pre_swap_f1
                    day_result.post_swap_rebuilt_f1 = post_swap_f1
                    day_result.is_rebuild = True
                    day_result.person_f1_before_rebuild = pre_swap_f1
                    logging.info(f"  SWAP COMPLETE: F1 {pre_swap_f1:.4f} -> {post_swap_f1:.4f}")
                except Exception as e:
                    logging.error(f"  PARALLEL SWAP FAILED: {e}")
                    day_result.parallel_swap_occurred = False
                self.active_rebuild = None  # Always reset, even on failure

            # If a rebuild was requested, start a parallel rebuild instead of executing inline
            if import_mode == 'rebuild' and self.active_rebuild is None:
                K = self.config.parallel_rebuild_duration
                self.active_rebuild = ParallelRebuildState(
                    snapshot_day=day, duration=K, completion_day=day + K)
                logging.info(f"  PARALLEL REBUILD TRIGGERED: snapshot day {day}, "
                            f"completes day {day + K} (K={K})")
                import_mode = None  # Continue incremental on live database
            elif import_mode == 'rebuild' and self.active_rebuild is not None:
                logging.info(f"  REBUILD SKIPPED: parallel rebuild already in progress "
                            f"(snapshot day {self.active_rebuild.snapshot_day}, "
                            f"completes day {self.active_rebuild.completion_day})")
                import_mode = None  # Continue incremental

            # Track backlog for in-progress rebuild (exclude snapshot day — already in snapshot)
            if self.active_rebuild and not self.active_rebuild.is_complete(day) and day > self.active_rebuild.snapshot_day:
                self.active_rebuild.add_to_backlog(day)
                day_result.parallel_rebuild_in_progress = True
                day_result.parallel_rebuild_days_remaining = self.active_rebuild.completion_day - day

        # Track rebuild for marginal F1 gain analysis (non-parallel mode)
        elif import_mode == 'rebuild' and day > 0:
            day_result.is_rebuild = True
            day_result.person_f1_before_rebuild = last_person_quality.get('f1', 0)

        logging.info(f"\n--- Importing Data (Day {day}) ---")
        try:
            # Use extended import when contract or department data is available
            if self.config.contract_records_data_path or self.config.department_data_path:
                stats = self.importer.import_extended_data(
                    person_file=person_path,
                    org_file=org_path,
                    department_file=self.config.department_data_path,
                    contract_file=self.config.contract_data_path,
                    contract_records_file=self.config.contract_records_data_path,
                    person_dept_file=self.config.person_dept_assignments_path,
                    batch_day=day,
                    mode_override=import_mode
                )
            else:
                stats = self.importer.import_integrated_data(
                    person_file=person_path, org_file=org_path, batch_day=day,
                    mode_override=import_mode
                )
            logging.info(f"  Imported: {stats.get('person_records_imported', 0)} persons, {stats.get('org_records_imported', 0)} orgs")
        except Exception as e:
            logging.error(f"Import failed: {e}")
            return day_result
        
        if self.config.process_orgs and org_path:
            logging.info(f"\n--- Organization Evaluation (Day {day}) ---")
            try:
                org_result = EntityDayResult(entity_type="organization", day=day, timestamp=datetime.now().isoformat())
                org_result.records_processed = stats.get('org_records_imported', 0)
                org_result.similarity_relationships = stats.get('org_similarity_relationships', 0)
                org_result.clusters_created = stats.get('org_clusters_created', 0)
                org_result.total_records = self._get_record_count("organization")
                org_result.total_clusters = self._get_cluster_count("organization")
                org_result.affected_records = stats.get('org_affected_records', org_result.records_processed)
                quality = self._evaluate_entity_quality("organization", day=day)
                org_result.resolution_precision = quality.get('precision', 0)
                org_result.resolution_recall = quality.get('recall', 0)
                org_result.resolution_f1 = quality.get('f1', 0)
                org_result.explainability_score = quality.get('explainability', 0)
                org_result.orphan_ratio = quality.get('orphan_ratio', 0)
                logging.info(f"  Organizations: F1={org_result.resolution_f1:.4f}, clusters={org_result.total_clusters}")
                day_result.org_result = org_result
                
                # Feed org quality back to adaptive engine for joint tracking (NEW)
                if self.gim_adapter is not None and hasattr(self.gim_adapter, 'add_org_quality_observation'):
                    self.gim_adapter.add_org_quality_observation({
                        'precision': org_result.resolution_precision,
                        'recall': org_result.resolution_recall,
                        'f1': org_result.resolution_f1,
                    })
            except Exception as e:
                logging.error(f"Organization evaluation failed: {e}")
        
        if self.config.process_persons and person_path:
            logging.info(f"\n--- Person Evaluation (Day {day}) ---")
            try:
                person_result = EntityDayResult(entity_type="person", day=day, timestamp=datetime.now().isoformat())
                person_result.records_processed = stats.get('person_records_imported', 0)
                person_result.similarity_relationships = stats.get('person_similarity_relationships', 0)
                person_result.clusters_created = stats.get('person_clusters_created', 0)
                person_result.total_records = self._get_record_count("person")
                person_result.total_clusters = self._get_cluster_count("person")
                person_result.affected_records = stats.get('person_affected_records', person_result.records_processed)
                quality = self._evaluate_entity_quality("person", day=day)
                person_result.resolution_precision = quality.get('precision', 0)
                person_result.resolution_recall = quality.get('recall', 0)
                person_result.resolution_f1 = quality.get('f1', 0)
                person_result.explainability_score = quality.get('explainability', 0)
                person_result.orphan_ratio = quality.get('orphan_ratio', 0)
                logging.info(f"  Persons: F1={person_result.resolution_f1:.4f}, clusters={person_result.total_clusters}")
                day_result.person_result = person_result
                
                # Feed quality back to GIM/Adaptive adapter for learning
                if self.gim_adapter is not None:
                    self.gim_adapter.add_quality_observation({
                        'precision': person_result.resolution_precision,
                        'recall': person_result.resolution_recall,
                        'f1': person_result.resolution_f1,
                    })
            except Exception as e:
                logging.error(f"Person evaluation failed: {e}")
        
        self._extract_profiler_metrics(day_result)
        
        if self.config.process_cross_entity and stats.get('cross_entity_links', 0) > 0:
            day_result.cross_entity_links_created = stats.get('cross_entity_links', 0)
        
        day_result.total_duration_sec = time.time() - day_start
        day_result.total_records_processed = (
            (day_result.person_result.records_processed if day_result.person_result else 0) +
            (day_result.org_result.records_processed if day_result.org_result else 0)
        )

        # Compute marginal F1 gain for rebuild days
        if day_result.is_rebuild:
            if day_result.parallel_swap_occurred:
                # For parallel rebuilds, the post-swap F1 comes from the swap evaluation
                day_result.person_f1_after_rebuild = day_result.post_swap_rebuilt_f1
            elif day_result.person_result:
                day_result.person_f1_after_rebuild = day_result.person_result.resolution_f1
            day_result.person_marginal_f1_gain = (
                day_result.person_f1_after_rebuild - day_result.person_f1_before_rebuild
            )
            day_result.rebuild_duration_sec = day_result.total_duration_sec
            day_result.rebuild_roi = (
                day_result.person_marginal_f1_gain / max(0.001, day_result.rebuild_duration_sec)
            )
            logging.info(f"  Rebuild analysis: F1 {day_result.person_f1_before_rebuild:.4f} -> "
                         f"{day_result.person_f1_after_rebuild:.4f} "
                         f"(+{day_result.person_marginal_f1_gain:+.4f}, "
                         f"ROI={day_result.rebuild_roi:.6f}/s)")

        logging.info(f"\nDay {day} complete: {day_result.total_duration_sec:.2f}s, {day_result.total_records_processed} records")
        return day_result
    
    # =========================================================================
    # PARALLEL REBUILD SWAP
    # =========================================================================

    def _execute_parallel_swap(self, current_day: int, person_path: str, org_path: str) -> float:
        """
        Execute the parallel rebuild: import snapshot into shadow DB, replay backlog, swap.

        Returns the post-swap person F1 on the rebuilt database.
        """
        rebuild = self.active_rebuild
        shadow = self.shadow_database
        old_live = self.live_database

        logging.info(f"  === EXECUTING PARALLEL SWAP ===")
        logging.info(f"  Snapshot day: {rebuild.snapshot_day}, backlog: {rebuild.backlog_days}")
        logging.info(f"  Shadow DB: {shadow}, Live DB: {old_live}")
        swap_start = time.time()

        # 1. Clear the shadow database
        self._clear_target_database(shadow)

        # 2. Switch importer to shadow database
        self._switch_database(shadow)

        # 3. Import snapshot (days 0..snapshot_day) as initial load
        logging.info(f"  Importing snapshot (days 0-{rebuild.snapshot_day}) into {shadow}...")
        if self.config.contract_records_data_path or self.config.department_data_path:
            self.importer.import_extended_data(
                person_file=person_path,
                org_file=self.config.org_data_path,
                department_file=self.config.department_data_path,
                contract_file=self.config.contract_data_path,
                contract_records_file=self.config.contract_records_data_path,
                person_dept_file=self.config.person_dept_assignments_path,
                batch_day_max=rebuild.snapshot_day,
                mode_override='initial'
            )
        else:
            self.importer.import_integrated_data(
                person_file=person_path,
                org_file=self.config.org_data_path,
                batch_day_max=rebuild.snapshot_day,
                mode_override='initial'
            )

        # 4. Replay backlog days incrementally on shadow
        for backlog_day in rebuild.backlog_days:
            logging.info(f"  Replaying backlog day {backlog_day} on {shadow}...")
            if self.config.contract_records_data_path or self.config.department_data_path:
                self.importer.import_extended_data(
                    person_file=person_path,
                    org_file=self.config.org_data_path,
                    department_file=self.config.department_data_path,
                    contract_file=self.config.contract_data_path,
                    contract_records_file=self.config.contract_records_data_path,
                    person_dept_file=self.config.person_dept_assignments_path,
                    batch_day=backlog_day,
                    mode_override=None  # auto-detect: incremental
                )
            else:
                self.importer.import_integrated_data(
                    person_file=person_path,
                    org_file=self.config.org_data_path,
                    batch_day=backlog_day,
                    mode_override=None
                )

        # 5. Evaluate quality on the rebuilt database
        rebuilt_f1 = 0.0
        try:
            quality = self._evaluate_entity_quality("person", day=current_day)
            rebuilt_f1 = quality.get('f1', 0.0)
        except Exception as e:
            logging.error(f"  Post-swap evaluation failed: {e}")

        # 6. Swap: shadow becomes live, old live becomes new shadow
        self.shadow_database = old_live
        # self.live_database already points to shadow from _switch_database() in step 2

        swap_duration = time.time() - swap_start
        logging.info(f"  Swap completed in {swap_duration:.2f}s, rebuilt F1={rebuilt_f1:.4f}")
        return rebuilt_f1

    # =========================================================================
    # COUNT RECORDS FROM CSV
    # =========================================================================
    
    def _count_records_for_day(self, filepath: str, day: int, entity_type: str) -> int:
        """Count how many records will be imported for a specific day from CSV."""
        import pandas as pd
        try:
            df = pd.read_csv(filepath)
            if 'batch_day' in df.columns:
                return len(df[df['batch_day'] == day])
            elif 'BATCH_DAY' in df.columns:
                return len(df[df['BATCH_DAY'] == day])
            return len(df) if day == 0 else 0
        except Exception as e:
            logging.warning(f"Could not count records from {filepath}: {e}")
            return 0
    
    # =========================================================================
    # DECISION ENGINE METHODS - SUPPORTS RULE, GIM, AND ADAPTIVE
    # =========================================================================
    
    def _get_decision(self, day: int, entity_type: str, last_quality: Dict[str, float]) -> Dict[str, Any]:
        """
        Query decision engine for update strategy.
        
        Routes to appropriate decision engine based on config:
        - adaptive: Graph-contextual learning engine
        - gim: Graph Impact Metrics engine
        - rule: Static threshold-based engine
        """
        # Check if any decision engine is available
        if not self.config.use_decision_engine:
            return {
                'update_decision': self.config.update_strategy, 
                'clustering_algorithm': self.current_clustering_algorithm, 
                'reason': 'Decision engine disabled'
            }
        
        # Use GIM/Adaptive adapter if configured
        if self.gim_adapter is not None:
            if self.config.decision_engine_mode in ('adaptive', 'smart'):
                return self._get_adaptive_decision(day, entity_type, last_quality)
            else:
                return self._get_gim_decision(day, entity_type, last_quality)
        
        # Use rule-based engine
        if self.decision_engine is not None:
            return self._get_rule_based_decision(day, entity_type, last_quality)
        
        # Fallback if nothing available
        return {
            'update_decision': self.config.update_strategy, 
            'clustering_algorithm': self.current_clustering_algorithm, 
            'reason': 'No decision engine available'
        }
    
    def _get_adaptive_decision(self, day: int, entity_type: str, last_quality: Dict[str, float]) -> Dict[str, Any]:
        """
        Get decision from Adaptive decision engine.
        
        Uses graph-contextual learning with progressive sophistication:
        - Level 1 (Days 0-5): Exploration
        - Level 2 (Days 5-15): Outcome-based
        - Level 3 (Days 15+): Context-aware
        """
        try:
            # Call adaptive engine's decide() method
            result = self.gim_adapter.decide()
            
            # Extract result fields
            update_decision = result.action.value if hasattr(result.action, 'value') else str(result.action)
            algorithm = result.algorithm
            reason = result.reason
            confidence = result.confidence
            level = result.level.value if hasattr(result.level, 'value') else result.level
            
            # Handle skip -> incremental conversion
            if update_decision == 'skip':
                update_decision = 'incremental'
                reason = f"Processing (adaptive suggested skip: {reason})"
            
            # Log decision details
            level_names = {1: 'Exploration', 2: 'Outcome-Based', 3: 'Context-Aware'}
            level_name = level_names.get(level, f'Level {level}')
            
            logging.info(f"  Adaptive Engine: {update_decision} (clustering: {algorithm})")
            logging.info(f"    Level: {level_name}")
            logging.info(f"    Reason: {reason}")
            logging.info(f"    Confidence: {confidence:.1%}")
            
            # Build GIM-compatible metrics dict
            gim_metrics = {
                'confidence': confidence,
                'level': level,
                'level_name': level_name,
                'predictions': result.predictions,
                'key_dimensions': result.key_dimensions,
            }
            
            # Add graph dimensions if available
            if result.graph_dimensions:
                gim_metrics['graph_dimensions'] = result.graph_dimensions.to_dict()
            
            # Add correlations if available (Level 3)
            if result.correlations:
                gim_metrics['correlations'] = result.correlations
            
            return {
                'update_decision': update_decision,
                'clustering_algorithm': algorithm,
                'reason': reason,
                'level': level,
                'gim_metrics': gim_metrics,
                'threshold': result.threshold,
            }
            
        except Exception as e:
            logging.warning(f"Adaptive decision error: {e}, using defaults")
            import traceback
            traceback.print_exc()
            return {
                'update_decision': self.config.update_strategy,
                'clustering_algorithm': self.current_clustering_algorithm,
                'reason': f'Adaptive fallback due to error: {e}',
                'level': 0,
                'gim_metrics': {},
                'threshold': None,
            }
    
    def _get_gim_decision(self, day: int, entity_type: str, last_quality: Dict[str, float]) -> Dict[str, Any]:
        """
        Get decision from GIM-based adapter.
        
        Uses GraphImpactAnalyzer for evidence-based decisions with:
        - Impact metrics
        - Degradation forecasting
        - Pareto-optimal algorithm selection
        """
        try:
            # Initialize baseline on day 0
            if day == 0:
                self.gim_adapter.initialize_baseline()
                logging.info(f"  GIM Decision Engine: incremental (clustering: {self.current_clustering_algorithm})")
                logging.info(f"    Reason: Day 0 - Initial load (baseline captured)")
                return {
                    'update_decision': 'incremental', 
                    'clustering_algorithm': self.current_clustering_algorithm, 
                    'reason': 'Day 0 - Initial load (GIM baseline captured)',
                    'gim_metrics': {}
                }
            
            # Build compatible inputs for GIM adapter
            try:
                from .update_decision_engine import ExplainabilitySnapshot, DataChangeMetrics
            except ImportError:
                from update_decision_engine import ExplainabilitySnapshot, DataChangeMetrics
            
            # Get current state metrics
            baseline_records = self._get_record_count(entity_type)
            filepath = self.config.person_data_path if entity_type == "person" else self.config.org_data_path
            new_records_count = self._count_records_for_day(filepath, day, entity_type) if filepath else 0
            current_records = baseline_records + new_records_count
            
            change_metrics = DataChangeMetrics.compute(
                current_count=current_records, 
                baseline_count=baseline_records
            )
            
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
            
            # Call GIM adapter
            result = self.gim_adapter.evaluate(
                subgraph=entity_type,
                current_state=current_state,
                baseline_state=None,
                change_metrics=change_metrics,
                historical_precision=last_quality.get('precision', 0.5)
            )
            
            # Process result
            update_decision = result.update_decision.value
            if update_decision == 'skip':
                update_decision = 'incremental'
                reason = f"Processing (GIM suggested skip: {result.update_reason})"
            else:
                reason = result.update_reason
            
            # Log decision details
            logging.info(f"  GIM Decision Engine: {update_decision} (clustering: {result.clustering_algorithm})")
            logging.info(f"    Reason: {reason}")
            logging.info(f"    Confidence: {result.confidence:.1%}")
            logging.info(f"    Impact: {result.impact_severity}")
            if result.clustering_reason:
                logging.info(f"    Algorithm: {result.clustering_reason}")
            
            return {
                'update_decision': update_decision, 
                'clustering_algorithm': result.clustering_algorithm, 
                'reason': reason,
                'clustering_reason': result.clustering_reason,
                'record_delta': result.record_delta,
                'gim_metrics': {
                    'confidence': result.confidence,
                    'impact_severity': result.impact_severity,
                    'impact_metrics': result.impact_metrics,
                    'degradation_forecast': result.degradation_forecast,
                    'algorithm_comparison': result.algorithm_comparison,
                }
            }
            
        except Exception as e:
            logging.warning(f"GIM decision error: {e}, using defaults")
            import traceback
            traceback.print_exc()
            return {
                'update_decision': self.config.update_strategy, 
                'clustering_algorithm': self.current_clustering_algorithm, 
                'reason': f'GIM fallback due to error: {e}',
                'gim_metrics': {}
            }
    
    def _get_rule_based_decision(self, day: int, entity_type: str, last_quality: Dict[str, float]) -> Dict[str, Any]:
        """
        Get decision from rule-based engine (original logic).
        
        Uses UpdateDecisionEngine with static thresholds.
        """
        try:
            try:
                from .update_decision_engine import ExplainabilitySnapshot, DataChangeMetrics
            except ImportError:
                from update_decision_engine import ExplainabilitySnapshot, DataChangeMetrics
            
            if day == 0:
                logging.info(f"  Decision Engine: incremental (clustering: {self.current_clustering_algorithm})")
                logging.info(f"    Reason: Day 0 - Initial load")
                return {
                    'update_decision': 'incremental', 
                    'clustering_algorithm': self.current_clustering_algorithm, 
                    'reason': 'Day 0 - Initial load (always process)'
                }
            
            # Compute metrics
            baseline_records = self._get_record_count(entity_type)
            filepath = self.config.person_data_path if entity_type == "person" else self.config.org_data_path
            new_records_count = self._count_records_for_day(filepath, day, entity_type) if filepath else 0
            current_records = baseline_records + new_records_count
            
            change_metrics = DataChangeMetrics.compute(
                current_count=current_records, 
                baseline_count=baseline_records
            )
            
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
                orphan_ratio=last_quality.get('orphan_ratio', 0.5)
            ) if day > 0 else None
            
            # Call rule-based engine
            result = self.decision_engine.evaluate(
                subgraph=entity_type, 
                current_state=current_state, 
                baseline_state=baseline_state, 
                change_metrics=change_metrics, 
                historical_precision=last_quality.get('precision', 0.5)
            )
            
            update_decision = result.update_decision.value
            if update_decision == 'skip':
                update_decision = 'incremental'
                reason = f"Processing (engine suggested skip: {result.update_reason})"
            else:
                reason = result.update_reason
            
            logging.info(f"  Decision Engine: {update_decision} (clustering: {result.clustering_algorithm.value})")
            logging.info(f"    Reason: {reason}")
            if result.clustering_reason:
                logging.info(f"    Clustering: {result.clustering_reason}")
            
            return {
                'update_decision': update_decision, 
                'clustering_algorithm': result.clustering_algorithm.value, 
                'reason': reason, 
                'clustering_reason': result.clustering_reason, 
                'record_delta': result.record_delta
            }
            
        except Exception as e:
            logging.warning(f"Decision engine error: {e}, using defaults")
            return {
                'update_decision': self.config.update_strategy, 
                'clustering_algorithm': self.current_clustering_algorithm, 
                'reason': f'Fallback due to error: {e}'
            }
    
    def _evaluate_entity_quality(self, entity_type: str, day: Optional[int] = None, importer=None) -> Dict[str, float]:
        """Evaluate clustering quality against ground truth.

        Args:
            entity_type: "person" or "organization"
            day: If provided, applies per-day ground truth slicing so only
                 records with BATCH_DAY <= day are included in the expected pairs.
            importer: Unused, kept for backward compatibility.
        """
        evaluator = self.person_evaluator if entity_type == "person" else self.org_evaluator
        if not evaluator:
            return {'precision': 0, 'recall': 0, 'f1': 0, 'explainability': 0, 'orphan_ratio': 1}

        # Apply per-day ground truth filter
        if day is not None:
            evaluator.set_day_filter(day)

        try:
            clusters = {}
            with self.driver.session(database=self.config.neo4j_database) as session:
                if entity_type == "person":
                    result = session.run('MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person) RETURN p.clusterId as cluster_id, collect(pr.id) as record_ids')
                else:
                    result = session.run('MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup) RETURN og.clusterId as cluster_id, collect(o.id) as record_ids')
                for record in result:
                    clusters[record['cluster_id']] = record['record_ids']

            if not clusters:
                return {'precision': 0, 'recall': 0, 'f1': 0, 'explainability': 0, 'orphan_ratio': 1}

            metrics = evaluator.evaluate_clusters(clusters)
            total_records = self._get_record_count(entity_type)
            resolved = self._get_resolved_count(entity_type)
            orphan_ratio = (total_records - resolved) / max(1, total_records)
            explainability = (1 - orphan_ratio) * 0.7 + min(1.0, metrics.f1_score) * 0.3
            return {'precision': metrics.precision, 'recall': metrics.recall, 'f1': metrics.f1_score, 'explainability': explainability, 'orphan_ratio': orphan_ratio}
        finally:
            # Always reset the day filter to avoid leaking state
            if day is not None:
                evaluator.reset_day_filter()
    
    # =========================================================================
    # CROSS-ENTITY ACCURACY
    # =========================================================================
    
    def _calculate_cross_entity_accuracy(self) -> float:
        """
        Calculate accuracy of Person -> Organization links against ground truth.
        
        For each WORKS_FOR_ORG relationship, checks if ANY PersonRecord that resolved
        to that Person has an employerId matching the Organization (by record ID or trueEntityId).
        """
        query = """
        MATCH (p:Person)-[r:WORKS_FOR_ORG]->(o:Organization)
        WITH p, o
        OPTIONAL MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p)
        WHERE pr.employerId IS NOT NULL 
          AND (pr.employerId = o.id OR pr.employerId = o.trueEntityId)
        WITH p, o, count(pr) as matching_records
        RETURN 
            count(*) as total_links,
            sum(CASE WHEN matching_records > 0 THEN 1 ELSE 0 END) as correct_links
        """
        try:
            with self.driver.session(database=self.config.neo4j_database) as session:
                result = session.run(query).single()
                if result:
                    total = result['total_links'] or 0
                    correct = result['correct_links'] or 0
                    if total > 0:
                        accuracy = correct / total
                        logging.info(f"  Cross-entity accuracy: {correct}/{total} = {accuracy:.4f}")
                        return accuracy
        except Exception as e:
            logging.warning(f"Could not calculate cross-entity accuracy: {e}")
        return 0.0
    
    def _get_record_count(self, entity_type: str) -> int:
        label = "PersonRecord" if entity_type == "person" else "Organization"
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run(f"MATCH (n:{label}) RETURN count(n) as c").single()
            return result['c'] if result else 0
    
    def _get_cluster_count(self, entity_type: str) -> int:
        label = "Person" if entity_type == "person" else "OrganizationGroup"
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run(f"MATCH (n:{label}) RETURN count(n) as c").single()
            return result['c'] if result else 0
    
    def _get_resolved_count(self, entity_type: str) -> int:
        query = "MATCH (r:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person) RETURN count(r) as c" if entity_type == "person" else "MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup) RETURN count(o) as c"
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run(query).single()
            return result['c'] if result else 0
    
    def run(self) -> IntegratedExperimentReport:
        """Run the complete experiment."""
        logging.info("=" * 70)
        logging.info("STARTING INTEGRATED EXPERIMENT")
        logging.info(f"Experiment: {self.config.experiment_name}")
        logging.info(f"Strategy: {self.config.update_strategy}")
        logging.info(f"Decision Engine: {self.config.decision_engine_mode}")
        logging.info(f"Days: {self.config.num_days}")
        logging.info("=" * 70)
        
        self.report.start_time = datetime.now().isoformat()
        experiment_start = time.time()
        
        try:
            self.setup()
            self.importer = self._create_profiled_importer(use_louvain=(self.current_clustering_algorithm == "louvain"))
            last_person_quality = {'precision': 0.5, 'recall': 0.5, 'f1': 0.5, 'orphan_ratio': 0.5}
            last_org_quality = {'precision': 0.5, 'recall': 0.5, 'f1': 0.5, 'orphan_ratio': 0.5}
            
            for day in range(self.config.num_days):
                try:
                    day_result = self._process_day(day=day, last_person_quality=last_person_quality, last_org_quality=last_org_quality)
                    self.report.daily_results.append(day_result)
                    if day_result.skipped:
                        self.report.days_skipped += 1
                    else:
                        self.report.days_processed += 1
                    if day_result.person_result:
                        last_person_quality = {'precision': day_result.person_result.resolution_precision, 'recall': day_result.person_result.resolution_recall, 'f1': day_result.person_result.resolution_f1, 'orphan_ratio': day_result.person_result.orphan_ratio}
                        self.report.total_person_records += day_result.person_result.records_processed
                    if day_result.org_result:
                        last_org_quality = {'precision': day_result.org_result.resolution_precision, 'recall': day_result.org_result.resolution_recall, 'f1': day_result.org_result.resolution_f1, 'orphan_ratio': day_result.org_result.orphan_ratio}
                        self.report.total_org_records += day_result.org_result.records_processed
                except Exception as e:
                    logging.error(f"Day {day} failed: {e}")
                    import traceback
                    traceback.print_exc()
                    self.report.days_skipped += 1
            
            # Normalized final comparison: perform a final full rebuild to isolate
            # whether maintenance strategy affects achievable end-state quality
            self._run_normalized_final_comparison()

            self.report.end_time = datetime.now().isoformat()
            self.report.total_duration_sec = time.time() - experiment_start
            self._compute_final_metrics()
        finally:
            self.teardown()
        
        return self.report
    
    def _run_normalized_final_comparison(self):
        """Perform a final full rebuild and evaluate to isolate end-state quality.

        After the 30-day simulation, this triggers a full rebuild for ALL data
        (batch_day=None, mode_override='rebuild') and evaluates quality. This
        isolates the question: does the maintenance strategy during the 30 days
        affect the final achievable quality?

        If all strategies converge to the same normalized F1, the operational
        question becomes purely about AUC-F1 (quality during operation) and
        compute cost.
        """
        logging.info(f"\n{'='*60}")
        logging.info("NORMALIZED FINAL COMPARISON - Full Rebuild")
        logging.info(f"{'='*60}")

        try:
            person_path = self.config.person_data_path or self.config.synthetic_data_path
            org_path = self.config.org_data_path

            # Clear database first — all records are already present from the simulation,
            # so a rebuild mode would fail with constraint violations when trying to re-import.
            # Instead, clear and do a fresh initial import of all records.
            logging.info("  Clearing database for clean rebuild...")
            with self.driver.session(database=self.config.neo4j_database) as session:
                session.run("MATCH (n) DETACH DELETE n")

            if self.config.contract_records_data_path or self.config.department_data_path:
                self.importer.import_extended_data(
                    person_file=person_path, org_file=org_path,
                    department_file=self.config.department_data_path,
                    contract_file=self.config.contract_data_path,
                    contract_records_file=self.config.contract_records_data_path,
                    person_dept_file=self.config.person_dept_assignments_path,
                    batch_day=None, mode_override='initial'
                )
            else:
                self.importer.import_integrated_data(
                    person_file=person_path, org_file=org_path,
                    batch_day=None, mode_override='initial'
                )

            # Evaluate with full ground truth (no day filter — all records present)
            if self.person_evaluator:
                quality = self._evaluate_entity_quality("person")
                self.report.person_normalized_f1 = quality.get('f1', 0)
                logging.info(f"  Person normalized F1: {self.report.person_normalized_f1:.4f}")

            if self.org_evaluator:
                quality = self._evaluate_entity_quality("organization")
                self.report.org_normalized_f1 = quality.get('f1', 0)
                logging.info(f"  Org normalized F1: {self.report.org_normalized_f1:.4f}")
        except Exception as e:
            logging.warning(f"Normalized final comparison failed: {e}")

    def _compute_final_metrics(self):
        """Compute summary metrics from daily results."""
        if not self.report.daily_results:
            return
        last_day = self.report.daily_results[-1]
        if last_day.person_result:
            self.report.person_final_precision = last_day.person_result.resolution_precision
            self.report.person_final_recall = last_day.person_result.resolution_recall
            self.report.person_final_f1 = last_day.person_result.resolution_f1
            self.report.person_clusters = last_day.person_result.total_clusters
        if last_day.org_result:
            self.report.org_final_precision = last_day.org_result.resolution_precision
            self.report.org_final_recall = last_day.org_result.resolution_recall
            self.report.org_final_f1 = last_day.org_result.resolution_f1
            self.report.org_clusters = last_day.org_result.total_clusters

        # AUC-F1: mean of daily F1 scores (operational quality metric)
        person_f1s = [d.person_result.resolution_f1 for d in self.report.daily_results if d.person_result]
        org_f1s = [d.org_result.resolution_f1 for d in self.report.daily_results if d.org_result]
        self.report.person_auc_f1 = sum(person_f1s) / len(person_f1s) if person_f1s else 0.0
        self.report.org_auc_f1 = sum(org_f1s) / len(org_f1s) if org_f1s else 0.0

        # Rebuild marginal gain summary
        rebuild_days = [d for d in self.report.daily_results if d.is_rebuild]
        self.report.total_rebuilds = len(rebuild_days)
        self.report.rebuild_marginal_gains = [
            {
                'day': d.day,
                'person_f1_before': d.person_f1_before_rebuild,
                'person_f1_after': d.person_f1_after_rebuild,
                'marginal_gain': d.person_marginal_f1_gain,
                'duration_sec': d.rebuild_duration_sec,
                'roi': d.rebuild_roi,
            }
            for d in rebuild_days
        ]

        # Parallel rebuild summary
        swap_days = [d for d in self.report.daily_results if d.parallel_swap_occurred]
        self.report.parallel_rebuild_swaps = len(swap_days)
        self.report.parallel_rebuild_duration_k = self.config.parallel_rebuild_duration if self.config.enable_parallel_rebuild else 0

        self.report.total_cross_entity_links = sum(d.cross_entity_links_created for d in self.report.daily_results)
        self.report.cross_entity_accuracy = self._calculate_cross_entity_accuracy()
        self.report.total_import_time_sec = sum(d.total_duration_sec for d in self.report.daily_results)
        heap_deltas = []
        for d in self.report.daily_results:
            if d.person_result:
                heap_deltas.append(d.person_result.heap_used_delta_mb)
            if d.org_result:
                heap_deltas.append(d.org_result.heap_used_delta_mb)
        self.report.max_heap_delta_mb = max(heap_deltas) if heap_deltas else 0
    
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
        
        # Export analysis if using GIM or Adaptive adapter
        if self.gim_adapter is not None:
            analysis_export_path = filepath.replace('.json', '_analysis.json')
            with open(analysis_export_path, 'w') as f:
                json.dump(self.gim_adapter.get_analysis_export(), f, indent=2, default=str)
            logging.info(f"Analysis saved to {analysis_export_path}")
        
        return filepath
    
    def print_summary(self):
        """Print experiment summary."""
        print("\n" + "=" * 70)
        print("INTEGRATED EXPERIMENT COMPLETE")
        print("=" * 70)
        print(f"Experiment: {self.config.experiment_name}")
        print(f"Strategy: {self.report.strategy}")
        print(f"Decision Engine: {self.config.decision_engine_mode}")
        print(f"Duration: {self.report.total_duration_sec:.2f} seconds")
        print(f"\n--- Person Entity Resolution ---")
        print(f"Records: {self.report.total_person_records:,}")
        print(f"Clusters: {self.report.person_clusters:,}")
        print(f"Precision: {self.report.person_final_precision:.4f}")
        print(f"Recall: {self.report.person_final_recall:.4f}")
        print(f"F1: {self.report.person_final_f1:.4f}")
        print(f"AUC-F1: {self.report.person_auc_f1:.4f}")
        if self.report.person_normalized_f1 > 0:
            print(f"Normalized F1 (post-rebuild): {self.report.person_normalized_f1:.4f}")
        print(f"\n--- Organization Entity Resolution ---")
        print(f"Records: {self.report.total_org_records:,}")
        print(f"Clusters: {self.report.org_clusters:,}")
        print(f"Precision: {self.report.org_final_precision:.4f}")
        print(f"Recall: {self.report.org_final_recall:.4f}")
        print(f"F1: {self.report.org_final_f1:.4f}")
        print(f"AUC-F1: {self.report.org_auc_f1:.4f}")
        if self.report.org_normalized_f1 > 0:
            print(f"Normalized F1 (post-rebuild): {self.report.org_normalized_f1:.4f}")
        print(f"\n--- Cross-Entity ---")
        print(f"WORKS_FOR_ORG links: {self.report.total_cross_entity_links:,}")
        print(f"Cross-entity accuracy: {self.report.cross_entity_accuracy:.4f}")
        print(f"\n--- Decision Engine ---")
        print(f"Days processed: {self.report.days_processed}")
        print(f"Days skipped: {self.report.days_skipped}")
        
        # Print adaptive engine summary if available
        if self.config.decision_engine_mode in ('adaptive', 'smart') and self.gim_adapter is not None:
            try:
                export = self.gim_adapter.get_analysis_export()
                summary = export.get('summary', {})
                print(f"\n--- Adaptive Engine Summary ---")
                print(f"  Louvain avg F1: {summary.get('louvain_avg_f1', 0):.4f}")
                print(f"  WCC avg F1: {summary.get('wcc_avg_f1', 0):.4f}")
                print(f"  Total rebuilds: {summary.get('total_rebuilds', 0)}")
                if hasattr(self.gim_adapter, 'correlations') and self.gim_adapter.correlations:
                    print(f"  Learned correlations: {len(self.gim_adapter.correlations.get('louvain', {}))} dimensions")
                
                # Org tracking summary (NEW â€" unified engine v3.0)
                if summary.get('org_final_f1', 0) > 0:
                    print(f"\n--- Organization Tracking (Unified Engine) ---")
                    print(f"  Org final F1: {summary.get('org_final_f1', 0):.4f}")
                    print(f"  Org avg F1 (last 5): {summary.get('org_avg_f1', 0):.4f}")
                
                # Show last day's org dimensions if available
                dim_history = export.get('dimension_history', [])
                if dim_history:
                    last_dims = dim_history[-1]
                    if last_dims.get('org_total_nodes', 0) > 0:
                        print(f"  Org nodes: {last_dims.get('org_total_nodes', 0)}")
                        print(f"  Org edges: {last_dims.get('org_total_edges', 0)}")
                        print(f"  Org clusters: {last_dims.get('org_total_clusters', 0)}")
                        print(f"  Org singleton ratio: {last_dims.get('org_singleton_ratio', 0):.1%}")
                        print(f"  Org modularity: {last_dims.get('org_modularity', 0):.3f}")
            except Exception:
                pass
        
        # Print daily decisions
        for day_result in self.report.daily_results:
            if day_result.skipped:
                print(f"  Day {day_result.day}: SKIPPED - {day_result.skip_reason}")
            else:
                # Build info string based on engine type
                extra_info = ""
                if day_result.gim_metrics:
                    if 'level_name' in day_result.gim_metrics:
                        # Adaptive engine
                        level = day_result.gim_metrics.get('level_name', '')
                        conf = day_result.gim_metrics.get('confidence', 0)
                        extra_info = f" [Level: {level}, conf={conf:.0%}]"
                    elif 'impact_severity' in day_result.gim_metrics:
                        # GIM engine
                        impact = day_result.gim_metrics.get('impact_severity', '')
                        conf = day_result.gim_metrics.get('confidence', 0)
                        extra_info = f" [GIM: {impact}, conf={conf:.0%}]"
                
                print(f"  Day {day_result.day}: {day_result.update_decision} (clustering: {day_result.clustering_algorithm}){extra_info}")
        
        print(f"\n--- Performance ---")
        print(f"Max heap delta: {self.report.max_heap_delta_mb:.1f} MB")
        print("=" * 70 + "\n")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run integrated experiment with Person + Organization support")
    parser.add_argument('--person-data', required=True, help='Path to person records CSV')
    parser.add_argument('--org-data', default=None, help='Path to org records CSV')
    parser.add_argument('--person-ground-truth', required=True, help='Path to person_ground_truth.json')
    parser.add_argument('--org-ground-truth', default=None, help='Path to org_ground_truth.json')
    parser.add_argument('--output-dir', default='./results', help='Output directory')
    parser.add_argument('--strategy', choices=['incremental', 'full_rebuild', 'adaptive'], default='incremental')
    parser.add_argument('--clustering', choices=['wcc', 'louvain', 'adaptive'], default='louvain')
    parser.add_argument('--num-days', type=int, default=30)
    parser.add_argument('--persons-only', action='store_true', help='Process only persons')
    parser.add_argument('--orgs-only', action='store_true', help='Process only organizations')
    parser.add_argument('--no-cross-entity', action='store_true', help='Skip cross-entity linking')
    parser.add_argument('--uri', default='bolt://localhost:7687')
    parser.add_argument('--user', default='neo4j')
    parser.add_argument('--password', required=True)
    parser.add_argument('--database', default='synthetic')
    parser.add_argument('--clear', action='store_true', help='Clear database before running')
    parser.add_argument('--experiment-name', default=None)
    parser.add_argument('--enable-wandb', action='store_true')
    parser.add_argument('--person-threshold', type=float, default=0.90,
                        help='Person similarity threshold (default: 0.90)')
    parser.add_argument('--similarity-method', type=str, default='dice',
                        choices=['dice', 'jaro_winkler', 'levenshtein', 'component'],
                        help='Name similarity method (default: dice)')
    parser.add_argument('--nickname-expansion', action='store_true',
                        help='Normalize names with nickname dictionary before similarity')
    parser.add_argument('--diff-employer-threshold', type=float, default=999.0,
                        help='Threshold for different employers (999.0=blocked, 0.95=strict match)')
    parser.add_argument('--first-last-retrieval', action='store_true',
                        help='Use first+last name only for fulltext candidate retrieval (skip middle words)')
    parser.add_argument('--no-cascading', action='store_true',
                        help='Disable cascading org->person resolution')
    parser.add_argument('--no-contract-signal', action='store_true',
                        help='Disable contract co-occurrence signal for orgs')
    parser.add_argument('--department-data', default=None,
                        help='Path to departments CSV (enables extended mode)')
    parser.add_argument('--contract-data', default=None,
                        help='Path to contracts CSV (enables extended mode)')
    parser.add_argument('--contract-records-data', default=None,
                        help='Path to contract records CSV (enables contract co-occurrence)')
    parser.add_argument('--person-dept-data', default=None,
                        help='Path to person-department assignments CSV')
    # Decision engine mode: rule, gim, or adaptive
    parser.add_argument('--decision-engine', choices=['rule', 'gim', 'adaptive', 'smart'], default='rule',
                        help='Decision engine: rule (threshold), gim (impact), adaptive (learning), or smart (Thompson Sampling)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--force-algorithm', choices=['wcc', 'louvain'], default=None,
                        help='Force specific clustering algorithm, overriding engine selection every day')
    parser.add_argument('--rebuild-every', type=int, default=None,
                        help='Schedule a full rebuild every N days (overrides engine rebuild decisions)')
    parser.add_argument('--no-rebuilds', action='store_true',
                        help='Suppress engine rebuild requests (log but do not execute)')
    parser.add_argument('--parallel-rebuild', action='store_true',
                        help='Enable parallel rebuild simulation (blue-green KG deployment)')
    parser.add_argument('--rebuild-duration', type=int, default=3,
                        help='Simulated days per rebuild in parallel mode (K, default: 3)')
    parser.add_argument('--drift-threshold', type=float, default=None,
                        help='Smart engine: F1 drop threshold to trigger CT rebuild (default: 0.02 = 2pp)')
    parser.add_argument('--drift-lookback', type=int, default=None,
                        help='Smart engine: rolling window size (days) for F1 drop comparison (default: 5)')
    parser.add_argument('--drift-cooldown', type=int, default=None,
                        help='Smart engine: minimum days between rebuilds (default: 5)')
    parser.add_argument('--drift-min-day', type=int, default=None,
                        help='Smart engine: earliest day a rebuild can be triggered (default: 6)')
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
        person_similarity_threshold=args.person_threshold,
        enable_cascading_resolution=not args.no_cascading,
        enable_contract_signal=not args.no_contract_signal,
        department_data_path=args.department_data,
        contract_data_path=args.contract_data,
        contract_records_data_path=args.contract_records_data,
        person_dept_assignments_path=args.person_dept_data,
        decision_engine_mode=args.decision_engine,
        seed=args.seed,
        force_clustering_algorithm=args.force_algorithm,
        rebuild_every_n_days=args.rebuild_every,
        suppress_engine_rebuilds=args.no_rebuilds,
        enable_parallel_rebuild=args.parallel_rebuild,
        parallel_rebuild_duration=args.rebuild_duration,
        similarity_method=args.similarity_method,
        nickname_expansion=args.nickname_expansion,
        diff_employer_threshold=args.diff_employer_threshold,
        first_last_retrieval=args.first_last_retrieval,
    )
    # Smart engine drift threshold overrides (optional)
    config.drift_threshold = args.drift_threshold
    config.drift_lookback  = args.drift_lookback
    config.drift_cooldown  = args.drift_cooldown
    config.drift_min_day   = args.drift_min_day
    runner = IntegratedExperimentRunner(config)
    report = runner.run()
    runner.save_report()
    runner.print_summary()


if __name__ == "__main__":
    main()