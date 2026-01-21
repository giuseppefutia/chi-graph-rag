"""
Integrated Experiment Runner for Knowledge Graph MLOps

This module orchestrates the complete experimental workflow WITH profiling integration:
1. Load synthetic data
2. Query Decision Engine with historical metrics
3. Run profiled importers (captures timing, memory, heap)
4. Evaluate against ground truth
5. Store all metrics in MetricsStore
6. Feed back to Decision Engine for adaptive thresholds
7. Generate comprehensive reports

Key difference from original experiment_runner.py:
- Uses ProfiledImporter instead of standalone importer
- Captures full profiler metrics (not just time.time() delta)
- Stores metrics in MetricsStore for historical analysis
- Feeds actual metrics to DecisionEngine (closes the feedback loop)

Usage:
    from mlops_evaluation.experiment_runner_integrated import (
        IntegratedExperimentRunner, ExperimentConfig
    )
    
    config = ExperimentConfig(
        experiment_name="my_experiment",
        synthetic_data_path="data/synthetic/synthetic_records.csv",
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
from unittest import result

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class IntegratedDayResult:
    """
    Results from a single day's update - EXTENDED with profiler metrics.
    """
    
    day: int
    timestamp: str = ""
    
    # Processing stats
    records_processed: int = 0
    skipped: bool = False
    
    # === PROFILER METRICS (NEW) ===
    # Performance profiler
    duration_sec: float = 0.0
    peak_memory_mb: float = 0.0
    step_count: int = 0
    failed_steps: int = 0
    
    # Neo4j profiler
    heap_used_initial_mb: float = 0.0
    heap_used_peak_mb: float = 0.0
    heap_used_delta_mb: float = 0.0
    
    # Per-step breakdown (for bottleneck analysis)
    step_timings: Dict[str, float] = field(default_factory=dict)
    
    # === ENTITY METRICS ===
    similarity_relationships: int = 0
    clusters_created: int = 0
    wcc_component_count: int = 0
    affected_records: int = 0
    
    # === QUALITY METRICS (vs ground truth) ===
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
    
    # === DECISION METRICS (NEW) ===
    update_decision: str = ""
    clustering_algorithm: str = ""
    decision_reason: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IntegratedExperimentConfig:
    """Configuration for an integrated experiment run."""
    
    experiment_name: str
    
    # Data paths
    synthetic_data_path: str
    ground_truth_path: str
    output_dir: str
    
    # Simulation parameters
    num_days: int = 30
    initial_load_day: int = 0
    
    # Update strategy
    update_strategy: str = "incremental"  # "incremental", "full_rebuild", "adaptive"
    
    # Clustering algorithm (or "adaptive" to use decision engine)
    clustering_algorithm: str = "adaptive"  # "louvain", "wcc", "adaptive"
    
    # Metrics store
    metrics_store_path: str = "./metrics_store"
    
    # Decision engine
    use_decision_engine: bool = True
    
    # Policy thresholds (for adaptive mode)
    min_record_delta: int = 50
    max_staleness_hours: float = 24
    
    # Neo4j connection
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_database: str = "synthetic"
    
    # W&B integration
    enable_wandb: bool = False  # Can be expensive for 30-day experiments
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['neo4j_password'] = '***'  # Don't log password
        return d


@dataclass
class IntegratedExperimentReport:
    """Complete report from an integrated experiment run."""
    
    config: IntegratedExperimentConfig
    strategy: str = ""
    clustering_algorithm: str = ""
    start_time: str = ""
    end_time: str = ""
    
    # Summary
    total_duration_sec: float = 0.0
    total_records_processed: int = 0
    days_processed: int = 0
    days_skipped: int = 0
    
    # === AGGREGATED PROFILER METRICS (NEW) ===
    total_import_time_sec: float = 0.0
    avg_import_time_sec: float = 0.0
    max_import_time_sec: float = 0.0
    total_peak_memory_mb: float = 0.0
    max_heap_delta_mb: float = 0.0
    
    # Step-level analysis
    slowest_steps: List[Dict[str, Any]] = field(default_factory=list)
    total_failed_steps: int = 0
    
    # Final quality
    final_precision: float = 0.0
    final_recall: float = 0.0
    final_f1: float = 0.0
    final_explainability: float = 0.0
    
    # Quality trends
    f1_trend: str = ""  # "improving", "degrading", "stable"
    f1_change_pct: float = 0.0
    
    # Trends
    daily_results: List[IntegratedDayResult] = field(default_factory=list)
    
    # Decision engine usage
    decisions_made: int = 0
    algorithm_switches: int = 0
    
    # Anomalies detected
    anomalies: List[Dict[str, Any]] = field(default_factory=list)
    
    # Efficiency metrics
    avg_time_per_day: float = 0.0
    avg_time_per_record: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'config': self.config.to_dict(),
            'strategy': self.strategy,
            'clustering_algorithm': self.clustering_algorithm,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'summary': {
                'total_duration_sec': round(self.total_duration_sec, 2),
                'total_records_processed': self.total_records_processed,
                'days_processed': self.days_processed,
                'days_skipped': self.days_skipped,
                'avg_time_per_day': round(self.avg_time_per_day, 2),
                'avg_time_per_record': round(self.avg_time_per_record, 4),
            },
            'profiler_summary': {
                'total_import_time_sec': round(self.total_import_time_sec, 2),
                'avg_import_time_sec': round(self.avg_import_time_sec, 2),
                'max_import_time_sec': round(self.max_import_time_sec, 2),
                'total_peak_memory_mb': round(self.total_peak_memory_mb, 1),
                'max_heap_delta_mb': round(self.max_heap_delta_mb, 1),
                'total_failed_steps': self.total_failed_steps,
                'slowest_steps': self.slowest_steps[:5],
            },
            'final_quality': {
                'precision': round(self.final_precision, 4),
                'recall': round(self.final_recall, 4),
                'f1': round(self.final_f1, 4),
                'explainability': round(self.final_explainability, 4),
                'f1_trend': self.f1_trend,
                'f1_change_pct': round(self.f1_change_pct, 4),
            },
            'decision_engine': {
                'decisions_made': self.decisions_made,
                'algorithm_switches': self.algorithm_switches,
            },
            'anomalies': self.anomalies,
            'daily_results': [d.to_dict() for d in self.daily_results],
        }


# =============================================================================
# INTEGRATED EXPERIMENT RUNNER
# =============================================================================

class IntegratedExperimentRunner:
    """
    Runs experiments with full profiling integration.
    
    Key features:
    - Uses ProfiledImporter for all imports
    - Captures full profiler metrics per day
    - Stores metrics in MetricsStore
    - Feeds metrics to DecisionEngine for adaptive decisions
    - Detects anomalies and trends
    """
    
    def __init__(self, config: IntegratedExperimentConfig):
        """
        Initialize runner.
        
        Args:
            config: Experiment configuration
        """
        self.config = config
        self.report = IntegratedExperimentReport(
            config=config,
            strategy=config.update_strategy,
            clustering_algorithm=config.clustering_algorithm,
        )
        
        # Components (initialized in setup())
        self.driver = None
        self.metrics_store = None
        self.decision_engine = None
        self.evaluator = None
        
        # Data tracking
        self.records_by_day: Dict[int, List[Dict]] = defaultdict(list)
        
        # Clustering algorithm tracking
        self.current_clustering_algorithm = "louvain"
        self.previous_clustering_algorithm = "louvain"
        
        logging.info(f"IntegratedExperimentRunner initialized: {config.experiment_name}")
        logging.info(f"  Strategy: {config.update_strategy}")
        logging.info(f"  Clustering: {config.clustering_algorithm}")
        logging.info(f"  Decision Engine: {'enabled' if config.use_decision_engine else 'disabled'}")
    
    def setup(self):
        """Setup all components."""
        from neo4j import GraphDatabase
        from .metrics_store import MetricsStore
        from .evaluation_metrics import EntityResolutionEvaluator
        
        # Connect to Neo4j
        logging.info(f"Connecting to Neo4j at {self.config.neo4j_uri}...")
        self.driver = GraphDatabase.driver(
            self.config.neo4j_uri,
            auth=(self.config.neo4j_user, self.config.neo4j_password)
        )
        
        # Verify connection
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run("RETURN 1 as n").single()
            logging.info(f"Connected to Neo4j database: {self.config.neo4j_database}")
        
        # Initialize metrics store
        self.metrics_store = MetricsStore(self.config.metrics_store_path)
        logging.info(f"MetricsStore initialized at {self.config.metrics_store_path}")
        
        # Initialize decision engine (if enabled)
        if self.config.use_decision_engine:
            from .update_decision_engine import UpdateDecisionEngine, create_default_policies
            policies = create_default_policies()
            self.decision_engine = UpdateDecisionEngine(policies)
            logging.info("DecisionEngine initialized with default policies")
        
        # Initialize evaluator
        self.evaluator = EntityResolutionEvaluator(self.config.ground_truth_path)
        logging.info("Evaluator initialized with ground truth")
        
        # Set initial clustering algorithm
        if self.config.clustering_algorithm != "adaptive":
            self.current_clustering_algorithm = self.config.clustering_algorithm
        
        logging.info("Setup complete")
    
    def teardown(self):
        """Cleanup connections."""
        if self.driver:
            self.driver.close()
            logging.info("Neo4j connection closed")
    
    def clear_database(self):
        """Clear all data from database."""
        logging.info("Clearing database...")
        with self.driver.session(database=self.config.neo4j_database) as session:
            session.run("MATCH (n) DETACH DELETE n")
        logging.info("Database cleared")
    
    def load_data(self):
        """Load synthetic data grouped by day."""
        import csv
        
        logging.info(f"Loading synthetic data from {self.config.synthetic_data_path}...")
        
        with open(self.config.synthetic_data_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                day = int(row.get('BATCH_DAY', 0))
                self.records_by_day[day].append(row)
        
        total = sum(len(records) for records in self.records_by_day.values())
        logging.info(f"Loaded {total} records across {len(self.records_by_day)} days")
    
    # -------------------------------------------------------------------------
    # Profiled Importer Creation
    # -------------------------------------------------------------------------
    
    """
FIX FOR: Heap profiling not working in experiment_runner_integrated.py

PROBLEM:
- Neo4jProfiler was being initialized BEFORE the driver was set
- self._init_profiler() uses self._driver, but it was None at call time
- The driver was only set AFTER __init__ completed (line 411)

SOLUTION:
- Pass driver as a parameter to __init__
- Set self._driver BEFORE calling _init_profiler()

LOCATION: Lines 365-413 in mlops_evaluation/experiment_runner_integrated.py

Replace the entire _create_profiled_importer method with the code below:
"""

    # -------------------------------------------------------------------------
    # Profiled Importer Creation
    # -------------------------------------------------------------------------
    
    def _create_profiled_importer(self, use_louvain: bool = True):
        """
        Create a PROFILED importer instance.
        
        This combines SyntheticImporter (for import logic) with 
        ProfiledChicagoImporter (for profiling).
        """
        from mlops_evaluation.synthetic_importer import synthetic_importer_factory, MinimalBaseImporter
        from profiling.import_profiler_extended import ProfiledChicagoImporter
        
        # First create the base SyntheticImporter class
        BaseSyntheticImporter = synthetic_importer_factory(MinimalBaseImporter, "neo4j")
        
        # Capture self.driver in closure for use in nested class
        driver_ref = self.driver
        
        # Now create a profiled version that inherits from both
        class ProfiledSyntheticImporter(ProfiledChicagoImporter, BaseSyntheticImporter):
            """
            Synthetic importer with full profiling capabilities.
            
            Inherits:
            - BaseSyntheticImporter: import_day, import_initial_load, get_current_clusters
            - ProfiledChicagoImporter: profiling methods
            """
            
            def __init__(self, database: str, use_louvain: bool, driver, enable_wandb: bool = False):
                # Initialize the base synthetic importer
                BaseSyntheticImporter.__init__(self, database=database, use_louvain=use_louvain)
                
                # Set the driver BEFORE initializing profiler
                self._driver = driver
                
                # Now initialize profiling - driver is available
                self._init_profiler(
                    script_name=f"SyntheticImporter_{'louvain' if use_louvain else 'wcc'}",
                    enable_wandb=enable_wandb,
                    entity_type="person",
                    tags=["synthetic", "experiment"]
                )
        
        # Create and configure importer - pass driver in constructor
        importer = ProfiledSyntheticImporter(
            database=self.config.neo4j_database,
            use_louvain=use_louvain,
            driver=self.driver,
            enable_wandb=self.config.enable_wandb,
        )
        
        return importer
    
    def _extract_profiler_metrics(self, importer) -> Dict[str, Any]:
        """
        Extract all profiler metrics from an importer after it runs.
        
        Returns:
            Dict with profiler_metrics, neo4j_metrics, entity_metrics
        """
        result = {
            'profiler_metrics': {},
            'neo4j_metrics': {},
            'entity_metrics': {},
        }
        
        # Performance profiler
        if hasattr(importer, 'profiler') and importer.profiler:
            report = importer.profiler.get_report()
            result['profiler_metrics'] = {
                'total_duration': report.total_duration,
                'total_memory_peak': report.total_memory_peak,
                'total_steps': len(report.steps),
                'failed_steps': sum(1 for s in report.steps if not s.success),
                'steps': [s.to_dict() for s in report.steps],
            }
        
        # Neo4j profiler
        if hasattr(importer, 'neo4j_profiler') and importer.neo4j_profiler:
            neo4j_report = importer.neo4j_profiler.get_report()
            result['neo4j_metrics'] = neo4j_report.to_dict()
        
        # Entity metrics
        if hasattr(importer, 'entity_metrics'):
            result['entity_metrics'] = importer.entity_metrics.copy()
        if hasattr(importer, 'import_stats'):
            result['entity_metrics'].update(importer.import_stats)
        
        return result
    
    # -------------------------------------------------------------------------
    # Decision Engine Integration
    # -------------------------------------------------------------------------
    
    def _get_decision(
        self,
        day: int,
        records_count: int,
        last_quality: Dict[str, float],
    ) -> Dict[str, Any]:
        """
        Query decision engine for update strategy and clustering algorithm.
        
        Args:
            day: Current day
            records_count: Number of new records
            last_quality: Quality metrics from previous day
            
        Returns:
            Dict with update_decision, clustering_algorithm, reason
        """
        if not self.config.use_decision_engine or not self.decision_engine:
            # Use config defaults
            return {
                'update_decision': self.config.update_strategy,
                'clustering_algorithm': self.current_clustering_algorithm,
                'reason': 'Using config defaults (decision engine disabled)',
            }
        
        from .update_decision_engine import (
            ExplainabilitySnapshot, DataChangeMetrics
        )
        
        # Build current state snapshot
        current_state = ExplainabilitySnapshot(
            entity_coverage=1.0 - last_quality.get('orphan_ratio', 0),
            orphan_ratio=last_quality.get('orphan_ratio', 0),
            cluster_modularity=last_quality.get('explainability', 0),
            singleton_ratio=last_quality.get('singleton_ratio', 0.5),
        )
        
        # Get baseline from metrics store
        history = self.metrics_store.get_historical_metrics("person", days=7)
        baseline_records = history[-1].records_processed if history else 0
        
        # Compute change metrics
        change_metrics = DataChangeMetrics.compute(
            current_count=baseline_records + records_count,
            baseline_count=baseline_records,
        )
        
        # Get historical precision for clustering selection
        historical_precision = last_quality.get('precision', 0.5)
        
        # Query decision engine
        result = self.decision_engine.evaluate(
            subgraph='entity_resolution',
            current_state=current_state,
            baseline_state=None,
            change_metrics=change_metrics,
            historical_precision=historical_precision,
        )
        
        return {
            'update_decision': result.update_decision.value,
            'clustering_algorithm': result.clustering_algorithm.value,
            'reason': f"{result.update_reason} | {result.clustering_reason}",
        }
    
    # -------------------------------------------------------------------------
    # Core Processing
    # -------------------------------------------------------------------------
    
    def _process_day(
        self,
        day: int,
        records: List[Dict],
        last_quality: Dict[str, float],
    ) -> IntegratedDayResult:
        """
        Process a single day with full profiling.
        
        Args:
            day: Day number
            records: Records to import
            last_quality: Quality metrics from previous day
            
        Returns:
            IntegratedDayResult with all metrics
        """
        logging.info(f"Processing day {day} with {len(records)} records...")
        
        # 1. Get decision from engine
        decision = self._get_decision(day, len(records), last_quality)
        
        # Track algorithm switches
        if decision['clustering_algorithm'] != self.current_clustering_algorithm:
            self.previous_clustering_algorithm = self.current_clustering_algorithm
            self.current_clustering_algorithm = decision['clustering_algorithm']
            self.report.algorithm_switches += 1
            logging.info(f"  Clustering algorithm switched: "
                        f"{self.previous_clustering_algorithm} → {self.current_clustering_algorithm}")
        
        self.report.decisions_made += 1
        
        # 2. Create profiled importer
        use_louvain = self.current_clustering_algorithm == "louvain"
        importer = self._create_profiled_importer(use_louvain=use_louvain)
        
        # 3. Run import with profiling
        # The importer tracks all metrics internally
        if day == 0:
            stats = importer.import_initial_load(self.config.synthetic_data_path)
        else:
            stats = importer.import_day(self.config.synthetic_data_path, day=day)
        
        # 4. Extract profiler metrics
        metrics = self._extract_profiler_metrics(importer)
        
        # 5. Evaluate quality
        quality = self._evaluate_quality(importer)
        
        # 6. Build day result
        profiler = metrics['profiler_metrics']
        neo4j = metrics.get('neo4j_metrics', {}).get('summary', {})
        entity = metrics['entity_metrics']
        
        # Extract step timings
        step_timings = {}
        for step in profiler.get('steps', []):
            step_timings[step.get('step_name', 'unknown')] = step.get('duration_seconds', 0)
        
        result = IntegratedDayResult(
            day=day,
            timestamp=datetime.now().isoformat(),
            records_processed=stats.get('records_imported', len(records)),
            
            # Profiler metrics
            duration_sec=profiler.get('total_duration', 0),
            peak_memory_mb=profiler.get('total_memory_peak', 0),
            step_count=profiler.get('total_steps', 0),
            failed_steps=profiler.get('failed_steps', 0),
            
            # Neo4j metrics
            heap_used_initial_mb=neo4j.get('heap_used_initial_mb', 0),
            heap_used_peak_mb=neo4j.get('heap_used_peak_mb', 0),
            heap_used_delta_mb=neo4j.get('heap_used_delta_mb', 0),
            
            # Step timings
            step_timings=step_timings,
            
            # Entity metrics
            similarity_relationships=entity.get('similarity_relationships', 0),
            clusters_created=entity.get('clusters_created', 0),
            wcc_component_count=entity.get('wcc_component_count', 0),
            affected_records=stats.get('affected_records', 0),
            
            # Quality metrics
            resolution_precision=quality['precision'],
            resolution_recall=quality['recall'],
            resolution_f1=quality['f1'],
            explainability_score=quality['explainability'],
            orphan_ratio=quality['orphan_ratio'],
            
            # Graph state
            total_records=self._get_total_records(),
            total_clusters=self._get_total_clusters(),
            
            # Decision metrics
            update_decision=decision['update_decision'],
            clustering_algorithm=decision['clustering_algorithm'],
            decision_reason=decision['reason'],
        )

        entity['total_records'] = self._get_total_records()
        # 7. Store in metrics store
        run_id = f"{self.config.experiment_name}_day_{day}"
        self.metrics_store.store_run(
            run_id=run_id,
            entity_type="person",
            day=day,
            profiler_metrics={**profiler, 'neo4j': metrics.get('neo4j_metrics', {})},
            evaluation_metrics=quality,
            decision_metrics=decision,
            entity_metrics=entity,
        )
        
        # 8. Check for anomalies
        anomalies = self.metrics_store.detect_anomalies("person")
        for anomaly in anomalies:
            self.report.anomalies.append(anomaly.to_dict())
            logging.warning(f"  Anomaly detected: {anomaly.metric_name} = {anomaly.actual_value:.2f} "
                          f"(expected {anomaly.expected_value:.2f})")
        
        logging.info(f"  Day {day} complete: duration={result.duration_sec:.2f}s, "
                    f"F1={result.resolution_f1:.4f}, heap_delta={result.heap_used_delta_mb:.1f}MB")
        
        return result
    
    def _evaluate_quality(self, importer) -> Dict[str, float]:
        """Evaluate current clustering against ground truth."""
        clusters = importer.get_current_clusters()
        
        if not clusters:
            return {
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'explainability': 0.0,
                'orphan_ratio': 1.0,
            }
        
        metrics = self.evaluator.evaluate_clusters(clusters)
        
        # Compute explainability
        total_records = self._get_total_records()
        resolved = self._get_resolved_records()
        orphan_ratio = (total_records - resolved) / max(1, total_records)
        explainability = (1 - orphan_ratio) * 0.7 + min(1.0, metrics.f1_score) * 0.3
        
        return {
            'precision': metrics.precision,
            'recall': metrics.recall,
            'f1': metrics.f1_score,
            'explainability': explainability,
            'orphan_ratio': orphan_ratio,
        }
    
    def _get_total_records(self) -> int:
        """Get total PersonRecord count."""
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run("MATCH (pr:PersonRecord) RETURN count(pr) as n").single()
            return result['n'] if result else 0
    
    def _get_total_clusters(self) -> int:
        """Get total Person (cluster) count."""
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run("MATCH (p:Person) RETURN count(p) as n").single()
            return result['n'] if result else 0
    
    def _get_resolved_records(self) -> int:
        """Get count of resolved records."""
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run("""
                MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(:Person)
                RETURN count(pr) as n
            """).single()
            return result['n'] if result else 0
    
    # -------------------------------------------------------------------------
    # Main Run Methods
    # -------------------------------------------------------------------------
    
    def run(self) -> IntegratedExperimentReport:
        """
        Run the complete experiment with integrated profiling.
        
        Returns:
            IntegratedExperimentReport with all metrics and analysis
        """
        self.report.start_time = datetime.now().isoformat()
        experiment_start = time.time()
        
        try:
            # Setup
            self.setup()
            self.load_data()
            self.clear_database()
            
            # Initial quality (before any imports)
            last_quality = {
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'explainability': 0.0,
                'orphan_ratio': 1.0,
            }
            
            # Process each day
            for day in range(0, self.config.num_days + 1):
                logging.info("=" * 60)
                logging.info(f"DAY {day}")
                logging.info("=" * 60)
                
                # Get records for this day
                if day == 0:
                    # Day 0 includes all records up to day 0
                    records = self.records_by_day.get(0, [])
                else:
                    records = self.records_by_day.get(day, [])
                
                if not records and day > 0:
                    logging.info(f"Day {day}: No records, skipping")
                    
                    # Create skip result
                    skip_result = IntegratedDayResult(
                        day=day,
                        timestamp=datetime.now().isoformat(),
                        skipped=True,
                        resolution_precision=last_quality['precision'],
                        resolution_recall=last_quality['recall'],
                        resolution_f1=last_quality['f1'],
                        explainability_score=last_quality['explainability'],
                        total_records=self._get_total_records(),
                        total_clusters=self._get_total_clusters(),
                    )
                    self.report.daily_results.append(skip_result)
                    self.report.days_skipped += 1
                    continue
                
                # Process day
                try:
                    day_result = self._process_day(day, records, last_quality)
                    self.report.daily_results.append(day_result)
                    self.report.total_records_processed += day_result.records_processed
                    self.report.days_processed += 1
                    
                    # Update last quality
                    last_quality = {
                        'precision': day_result.resolution_precision,
                        'recall': day_result.resolution_recall,
                        'f1': day_result.resolution_f1,
                        'explainability': day_result.explainability_score,
                        'orphan_ratio': day_result.orphan_ratio,
                    }
                    
                except Exception as e:
                    logging.error(f"Day {day} failed: {e}")
                    import traceback
                    traceback.print_exc()
                    
                    # Record failure
                    fail_result = IntegratedDayResult(
                        day=day,
                        timestamp=datetime.now().isoformat(),
                        skipped=True,
                    )
                    self.report.daily_results.append(fail_result)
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
        
        processed_days = [d for d in self.report.daily_results if not d.skipped]
        
        if not processed_days:
            return
        
        # Final quality from last day
        last = processed_days[-1]
        self.report.final_precision = last.resolution_precision
        self.report.final_recall = last.resolution_recall
        self.report.final_f1 = last.resolution_f1
        self.report.final_explainability = last.explainability_score
        
        # Profiler aggregates
        durations = [d.duration_sec for d in processed_days]
        self.report.total_import_time_sec = sum(durations)
        self.report.avg_import_time_sec = sum(durations) / len(durations)
        self.report.max_import_time_sec = max(durations)
        
        self.report.total_peak_memory_mb = max(d.peak_memory_mb for d in processed_days)
        self.report.max_heap_delta_mb = max(d.heap_used_delta_mb for d in processed_days)
        self.report.total_failed_steps = sum(d.failed_steps for d in processed_days)
        
        # Step analysis
        step_times: Dict[str, List[float]] = defaultdict(list)
        for day in processed_days:
            for step_name, duration in day.step_timings.items():
                step_times[step_name].append(duration)
        
        self.report.slowest_steps = sorted(
            [
                {'step_name': name, 'avg_duration': sum(times) / len(times), 'max_duration': max(times)}
                for name, times in step_times.items()
            ],
            key=lambda x: x['avg_duration'],
            reverse=True,
        )[:5]
        
        # F1 trend
        f1_values = [d.resolution_f1 for d in processed_days]
        if len(f1_values) >= 7:
            recent_avg = sum(f1_values[-7:]) / 7
            early_avg = sum(f1_values[:7]) / 7
            self.report.f1_change_pct = (recent_avg - early_avg) / early_avg if early_avg > 0 else 0
            
            if self.report.f1_change_pct > 0.02:
                self.report.f1_trend = "improving"
            elif self.report.f1_change_pct < -0.02:
                self.report.f1_trend = "degrading"
            else:
                self.report.f1_trend = "stable"
        
        # Time averages
        total_time = self.report.total_import_time_sec
        self.report.avg_time_per_day = total_time / len(processed_days)
        
        if self.report.total_records_processed > 0:
            self.report.avg_time_per_record = total_time / self.report.total_records_processed
    
    def save_report(self, report: Optional[IntegratedExperimentReport] = None, suffix: str = ""):
        """Save report to JSON file."""
        report = report or self.report
        
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        filename = f"integrated_report_{self.config.experiment_name}"
        if suffix:
            filename += f"_{suffix}"
        filename += f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        filepath = os.path.join(self.config.output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(report.to_dict(), f, indent=2, default=str)
        
        logging.info(f"Report saved to {filepath}")
        return filepath
    
    def print_summary(self, report: Optional[IntegratedExperimentReport] = None):
        """Print experiment summary."""
        report = report or self.report
        
        print("\n" + "=" * 70)
        print("INTEGRATED EXPERIMENT COMPLETE")
        print("=" * 70)
        print(f"Experiment: {self.config.experiment_name}")
        print(f"Strategy: {report.strategy}")
        print(f"Clustering: {report.clustering_algorithm}")
        
        print(f"\n--- Performance ---")
        print(f"Total duration: {report.total_duration_sec:.2f} seconds")
        print(f"Import time: {report.total_import_time_sec:.2f} seconds")
        print(f"Avg time per day: {report.avg_time_per_day:.2f} seconds")
        print(f"Max heap delta: {report.max_heap_delta_mb:.1f} MB")
        print(f"Failed steps: {report.total_failed_steps}")
        
        print(f"\n--- Quality ---")
        print(f"Final Precision: {report.final_precision:.4f}")
        print(f"Final Recall: {report.final_recall:.4f}")
        print(f"Final F1: {report.final_f1:.4f}")
        print(f"F1 Trend: {report.f1_trend} ({report.f1_change_pct:+.2%})")
        
        print(f"\n--- Processing ---")
        print(f"Records processed: {report.total_records_processed}")
        print(f"Days processed: {report.days_processed}, skipped: {report.days_skipped}")
        print(f"Decision engine calls: {report.decisions_made}")
        print(f"Algorithm switches: {report.algorithm_switches}")
        
        if report.slowest_steps:
            print(f"\n--- Slowest Steps ---")
            for step in report.slowest_steps[:3]:
                print(f"  {step['step_name']}: avg={step['avg_duration']:.2f}s, max={step['max_duration']:.2f}s")
        
        if report.anomalies:
            print(f"\n--- Anomalies ({len(report.anomalies)}) ---")
            for a in report.anomalies[:3]:
                print(f"  [{a['severity']}] Day {a['day']}: {a['metric_name']} = {a['actual_value']:.2f}")
        
        print("=" * 70 + "\n")


# =============================================================================
# CLI
# =============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run integrated experiment with profiling"
    )
    parser.add_argument('--synthetic-data', required=True,
                        help='Path to synthetic_records.csv')
    parser.add_argument('--ground-truth', required=True,
                        help='Path to ground_truth.json')
    parser.add_argument('--output-dir', default='./results',
                        help='Output directory for results')
    parser.add_argument('--metrics-store', default='./metrics_store',
                        help='Path to metrics store database')
    parser.add_argument('--strategy', choices=['incremental', 'full_rebuild', 'adaptive'],
                        default='incremental',
                        help='Update strategy')
    parser.add_argument('--clustering', choices=['wcc', 'louvain', 'adaptive'],
                        default='adaptive',
                        help='Clustering algorithm (adaptive uses decision engine)')
    parser.add_argument('--num-days', type=int, default=30,
                        help='Number of days to simulate')
    parser.add_argument('--uri', default='bolt://localhost:7687',
                        help='Neo4j URI')
    parser.add_argument('--user', default='neo4j',
                        help='Neo4j user')
    parser.add_argument('--password', required=True,
                        help='Neo4j password')
    parser.add_argument('--database', default='synthetic',
                        help='Neo4j database name')
    parser.add_argument('--experiment-name', default=None,
                        help='Experiment name (default: auto-generated)')
    parser.add_argument('--enable-wandb', action='store_true',
                        help='Enable W&B logging (can be expensive)')
    
    args = parser.parse_args()
    
    # Generate experiment name if not provided
    experiment_name = args.experiment_name or f"integrated_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Create config
    config = IntegratedExperimentConfig(
        experiment_name=experiment_name,
        synthetic_data_path=args.synthetic_data,
        ground_truth_path=args.ground_truth,
        output_dir=args.output_dir,
        metrics_store_path=args.metrics_store,
        num_days=args.num_days,
        update_strategy=args.strategy,
        clustering_algorithm=args.clustering,
        use_decision_engine=(args.clustering == 'adaptive' or args.strategy == 'adaptive'),
        neo4j_uri=args.uri,
        neo4j_user=args.user,
        neo4j_password=args.password,
        neo4j_database=args.database,
        enable_wandb=args.enable_wandb,
    )
    
    # Run experiment
    runner = IntegratedExperimentRunner(config)
    report = runner.run()
    
    # Save and print summary
    runner.save_report(report)
    runner.print_summary(report)
    
    # Print metrics store summary
    runner.metrics_store.print_summary("person", days=config.num_days)


if __name__ == "__main__":
    main()
