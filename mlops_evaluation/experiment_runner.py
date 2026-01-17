"""
Experiment Runner for 30-Day Incremental Update Simulation

This module orchestrates the complete experimental workflow:
1. Load synthetic data
2. Run incremental updates over simulated days
3. Profile each update
4. Evaluate against ground truth
5. Generate reports

Usage:
    python -m mlops_evaluation.experiment_runner \
        --synthetic-data data/synthetic/synthetic_records.csv \
        --ground-truth data/synthetic/ground_truth.json \
        --password YOUR_PASSWORD \
        --output-dir results/
"""

import os
import json
import logging
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Any, Optional
from collections import defaultdict

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class DayResult:
    """Results from a single day's update."""
    
    day: int
    timestamp: str = ""
    
    # Processing stats
    records_processed: int = 0
    skipped: bool = False
    
    # Profiling metrics
    duration_sec: float = 0.0
    peak_memory_mb: float = 0.0
    heap_delta_mb: float = 0.0
    
    # Entity metrics
    similarity_relationships: int = 0
    clusters_created: int = 0
    affected_records: int = 0
    
    # Quality metrics (vs ground truth)
    resolution_precision: float = 0.0
    resolution_recall: float = 0.0
    resolution_f1: float = 0.0
    
    # Explainability
    explainability_score: float = 0.0
    orphan_ratio: float = 0.0
    
    # Graph state
    total_records: int = 0
    total_clusters: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentConfig:
    """Configuration for an experiment run."""
    
    experiment_name: str
    
    # Data paths
    synthetic_data_path: str
    ground_truth_path: str
    output_dir: str
    
    # Simulation parameters
    num_days: int = 30
    initial_load_day: int = 0
    
    # Update strategy
    update_strategy: str = "incremental"  # "incremental", "full_rebuild", "both"
    
    # Clustering algorithm
    clustering_algorithm: str = "louvain"  # "louvain", "wcc", "both"
    
    # Policy thresholds (for threshold_based)
    min_record_delta: int = 50
    max_staleness_hours: float = 24
    
    # Neo4j connection
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_database: str = "synthetic"
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['neo4j_password'] = '***'  # Don't log password
        return d


@dataclass 
class ExperimentReport:
    """Complete report from an experiment run."""
    
    config: ExperimentConfig
    strategy: str = ""
    clustering_algorithm: str = ""
    start_time: str = ""
    end_time: str = ""
    
    # Summary
    total_duration_sec: float = 0.0
    total_records_processed: int = 0
    days_processed: int = 0
    days_skipped: int = 0
    
    # Final quality
    final_precision: float = 0.0
    final_recall: float = 0.0
    final_f1: float = 0.0
    final_explainability: float = 0.0
    
    # Trends
    daily_results: List[DayResult] = field(default_factory=list)
    
    # Efficiency metrics
    avg_time_per_day: float = 0.0
    avg_time_per_record: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'config': self.config.to_dict(),
            'strategy': self.strategy,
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
            'final_quality': {
                'precision': round(self.final_precision, 4),
                'recall': round(self.final_recall, 4),
                'f1': round(self.final_f1, 4),
                'explainability': round(self.final_explainability, 4),
            },
            'daily_results': [d.to_dict() for d in self.daily_results],
        }


# =============================================================================
# EXPERIMENT RUNNER (Concrete Implementation)
# =============================================================================

class ExperimentRunner:
    """
    Runs 30-day incremental update simulation with profiling.
    
    Directly uses SyntheticImporter - no subclassing required.
    
    Usage:
        config = ExperimentConfig(
            experiment_name="my_experiment",
            synthetic_data_path="data/synthetic/synthetic_records.csv",
            ground_truth_path="data/synthetic/ground_truth.json",
            output_dir="results/",
            neo4j_password="password",
        )
        
        runner = ExperimentRunner(config)
        report = runner.run()
        runner.save_report()
    """
    
    def __init__(self, config: ExperimentConfig):
        """
        Initialize runner.
        
        Args:
            config: Experiment configuration
        """
        self.config = config
        self.report = ExperimentReport(
            config=config, 
            strategy=config.update_strategy,
            clustering_algorithm=config.clustering_algorithm
        )
        
        # Neo4j connection
        self.driver = None
        
        # Importer and evaluator
        self.importer = None
        self.evaluator = None
        
        # Data tracking
        self.records_by_day: Dict[int, List[Dict]] = defaultdict(list)
        
        logging.info(f"ExperimentRunner initialized: {config.experiment_name}")
        logging.info(f"  Strategy: {config.update_strategy}, Clustering: {config.clustering_algorithm}")
    
    def setup(self):
        """Setup Neo4j connection, importer, and evaluator."""
        from neo4j import GraphDatabase
        from .synthetic_importer import create_standalone_importer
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
        
        # Determine clustering algorithm
        use_louvain = self.config.clustering_algorithm.lower() == "louvain"
        
        # Create importer
        self.importer = create_standalone_importer(
            database=self.config.neo4j_database,
            use_louvain=use_louvain
        )
        self.importer._driver = self.driver  # Share driver connection
        
        logging.info(f"Using clustering algorithm: {self.config.clustering_algorithm}")
        
        # Create evaluator
        self.evaluator = EntityResolutionEvaluator(self.config.ground_truth_path)
        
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
        """Load synthetic data to get record counts per day."""
        import csv
        
        logging.info(f"Loading synthetic data from {self.config.synthetic_data_path}...")
        
        with open(self.config.synthetic_data_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                day = int(row.get('BATCH_DAY', 0))
                self.records_by_day[day].append(row)
        
        total = sum(len(records) for records in self.records_by_day.values())
        logging.info(f"Loaded {total} records across {len(self.records_by_day)} days")
        logging.info(f"Day distribution: {[(d, len(r)) for d, r in sorted(self.records_by_day.items())[:5]]}...")
    
    def get_graph_stats(self) -> Dict[str, int]:
        """Get current graph statistics."""
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run("""
                MATCH (pr:PersonRecord)
                WITH count(pr) as records
                OPTIONAL MATCH (p:Person)
                WITH records, count(p) as clusters
                RETURN records, clusters
            """).single()
            
            return {
                'total_records': result['records'] if result else 0,
                'total_clusters': result['clusters'] if result else 0,
            }
    
    def evaluate_quality(self) -> Dict[str, float]:
        """Evaluate current clustering against ground truth."""
        clusters = self.importer.get_current_clusters()
        
        if not clusters:
            return {
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'explainability': 0.0,
                'orphan_ratio': 1.0,
            }
        
        metrics = self.evaluator.evaluate_clusters(clusters)
        
        # Compute simple explainability score
        graph_stats = self.get_graph_stats()
        total_records = graph_stats['total_records']
        
        # Count resolved records
        with self.driver.session(database=self.config.neo4j_database) as session:
            result = session.run("""
                MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(:Person)
                RETURN count(pr) as resolved
            """).single()
            resolved = result['resolved'] if result else 0
        
        orphan_ratio = (total_records - resolved) / max(1, total_records)
        explainability = (1 - orphan_ratio) * 0.7 + min(1.0, metrics.f1_score) * 0.3
        
        return {
            'precision': metrics.precision,
            'recall': metrics.recall,
            'f1': metrics.f1_score,
            'explainability': explainability,
            'orphan_ratio': orphan_ratio,
        }
    
    def run_incremental(self) -> ExperimentReport:
        """
        Run incremental update strategy.
        
        Day 0: import_initial_load()
        Days 1-N: import_day()
        """
        report = ExperimentReport(
            config=self.config,
            strategy='incremental',
            start_time=datetime.now().isoformat(),
        )
        
        experiment_start = time.time()
        
        # Clear database
        self.clear_database()
        
        # Day 0: Initial load
        logging.info("=" * 60)
        logging.info("DAY 0: INITIAL LOAD")
        logging.info("=" * 60)
        
        day_start = time.time()
        stats = self.importer.import_initial_load(self.config.synthetic_data_path)
        day_duration = time.time() - day_start
        
        graph_stats = self.get_graph_stats()
        quality = self.evaluate_quality()
        
        day0_result = DayResult(
            day=0,
            timestamp=datetime.now().isoformat(),
            records_processed=stats['records_imported'],
            duration_sec=day_duration,
            similarity_relationships=stats['similarity_relationships'],
            clusters_created=stats['clusters_created'],
            affected_records=0,
            resolution_precision=quality['precision'],
            resolution_recall=quality['recall'],
            resolution_f1=quality['f1'],
            explainability_score=quality['explainability'],
            orphan_ratio=quality['orphan_ratio'],
            total_records=graph_stats['total_records'],
            total_clusters=graph_stats['total_clusters'],
        )
        report.daily_results.append(day0_result)
        report.total_records_processed += stats['records_imported']
        report.days_processed += 1
        
        logging.info(f"Day 0 complete: {stats['records_imported']} records, "
                     f"F1={quality['f1']:.4f}, Time={day_duration:.2f}s")
        
        # Days 1-N: Incremental updates
        for day in range(1, self.config.num_days + 1):
            logging.info("=" * 60)
            logging.info(f"DAY {day}: INCREMENTAL UPDATE")
            logging.info("=" * 60)
            
            # Check if there are records for this day
            if day not in self.records_by_day or len(self.records_by_day[day]) == 0:
                logging.info(f"Day {day}: No records, skipping")
                
                # Copy previous day's quality metrics
                prev = report.daily_results[-1] if report.daily_results else None
                skip_result = DayResult(
                    day=day,
                    timestamp=datetime.now().isoformat(),
                    skipped=True,
                    resolution_precision=prev.resolution_precision if prev else 0,
                    resolution_recall=prev.resolution_recall if prev else 0,
                    resolution_f1=prev.resolution_f1 if prev else 0,
                    explainability_score=prev.explainability_score if prev else 0,
                    total_records=prev.total_records if prev else 0,
                    total_clusters=prev.total_clusters if prev else 0,
                )
                report.daily_results.append(skip_result)
                report.days_skipped += 1
                continue
            
            day_start = time.time()
            
            try:
                stats = self.importer.import_day(self.config.synthetic_data_path, day=day)
                day_duration = time.time() - day_start
                
                graph_stats = self.get_graph_stats()
                quality = self.evaluate_quality()
                
                day_result = DayResult(
                    day=day,
                    timestamp=datetime.now().isoformat(),
                    records_processed=stats['records_imported'],
                    duration_sec=day_duration,
                    similarity_relationships=stats['similarity_relationships'],
                    clusters_created=stats['clusters_created'],
                    affected_records=stats['affected_records'],
                    resolution_precision=quality['precision'],
                    resolution_recall=quality['recall'],
                    resolution_f1=quality['f1'],
                    explainability_score=quality['explainability'],
                    orphan_ratio=quality['orphan_ratio'],
                    total_records=graph_stats['total_records'],
                    total_clusters=graph_stats['total_clusters'],
                )
                report.daily_results.append(day_result)
                report.total_records_processed += stats['records_imported']
                report.days_processed += 1
                
                logging.info(f"Day {day} complete: {stats['records_imported']} records, "
                             f"affected={stats['affected_records']}, "
                             f"F1={quality['f1']:.4f}, Time={day_duration:.2f}s")
                
            except Exception as e:
                logging.error(f"Day {day} failed: {e}")
                import traceback
                traceback.print_exc()
                
                # Record failure
                day_result = DayResult(
                    day=day,
                    timestamp=datetime.now().isoformat(),
                    skipped=True,
                )
                report.daily_results.append(day_result)
                report.days_skipped += 1
        
        # Finalize report
        report.end_time = datetime.now().isoformat()
        report.total_duration_sec = time.time() - experiment_start
        self._compute_final_metrics(report)
        
        return report
    
    def run_full_rebuild(self) -> ExperimentReport:
        """
        Run full rebuild strategy (baseline).
        
        Each day rebuilds the entire graph from scratch.
        """
        report = ExperimentReport(
            config=self.config,
            strategy='full_rebuild',
            start_time=datetime.now().isoformat(),
        )
        
        experiment_start = time.time()
        
        for day in range(0, self.config.num_days + 1):
            logging.info("=" * 60)
            logging.info(f"DAY {day}: FULL REBUILD")
            logging.info("=" * 60)
            
            # Clear and rebuild
            self.clear_database()
            
            day_start = time.time()
            stats = self.importer.full_rebuild_up_to_day(self.config.synthetic_data_path, day)
            day_duration = time.time() - day_start
            
            graph_stats = self.get_graph_stats()
            quality = self.evaluate_quality()
            
            day_result = DayResult(
                day=day,
                timestamp=datetime.now().isoformat(),
                records_processed=stats['records_imported'],
                duration_sec=day_duration,
                similarity_relationships=stats['similarity_relationships'],
                clusters_created=stats['clusters_created'],
                affected_records=stats['records_imported'],  # All records affected in rebuild
                resolution_precision=quality['precision'],
                resolution_recall=quality['recall'],
                resolution_f1=quality['f1'],
                explainability_score=quality['explainability'],
                orphan_ratio=quality['orphan_ratio'],
                total_records=graph_stats['total_records'],
                total_clusters=graph_stats['total_clusters'],
            )
            report.daily_results.append(day_result)
            report.total_records_processed += stats['records_imported']
            report.days_processed += 1
            
            logging.info(f"Day {day} complete: {stats['records_imported']} records, "
                         f"F1={quality['f1']:.4f}, Time={day_duration:.2f}s")
        
        # Finalize report
        report.end_time = datetime.now().isoformat()
        report.total_duration_sec = time.time() - experiment_start
        self._compute_final_metrics(report)
        
        return report
    
    def _compute_final_metrics(self, report: ExperimentReport):
        """Compute summary metrics from daily results."""
        if not report.daily_results:
            return
        
        # Final quality from last day
        last = report.daily_results[-1]
        report.final_precision = last.resolution_precision
        report.final_recall = last.resolution_recall
        report.final_f1 = last.resolution_f1
        report.final_explainability = last.explainability_score
        
        # Averages
        processed_days = [d for d in report.daily_results if not d.skipped]
        if processed_days:
            total_time = sum(d.duration_sec for d in processed_days)
            report.avg_time_per_day = total_time / len(processed_days)
            
            if report.total_records_processed > 0:
                report.avg_time_per_record = total_time / report.total_records_processed
    
    def run(self) -> ExperimentReport:
        """
        Run experiment based on configured strategy.
        
        Returns:
            ExperimentReport with all results
        """
        try:
            self.setup()
            self.load_data()
            
            if self.config.update_strategy == "incremental":
                return self.run_incremental()
            elif self.config.update_strategy == "full_rebuild":
                return self.run_full_rebuild()
            else:
                logging.error(f"Unknown strategy: {self.config.update_strategy}")
                raise ValueError(f"Unknown strategy: {self.config.update_strategy}")
        
        finally:
            self.teardown()
    
    def save_report(self, report: Optional[ExperimentReport] = None, filepath: Optional[str] = None):
        """Save experiment report to JSON."""
        if report is None:
            report = self.report
        
        if filepath is None:
            os.makedirs(self.config.output_dir, exist_ok=True)
            filename = f"{report.strategy}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            filepath = os.path.join(self.config.output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(report.to_dict(), f, indent=2)
        
        logging.info(f"Report saved to {filepath}")
        return filepath


# =============================================================================
# COMPARISON UTILITIES
# =============================================================================

def run_both_strategies(config: ExperimentConfig) -> tuple:
    """
    Run both incremental and full_rebuild strategies for comparison.
    
    Returns:
        Tuple of (incremental_report, full_rebuild_report)
    """
    # Run incremental
    logging.info("\n" + "#" * 70)
    logging.info("# RUNNING INCREMENTAL STRATEGY")
    logging.info("#" * 70 + "\n")
    
    config_incr = ExperimentConfig(
        experiment_name=config.experiment_name + "_incremental",
        synthetic_data_path=config.synthetic_data_path,
        ground_truth_path=config.ground_truth_path,
        output_dir=config.output_dir,
        num_days=config.num_days,
        update_strategy="incremental",
        neo4j_uri=config.neo4j_uri,
        neo4j_user=config.neo4j_user,
        neo4j_password=config.neo4j_password,
        neo4j_database=config.neo4j_database,
    )
    
    runner_incr = ExperimentRunner(config_incr)
    report_incr = runner_incr.run()
    runner_incr.save_report(report_incr)
    
    # Run full rebuild
    logging.info("\n" + "#" * 70)
    logging.info("# RUNNING FULL REBUILD STRATEGY")
    logging.info("#" * 70 + "\n")
    
    config_rebuild = ExperimentConfig(
        experiment_name=config.experiment_name + "_full_rebuild",
        synthetic_data_path=config.synthetic_data_path,
        ground_truth_path=config.ground_truth_path,
        output_dir=config.output_dir,
        num_days=config.num_days,
        update_strategy="full_rebuild",
        neo4j_uri=config.neo4j_uri,
        neo4j_user=config.neo4j_user,
        neo4j_password=config.neo4j_password,
        neo4j_database=config.neo4j_database,
    )
    
    runner_rebuild = ExperimentRunner(config_rebuild)
    report_rebuild = runner_rebuild.run()
    runner_rebuild.save_report(report_rebuild)
    
    return report_incr, report_rebuild


def print_comparison(incr_report: ExperimentReport, rebuild_report: ExperimentReport):
    """Print comparison of two experiment reports."""
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPARISON")
    print("=" * 70)
    
    print(f"\n{'Metric':<30} {'Incremental':<20} {'Full Rebuild':<20}")
    print("-" * 70)
    print(f"{'Total Duration (sec)':<30} {incr_report.total_duration_sec:<20.2f} {rebuild_report.total_duration_sec:<20.2f}")
    print(f"{'Total Records Processed':<30} {incr_report.total_records_processed:<20} {rebuild_report.total_records_processed:<20}")
    print(f"{'Days Processed':<30} {incr_report.days_processed:<20} {rebuild_report.days_processed:<20}")
    print(f"{'Days Skipped':<30} {incr_report.days_skipped:<20} {rebuild_report.days_skipped:<20}")
    print(f"{'Final F1':<30} {incr_report.final_f1:<20.4f} {rebuild_report.final_f1:<20.4f}")
    print(f"{'Avg Time/Day (sec)':<30} {incr_report.avg_time_per_day:<20.2f} {rebuild_report.avg_time_per_day:<20.2f}")
    
    # Compute speedup
    if rebuild_report.total_duration_sec > 0:
        speedup = rebuild_report.total_duration_sec / max(0.001, incr_report.total_duration_sec)
        print(f"\n{'Speedup (Incremental)':<30} {speedup:.2f}x faster")
    
    # F1 difference
    f1_diff = incr_report.final_f1 - rebuild_report.final_f1
    print(f"{'F1 Difference':<30} {f1_diff:+.4f}")
    
    print("\n" + "-" * 70)
    print("F1 Score Over Time (sampled):")
    print(f"{'Day':<10} {'Incremental':<20} {'Full Rebuild':<20}")
    print("-" * 70)
    
    # Sample days to show
    sample_days = [0, 5, 10, 15, 20, 25, 30]
    for day in sample_days:
        if day < len(incr_report.daily_results) and day < len(rebuild_report.daily_results):
            incr_f1 = incr_report.daily_results[day].resolution_f1
            rebuild_f1 = rebuild_report.daily_results[day].resolution_f1
            print(f"{day:<10} {incr_f1:<20.4f} {rebuild_f1:<20.4f}")
    
    print("=" * 70)


# =============================================================================
# CLI INTERFACE
# =============================================================================

def run_both_clustering_algorithms(config: ExperimentConfig):
    """
    Run experiment with both WCC and Louvain clustering algorithms and compare.
    
    Args:
        config: Base experiment configuration (clustering_algorithm will be overridden)
        
    Returns:
        Tuple of (wcc_report, louvain_report)
    """
    from copy import deepcopy
    
    # Run with WCC
    print("\n" + "=" * 70)
    print("RUNNING WITH WCC CLUSTERING")
    print("=" * 70)
    
    config_wcc = deepcopy(config)
    config_wcc.clustering_algorithm = "wcc"
    config_wcc.experiment_name = f"{config.experiment_name}_wcc"
    
    runner_wcc = ExperimentRunner(config_wcc)
    report_wcc = runner_wcc.run()
    runner_wcc.save_report(report_wcc)
    
    # Run with Louvain
    print("\n" + "=" * 70)
    print("RUNNING WITH LOUVAIN CLUSTERING")
    print("=" * 70)
    
    config_louvain = deepcopy(config)
    config_louvain.clustering_algorithm = "louvain"
    config_louvain.experiment_name = f"{config.experiment_name}_louvain"
    
    runner_louvain = ExperimentRunner(config_louvain)
    report_louvain = runner_louvain.run()
    runner_louvain.save_report(report_louvain)
    
    return report_wcc, report_louvain


def print_clustering_comparison(wcc_report: ExperimentReport, louvain_report: ExperimentReport):
    """Print comparison of WCC vs Louvain clustering algorithms."""
    print("\n" + "=" * 70)
    print("CLUSTERING ALGORITHM COMPARISON")
    print("=" * 70)
    print(f"Strategy: {wcc_report.strategy}")
    
    print(f"\n{'Metric':<30} {'WCC':<20} {'Louvain':<20}")
    print("-" * 70)
    print(f"{'Total Duration (sec)':<30} {wcc_report.total_duration_sec:<20.2f} {louvain_report.total_duration_sec:<20.2f}")
    print(f"{'Total Records Processed':<30} {wcc_report.total_records_processed:<20} {louvain_report.total_records_processed:<20}")
    print(f"{'Days Processed':<30} {wcc_report.days_processed:<20} {louvain_report.days_processed:<20}")
    print(f"{'Final Precision':<30} {wcc_report.final_precision:<20.4f} {louvain_report.final_precision:<20.4f}")
    print(f"{'Final Recall':<30} {wcc_report.final_recall:<20.4f} {louvain_report.final_recall:<20.4f}")
    print(f"{'Final F1':<30} {wcc_report.final_f1:<20.4f} {louvain_report.final_f1:<20.4f}")
    print(f"{'Avg Time/Day (sec)':<30} {wcc_report.avg_time_per_day:<20.2f} {louvain_report.avg_time_per_day:<20.2f}")
    
    # F1 difference
    f1_diff = louvain_report.final_f1 - wcc_report.final_f1
    print(f"\n{'Louvain F1 Improvement':<30} {f1_diff:+.4f}")
    
    # Time difference
    if wcc_report.total_duration_sec > 0:
        time_ratio = louvain_report.total_duration_sec / wcc_report.total_duration_sec
        print(f"{'Louvain Time Ratio':<30} {time_ratio:.2f}x")
    
    print("\n" + "-" * 70)
    print("F1 Score Over Time (sampled):")
    print(f"{'Day':<10} {'WCC':<20} {'Louvain':<20} {'Difference':<15}")
    print("-" * 70)
    
    # Sample days to show
    sample_days = [0, 5, 10, 15, 20, 25, 30]
    for day in sample_days:
        if day < len(wcc_report.daily_results) and day < len(louvain_report.daily_results):
            wcc_f1 = wcc_report.daily_results[day].resolution_f1
            louvain_f1 = louvain_report.daily_results[day].resolution_f1
            diff = louvain_f1 - wcc_f1
            print(f"{day:<10} {wcc_f1:<20.4f} {louvain_f1:<20.4f} {diff:+.4f}")
    
    print("=" * 70)
    
    # Summary recommendation
    print("\n📊 RECOMMENDATION:")
    if louvain_report.final_f1 > wcc_report.final_f1 * 1.1:
        print("  Louvain significantly outperforms WCC (+10%+ F1). Use Louvain.")
    elif wcc_report.final_f1 > louvain_report.final_f1 * 1.1:
        print("  WCC significantly outperforms Louvain (+10%+ F1). Use WCC.")
    elif abs(f1_diff) < 0.02:
        print("  Both algorithms perform similarly. Use WCC for simplicity/speed.")
    else:
        print(f"  Louvain is {'better' if f1_diff > 0 else 'worse'} by {abs(f1_diff):.4f} F1.")
    print("")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run 30-day incremental update simulation"
    )
    parser.add_argument('--synthetic-data', required=True,
                        help='Path to synthetic_records.csv')
    parser.add_argument('--ground-truth', required=True,
                        help='Path to ground_truth.json')
    parser.add_argument('--output-dir', default='./results',
                        help='Output directory for results')
    parser.add_argument('--strategy', choices=['incremental', 'full_rebuild', 'both'],
                        default='incremental',
                        help='Which update strategy to run')
    parser.add_argument('--clustering', choices=['wcc', 'louvain', 'both'],
                        default='louvain',
                        help='Which clustering algorithm to use (wcc, louvain, or both to compare)')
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
    
    args = parser.parse_args()
    
    # Generate experiment name if not provided
    experiment_name = args.experiment_name or f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Create config
    config = ExperimentConfig(
        experiment_name=experiment_name,
        synthetic_data_path=args.synthetic_data,
        ground_truth_path=args.ground_truth,
        output_dir=args.output_dir,
        num_days=args.num_days,
        update_strategy=args.strategy,
        clustering_algorithm=args.clustering,
        neo4j_uri=args.uri,
        neo4j_user=args.user,
        neo4j_password=args.password,
        neo4j_database=args.database,
    )
    
    # Handle clustering comparison
    if args.clustering == 'both':
        if args.strategy == 'both':
            print("Note: Running clustering comparison with 'incremental' strategy only.")
            config.update_strategy = 'incremental'
        
        wcc_report, louvain_report = run_both_clustering_algorithms(config)
        print_clustering_comparison(wcc_report, louvain_report)
    
    # Handle strategy comparison
    elif args.strategy == 'both':
        incr_report, rebuild_report = run_both_strategies(config)
        print_comparison(incr_report, rebuild_report)
    
    # Single run
    else:
        runner = ExperimentRunner(config)
        report = runner.run()
        runner.save_report(report)
        
        # Print summary
        print("\n" + "=" * 60)
        print("EXPERIMENT COMPLETE")
        print("=" * 60)
        print(f"Strategy: {report.strategy}")
        print(f"Clustering: {report.clustering_algorithm}")
        print(f"Total duration: {report.total_duration_sec:.2f} seconds")
        print(f"Records processed: {report.total_records_processed}")
        print(f"Days processed: {report.days_processed}, skipped: {report.days_skipped}")
        print(f"Final Precision: {report.final_precision:.4f}")
        print(f"Final Recall: {report.final_recall:.4f}")
        print(f"Final F1: {report.final_f1:.4f}")
        print(f"Avg time per day: {report.avg_time_per_day:.2f} seconds")
        print("=" * 60)


if __name__ == "__main__":
    main()
