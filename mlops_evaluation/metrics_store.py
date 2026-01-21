"""
Metrics Store for MLOps Pipeline Integration

This module provides persistence and querying of profiler and evaluator metrics,
enabling the feedback loop between:
- Profilers (timing, memory, heap usage)
- Evaluators (P/R/F1 against ground truth)
- Decision Engine (policy-based update decisions)
- Experiment Runner (orchestration)

Key features:
- Store and retrieve run metrics by entity type, day, and run_id
- Compute historical percentiles for adaptive thresholds
- Detect anomalies based on historical baselines
- Track trends over time for degradation detection

Usage:
    from mlops_evaluation.metrics_store import MetricsStore
    
    store = MetricsStore("./metrics_db")
    
    # Store a run's metrics
    store.store_run(
        run_id="exp_001_day_5",
        entity_type="person",
        day=5,
        profiler_metrics={...},
        evaluation_metrics={...},
        decision_metrics={...}
    )
    
    # Query historical metrics
    history = store.get_historical_metrics("person", days=30)
    
    # Get percentiles for adaptive thresholds
    percentiles = store.get_cost_percentiles("person")
    
    # Detect anomalies
    anomalies = store.detect_anomalies("person", current_metrics)
"""

import json
import logging
import os
import sqlite3
import statistics
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path

logging.basicConfig(level=logging.INFO)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class RunMetrics:
    """Complete metrics from a single pipeline run."""
    
    run_id: str
    entity_type: str
    day: int
    timestamp: str = ""
    
    # Profiler metrics
    duration_sec: float = 0.0
    peak_memory_mb: float = 0.0
    heap_used_initial_mb: float = 0.0
    heap_used_peak_mb: float = 0.0
    heap_used_delta_mb: float = 0.0
    
    # Step-level metrics (stored as JSON)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    step_count: int = 0
    failed_steps: int = 0
    
    # Entity metrics
    records_processed: int = 0
    records_created: int = 0
    similarity_relationships: int = 0
    clusters_created: int = 0
    wcc_component_count: int = 0
    
    # Evaluation metrics
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    
    # Explainability metrics
    entity_coverage: float = 0.0
    orphan_ratio: float = 0.0
    singleton_ratio: float = 0.0
    avg_cluster_size: float = 0.0
    
    # Decision metrics
    update_decision: str = ""
    clustering_algorithm: str = ""
    decision_reason: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['steps'] = json.dumps(d['steps'])
        return d
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'RunMetrics':
        if isinstance(d.get('steps'), str):
            d['steps'] = json.loads(d['steps'])
        d.pop('id', None)  # Remove 'id' if present (database auto-generated field)
        return cls(**d)


@dataclass
class Anomaly:
    """Represents a detected anomaly in metrics."""
    
    run_id: str
    day: int
    metric_name: str
    actual_value: float
    expected_value: float
    threshold: float
    deviation_pct: float
    severity: str  # "warning" or "critical"
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass 
class TrendAnalysis:
    """Results from trend analysis over time."""
    
    metric_name: str
    days_analyzed: int
    
    # Trend direction
    trend_direction: str  # "increasing", "decreasing", "stable"
    slope: float  # Change per day
    
    # Statistics
    mean: float
    std: float
    min_value: float
    max_value: float
    
    # Recent vs historical comparison
    recent_avg: float  # Last 7 days
    historical_avg: float  # Days before that
    change_pct: float  # (recent - historical) / historical
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# METRICS STORE
# =============================================================================

class MetricsStore:
    """
    Persistence layer for profiler and evaluator metrics.
    
    Uses SQLite for simplicity and portability. Can be extended to use
    other backends (PostgreSQL, InfluxDB, etc.) if needed.
    """
    
    def __init__(self, db_path: str = "./metrics_store"):
        """
        Initialize metrics store.
        
        Args:
            db_path: Path to SQLite database directory
        """
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.db_file = self.db_path / "metrics.db"
        
        self._init_db()
        logging.info(f"MetricsStore initialized at {self.db_file}")
    
    def _init_db(self):
        """Initialize database schema."""
        with sqlite3.connect(self.db_file) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS run_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    day INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    
                    -- Profiler metrics
                    duration_sec REAL,
                    peak_memory_mb REAL,
                    heap_used_initial_mb REAL,
                    heap_used_peak_mb REAL,
                    heap_used_delta_mb REAL,
                    
                    -- Step metrics
                    steps TEXT,  -- JSON
                    step_count INTEGER,
                    failed_steps INTEGER,
                    
                    -- Entity metrics
                    records_processed INTEGER,
                    records_created INTEGER,
                    similarity_relationships INTEGER,
                    clusters_created INTEGER,
                    wcc_component_count INTEGER,
                    
                    -- Evaluation metrics
                    precision REAL,
                    recall REAL,
                    f1_score REAL,
                    
                    -- Explainability metrics
                    entity_coverage REAL,
                    orphan_ratio REAL,
                    singleton_ratio REAL,
                    avg_cluster_size REAL,
                    
                    -- Decision metrics
                    update_decision TEXT,
                    clustering_algorithm TEXT,
                    decision_reason TEXT,
                    
                    -- Indexes
                    UNIQUE(run_id, entity_type, day)
                )
            """)
            
            # Create indexes for common queries
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_entity_type_day 
                ON run_metrics(entity_type, day)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp 
                ON run_metrics(timestamp)
            """)
            
            conn.commit()
    
    # -------------------------------------------------------------------------
    # Storage
    # -------------------------------------------------------------------------
    
    def store_run(
        self,
        run_id: str,
        entity_type: str,
        day: int,
        profiler_metrics: Optional[Dict[str, Any]] = None,
        evaluation_metrics: Optional[Dict[str, Any]] = None,
        decision_metrics: Optional[Dict[str, Any]] = None,
        entity_metrics: Optional[Dict[str, Any]] = None,
    ) -> RunMetrics:
        """
        Store metrics from a pipeline run.
        
        Args:
            run_id: Unique identifier for the run
            entity_type: Type of entity (person, organization, contract, etc.)
            day: Simulation day
            profiler_metrics: Output from ProfiledImporter.profiler.get_report()
            evaluation_metrics: Output from EntityResolutionEvaluator
            decision_metrics: Output from DecisionEngine
            entity_metrics: Output from ProfiledImporter.entity_metrics
            
        Returns:
            RunMetrics object that was stored
        """
        metrics = RunMetrics(
            run_id=run_id,
            entity_type=entity_type,
            day=day,
            timestamp=datetime.now().isoformat(),
        )
        
        # Extract profiler metrics
        if profiler_metrics:
            metrics.duration_sec = profiler_metrics.get('total_duration', 0.0)
            metrics.peak_memory_mb = profiler_metrics.get('total_memory_peak', 0.0)
            metrics.step_count = profiler_metrics.get('total_steps', 0)
            metrics.failed_steps = profiler_metrics.get('failed_steps', 0)
            metrics.steps = profiler_metrics.get('steps', [])
            
            # Neo4j heap metrics (if available)
            neo4j = profiler_metrics.get('neo4j', {})
            if isinstance(neo4j, dict):
                summary = neo4j.get('summary', {})
                metrics.heap_used_initial_mb = summary.get('heap_used_initial_mb', 0.0)
                metrics.heap_used_peak_mb = summary.get('heap_used_peak_mb', 0.0)
                metrics.heap_used_delta_mb = summary.get('heap_used_delta_mb', 0.0)
        
        # Extract entity metrics
        if entity_metrics:
            metrics.records_processed = entity_metrics.get('total_records') or entity_metrics.get('records_imported') or entity_metrics.get('records_processed', 0)
            metrics.records_created = entity_metrics.get('records_created', 0)
            metrics.similarity_relationships = entity_metrics.get('similarity_relationships', 0)
            metrics.clusters_created = entity_metrics.get('clusters_created', 0)
            metrics.wcc_component_count = entity_metrics.get('wcc_component_count', 0)
            metrics.singleton_ratio = entity_metrics.get('singleton_clusters', 0) / max(1, metrics.clusters_created)
            metrics.avg_cluster_size = entity_metrics.get('avg_cluster_size', 0.0)
        
        # Extract evaluation metrics
        if evaluation_metrics:
            metrics.precision = evaluation_metrics.get('precision', 0.0)
            metrics.recall = evaluation_metrics.get('recall', 0.0)
            metrics.f1_score = evaluation_metrics.get('f1_score', evaluation_metrics.get('f1', 0.0))
            metrics.orphan_ratio = evaluation_metrics.get('orphan_ratio', 0.0)
            metrics.entity_coverage = 1.0 - metrics.orphan_ratio
        
        # Extract decision metrics
        if decision_metrics:
            metrics.update_decision = decision_metrics.get('update_decision', '')
            metrics.clustering_algorithm = decision_metrics.get('clustering_algorithm', '')
            metrics.decision_reason = decision_metrics.get('update_reason', '')
        
        # Store in database
        self._insert_metrics(metrics)
        
        logging.info(f"Stored metrics for {entity_type} day {day}: "
                     f"duration={metrics.duration_sec:.2f}s, F1={metrics.f1_score:.4f}")
        
        return metrics
    
    def _insert_metrics(self, metrics: RunMetrics):
        """Insert or update metrics in database."""
        with sqlite3.connect(self.db_file) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO run_metrics (
                    run_id, entity_type, day, timestamp,
                    duration_sec, peak_memory_mb, 
                    heap_used_initial_mb, heap_used_peak_mb, heap_used_delta_mb,
                    steps, step_count, failed_steps,
                    records_processed, records_created, similarity_relationships,
                    clusters_created, wcc_component_count,
                    precision, recall, f1_score,
                    entity_coverage, orphan_ratio, singleton_ratio, avg_cluster_size,
                    update_decision, clustering_algorithm, decision_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                metrics.run_id, metrics.entity_type, metrics.day, metrics.timestamp,
                metrics.duration_sec, metrics.peak_memory_mb,
                metrics.heap_used_initial_mb, metrics.heap_used_peak_mb, metrics.heap_used_delta_mb,
                json.dumps(metrics.steps), metrics.step_count, metrics.failed_steps,
                metrics.records_processed, metrics.records_created, metrics.similarity_relationships,
                metrics.clusters_created, metrics.wcc_component_count,
                metrics.precision, metrics.recall, metrics.f1_score,
                metrics.entity_coverage, metrics.orphan_ratio, metrics.singleton_ratio, metrics.avg_cluster_size,
                metrics.update_decision, metrics.clustering_algorithm, metrics.decision_reason,
            ))
            conn.commit()
    
    # -------------------------------------------------------------------------
    # Retrieval
    # -------------------------------------------------------------------------
    
    def get_run(self, run_id: str, entity_type: str, day: int) -> Optional[RunMetrics]:
        """Get metrics for a specific run."""
        with sqlite3.connect(self.db_file) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT * FROM run_metrics 
                WHERE run_id = ? AND entity_type = ? AND day = ?
            """, (run_id, entity_type, day))
            row = cursor.fetchone()
            
            if row:
                return RunMetrics.from_dict(dict(row))
            return None
    
    def get_historical_metrics(
        self,
        entity_type: str,
        days: int = 30,
        run_id_prefix: Optional[str] = None,
    ) -> List[RunMetrics]:
        """
        Get historical metrics for an entity type.
        
        Args:
            entity_type: Type of entity
            days: Number of days of history to retrieve
            run_id_prefix: Optional filter by run_id prefix
            
        Returns:
            List of RunMetrics ordered by day ascending
        """
        with sqlite3.connect(self.db_file) as conn:
            conn.row_factory = sqlite3.Row
            
            if run_id_prefix:
                cursor = conn.execute("""
                    SELECT * FROM run_metrics 
                    WHERE entity_type = ? AND run_id LIKE ?
                    ORDER BY day ASC
                    LIMIT ?
                """, (entity_type, f"{run_id_prefix}%", days))
            else:
                cursor = conn.execute("""
                    SELECT * FROM run_metrics 
                    WHERE entity_type = ?
                    ORDER BY day DESC
                    LIMIT ?
                """, (entity_type, days))
            
            rows = cursor.fetchall()
            metrics = [RunMetrics.from_dict(dict(row)) for row in rows]
            
            # Return in ascending order by day
            return sorted(metrics, key=lambda m: m.day)
    
    def get_latest_metrics(self, entity_type: str) -> Optional[RunMetrics]:
        """Get the most recent metrics for an entity type."""
        with sqlite3.connect(self.db_file) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT * FROM run_metrics 
                WHERE entity_type = ?
                ORDER BY timestamp DESC
                LIMIT 1
            """, (entity_type,))
            row = cursor.fetchone()
            
            if row:
                return RunMetrics.from_dict(dict(row))
            return None
    
    # -------------------------------------------------------------------------
    # Analytics
    # -------------------------------------------------------------------------
    
    def get_cost_percentiles(
        self,
        entity_type: str,
        days: int = 30,
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute percentiles for cost metrics (timing, memory, heap).
        
        Useful for adaptive thresholds in decision engine.
        
        Returns:
            Dict with percentiles for each metric:
            {
                "duration_sec": {"p50": 45.2, "p90": 78.5, "p95": 92.1, "p99": 120.3},
                "peak_memory_mb": {...},
                "heap_used_delta_mb": {...}
            }
        """
        history = self.get_historical_metrics(entity_type, days)
        
        if not history:
            return {}
        
        metrics_to_analyze = [
            'duration_sec', 'peak_memory_mb', 'heap_used_delta_mb', 'heap_used_peak_mb'
        ]
        
        result = {}
        for metric_name in metrics_to_analyze:
            values = [getattr(m, metric_name, 0) for m in history if getattr(m, metric_name, 0) > 0]
            
            if values:
                values_sorted = sorted(values)
                n = len(values_sorted)
                
                result[metric_name] = {
                    'p50': values_sorted[int(n * 0.50)] if n > 0 else 0,
                    'p90': values_sorted[int(n * 0.90)] if n > 1 else values_sorted[-1],
                    'p95': values_sorted[int(n * 0.95)] if n > 2 else values_sorted[-1],
                    'p99': values_sorted[int(n * 0.99)] if n > 3 else values_sorted[-1],
                    'mean': statistics.mean(values),
                    'std': statistics.stdev(values) if len(values) > 1 else 0,
                }
        
        return result
    
    def get_quality_trend(
        self,
        entity_type: str,
        days: int = 30,
    ) -> Dict[str, TrendAnalysis]:
        """
        Analyze quality trends over time.
        
        Returns:
            Dict with trend analysis for each quality metric
        """
        history = self.get_historical_metrics(entity_type, days)
        
        if len(history) < 3:
            return {}
        
        metrics_to_analyze = ['f1_score', 'precision', 'recall', 'orphan_ratio']
        
        result = {}
        for metric_name in metrics_to_analyze:
            values = [getattr(m, metric_name, 0) for m in history]
            
            if not values:
                continue
            
            # Compute trend (simple linear regression slope)
            n = len(values)
            x_mean = (n - 1) / 2
            y_mean = statistics.mean(values)
            
            numerator = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(values))
            denominator = sum((i - x_mean) ** 2 for i in range(n))
            slope = numerator / denominator if denominator > 0 else 0
            
            # Determine trend direction
            if slope > 0.001:
                direction = "increasing"
            elif slope < -0.001:
                direction = "decreasing"
            else:
                direction = "stable"
            
            # Compare recent vs historical
            recent_window = 7
            recent_values = values[-recent_window:] if len(values) >= recent_window else values
            historical_values = values[:-recent_window] if len(values) > recent_window else []
            
            recent_avg = statistics.mean(recent_values)
            historical_avg = statistics.mean(historical_values) if historical_values else recent_avg
            change_pct = (recent_avg - historical_avg) / historical_avg if historical_avg > 0 else 0
            
            result[metric_name] = TrendAnalysis(
                metric_name=metric_name,
                days_analyzed=n,
                trend_direction=direction,
                slope=slope,
                mean=y_mean,
                std=statistics.stdev(values) if len(values) > 1 else 0,
                min_value=min(values),
                max_value=max(values),
                recent_avg=recent_avg,
                historical_avg=historical_avg,
                change_pct=change_pct,
            )
        
        return result
    
    def detect_anomalies(
        self,
        entity_type: str,
        current_metrics: Optional[RunMetrics] = None,
        threshold_std: float = 2.0,
    ) -> List[Anomaly]:
        """
        Detect anomalies in current metrics compared to historical baseline.
        
        Args:
            entity_type: Type of entity
            current_metrics: Current run metrics (if None, uses latest from DB)
            threshold_std: Number of standard deviations for anomaly detection
            
        Returns:
            List of detected anomalies
        """
        if current_metrics is None:
            current_metrics = self.get_latest_metrics(entity_type)
            if not current_metrics:
                return []
        
        history = self.get_historical_metrics(entity_type, days=30)
        
        if len(history) < 5:
            return []  # Not enough history for anomaly detection
        
        anomalies = []
        
        metrics_to_check = [
            ('duration_sec', 'warning', 'critical'),
            ('peak_memory_mb', 'warning', 'critical'),
            ('heap_used_delta_mb', 'warning', 'critical'),
            ('f1_score', 'warning', 'critical'),  # Inverse check
        ]
        
        for metric_name, warn_level, crit_level in metrics_to_check:
            values = [getattr(m, metric_name, 0) for m in history]
            current_value = getattr(current_metrics, metric_name, 0)
            
            if not values or current_value == 0:
                continue
            
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0
            
            if std == 0:
                continue
            
            # For F1 score, check for decrease (anomaly if significantly lower)
            # For cost metrics, check for increase (anomaly if significantly higher)
            if metric_name == 'f1_score':
                deviation = (mean - current_value) / std
            else:
                deviation = (current_value - mean) / std
            
            deviation_pct = abs(current_value - mean) / mean if mean > 0 else 0
            
            if deviation > threshold_std * 1.5:
                severity = crit_level
            elif deviation > threshold_std:
                severity = warn_level
            else:
                continue
            
            anomalies.append(Anomaly(
                run_id=current_metrics.run_id,
                day=current_metrics.day,
                metric_name=metric_name,
                actual_value=current_value,
                expected_value=mean,
                threshold=mean + threshold_std * std,
                deviation_pct=deviation_pct,
                severity=severity,
            ))
        
        return anomalies
    
    def get_slowest_steps(
        self,
        entity_type: str,
        top_k: int = 5,
        days: int = 30,
    ) -> List[Dict[str, Any]]:
        """
        Get the slowest pipeline steps across historical runs.
        
        Returns:
            List of dicts with step_name, avg_duration, max_duration, occurrence_count
        """
        history = self.get_historical_metrics(entity_type, days)
        
        step_times: Dict[str, List[float]] = {}
        
        for run in history:
            for step in run.steps:
                name = step.get('step_name', 'unknown')
                duration = step.get('duration_sec', 0)
                
                if name not in step_times:
                    step_times[name] = []
                step_times[name].append(duration)
        
        # Compute aggregates
        step_stats = []
        for name, times in step_times.items():
            step_stats.append({
                'step_name': name,
                'avg_duration': statistics.mean(times),
                'max_duration': max(times),
                'min_duration': min(times),
                'occurrence_count': len(times),
            })
        
        # Sort by avg duration descending
        step_stats.sort(key=lambda x: x['avg_duration'], reverse=True)
        
        return step_stats[:top_k]
    
    # -------------------------------------------------------------------------
    # Utility
    # -------------------------------------------------------------------------
    
    def export_to_json(self, entity_type: str, output_path: str, days: int = 30):
        """Export historical metrics to JSON file."""
        history = self.get_historical_metrics(entity_type, days)
        
        output = {
            'entity_type': entity_type,
            'exported_at': datetime.now().isoformat(),
            'runs': [m.to_dict() for m in history],
            'percentiles': self.get_cost_percentiles(entity_type, days),
            'trends': {k: v.to_dict() for k, v in self.get_quality_trend(entity_type, days).items()},
        }
        
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2, default=str)
        
        logging.info(f"Exported {len(history)} runs to {output_path}")
    
    def print_summary(self, entity_type: str, days: int = 30):
        """Print human-readable summary of metrics."""
        history = self.get_historical_metrics(entity_type, days)
        percentiles = self.get_cost_percentiles(entity_type, days)
        trends = self.get_quality_trend(entity_type, days)
        
        print("\n" + "=" * 70)
        print(f"METRICS SUMMARY: {entity_type.upper()}")
        print(f"Last {len(history)} runs")
        print("=" * 70)
        
        if not history:
            print("No historical data available.")
            return
        
        # Latest run
        latest = history[-1]
        print(f"\nLatest Run (day {latest.day}):")
        print(f"  Duration: {latest.duration_sec:.2f}s")
        print(f"  Memory Peak: {latest.peak_memory_mb:.1f} MB")
        print(f"  Heap Delta: {latest.heap_used_delta_mb:.1f} MB")
        print(f"  F1 Score: {latest.f1_score:.4f}")
        print(f"  Records: {latest.records_processed}")
        
        # Percentiles
        if percentiles:
            print(f"\nCost Percentiles (last {days} days):")
            for metric, pcts in percentiles.items():
                print(f"  {metric}:")
                print(f"    p50={pcts['p50']:.2f}, p90={pcts['p90']:.2f}, "
                      f"p95={pcts['p95']:.2f}, p99={pcts['p99']:.2f}")
        
        # Trends
        if trends:
            print(f"\nQuality Trends:")
            for metric, trend in trends.items():
                direction_symbol = "↑" if trend.trend_direction == "increasing" else (
                    "↓" if trend.trend_direction == "decreasing" else "→"
                )
                print(f"  {metric}: {direction_symbol} {trend.trend_direction} "
                      f"(recent={trend.recent_avg:.4f}, change={trend.change_pct:+.1%})")
        
        # Anomalies
        anomalies = self.detect_anomalies(entity_type, latest)
        if anomalies:
            print(f"\n⚠️  Anomalies Detected:")
            for a in anomalies:
                print(f"  [{a.severity.upper()}] {a.metric_name}: "
                      f"{a.actual_value:.2f} (expected {a.expected_value:.2f}, "
                      f"+{a.deviation_pct:.1%})")
        
        print("=" * 70 + "\n")


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_metrics_from_profiled_importer(
    importer,
    run_id: str,
    entity_type: str,
    day: int,
) -> Dict[str, Any]:
    """
    Extract metrics from a ProfiledChicagoImporter instance.
    
    Args:
        importer: ProfiledChicagoImporter instance (after running import)
        run_id: Unique identifier for this run
        entity_type: Type of entity being imported
        day: Simulation day
        
    Returns:
        Dict with profiler_metrics and entity_metrics ready for MetricsStore
    """
    profiler_metrics = {}
    entity_metrics = {}
    
    # Get performance profiler report
    if hasattr(importer, 'profiler') and importer.profiler:
        report = importer.profiler.get_report()
        profiler_metrics = {
            'total_duration': report.total_duration,
            'total_memory_peak': report.total_memory_peak,
            'total_steps': len(report.steps),
            'failed_steps': sum(1 for s in report.steps if not s.success),
            'steps': [s.to_dict() for s in report.steps],
        }
    
    # Get Neo4j profiler report
    if hasattr(importer, 'neo4j_profiler') and importer.neo4j_profiler:
        neo4j_report = importer.neo4j_profiler.get_report()
        profiler_metrics['neo4j'] = neo4j_report.to_dict()
    
    # Get entity metrics
    if hasattr(importer, 'entity_metrics'):
        entity_metrics = importer.entity_metrics.copy()
    
    return {
        'profiler_metrics': profiler_metrics,
        'entity_metrics': entity_metrics,
    }


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Metrics Store CLI")
    parser.add_argument('--db-path', default='./metrics_store', help='Database path')
    parser.add_argument('--entity-type', default='person', help='Entity type to query')
    parser.add_argument('--days', type=int, default=30, help='Days of history')
    parser.add_argument('--export', help='Export to JSON file')
    parser.add_argument('--summary', action='store_true', help='Print summary')
    
    args = parser.parse_args()
    
    store = MetricsStore(args.db_path)
    
    if args.export:
        store.export_to_json(args.entity_type, args.export, args.days)
    
    if args.summary:
        store.print_summary(args.entity_type, args.days)
