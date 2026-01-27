"""
Neo4j Profiler Module

Tracks Neo4j server-side metrics:
- JVM Heap memory (via JMX or dbms.listPools)
- Page cache statistics
- Per-step metrics

Works with both Neo4j Community and Enterprise editions.
"""

import time
import threading
import logging
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from .base import Neo4jMetrics, bytes_to_mb


@dataclass
class Neo4jSnapshot:
    """Point-in-time snapshot of Neo4j memory metrics."""
    timestamp: float = 0.0
    heap_used_mb: float = 0.0
    heap_committed_mb: float = 0.0
    heap_max_mb: float = 0.0
    page_cache_used_mb: float = 0.0
    page_cache_total_mb: float = 0.0
    page_cache_hits: int = 0
    page_cache_faults: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp,
            'heap_used_mb': round(self.heap_used_mb, 2),
            'heap_max_mb': round(self.heap_max_mb, 2),
            'page_cache_used_mb': round(self.page_cache_used_mb, 2),
        }


class Neo4jProfiler:
    """
    Profiles Neo4j server resource consumption.
    
    Features:
    - Heap memory tracking (JMX or listPools fallback)
    - Page cache metrics
    - Background sampling for peak detection
    - Per-step tracking
    """
    
    def __init__(
        self,
        driver,
        database: str = "neo4j",
        sampling_interval: float = 1.0
    ):
        """
        Initialize Neo4j profiler.
        
        Args:
            driver: Neo4j driver instance
            database: Database name for queries
            sampling_interval: Interval for background sampling (seconds)
        """
        self.driver = driver
        self.database = database
        self.sampling_interval = sampling_interval
        
        # Detect available metrics methods
        self._has_jmx = self._check_jmx_available()
        logging.debug(f"Neo4jProfiler: JMX available = {self._has_jmx}")
        
        # Sampling state
        self.snapshots: List[Neo4jSnapshot] = []
        self._step_snapshots: List[Neo4jSnapshot] = []
        self._stop_event: Optional[threading.Event] = None
        self._sampler_thread: Optional[threading.Thread] = None
        
        # Step tracking
        self._current_step: Optional[str] = None
        self._step_start_snapshot: Optional[Neo4jSnapshot] = None
        
        # Overall tracking
        self.start_time = time.time()
        self.initial_snapshot = self._take_snapshot()
        if self.initial_snapshot:
            self.snapshots.append(self.initial_snapshot)
        
        logging.info("Neo4jProfiler initialized")
    
    def _check_jmx_available(self) -> bool:
        """Check if JMX queries are available (Enterprise feature)."""
        try:
            with self.driver.session(database="system") as session:
                session.run("""
                    CALL dbms.queryJmx('java.lang:type=Memory')
                    YIELD attributes
                    RETURN attributes LIMIT 1
                """).single()
                return True
        except Exception:
            return False
    
    def _take_snapshot(self) -> Optional[Neo4jSnapshot]:
        """Take a point-in-time snapshot of Neo4j metrics."""
        snapshot = Neo4jSnapshot(timestamp=time.time())
        
        try:
            with self.driver.session(database="system") as session:
                # Method 1: Try JMX for heap (Enterprise)
                if self._has_jmx:
                    try:
                        result = session.run("""
                            CALL dbms.queryJmx('java.lang:type=Memory')
                            YIELD attributes
                            RETURN attributes
                        """).single()
                        
                        if result:
                            attrs = result['attributes']
                            heap = attrs.get('HeapMemoryUsage', {}).get('value', {}).get('properties', {})
                            snapshot.heap_used_mb = bytes_to_mb(heap.get('used', 0))
                            snapshot.heap_committed_mb = bytes_to_mb(heap.get('committed', 0))
                            snapshot.heap_max_mb = bytes_to_mb(heap.get('max', 0))
                    except Exception as e:
                        logging.debug(f"JMX query failed: {e}")
                
                # Method 2: Try listPools for heap (Community fallback)
                if snapshot.heap_used_mb == 0:
                    try:
                        result = session.run("""
                            CALL dbms.listPools()
                            YIELD pool, heapMemoryUsedBytes
                            RETURN sum(toInteger(coalesce(heapMemoryUsedBytes, 0))) as total
                        """).single()
                        
                        if result and result['total']:
                            snapshot.heap_used_mb = bytes_to_mb(result['total'])
                    except Exception as e:
                        logging.debug(f"listPools heap query failed: {e}")
                
                # Method 3: Try listPools for page cache
                try:
                    result = session.run("""
                        CALL dbms.listPools()
                        YIELD pool, nativeMemoryUsedBytes, totalPoolMemoryBytes
                        WHERE pool = 'Page Cache'
                        RETURN nativeMemoryUsedBytes as used, totalPoolMemoryBytes as total
                    """).single()
                    
                    if result:
                        used = result['used']
                        total = result['total']
                        if used is not None and str(used).lower() != 'unbounded':
                            snapshot.page_cache_used_mb = bytes_to_mb(int(used))
                        if total is not None and str(total).lower() != 'unbounded':
                            snapshot.page_cache_total_mb = bytes_to_mb(int(total))
                except Exception as e:
                    logging.debug(f"Page cache query failed: {e}")
                
                # Method 4: Try JMX for page cache hits/faults
                if self._has_jmx:
                    try:
                        result = session.run("""
                            CALL dbms.queryJmx('org.neo4j:instance=kernel#0,name=Page cache')
                            YIELD attributes
                            RETURN attributes
                        """).single()
                        
                        if result:
                            attrs = result.get('attributes', {})
                            if 'Hits' in attrs:
                                snapshot.page_cache_hits = attrs['Hits'].get('value', 0)
                            if 'Faults' in attrs:
                                snapshot.page_cache_faults = attrs['Faults'].get('value', 0)
                    except Exception:
                        pass
                
        except Exception as e:
            logging.debug(f"Neo4j snapshot failed: {e}")
            return None
        
        return snapshot
    
    # =========================================================================
    # STEP TRACKING
    # =========================================================================
    
    def start_step(self, step_name: str) -> None:
        """Start tracking a step."""
        if self._current_step:
            logging.warning(f"Step '{self._current_step}' not ended before starting '{step_name}'")
            self.end_step()
        
        self._current_step = step_name
        self._step_start_snapshot = self._take_snapshot()
        self._step_snapshots = []
        
        if self._step_start_snapshot:
            self._step_snapshots.append(self._step_start_snapshot)
        
        logging.debug(f"Neo4j step started: {step_name}")
    
    def end_step(self) -> Optional[Neo4jMetrics]:
        """End tracking the current step and return metrics."""
        if not self._current_step:
            logging.warning("No active step to end")
            return None
        
        end_snapshot = self._take_snapshot()
        metrics = Neo4jMetrics()
        
        if self._step_start_snapshot:
            metrics.heap_used_start_mb = self._step_start_snapshot.heap_used_mb
            metrics.heap_max_mb = self._step_start_snapshot.heap_max_mb
        
        if end_snapshot:
            metrics.heap_used_end_mb = end_snapshot.heap_used_mb
            metrics.heap_used_delta_mb = metrics.heap_used_end_mb - metrics.heap_used_start_mb
            
            # Calculate peak from step snapshots
            if self._step_snapshots:
                metrics.heap_used_peak_mb = max(s.heap_used_mb for s in self._step_snapshots)
            else:
                metrics.heap_used_peak_mb = max(metrics.heap_used_start_mb, metrics.heap_used_end_mb)
            
            # Page cache hit ratio for step
            if self._step_start_snapshot:
                hits_delta = end_snapshot.page_cache_hits - self._step_start_snapshot.page_cache_hits
                faults_delta = end_snapshot.page_cache_faults - self._step_start_snapshot.page_cache_faults
                total = hits_delta + faults_delta
                if total > 0:
                    metrics.page_cache_hit_ratio = hits_delta / total
                    metrics.page_cache_hits = hits_delta
                    metrics.page_cache_misses = faults_delta
        
        logging.debug(f"Neo4j step ended: {self._current_step} "
                     f"(heap_delta={metrics.heap_used_delta_mb:+.1f}MB)")
        
        self._current_step = None
        self._step_start_snapshot = None
        self._step_snapshots = []
        
        return metrics
    
    # =========================================================================
    # BACKGROUND SAMPLING
    # =========================================================================
    
    def start_sampling(self) -> None:
        """Start background sampling."""
        if self._sampler_thread and self._sampler_thread.is_alive():
            logging.warning("Sampling already running")
            return
        
        self._stop_event = threading.Event()
        self._sampler_thread = threading.Thread(
            target=self._sample_loop,
            args=(self._stop_event,),
            daemon=True
        )
        self._sampler_thread.start()
        logging.debug("Neo4j background sampling started")
    
    def stop_sampling(self) -> None:
        """Stop background sampling."""
        if self._stop_event:
            self._stop_event.set()
        if self._sampler_thread:
            self._sampler_thread.join(timeout=self.sampling_interval * 3)
        
        # Take final snapshot
        final = self._take_snapshot()
        if final:
            self.snapshots.append(final)
        
        logging.debug("Neo4j background sampling stopped")
    
    def _sample_loop(self, stop_event: threading.Event) -> None:
        """Background sampling loop."""
        while not stop_event.is_set():
            snapshot = self._take_snapshot()
            if snapshot:
                self.snapshots.append(snapshot)
                if self._current_step:
                    self._step_snapshots.append(snapshot)
            stop_event.wait(self.sampling_interval)
    
    # =========================================================================
    # METRICS RETRIEVAL
    # =========================================================================
    
    def get_current_metrics(self) -> Optional[Neo4jMetrics]:
        """Get current Neo4j metrics (instant, not delta)."""
        snapshot = self._take_snapshot()
        if not snapshot:
            return None
        
        return Neo4jMetrics(
            heap_used_start_mb=snapshot.heap_used_mb,
            heap_used_end_mb=snapshot.heap_used_mb,
            heap_used_peak_mb=snapshot.heap_used_mb,
            heap_max_mb=snapshot.heap_max_mb,
        )
    
    def get_overall_metrics(self) -> Neo4jMetrics:
        """Get overall metrics since profiler creation."""
        metrics = Neo4jMetrics()
        
        if self.initial_snapshot:
            metrics.heap_used_start_mb = self.initial_snapshot.heap_used_mb
            metrics.heap_max_mb = self.initial_snapshot.heap_max_mb
        
        final = self.snapshots[-1] if self.snapshots else self._take_snapshot()
        if final:
            metrics.heap_used_end_mb = final.heap_used_mb
            metrics.heap_used_delta_mb = metrics.heap_used_end_mb - metrics.heap_used_start_mb
        
        if self.snapshots:
            metrics.heap_used_peak_mb = max(s.heap_used_mb for s in self.snapshots)
        
        return metrics
    
    def get_report_dict(self) -> Dict[str, Any]:
        """Get a summary report as dictionary."""
        metrics = self.get_overall_metrics()
        return {
            'summary': {
                'total_duration_sec': round(time.time() - self.start_time, 2),
                'heap_max_mb': round(metrics.heap_max_mb, 2),
                'heap_used_initial_mb': round(metrics.heap_used_start_mb, 2),
                'heap_used_final_mb': round(metrics.heap_used_end_mb, 2),
                'heap_used_peak_mb': round(metrics.heap_used_peak_mb, 2),
                'heap_used_delta_mb': round(metrics.heap_used_delta_mb, 2),
            },
            'snapshot_count': len(self.snapshots),
        }
    
    def print_summary(self) -> None:
        """Print a summary of Neo4j resource usage."""
        metrics = self.get_overall_metrics()
        duration = time.time() - self.start_time
        
        print("\n" + "=" * 60)
        print("NEO4J RESOURCE CONSUMPTION")
        print("=" * 60)
        print(f"Duration:     {duration:.2f} sec")
        print(f"Heap Max:     {metrics.heap_max_mb:.1f} MB")
        print(f"Heap Start:   {metrics.heap_used_start_mb:.1f} MB")
        print(f"Heap End:     {metrics.heap_used_end_mb:.1f} MB")
        print(f"Heap Peak:    {metrics.heap_used_peak_mb:.1f} MB")
        print(f"Heap Delta:   {metrics.heap_used_delta_mb:+.1f} MB")
        print("=" * 60 + "\n")
