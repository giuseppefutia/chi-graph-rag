# neo4j_profiler.py

"""
Neo4j Resource Profiler

Tracks Neo4j memory consumption and basic resource usage during
knowledge graph construction pipelines.

Uses dbms.queryJmx for JVM memory metrics and dbms.listPools
for page cache metrics.
"""

import time
import threading
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import json
from pathlib import Path


@dataclass
class Neo4jMemorySnapshot:
    """Point-in-time snapshot of Neo4j memory metrics."""
    timestamp: float
    # Heap memory
    heap_used_mb: float = 0.0
    heap_committed_mb: float = 0.0
    heap_max_mb: float = 0.0
    heap_usage_percent: float = 0.0
    # Non-heap memory
    non_heap_used_mb: float = 0.0
    non_heap_committed_mb: float = 0.0
    # Page cache (from dbms.listPools)
    page_cache_used_mb: float = 0.0
    page_cache_total_mb: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "heap_used_mb": round(self.heap_used_mb, 2),
            "heap_committed_mb": round(self.heap_committed_mb, 2),
            "heap_max_mb": round(self.heap_max_mb, 2),
            "heap_usage_percent": round(self.heap_usage_percent, 2),
            "non_heap_used_mb": round(self.non_heap_used_mb, 2),
            "non_heap_committed_mb": round(self.non_heap_committed_mb, 2),
            "page_cache_used_mb": round(self.page_cache_used_mb, 2),
            "page_cache_total_mb": round(self.page_cache_total_mb, 2),
        }


@dataclass
class Neo4jStepMetrics:
    """Neo4j resource metrics for a profiling step."""
    step_name: str
    start_time: float = 0.0
    end_time: float = 0.0
    duration_sec: float = 0.0
    # Heap metrics
    heap_used_start_mb: float = 0.0
    heap_used_end_mb: float = 0.0
    heap_used_delta_mb: float = 0.0
    heap_used_peak_mb: float = 0.0
    # Page cache metrics
    page_cache_used_start_mb: float = 0.0
    page_cache_used_end_mb: float = 0.0
    page_cache_used_delta_mb: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_name": self.step_name,
            "duration_sec": round(self.duration_sec, 2),
            "heap_used_start_mb": round(self.heap_used_start_mb, 2),
            "heap_used_end_mb": round(self.heap_used_end_mb, 2),
            "heap_used_delta_mb": round(self.heap_used_delta_mb, 2),
            "heap_used_peak_mb": round(self.heap_used_peak_mb, 2),
            "page_cache_used_start_mb": round(self.page_cache_used_start_mb, 2),
            "page_cache_used_end_mb": round(self.page_cache_used_end_mb, 2),
            "page_cache_used_delta_mb": round(self.page_cache_used_delta_mb, 2),
        }


@dataclass
class Neo4jProfileReport:
    """Complete Neo4j profiling report."""
    total_duration_sec: float = 0.0
    # Heap metrics
    heap_max_mb: float = 0.0
    heap_used_initial_mb: float = 0.0
    heap_used_final_mb: float = 0.0
    heap_used_peak_mb: float = 0.0
    # Page cache metrics
    page_cache_total_mb: float = 0.0
    page_cache_used_initial_mb: float = 0.0
    page_cache_used_final_mb: float = 0.0
    page_cache_used_peak_mb: float = 0.0
    # Steps and snapshots
    steps: List[Neo4jStepMetrics] = field(default_factory=list)
    snapshots: List[Neo4jMemorySnapshot] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": {
                "total_duration_sec": round(self.total_duration_sec, 2),
                # Heap
                "heap_max_mb": round(self.heap_max_mb, 2),
                "heap_used_initial_mb": round(self.heap_used_initial_mb, 2),
                "heap_used_final_mb": round(self.heap_used_final_mb, 2),
                "heap_used_peak_mb": round(self.heap_used_peak_mb, 2),
                "heap_used_delta_mb": round(self.heap_used_final_mb - self.heap_used_initial_mb, 2),
                # Page cache
                "page_cache_total_mb": round(self.page_cache_total_mb, 2),
                "page_cache_used_initial_mb": round(self.page_cache_used_initial_mb, 2),
                "page_cache_used_final_mb": round(self.page_cache_used_final_mb, 2),
                "page_cache_used_peak_mb": round(self.page_cache_used_peak_mb, 2),
            },
            "steps": [s.to_dict() for s in self.steps],
            "snapshot_count": len(self.snapshots),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def print_summary(self):
        """Print a formatted summary of Neo4j resource usage."""
        print("\n" + "=" * 80)
        print("NEO4J RESOURCE CONSUMPTION")
        print("=" * 80)
        print(f"Total Duration: {self.total_duration_sec:.2f} seconds")
        print(f"\nHEAP MEMORY:")
        print(f"  Max: {self.heap_max_mb:.2f} MB")
        print(f"  Initial: {self.heap_used_initial_mb:.2f} MB")
        print(f"  Final: {self.heap_used_final_mb:.2f} MB")
        print(f"  Peak: {self.heap_used_peak_mb:.2f} MB")
        print(f"  Delta: {self.heap_used_final_mb - self.heap_used_initial_mb:.2f} MB")
        print(f"\nPAGE CACHE:")
        print(f"  Total: {self.page_cache_total_mb:.2f} MB")
        print(f"  Initial: {self.page_cache_used_initial_mb:.2f} MB")
        print(f"  Final: {self.page_cache_used_final_mb:.2f} MB")
        print(f"  Peak: {self.page_cache_used_peak_mb:.2f} MB")

        print("\n" + "-" * 80)
        print(f"{'Step':<35} {'Time (s)':<10} {'Heap Δ':<12} {'Heap Peak':<12} {'Cache Δ':<12}")
        print("-" * 80)

        for step in self.steps:
            print(
                f"{step.step_name:<35} "
                f"{step.duration_sec:<10.2f} "
                f"{step.heap_used_delta_mb:<12.2f} "
                f"{step.heap_used_peak_mb:<12.2f} "
                f"{step.page_cache_used_delta_mb:<12.2f}"
            )

        print("=" * 80 + "\n")


class Neo4jProfiler:
    """
    Profiles Neo4j resource consumption during pipeline execution.
    
    Uses dbms.queryJmx for JVM memory metrics and dbms.listPools
    for page cache metrics.
    """

    def __init__(
        self, 
        driver, 
        database: str = "neo4j",
        sampling_interval: float = 1.0
    ):
        self.driver = driver
        self.database = database
        self.sampling_interval = sampling_interval

        # Timing
        self.start_time = time.time()

        # Step tracking
        self.steps: List[Neo4jStepMetrics] = []
        self.current_step: Optional[Neo4jStepMetrics] = None

        # Memory snapshots
        self.snapshots: List[Neo4jMemorySnapshot] = []
        self._step_snapshots: List[Neo4jMemorySnapshot] = []
        self._stop_event: Optional[threading.Event] = None
        self._sampler_thread: Optional[threading.Thread] = None

        # Detect available features
        self._has_jmx = self._check_jmx_available()
        if self._has_jmx:
            logging.info("Neo4jProfiler: Using JMX for heap metrics")
        else:
            logging.info("Neo4jProfiler: JMX not available, using listPools only")

        # Take initial snapshot
        self.initial_snapshot = self._take_snapshot()
        if self.initial_snapshot:
            self.snapshots.append(self.initial_snapshot)
            self.heap_max_mb = self.initial_snapshot.heap_max_mb
            self.page_cache_total_mb = self.initial_snapshot.page_cache_total_mb
        else:
            self.heap_max_mb = 0.0
            self.page_cache_total_mb = 0.0

        logging.info("Neo4jProfiler initialized")

    def _check_jmx_available(self) -> bool:
        """Check if dbms.queryJmx is available."""
        try:
            with self.driver.session(database=self.database) as session:
                session.run("""
                    CALL dbms.queryJmx('java.lang:type=Memory')
                    YIELD attributes
                    RETURN attributes
                    LIMIT 1
                """).single()
                return True
        except Exception:
            return False

    @staticmethod
    def _parse_bytes_value(value) -> float:
        """Parse byte values that might be strings, ints, or 'Unbounded'."""
        if value is None:
            return 0.0
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            if value.lower() == 'unbounded':
                return 0.0
            try:
                return float(value)
            except ValueError:
                return 0.0
        return 0.0

    def _get_jvm_memory(self) -> Dict[str, float]:
        """Get JVM heap memory - falls back to listPools if JMX unavailable."""
        result = {
            "heap_used": 0.0,
            "heap_committed": 0.0,
            "heap_max": 0.0,
            "non_heap_used": 0.0,
            "non_heap_committed": 0.0,
        }
        
        if self._has_jmx:
            # Use JMX (Enterprise or compatible)
            try:
                with self.driver.session(database=self.database) as session:
                    query_result = session.run("""
                        CALL dbms.queryJmx('java.lang:type=Memory')
                        YIELD attributes
                        RETURN attributes
                    """).single()
                    
                    if query_result:
                        attrs = query_result['attributes']
                        
                        # Heap memory
                        heap_usage = attrs.get('HeapMemoryUsage', {}).get('value', {}).get('properties', {})
                        result["heap_used"] = heap_usage.get('used', 0)
                        result["heap_committed"] = heap_usage.get('committed', 0)
                        result["heap_max"] = heap_usage.get('max', 0)
                        
                        # Non-heap memory
                        non_heap_usage = attrs.get('NonHeapMemoryUsage', {}).get('value', {}).get('properties', {})
                        result["non_heap_used"] = non_heap_usage.get('used', 0)
                        result["non_heap_committed"] = non_heap_usage.get('committed', 0)
                        
            except Exception as e:
                logging.debug(f"JMX query failed: {e}")
        else:
            # Fallback: estimate from listPools (Community)
            try:
                with self.driver.session(database=self.database) as session:
                    query_result = session.run("""
                        CALL dbms.listPools()
                        YIELD pool, heapMemoryUsedBytes
                        RETURN sum(toInteger(heapMemoryUsedBytes)) as total_heap_used
                    """).single()
                    
                    if query_result:
                        result["heap_used"] = self._parse_bytes_value(query_result['total_heap_used'])
            except Exception as e:
                logging.debug(f"listPools query failed: {e}")
        
        return result

    def _get_page_cache(self) -> Dict[str, float]:
        """Get page cache metrics using dbms.listPools."""
        result = {
            "used": 0.0,
            "total": 0.0,
        }
        
        try:
            with self.driver.session(database=self.database) as session:
                query_result = session.run("""
                    CALL dbms.listPools()
                    YIELD pool, nativeMemoryUsedBytes, totalPoolMemoryBytes
                    WHERE pool = 'Page Cache'
                    RETURN nativeMemoryUsedBytes as used, totalPoolMemoryBytes as total
                """).single()
                
                if query_result:
                    result["used"] = self._parse_bytes_value(query_result['used'])
                    result["total"] = self._parse_bytes_value(query_result['total'])
                        
        except Exception as e:
            logging.debug(f"Could not get page cache metrics: {e}")
        
        return result

    def _take_snapshot(self) -> Optional[Neo4jMemorySnapshot]:
        """Take a point-in-time snapshot of memory metrics."""
        jvm = self._get_jvm_memory()
        page_cache = self._get_page_cache()

        # Convert bytes to MB
        bytes_to_mb = 1024 * 1024
        
        heap_used_mb = jvm["heap_used"] / bytes_to_mb
        heap_committed_mb = jvm["heap_committed"] / bytes_to_mb
        heap_max_mb = jvm["heap_max"] / bytes_to_mb
        heap_usage_percent = (heap_used_mb / heap_max_mb * 100) if heap_max_mb > 0 else 0

        return Neo4jMemorySnapshot(
            timestamp=time.time(),
            heap_used_mb=heap_used_mb,
            heap_committed_mb=heap_committed_mb,
            heap_max_mb=heap_max_mb,
            heap_usage_percent=heap_usage_percent,
            non_heap_used_mb=jvm["non_heap_used"] / bytes_to_mb,
            non_heap_committed_mb=jvm["non_heap_committed"] / bytes_to_mb,
            page_cache_used_mb=page_cache["used"] / bytes_to_mb,
            page_cache_total_mb=page_cache["total"] / bytes_to_mb,
        )

    def _snapshot_loop(self, stop_event: threading.Event) -> None:
        """Periodically take memory snapshots."""
        while not stop_event.is_set():
            snapshot = self._take_snapshot()
            if snapshot:
                self.snapshots.append(snapshot)
                self._step_snapshots.append(snapshot)
            
            stop_event.wait(self.sampling_interval)

    def start_sampling(self) -> None:
        """Start background sampling of memory metrics."""
        if self._sampler_thread and self._sampler_thread.is_alive():
            logging.warning("Sampling already running")
            return

        self._stop_event = threading.Event()
        self._sampler_thread = threading.Thread(
            target=self._snapshot_loop,
            args=(self._stop_event,),
            daemon=True
        )
        self._sampler_thread.start()
        logging.info("Neo4j background sampling started")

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
        
        logging.info("Neo4j background sampling stopped")

    def start_step(self, step_name: str) -> None:
        """Start tracking a new step."""
        if self.current_step:
            logging.warning(
                f"Step '{self.current_step.step_name}' not ended before starting '{step_name}'"
            )
            self.end_step()

        # Get starting memory
        snapshot = self._take_snapshot()
        
        self.current_step = Neo4jStepMetrics(
            step_name=step_name,
            start_time=time.time(),
            heap_used_start_mb=snapshot.heap_used_mb if snapshot else 0.0,
            heap_used_peak_mb=snapshot.heap_used_mb if snapshot else 0.0,
            page_cache_used_start_mb=snapshot.page_cache_used_mb if snapshot else 0.0,
        )

        # Reset step snapshots for peak tracking
        self._step_snapshots = []
        if snapshot:
            self._step_snapshots.append(snapshot)

        logging.debug(f"Started Neo4j profiling for step: {step_name}")

    def end_step(self) -> None:
        """End tracking the current step."""
        if not self.current_step:
            logging.warning("No active step to end")
            return

        end_time = time.time()
        snapshot = self._take_snapshot()
        
        heap_end = snapshot.heap_used_mb if snapshot else 0.0
        page_cache_end = snapshot.page_cache_used_mb if snapshot else 0.0

        # Calculate peak from step snapshots
        if self._step_snapshots:
            heap_peak = max(s.heap_used_mb for s in self._step_snapshots)
        else:
            heap_peak = max(self.current_step.heap_used_start_mb, heap_end)

        self.current_step.end_time = end_time
        self.current_step.duration_sec = end_time - self.current_step.start_time
        self.current_step.heap_used_end_mb = heap_end
        self.current_step.heap_used_delta_mb = heap_end - self.current_step.heap_used_start_mb
        self.current_step.heap_used_peak_mb = heap_peak
        self.current_step.page_cache_used_end_mb = page_cache_end
        self.current_step.page_cache_used_delta_mb = page_cache_end - self.current_step.page_cache_used_start_mb

        self.steps.append(self.current_step)

        logging.debug(
            f"Ended Neo4j profiling for step: {self.current_step.step_name} "
            f"(heap_delta={self.current_step.heap_used_delta_mb:.2f}MB, "
            f"peak={heap_peak:.2f}MB)"
        )

        self.current_step = None
        self._step_snapshots = []

    def get_report(self) -> Neo4jProfileReport:
        """Generate a complete Neo4j profiling report."""
        total_duration = time.time() - self.start_time

        # Get initial values
        initial_heap = self.initial_snapshot.heap_used_mb if self.initial_snapshot else 0.0
        initial_page_cache = self.initial_snapshot.page_cache_used_mb if self.initial_snapshot else 0.0
        
        # Get final values
        final_snapshot = self.snapshots[-1] if self.snapshots else None
        final_heap = final_snapshot.heap_used_mb if final_snapshot else 0.0
        final_page_cache = final_snapshot.page_cache_used_mb if final_snapshot else 0.0

        # Calculate overall peaks
        if self.snapshots:
            peak_heap = max(s.heap_used_mb for s in self.snapshots)
            peak_page_cache = max(s.page_cache_used_mb for s in self.snapshots)
        else:
            peak_heap = max(initial_heap, final_heap)
            peak_page_cache = max(initial_page_cache, final_page_cache)

        return Neo4jProfileReport(
            total_duration_sec=total_duration,
            # Heap
            heap_max_mb=self.heap_max_mb,
            heap_used_initial_mb=initial_heap,
            heap_used_final_mb=final_heap,
            heap_used_peak_mb=peak_heap,
            # Page cache
            page_cache_total_mb=self.page_cache_total_mb,
            page_cache_used_initial_mb=initial_page_cache,
            page_cache_used_final_mb=final_page_cache,
            page_cache_used_peak_mb=peak_page_cache,
            # Steps and snapshots
            steps=self.steps.copy(),
            snapshots=self.snapshots.copy(),
        )

    def save_report(self, filepath: str) -> None:
        """Save report to JSON file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        report = self.get_report()
        with open(filepath, "w") as f:
            f.write(report.to_json())
        logging.info(f"Neo4j report saved to: {filepath}")


# Standalone usage example
if __name__ == "__main__":
    from neo4j import GraphDatabase

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    # Update with your credentials
    driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", "password"))
    
    profiler = Neo4jProfiler(driver, database="chicago", sampling_interval=0.5)
    profiler.start_sampling()

    # Simulate some work
    profiler.start_step("Load data")
    time.sleep(1)
    profiler.end_step()

    profiler.start_step("Process data")
    time.sleep(0.5)
    profiler.end_step()

    profiler.stop_sampling()

    report = profiler.get_report()
    report.print_summary()

    driver.close()