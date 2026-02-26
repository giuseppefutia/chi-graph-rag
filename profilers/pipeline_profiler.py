"""
Pipeline Profiler Module

Main orchestrator that combines system profiling (CPU, memory, I/O) and
Neo4j profiling (heap, page cache) into a unified interface.

Supports two modes:
1. Step-based tracking (for mixin-style usage)
2. Operation-based tracking (for standalone usage)

This is the consolidated replacement for:
- enhanced_profiler.EnhancedProfiler
- performance_profiler.ImporterProfiler
"""

import time
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from .base import (
    CPUMetrics, MemoryMetrics, IOMetrics, Neo4jMetrics,
    StepMetrics, OperationSnapshot, ProfilerReport,
)
from .system_profiler import SystemProfiler
from .neo4j_profiler import Neo4jProfiler


class PipelineProfiler:
    """
    Unified profiler for knowledge graph pipelines.
    
    Combines:
    - CPU metrics (user time, system time, utilization)
    - Memory metrics (RSS, VMS, peak tracking)
    - I/O metrics (read/write bytes)
    - Neo4j metrics (heap, page cache)
    
    Usage (Step-based):
        profiler = PipelineProfiler(script_name="MyScript")
        
        profiler.start_step("Load data")
        # ... do work ...
        profiler.end_step()
        
        report = profiler.get_report()
        report.print_summary()
    
    Usage (Operation-based):
        profiler = PipelineProfiler(neo4j_driver=driver)
        
        profiler.start("import_data")
        # ... do work ...
        snapshot = profiler.stop("import_data")
        
        # For experiments: reset between days
        profiler.reset()
        profiler.set_context(day=1, entity_type="person")
    """
    
    def __init__(
        self,
        script_name: str = "",
        neo4j_driver=None,
        database: str = "neo4j",
        sampling_interval: float = 0.1,
    ):
        """
        Initialize pipeline profiler.
        
        Args:
            script_name: Name of the script being profiled
            neo4j_driver: Optional Neo4j driver for server metrics
            database: Neo4j database name
            sampling_interval: Interval for CPU/memory sampling
        """
        self.script_name = script_name
        self.database = database
        self.sampling_interval = sampling_interval
        
        # Initialize component profilers
        self._system = SystemProfiler(sampling_interval=sampling_interval)
        self._neo4j: Optional[Neo4jProfiler] = None
        
        if neo4j_driver:
            try:
                self._neo4j = Neo4jProfiler(
                    driver=neo4j_driver,
                    database=database,
                    sampling_interval=max(1.0, sampling_interval * 10)  # Less frequent for Neo4j
                )
            except Exception as e:
                logging.warning(f"Could not initialize Neo4j profiler: {e}")
        
        # Step tracking
        self._steps: List[StepMetrics] = []
        self._current_step: Optional[StepMetrics] = None
        self._step_start_time: float = 0.0
        
        # Operation tracking (for standalone mode)
        self._current_operation: Optional[str] = None
        self._operation_start_time: float = 0.0
        self._operation_start_timestamp: Optional[datetime] = None
        self._operation_snapshots: List[OperationSnapshot] = []
        
        # Context tracking
        self._current_day: int = 0
        self._current_entity_type: str = ""
        
        # Overall timing
        self._script_start_time = time.time()
        self._overall_peak_memory_mb: float = self._system.get_memory_mb()
        
        logging.info(f"PipelineProfiler initialized: {script_name}")
    
    def set_neo4j_driver(self, driver, database: str = None) -> bool:
        """
        Set or update the Neo4j driver for heap profiling.
        """
        if database:
            self.database = database
        
        if self._neo4j is not None:
            logging.debug("Neo4j profiler already initialized")
            return True
        
        if driver is None:
            logging.warning("Cannot initialize Neo4j profiler: driver is None")
            return False
        
        try:
            from .neo4j_profiler import Neo4jProfiler
            self._neo4j = Neo4jProfiler(
                driver=driver,
                database=self.database,
                sampling_interval=max(1.0, self.sampling_interval * 10)
            )
            logging.info(f"Neo4j profiler initialized for database '{self.database}'")
            return True
        except Exception as e:
            logging.warning(f"Could not initialize Neo4j profiler: {e}")
            return False
    
    # =========================================================================
    # CONTEXT MANAGEMENT
    # =========================================================================
    
    def set_context(self, day: int = 0, entity_type: str = "") -> None:
        """Set the current day and entity type context."""
        self._current_day = day
        self._current_entity_type = entity_type
        logging.debug(f"Context set: day={day}, entity_type={entity_type}")
    
    def reset(self) -> None:
        """
        Reset profiler state for a new day/entity.
        
        IMPORTANT: Call this at the start of each day to get fresh metrics!
        """
        self._steps = []
        self._current_step = None
        self._step_start_time = 0.0
        self._current_operation = None
        self._operation_start_time = 0.0
        self._operation_start_timestamp = None
        self._operation_snapshots = []
        
        # Re-initialize system profiler state
        self._system._cpu_samples = []
        self._system._memory_samples = []
        
        logging.debug(f"Profiler reset for day {self._current_day}, entity {self._current_entity_type}")
    
    # =========================================================================
    # STEP-BASED TRACKING (for mixin-style usage)
    # =========================================================================
    
    def start_step(self, step_name: str) -> None:
        """Start profiling a step."""
        if self._current_step:
            logging.warning(f"Step '{self._current_step.step_name}' not ended before "
                          f"starting '{step_name}'")
            self.end_step(success=False, error="Previous step not ended")
        
        self._step_start_time = time.time()
        self._current_step = StepMetrics(
            step_name=step_name,
            start_time=self._step_start_time,
        )
        
        # Start tracking in component profilers
        self._system.start_tracking()
        self._system.start_background_sampling()
        
        if self._neo4j:
            self._neo4j.start_step(step_name)
        
        logging.debug(f"Step started: {step_name}")
    
    def end_step(self, success: bool = True, error: Optional[str] = None) -> Optional[StepMetrics]:
        """End profiling the current step and return metrics."""
        if not self._current_step:
            logging.warning("No step to end")
            return None
        
        end_time = time.time()
        
        # Stop background sampling
        self._system.stop_background_sampling()
        
        # Get metrics from component profilers
        cpu, memory, io = self._system.stop_tracking()
        
        neo4j = Neo4jMetrics()
        if self._neo4j:
            neo4j_metrics = self._neo4j.end_step()
            if neo4j_metrics:
                neo4j = neo4j_metrics
        
        # Update step metrics
        step = self._current_step
        step.end_time = end_time
        step.duration_sec = end_time - self._step_start_time
        step.cpu = cpu
        step.memory = memory
        step.io = io
        step.neo4j = neo4j
        step.success = success
        step.error = error
        
        # Track overall peak
        if memory.memory_rss_peak_mb > self._overall_peak_memory_mb:
            self._overall_peak_memory_mb = memory.memory_rss_peak_mb
        
        self._steps.append(step)
        self._current_step = None
        
        logging.debug(f"Step ended: {step.step_name} ({step.duration_sec:.2f}s, "
                     f"CPU: {cpu.cpu_time_total_sec:.2f}s)")
        
        return step
    
    # =========================================================================
    # OPERATION-BASED TRACKING (for standalone/experiment usage)
    # =========================================================================
    
    def start(self, operation_name: str) -> None:
        """Start profiling an operation (standalone mode)."""
        self._current_operation = operation_name
        self._operation_start_time = time.time()
        self._operation_start_timestamp = datetime.now()
        
        # Start tracking
        self._system.start_tracking()
        self._system.start_background_sampling()
        
        if self._neo4j:
            self._neo4j.start_step(operation_name)
        
        logging.debug(f"Operation started: {operation_name}")
    
    def sample(self) -> None:
        """Take an intermediate sample (for long operations)."""
        self._system.sample()
    
    def stop(
        self,
        operation_name: Optional[str] = None,
        success: bool = True,
        error_message: str = ""
    ) -> OperationSnapshot:
        """Stop profiling an operation and return snapshot."""
        end_time = time.time()
        end_timestamp = datetime.now()
        
        if operation_name and operation_name != self._current_operation:
            logging.warning(f"Operation mismatch: started '{self._current_operation}', "
                          f"stopped '{operation_name}'")
        
        op_name = operation_name or self._current_operation or "unknown"
        
        # Stop sampling
        self._system.stop_background_sampling()
        
        # Get metrics
        cpu, memory, io = self._system.stop_tracking()
        
        neo4j = Neo4jMetrics()
        if self._neo4j:
            neo4j_metrics = self._neo4j.end_step()
            if neo4j_metrics:
                neo4j = neo4j_metrics
        
        # Create snapshot
        snapshot = OperationSnapshot(
            operation_name=op_name,
            start_time=self._operation_start_timestamp.isoformat() if self._operation_start_timestamp else "",
            end_time=end_timestamp.isoformat(),
            duration_sec=end_time - self._operation_start_time,
            cpu=cpu,
            memory=memory,
            io=io,
            neo4j=neo4j,
            success=success,
            error_message=error_message,
        )
        
        self._operation_snapshots.append(snapshot)
        self._current_operation = None
        
        logging.debug(f"Operation stopped: {op_name} ({snapshot.duration_sec:.2f}s)")
        
        return snapshot
    
    # =========================================================================
    # REPORTING
    # =========================================================================
    
    def get_report(self) -> ProfilerReport:
        """Generate a complete profiler report."""
        report = ProfilerReport(
            script_name=self.script_name,
            entity_type=self._current_entity_type,
            day=self._current_day,
            timestamp=datetime.now().isoformat(),
            steps=self._steps.copy(),
            total_steps=len(self._steps),
            failed_steps=sum(1 for s in self._steps if not s.success),
        )
        
        # Calculate aggregates from steps
        if self._steps:
            report.total_duration_sec = sum(s.duration_sec for s in self._steps)
            report.total_cpu_time_sec = sum(s.cpu.cpu_time_total_sec for s in self._steps)
            
            # Weighted average CPU percent
            total_weighted_cpu = sum(s.cpu.cpu_percent_avg * s.duration_sec for s in self._steps)
            if report.total_duration_sec > 0:
                report.avg_cpu_percent = total_weighted_cpu / report.total_duration_sec
            
            report.peak_memory_mb = max(s.memory.memory_rss_peak_mb for s in self._steps)
            report.memory_delta_mb = sum(s.memory.memory_rss_delta_mb for s in self._steps)
            report.total_io_read_mb = sum(s.io.io_read_mb for s in self._steps)
            report.total_io_write_mb = sum(s.io.io_write_mb for s in self._steps)
            
            # Neo4j aggregates
            neo4j_steps = [s for s in self._steps if s.neo4j.heap_used_start_mb > 0]
            if neo4j_steps:
                report.heap_used_start_mb = neo4j_steps[0].neo4j.heap_used_start_mb
                report.heap_used_end_mb = neo4j_steps[-1].neo4j.heap_used_end_mb
                report.heap_used_peak_mb = max(s.neo4j.heap_used_peak_mb for s in neo4j_steps)
                report.heap_used_delta_mb = report.heap_used_end_mb - report.heap_used_start_mb
        
        return report
    
    def get_latest_snapshot(self) -> Optional[OperationSnapshot]:
        """Get the most recent operation snapshot."""
        return self._operation_snapshots[-1] if self._operation_snapshots else None
    
    def get_all_snapshots(self) -> List[OperationSnapshot]:
        """Get all operation snapshots."""
        return self._operation_snapshots.copy()
    
    # =========================================================================
    # NEO4J SAMPLING CONTROL
    # =========================================================================
    
    def start_neo4j_sampling(self) -> None:
        """Start Neo4j background sampling."""
        if self._neo4j:
            self._neo4j.start_sampling()
    
    def stop_neo4j_sampling(self) -> None:
        """Stop Neo4j background sampling."""
        if self._neo4j:
            self._neo4j.stop_sampling()
    
    def get_neo4j_report(self) -> Optional[Dict[str, Any]]:
        """Get Neo4j profiler report."""
        if self._neo4j:
            return self._neo4j.get_report_dict()
        return None


# =============================================================================
# CONTEXT MANAGERS
# =============================================================================

class ProfilerStepContext:
    """
    Context manager for profiling steps.
    
    Usage:
        profiler = PipelineProfiler()
        
        with ProfilerStepContext(profiler, "Load data") as ctx:
            # ... do work ...
            ctx.sample()  # Optional intermediate samples
        
        # step metrics automatically saved
    """
    
    def __init__(self, profiler: PipelineProfiler, step_name: str):
        self.profiler = profiler
        self.step_name = step_name
        self.metrics: Optional[StepMetrics] = None
        self._success = True
        self._error: Optional[str] = None
    
    def __enter__(self):
        self.profiler.start_step(self.step_name)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self._success = False
            self._error = str(exc_val)
        
        self.metrics = self.profiler.end_step(
            success=self._success,
            error=self._error
        )
        return False  # Don't suppress exceptions
    
    def sample(self) -> None:
        """Take an intermediate sample."""
        self.profiler._system.sample()


class ProfilerOperationContext:
    """
    Context manager for profiling operations (standalone mode).
    
    Usage:
        profiler = PipelineProfiler(neo4j_driver=driver)
        
        with ProfilerOperationContext(profiler, "import_data") as ctx:
            # ... do work ...
            ctx.sample()
        
        snapshot = ctx.snapshot
    """
    
    def __init__(self, profiler: PipelineProfiler, operation_name: str):
        self.profiler = profiler
        self.operation_name = operation_name
        self.snapshot: Optional[OperationSnapshot] = None
        self._success = True
        self._error_message = ""
    
    def __enter__(self):
        self.profiler.start(self.operation_name)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self._success = False
            self._error_message = str(exc_val)
        
        self.snapshot = self.profiler.stop(
            self.operation_name,
            success=self._success,
            error_message=self._error_message
        )
        return False  # Don't suppress exceptions
    
    def sample(self) -> None:
        """Take an intermediate sample."""
        self.profiler.sample()
