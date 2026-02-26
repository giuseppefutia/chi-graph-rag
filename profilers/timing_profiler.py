"""
Timing Profiler Module

Simple, backend-agnostic profiler for measuring import performance
across different graph databases (Neo4j, Memgraph, TuringDB, FalkorDB).

Tracks:
- Wall clock time per step
- Records processed
- Throughput (records/sec)
"""

import time
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from contextlib import contextmanager


@dataclass
class StepMetrics:
    """Metrics for a single import step."""
    name: str
    duration_sec: float = 0.0
    records_processed: int = 0
    records_per_sec: float = 0.0
    success: bool = True
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'duration_sec': round(self.duration_sec, 3),
            'records_processed': self.records_processed,
            'records_per_sec': round(self.records_per_sec, 2),
            'success': self.success,
            'error': self.error,
        }


@dataclass 
class ImportProfile:
    """Complete profile of an import run."""
    backend: str
    importer_name: str
    start_time: float = 0.0
    end_time: float = 0.0
    total_duration_sec: float = 0.0
    total_records: int = 0
    overall_records_per_sec: float = 0.0
    steps: List[StepMetrics] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'backend': self.backend,
            'importer_name': self.importer_name,
            'total_duration_sec': round(self.total_duration_sec, 3),
            'total_records': self.total_records,
            'overall_records_per_sec': round(self.overall_records_per_sec, 2),
            'steps': [s.to_dict() for s in self.steps],
        }


class TimingProfiler:
    """
    Simple timing-based profiler for multi-database import comparison.
    
    Usage:
        profiler = TimingProfiler("memgraph", "ChicagoPeopleImporter")
        
        with profiler.track_step("Import PersonRecords", record_count=326111):
            # ... do import ...
        
        profiler.print_summary()
    """
    
    def __init__(self, backend: str, importer_name: str):
        """
        Initialize timing profiler.
        
        Args:
            backend: Database backend name (neo4j, memgraph, turingdb, falkordb)
            importer_name: Name of the importer class
        """
        self.backend = backend
        self.importer_name = importer_name
        
        self._profile = ImportProfile(
            backend=backend,
            importer_name=importer_name,
            start_time=time.time()
        )
        
        # Current step tracking
        self._current_step: Optional[str] = None
        self._step_start_time: float = 0.0
        self._step_records: int = 0
        
        logging.info(f"TimingProfiler initialized for {backend}/{importer_name}")
    
    @contextmanager
    def track_step(self, step_name: str, record_count: int = 0):
        """
        Context manager for tracking a step.
        
        Args:
            step_name: Name of the step
            record_count: Number of records to be processed (if known)
        
        Usage:
            with profiler.track_step("Import nodes", record_count=100000):
                importer.import_nodes()
        """
        self._start_step(step_name, record_count)
        error = None
        success = True
        
        try:
            yield self
        except Exception as e:
            error = str(e)
            success = False
            raise
        finally:
            self._end_step(success=success, error=error)
    
    def _start_step(self, step_name: str, record_count: int = 0) -> None:
        """Start tracking a step."""
        if self._current_step:
            logging.warning(f"Step '{self._current_step}' not ended before starting '{step_name}'")
        
        self._current_step = step_name
        self._step_start_time = time.time()
        self._step_records = record_count
        
        logging.info(f"[{self.backend}] Starting: {step_name}")
    
    def _end_step(self, success: bool = True, error: Optional[str] = None) -> None:
        """End tracking the current step."""
        if not self._current_step:
            return
        
        duration = time.time() - self._step_start_time
        records_per_sec = self._step_records / duration if duration > 0 and self._step_records > 0 else 0.0
        
        step = StepMetrics(
            name=self._current_step,
            duration_sec=duration,
            records_processed=self._step_records,
            records_per_sec=records_per_sec,
            success=success,
            error=error,
        )
        
        self._profile.steps.append(step)
        
        status = "✓" if success else "✗"
        logging.info(f"[{self.backend}] {status} {self._current_step}: {duration:.2f}s "
                    f"({self._step_records:,} records, {records_per_sec:,.0f} rec/s)")
        
        self._current_step = None
        self._step_start_time = 0.0
        self._step_records = 0
    
    def set_step_records(self, count: int) -> None:
        """Update the record count for the current step (if not known at start)."""
        self._step_records = count
    
    def finalize(self) -> ImportProfile:
        """Finalize profiling and compute totals."""
        self._profile.end_time = time.time()
        self._profile.total_duration_sec = self._profile.end_time - self._profile.start_time
        
        # Sum up records from all steps
        self._profile.total_records = sum(s.records_processed for s in self._profile.steps)
        
        # Overall throughput
        if self._profile.total_duration_sec > 0 and self._profile.total_records > 0:
            self._profile.overall_records_per_sec = (
                self._profile.total_records / self._profile.total_duration_sec
            )
        
        return self._profile
    
    def get_profile(self) -> ImportProfile:
        """Get the current profile (call finalize() first for complete data)."""
        return self._profile
    
    def print_summary(self) -> None:
        """Print a formatted summary table."""
        profile = self.finalize()
        
        print("\n" + "=" * 70)
        print(f"IMPORT PROFILING SUMMARY - {profile.backend.upper()}")
        print(f"Importer: {profile.importer_name}")
        print("=" * 70)
        print(f"{'Step':<35} {'Duration':>10} {'Records':>12} {'Rec/sec':>10}")
        print("-" * 70)
        
        for step in profile.steps:
            status = "" if step.success else " [FAILED]"
            records_str = f"{step.records_processed:,}" if step.records_processed > 0 else "-"
            rate_str = f"{step.records_per_sec:,.0f}" if step.records_per_sec > 0 else "-"
            print(f"{step.name:<35} {step.duration_sec:>9.2f}s {records_str:>12} {rate_str:>10}{status}")
        
        print("-" * 70)
        total_records_str = f"{profile.total_records:,}" if profile.total_records > 0 else "-"
        overall_rate_str = f"{profile.overall_records_per_sec:,.0f}" if profile.overall_records_per_sec > 0 else "-"
        print(f"{'TOTAL':<35} {profile.total_duration_sec:>9.2f}s {total_records_str:>12} {overall_rate_str:>10}")
        print("=" * 70 + "\n")
    
    def to_dict(self) -> Dict[str, Any]:
        """Export profile as dictionary (for JSON/logging)."""
        return self.finalize().to_dict()


class TimingProfilerMixin:
    """
    Mixin class to add timing profiling to importers.
    
    Usage:
        class MyImporter(TimingProfilerMixin, BaseImporter):
            def __init__(self):
                super().__init__()
                self._init_timing_profiler("MyImporter")
            
            def import_data(self, file):
                with self._track_step("Import nodes", record_count=1000):
                    self._do_import(file)
                
                self._print_timing_summary()
    """
    
    _timing_profiler: Optional[TimingProfiler] = None
    
    def _init_timing_profiler(self, importer_name: str) -> None:
        """Initialize the timing profiler."""
        backend = getattr(self, 'backend', 'unknown')
        self._timing_profiler = TimingProfiler(backend, importer_name)
    
    def _track_step(self, step_name: str, record_count: int = 0):
        """Context manager for tracking a step."""
        if self._timing_profiler:
            return self._timing_profiler.track_step(step_name, record_count)
        else:
            # No-op context manager if profiler not initialized
            from contextlib import nullcontext
            return nullcontext()
    
    def _set_step_records(self, count: int) -> None:
        """Update record count for current step."""
        if self._timing_profiler:
            self._timing_profiler.set_step_records(count)
    
    def _print_timing_summary(self) -> None:
        """Print timing summary."""
        if self._timing_profiler:
            self._timing_profiler.print_summary()
    
    def _get_timing_profile(self) -> Optional[ImportProfile]:
        """Get the timing profile."""
        if self._timing_profiler:
            return self._timing_profiler.finalize()
        return None