"""
Profiler Base Module

Shared dataclasses, protocols, and utilities for all profiler components.
"""

import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol
from numbers import Number

logging.basicConfig(level=logging.INFO)


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def safe_numeric(value: Any, default: float = 0.0) -> float:
    """
    Safely convert Neo4j values (including nulls) to numeric.
    Cypher aggregates like avg/max return null when no rows exist.
    """
    if value is None:
        return default
    if isinstance(value, Number):
        return float(value)
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def bytes_to_mb(bytes_value: int) -> float:
    """Convert bytes to megabytes."""
    return bytes_value / (1024 * 1024)


def format_duration(seconds: float) -> str:
    """Format duration in human-readable form."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}h {mins}m"


# =============================================================================
# CPU METRICS
# =============================================================================

@dataclass
class CPUMetrics:
    """CPU usage metrics for an operation."""
    cpu_time_user_sec: float = 0.0      # User-space CPU time
    cpu_time_system_sec: float = 0.0    # Kernel CPU time
    cpu_time_total_sec: float = 0.0     # Total CPU time
    cpu_percent_avg: float = 0.0        # Average CPU utilization
    cpu_percent_max: float = 0.0        # Peak CPU utilization
    cpu_percent_min: float = 100.0      # Minimum CPU utilization
    num_samples: int = 0                # Number of samples taken
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'cpu_time_user_sec': round(self.cpu_time_user_sec, 4),
            'cpu_time_system_sec': round(self.cpu_time_system_sec, 4),
            'cpu_time_total_sec': round(self.cpu_time_total_sec, 4),
            'cpu_percent_avg': round(self.cpu_percent_avg, 2),
            'cpu_percent_max': round(self.cpu_percent_max, 2),
            'cpu_percent_min': round(self.cpu_percent_min, 2) if self.cpu_percent_min < 100 else 0.0,
            'num_samples': self.num_samples,
        }


# =============================================================================
# MEMORY METRICS
# =============================================================================

@dataclass
class MemoryMetrics:
    """Memory usage metrics for an operation."""
    memory_rss_start_mb: float = 0.0    # Resident Set Size at start
    memory_rss_end_mb: float = 0.0      # RSS at end
    memory_rss_peak_mb: float = 0.0     # Peak RSS during operation
    memory_rss_delta_mb: float = 0.0    # Change in RSS
    memory_vms_start_mb: float = 0.0    # Virtual Memory Size at start
    memory_vms_end_mb: float = 0.0      # VMS at end
    memory_percent: float = 0.0         # % of system memory used
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'memory_rss_start_mb': round(self.memory_rss_start_mb, 2),
            'memory_rss_end_mb': round(self.memory_rss_end_mb, 2),
            'memory_rss_peak_mb': round(self.memory_rss_peak_mb, 2),
            'memory_rss_delta_mb': round(self.memory_rss_delta_mb, 2),
            'memory_vms_start_mb': round(self.memory_vms_start_mb, 2),
            'memory_vms_end_mb': round(self.memory_vms_end_mb, 2),
            'memory_percent': round(self.memory_percent, 2),
        }


# =============================================================================
# I/O METRICS
# =============================================================================

@dataclass
class IOMetrics:
    """I/O metrics for an operation."""
    io_read_bytes: int = 0              # Bytes read from disk
    io_write_bytes: int = 0             # Bytes written to disk
    io_read_mb: float = 0.0             # MB read
    io_write_mb: float = 0.0            # MB written
    io_read_count: int = 0              # Number of read operations
    io_write_count: int = 0             # Number of write operations
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'io_read_mb': round(self.io_read_mb, 2),
            'io_write_mb': round(self.io_write_mb, 2),
            'io_read_count': self.io_read_count,
            'io_write_count': self.io_write_count,
        }


# =============================================================================
# NEO4J METRICS
# =============================================================================

@dataclass
class Neo4jMetrics:
    """Neo4j server-side metrics."""
    heap_used_start_mb: float = 0.0
    heap_used_end_mb: float = 0.0
    heap_used_peak_mb: float = 0.0
    heap_used_delta_mb: float = 0.0     # end - start (positive = growth)
    heap_max_mb: float = 0.0
    page_cache_hits: int = 0
    page_cache_misses: int = 0
    page_cache_hit_ratio: float = 0.0
    query_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'heap_used_start_mb': round(self.heap_used_start_mb, 2),
            'heap_used_end_mb': round(self.heap_used_end_mb, 2),
            'heap_used_peak_mb': round(self.heap_used_peak_mb, 2),
            'heap_used_delta_mb': round(self.heap_used_delta_mb, 2),
            'heap_max_mb': round(self.heap_max_mb, 2),
            'page_cache_hit_ratio': round(self.page_cache_hit_ratio, 4),
            'query_count': self.query_count,
        }


# =============================================================================
# STEP METRICS
# =============================================================================

@dataclass
class StepMetrics:
    """Metrics for a single pipeline step."""
    step_name: str
    start_time: float = 0.0
    end_time: float = 0.0
    duration_sec: float = 0.0
    
    cpu: CPUMetrics = field(default_factory=CPUMetrics)
    memory: MemoryMetrics = field(default_factory=MemoryMetrics)
    io: IOMetrics = field(default_factory=IOMetrics)
    neo4j: Neo4jMetrics = field(default_factory=Neo4jMetrics)
    
    success: bool = True
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'step_name': self.step_name,
            'duration_sec': round(self.duration_sec, 4),
            'cpu': self.cpu.to_dict(),
            'memory': self.memory.to_dict(),
            'io': self.io.to_dict(),
            'neo4j': self.neo4j.to_dict(),
            'success': self.success,
            'error': self.error,
        }


# =============================================================================
# OPERATION SNAPSHOT (for standalone profiler)
# =============================================================================

@dataclass
class OperationSnapshot:
    """Complete snapshot of metrics for a single operation."""
    operation_name: str
    start_time: str = ""
    end_time: str = ""
    duration_sec: float = 0.0
    
    cpu: CPUMetrics = field(default_factory=CPUMetrics)
    memory: MemoryMetrics = field(default_factory=MemoryMetrics)
    io: IOMetrics = field(default_factory=IOMetrics)
    neo4j: Neo4jMetrics = field(default_factory=Neo4jMetrics)
    
    success: bool = True
    error_message: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'operation_name': self.operation_name,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'duration_sec': round(self.duration_sec, 4),
            'cpu': self.cpu.to_dict(),
            'memory': self.memory.to_dict(),
            'io': self.io.to_dict(),
            'neo4j': self.neo4j.to_dict(),
            'success': self.success,
            'error_message': self.error_message,
        }


# =============================================================================
# PROFILER REPORT
# =============================================================================

@dataclass
class ProfilerReport:
    """Complete profiler report for a pipeline run."""
    script_name: str = ""
    entity_type: str = ""
    day: int = 0
    timestamp: str = ""
    
    # Aggregate metrics
    total_duration_sec: float = 0.0
    total_cpu_time_sec: float = 0.0
    avg_cpu_percent: float = 0.0
    peak_memory_mb: float = 0.0
    memory_delta_mb: float = 0.0
    total_io_read_mb: float = 0.0
    total_io_write_mb: float = 0.0
    
    # Neo4j aggregates
    heap_used_start_mb: float = 0.0
    heap_used_end_mb: float = 0.0
    heap_used_peak_mb: float = 0.0
    heap_used_delta_mb: float = 0.0
    
    # Steps
    steps: List[StepMetrics] = field(default_factory=list)
    total_steps: int = 0
    failed_steps: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'metadata': {
                'script_name': self.script_name,
                'entity_type': self.entity_type,
                'day': self.day,
                'timestamp': self.timestamp,
            },
            'summary': {
                'total_duration_sec': round(self.total_duration_sec, 4),
                'total_cpu_time_sec': round(self.total_cpu_time_sec, 4),
                'avg_cpu_percent': round(self.avg_cpu_percent, 2),
                'peak_memory_mb': round(self.peak_memory_mb, 2),
                'memory_delta_mb': round(self.memory_delta_mb, 2),
                'total_io_read_mb': round(self.total_io_read_mb, 2),
                'total_io_write_mb': round(self.total_io_write_mb, 2),
                'heap_used_start_mb': round(self.heap_used_start_mb, 2),
                'heap_used_end_mb': round(self.heap_used_end_mb, 2),
                'heap_used_peak_mb': round(self.heap_used_peak_mb, 2),
                'heap_used_delta_mb': round(self.heap_used_delta_mb, 2),
                'total_steps': self.total_steps,
                'failed_steps': self.failed_steps,
            },
            'steps': [s.to_dict() for s in self.steps],
        }
    
    def print_summary(self):
        """Print a formatted summary."""
        print("\n" + "=" * 80)
        print(f"PROFILER REPORT: {self.script_name}")
        if self.entity_type:
            print(f"Entity Type: {self.entity_type}, Day: {self.day}")
        print("=" * 80)
        print(f"Total Duration: {format_duration(self.total_duration_sec)}")
        print(f"Total CPU Time: {self.total_cpu_time_sec:.2f} sec")
        print(f"Avg CPU %:      {self.avg_cpu_percent:.1f}%")
        print(f"Peak Memory:    {self.peak_memory_mb:.1f} MB")
        print(f"Memory Delta:   {self.memory_delta_mb:+.1f} MB")
        print(f"I/O Read:       {self.total_io_read_mb:.1f} MB")
        print(f"I/O Write:      {self.total_io_write_mb:.1f} MB")
        
        if self.heap_used_start_mb > 0:
            print(f"\nNeo4j Heap:")
            print(f"  Start:        {self.heap_used_start_mb:.1f} MB")
            print(f"  End:          {self.heap_used_end_mb:.1f} MB")
            print(f"  Peak:         {self.heap_used_peak_mb:.1f} MB")
            print(f"  Delta:        {self.heap_used_delta_mb:+.1f} MB")
        
        print("\n" + "-" * 80)
        print(f"{'Step':<35} {'Time':>8} {'CPU%':>8} {'Mem Δ':>10} {'Status':>10}")
        print("-" * 80)
        
        for step in self.steps:
            status = "✓" if step.success else "✗"
            print(f"{step.step_name:<35} "
                  f"{step.duration_sec:>8.2f} "
                  f"{step.cpu.cpu_percent_avg:>8.1f} "
                  f"{step.memory.memory_rss_delta_mb:>+10.1f} "
                  f"{status:>10}")
            if step.error:
                print(f"    Error: {step.error}")
        
        print("=" * 80 + "\n")


# =============================================================================
# PROFILER PROTOCOL (for dependency injection)
# =============================================================================

class ProfilerProtocol(Protocol):
    """Protocol defining the profiler interface."""
    
    def start_step(self, step_name: str) -> None:
        """Start profiling a step."""
        ...
    
    def end_step(self, success: bool = True, error: Optional[str] = None) -> None:
        """End profiling the current step."""
        ...
    
    def get_report(self) -> ProfilerReport:
        """Generate a profiler report."""
        ...
