"""
System Profiler Module

Tracks CPU, memory, and I/O metrics using psutil.
Provides both instant measurements and sampled tracking.
"""

import time
import threading
import logging
from typing import Dict, List, Optional, Tuple

from .base import (
    CPUMetrics, MemoryMetrics, IOMetrics,
    bytes_to_mb
)

# Try to import psutil for system metrics
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    logging.warning("psutil not available - install with: pip install psutil")


class SystemProfiler:
    """
    Profiles system resources (CPU, memory, I/O) during operations.
    
    Features:
    - CPU time tracking (user/system)
    - CPU utilization sampling
    - Memory RSS/VMS tracking with peak detection
    - I/O read/write tracking
    - Background sampling thread for accurate averages
    """
    
    def __init__(self, sampling_interval: float = 0.1):
        """
        Initialize system profiler.
        
        Args:
            sampling_interval: Interval for background sampling (seconds)
        """
        self.sampling_interval = sampling_interval
        
        if PSUTIL_AVAILABLE:
            self._process = psutil.Process()
            # Prime CPU measurement to avoid initial 0.0
            try:
                self._process.cpu_percent(interval=None)
            except Exception:
                pass
        else:
            self._process = None
        
        # Sampling state
        self._cpu_samples: List[float] = []
        self._memory_samples: List[float] = []
        self._stop_event: Optional[threading.Event] = None
        self._sampler_thread: Optional[threading.Thread] = None
        
        # Start state (for delta calculations)
        self._start_cpu_times = None
        self._start_io = None
        self._start_memory: Optional[Dict] = None
        
        logging.debug(f"SystemProfiler initialized (psutil: {PSUTIL_AVAILABLE})")
    
    @property
    def available(self) -> bool:
        """Check if system profiling is available."""
        return PSUTIL_AVAILABLE and self._process is not None
    
    # =========================================================================
    # INSTANT MEASUREMENTS
    # =========================================================================
    
    def get_memory_mb(self) -> float:
        """Get current memory RSS in MB."""
        if not self.available:
            return 0.0
        try:
            return bytes_to_mb(self._process.memory_info().rss)
        except Exception:
            return 0.0
    
    def get_memory_info(self) -> Dict[str, float]:
        """Get detailed memory information."""
        if not self.available:
            return {'rss': 0.0, 'vms': 0.0, 'percent': 0.0}
        try:
            mem = self._process.memory_info()
            return {
                'rss': bytes_to_mb(mem.rss),
                'vms': bytes_to_mb(mem.vms),
                'percent': self._process.memory_percent(),
            }
        except Exception:
            return {'rss': 0.0, 'vms': 0.0, 'percent': 0.0}
    
    def get_cpu_times(self) -> Dict[str, float]:
        """Get CPU times (user/system)."""
        if not self.available:
            return {'user': 0.0, 'system': 0.0}
        try:
            times = self._process.cpu_times()
            return {
                'user': times.user,
                'system': times.system,
            }
        except Exception:
            return {'user': 0.0, 'system': 0.0}
    
    def get_io_counters(self) -> Dict[str, int]:
        """Get I/O counters."""
        if not self.available:
            return {'read_bytes': 0, 'write_bytes': 0, 'read_count': 0, 'write_count': 0}
        try:
            io = self._process.io_counters()
            return {
                'read_bytes': io.read_bytes,
                'write_bytes': io.write_bytes,
                'read_count': io.read_count,
                'write_count': io.write_count,
            }
        except (psutil.AccessDenied, AttributeError, ValueError):
            # ValueError can occur with unusual /proc/io formats (e.g., containers)
            return {'read_bytes': 0, 'write_bytes': 0, 'read_count': 0, 'write_count': 0}
    
    # =========================================================================
    # OPERATION TRACKING
    # =========================================================================
    
    def start_tracking(self) -> None:
        """Start tracking an operation. Captures baseline metrics."""
        if not self.available:
            return
        
        # Reset samples
        self._cpu_samples = []
        self._memory_samples = []
        
        # Capture start state
        try:
            self._start_cpu_times = self._process.cpu_times()
        except Exception:
            self._start_cpu_times = None
        
        try:
            self._start_io = self._process.io_counters()
        except (psutil.AccessDenied, AttributeError, ValueError):
            # ValueError can occur with unusual /proc/io formats (e.g., containers)
            self._start_io = None
        
        mem_info = self.get_memory_info()
        self._start_memory = {
            'rss': mem_info['rss'],
            'vms': mem_info['vms'],
        }
        
        # Initial samples
        self._memory_samples.append(mem_info['rss'])
        try:
            self._cpu_samples.append(self._process.cpu_percent(interval=None))
        except Exception:
            pass
        
        logging.debug("System tracking started")
    
    def sample(self) -> None:
        """Take a sample of current metrics. Call periodically for accuracy."""
        if not self.available:
            return
        try:
            self._cpu_samples.append(self._process.cpu_percent(interval=None))
            self._memory_samples.append(self.get_memory_mb())
        except Exception:
            pass
    
    def stop_tracking(self) -> Tuple[CPUMetrics, MemoryMetrics, IOMetrics]:
        """
        Stop tracking and return computed metrics.
        
        Returns:
            Tuple of (CPUMetrics, MemoryMetrics, IOMetrics)
        """
        cpu = CPUMetrics()
        memory = MemoryMetrics()
        io = IOMetrics()
        
        if not self.available:
            return cpu, memory, io
        
        # Take final samples
        try:
            self._cpu_samples.append(self._process.cpu_percent(interval=None))
        except Exception:
            pass
        
        end_memory = self.get_memory_info()
        self._memory_samples.append(end_memory['rss'])
        
        # === CPU METRICS ===
        if self._start_cpu_times:
            try:
                end_cpu_times = self._process.cpu_times()
                cpu.cpu_time_user_sec = end_cpu_times.user - self._start_cpu_times.user
                cpu.cpu_time_system_sec = end_cpu_times.system - self._start_cpu_times.system
                cpu.cpu_time_total_sec = cpu.cpu_time_user_sec + cpu.cpu_time_system_sec
            except Exception:
                pass
        
        if self._cpu_samples:
            cpu.cpu_percent_avg = sum(self._cpu_samples) / len(self._cpu_samples)
            cpu.cpu_percent_max = max(self._cpu_samples)
            cpu.cpu_percent_min = min(self._cpu_samples)
            cpu.num_samples = len(self._cpu_samples)
        
        # === MEMORY METRICS ===
        if self._start_memory:
            memory.memory_rss_start_mb = self._start_memory['rss']
            memory.memory_vms_start_mb = self._start_memory['vms']
        
        memory.memory_rss_end_mb = end_memory['rss']
        memory.memory_vms_end_mb = end_memory['vms']
        memory.memory_percent = end_memory['percent']
        memory.memory_rss_delta_mb = memory.memory_rss_end_mb - memory.memory_rss_start_mb
        
        if self._memory_samples:
            memory.memory_rss_peak_mb = max(self._memory_samples)
        else:
            memory.memory_rss_peak_mb = max(memory.memory_rss_start_mb, memory.memory_rss_end_mb)
        
        # === I/O METRICS ===
        if self._start_io:
            try:
                end_io = self._process.io_counters()
                io.io_read_bytes = end_io.read_bytes - self._start_io.read_bytes
                io.io_write_bytes = end_io.write_bytes - self._start_io.write_bytes
                io.io_read_mb = bytes_to_mb(io.io_read_bytes)
                io.io_write_mb = bytes_to_mb(io.io_write_bytes)
                io.io_read_count = end_io.read_count - self._start_io.read_count
                io.io_write_count = end_io.write_count - self._start_io.write_count
            except (psutil.AccessDenied, AttributeError, ValueError):
                # ValueError can occur with unusual /proc/io formats (e.g., containers)
                pass
        
        logging.debug(f"System tracking stopped: CPU={cpu.cpu_time_total_sec:.2f}s, "
                     f"Mem={memory.memory_rss_delta_mb:+.1f}MB")
        
        return cpu, memory, io
    
    # =========================================================================
    # BACKGROUND SAMPLING
    # =========================================================================
    
    def start_background_sampling(self) -> None:
        """Start background sampling thread for accurate averages."""
        if not self.available:
            return
        
        if self._sampler_thread and self._sampler_thread.is_alive():
            logging.warning("Background sampling already running")
            return
        
        self._stop_event = threading.Event()
        self._sampler_thread = threading.Thread(
            target=self._sample_loop,
            args=(self._stop_event,),
            daemon=True
        )
        self._sampler_thread.start()
        logging.debug("Background sampling started")
    
    def stop_background_sampling(self) -> None:
        """Stop background sampling thread."""
        if self._stop_event:
            self._stop_event.set()
        if self._sampler_thread:
            self._sampler_thread.join(timeout=max(1.0, self.sampling_interval * 5))
        logging.debug("Background sampling stopped")
    
    def _sample_loop(self, stop_event: threading.Event) -> None:
        """Background sampling loop."""
        while not stop_event.is_set():
            self.sample()
            stop_event.wait(self.sampling_interval)
    
    # =========================================================================
    # OVERALL PEAK TRACKING
    # =========================================================================
    
    def get_overall_peak_memory_mb(self) -> float:
        """Get the peak memory observed across all samples."""
        if self._memory_samples:
            return max(self._memory_samples)
        return self.get_memory_mb()


# =============================================================================
# CONVENIENCE CONTEXT MANAGER
# =============================================================================

class SystemProfileContext:
    """
    Context manager for system profiling.
    
    Usage:
        profiler = SystemProfiler()
        
        with SystemProfileContext(profiler) as ctx:
            # ... do work ...
            ctx.sample()  # Optional intermediate samples
        
        cpu, memory, io = ctx.metrics
    """
    
    def __init__(self, profiler: SystemProfiler):
        self.profiler = profiler
        self.metrics: Optional[Tuple[CPUMetrics, MemoryMetrics, IOMetrics]] = None
    
    def __enter__(self):
        self.profiler.start_tracking()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.metrics = self.profiler.stop_tracking()
        return False  # Don't suppress exceptions
    
    def sample(self) -> None:
        """Take an intermediate sample."""
        self.profiler.sample()
