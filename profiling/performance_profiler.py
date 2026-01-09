"""
Core Performance Profiler

Tracks execution time, CPU usage, and memory consumption for
knowledge graph construction pipelines.

Updates in this version:
- REAL CPU sampling during each step (not just start/end snapshots)
- REAL peak memory during each step (sampled peak)
- CPU measurement is primed to avoid the common "0.0 first reading" issue
- Report includes "Unprofiled time" (total_duration - sum(step durations))
- JSON optionally includes profiled/unprofiled durations
"""

import time
import psutil
import logging
import threading
from typing import Callable, Any, Dict, List, Optional
from dataclasses import dataclass, field
from functools import wraps
import json
from pathlib import Path


@dataclass
class StepMetrics:
    """Metrics for a single step execution."""
    step_name: str
    start_time: float
    end_time: float
    duration: float
    cpu_percent_start: float
    cpu_percent_end: float
    cpu_percent_avg: float
    memory_mb_start: float
    memory_mb_end: float
    memory_mb_delta: float
    memory_mb_peak: float
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "step_name": self.step_name,
            "duration_seconds": round(self.duration, 2),
            "cpu_percent_avg": round(self.cpu_percent_avg, 2),
            "cpu_percent_start": round(self.cpu_percent_start, 2),
            "cpu_percent_end": round(self.cpu_percent_end, 2),
            "memory_mb_start": round(self.memory_mb_start, 2),
            "memory_mb_end": round(self.memory_mb_end, 2),
            "memory_mb_delta": round(self.memory_mb_delta, 2),
            "memory_mb_peak": round(self.memory_mb_peak, 2),
            "success": self.success,
            "error": self.error,
        }


@dataclass
class ProfileReport:
    """Complete profiling report."""
    script_name: str
    total_duration: float
    steps: List[StepMetrics] = field(default_factory=list)
    total_memory_peak: float = 0.0

    def _profiled_time(self) -> float:
        return sum(step.duration for step in self.steps)

    def _unprofiled_time(self) -> float:
        return max(0.0, self.total_duration - self._profiled_time())

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to dictionary (includes profiled/unprofiled time)."""
        profiled = self._profiled_time()
        unprofiled = self._unprofiled_time()
        return {
            "script_name": self.script_name,
            "total_duration_seconds": round(self.total_duration, 2),
            "profiled_duration_seconds": round(profiled, 2),
            "unprofiled_duration_seconds": round(unprofiled, 2),
            "total_memory_peak_mb": round(self.total_memory_peak, 2),
            "steps": [step.to_dict() for step in self.steps],
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert report to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def print_summary(self):
        """Print a formatted summary of the profiling results."""
        print("\n" + "=" * 80)
        print(f"PERFORMANCE REPORT: {self.script_name}")
        print("=" * 80)
        print(f"Total Duration: {self.total_duration:.2f} seconds")
        print(f"Peak Memory Usage: {self.total_memory_peak:.2f} MB")

        print("\n" + "-" * 80)
        print(f"{'Step':<40} {'Time (s)':<12} {'CPU %':<10} {'Mem Δ (MB)':<12} {'Status':<10}")
        print("-" * 80)

        profiled_time = 0.0
        for step in self.steps:
            profiled_time += step.duration
            status = "✓ SUCCESS" if step.success else "✗ FAILED"
            print(
                f"{step.step_name:<40} {step.duration:<12.2f} {step.cpu_percent_avg:<10.2f} "
                f"{step.memory_mb_delta:<12.2f} {status:<10}"
            )
            if step.error:
                print(f"  Error: {step.error}")

        unprofiled = max(0.0, self.total_duration - profiled_time)
        print(
            f"{'Unprofiled time':<40} {unprofiled:<12.2f} {0.0:<10.2f} "
            f"{0.0:<12.2f} {'—':<10}"
        )

        print("=" * 80 + "\n")


class ImporterProfiler:
    """
    Flexible profiler for monitoring performance of importer scripts.

    Improvements vs the original:
    - Samples CPU% repeatedly during each step, so avg is meaningful
    - Samples RSS repeatedly, so memory peak is meaningful
    - Primes cpu_percent to avoid initial 0.0 artifact
    """

    def __init__(self, script_name: str, sampling_interval: float = 0.1):
        """
        Initialize profiler.

        Args:
            script_name: Name of the script being profiled
            sampling_interval: Interval for CPU/memory sampling (seconds)
        """
        self.script_name = script_name
        self.sampling_interval = sampling_interval
        self.process = psutil.Process()

        self.steps: List[StepMetrics] = []
        self.script_start_time = time.time()

        # overall (true sampled) peak RSS
        self.overall_memory_peak = self._get_memory_mb()

        # current step state
        self.current_step_name: Optional[str] = None
        self.current_step_start: Optional[float] = None
        self.start_memory: float = 0.0

        # sampling state (per step)
        self._cpu_samples: List[float] = []
        self._mem_samples: List[float] = []
        self._stop_event: Optional[threading.Event] = None
        self._sampler_thread: Optional[threading.Thread] = None

        # PRIME CPU measurement to avoid first-call 0.0 behavior
        try:
            self.process.cpu_percent(interval=None)
        except Exception:
            pass

        logging.info(f"Profiler initialized for: {script_name}")

    def _get_memory_mb(self) -> float:
        """Get current memory usage in MB."""
        return self.process.memory_info().rss / 1024 / 1024

    def _sample_loop(self, stop_event: threading.Event) -> None:
        """
        Collect CPU and memory samples until stop_event is set.

        Note: cpu_percent(interval=None) returns usage since last call,
        so we call it at a fixed cadence (sampling_interval).
        """
        while not stop_event.is_set():
            try:
                cpu = self.process.cpu_percent(interval=None)
                mem = self._get_memory_mb()
            except Exception:
                cpu, mem = 0.0, 0.0

            self._cpu_samples.append(cpu)
            self._mem_samples.append(mem)
            self.overall_memory_peak = max(self.overall_memory_peak, mem)

            stop_event.wait(self.sampling_interval)

    def start_step(self, step_name: str) -> None:
        """Start profiling a step."""
        if self.current_step_name:
            logging.warning(
                f"Step '{self.current_step_name}' was not ended before starting '{step_name}'"
            )
            self.end_step(success=False, error="Previous step not ended cleanly")

        self.current_step_name = step_name
        self.current_step_start = time.time()

        # reset samples
        self._cpu_samples = []
        self._mem_samples = []

        # baseline memory
        self.start_memory = self._get_memory_mb()

        # prime CPU right at the start of the step
        try:
            self.process.cpu_percent(interval=None)
        except Exception:
            pass

        # start sampling thread
        self._stop_event = threading.Event()
        self._sampler_thread = threading.Thread(
            target=self._sample_loop, args=(self._stop_event,), daemon=True
        )
        self._sampler_thread.start()

        logging.info(f"Started profiling step: {step_name}")

    def end_step(self, success: bool = True, error: Optional[str] = None) -> None:
        """End profiling the current step."""
        if not self.current_step_name:
            logging.warning("No step is currently being profiled")
            return

        # stop sampling
        if self._stop_event is not None:
            self._stop_event.set()
        if self._sampler_thread is not None:
            self._sampler_thread.join(timeout=max(1.0, self.sampling_interval * 5))

        end_time = time.time()
        end_memory = self._get_memory_mb()
        self.overall_memory_peak = max(self.overall_memory_peak, end_memory)

        start_time = self.current_step_start or end_time
        duration = end_time - start_time
        memory_delta = end_memory - self.start_memory

        # CPU stats from samples
        if self._cpu_samples:
            cpu_start = self._cpu_samples[0]
            cpu_end = self._cpu_samples[-1]
            cpu_avg = sum(self._cpu_samples) / len(self._cpu_samples)
        else:
            cpu_start = cpu_end = cpu_avg = 0.0

        # true peak memory during step
        if self._mem_samples:
            mem_peak = max(self._mem_samples)
        else:
            mem_peak = max(self.start_memory, end_memory)

        metrics = StepMetrics(
            step_name=self.current_step_name,
            start_time=start_time,
            end_time=end_time,
            duration=duration,
            cpu_percent_start=cpu_start,
            cpu_percent_end=cpu_end,
            cpu_percent_avg=cpu_avg,
            memory_mb_start=self.start_memory,
            memory_mb_end=end_memory,
            memory_mb_delta=memory_delta,
            memory_mb_peak=mem_peak,
            success=success,
            error=error,
        )

        self.steps.append(metrics)

        logging.info(
            f"Completed step: {self.current_step_name} "
            f"(Duration: {duration:.2f}s, CPU avg: {cpu_avg:.2f}%, "
            f"Memory Δ: {memory_delta:.2f}MB, Peak: {mem_peak:.2f}MB)"
        )

        # clear step state
        self.current_step_name = None
        self.current_step_start = None
        self._stop_event = None
        self._sampler_thread = None

    def profile_step(self, step_name: str):
        """
        Decorator for profiling a method or function.
        """
        def decorator(func: Callable) -> Callable:
            @wraps(func)
            def wrapper(*args, **kwargs):
                self.start_step(step_name)
                try:
                    result = func(*args, **kwargs)
                    self.end_step(success=True)
                    return result
                except Exception as e:
                    self.end_step(success=False, error=str(e))
                    raise
            return wrapper
        return decorator

    def profile_context(self, step_name: str):
        """
        Context manager for profiling a code block.
        """
        return StepProfileContext(self, step_name)

    def get_report(self) -> ProfileReport:
        """Generate a complete profiling report."""
        total_duration = time.time() - self.script_start_time
        return ProfileReport(
            script_name=self.script_name,
            total_duration=total_duration,
            steps=self.steps.copy(),
            total_memory_peak=self.overall_memory_peak,
        )

    def save_report(self, filepath: str) -> None:
        """Save report to JSON file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        report = self.get_report()
        with open(filepath, "w") as f:
            f.write(report.to_json())
        logging.info(f"Report saved to: {filepath}")


class StepProfileContext:
    """Context manager for profiling steps."""

    def __init__(self, profiler: ImporterProfiler, step_name: str):
        self.profiler = profiler
        self.step_name = step_name

    def __enter__(self):
        self.profiler.start_step(self.step_name)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        success = exc_type is None
        error = str(exc_val) if exc_val else None
        self.profiler.end_step(success=success, error=error)
        return False


# Standalone usage example
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    profiler = ImporterProfiler("ExampleScript", sampling_interval=0.1)

    # Example usage
    with profiler.profile_context("Load data"):
        time.sleep(0.5)

    profiler.start_step("Process data")
    time.sleep(0.3)
    profiler.end_step()

    report = profiler.get_report()
    report.print_summary()

    profiler.save_report("./reports/example_report.json")
