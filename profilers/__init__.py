"""
Profilers Package

Consolidated profiling framework for knowledge graph MLOps pipelines.

Modules:
- base: Shared dataclasses and utilities
- system_profiler: CPU, memory, I/O tracking (psutil)
- neo4j_profiler: Neo4j heap and page cache tracking
- pipeline_profiler: Main orchestrator combining all profilers
- entity_tracking: Mixin class with entity-specific metrics and W&B integration

Quick Start (Standalone Mode):
    from profilers import PipelineProfiler, ProfilerOperationContext
    
    profiler = PipelineProfiler(
        script_name="my_script",
        neo4j_driver=driver,
        database="neo4j"
    )
    
    with ProfilerOperationContext(profiler, "import_data") as ctx:
        # ... do work ...
        ctx.sample()  # Optional intermediate samples
    
    snapshot = ctx.snapshot
    print(f"Duration: {snapshot.duration_sec:.2f}s")

Quick Start (Mixin Mode):
    from profilers import ProfiledImporterMixin
    
    class MyImporter(ProfiledImporterMixin, BaseImporter):
        def __init__(self):
            super().__init__()
            self._init_profiler(
                "MyImporter",
                enable_wandb=True,
                entity_type="person",
                tags=["my-tag"]
            )
        
        def import_data(self, filepath):
            self._track_step_start("Load data")
            try:
                # ... work ...
                self._track_csv_load(filepath, 1000, "my_source")
                self._track_step_end()
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._finalize_profiling()

Architecture:
    ┌─────────────────────────────────────────────────────────────────┐
    │                   entity_tracking.py                            │
    │                 (ProfiledImporterMixin)                         │
    │            [Entity metrics, W&B, Graph quality]                 │
    └──────────────────────────┬──────────────────────────────────────┘
                               │ uses
    ┌──────────────────────────▼──────────────────────────────────────┐
    │                  pipeline_profiler.py                           │
    │                  (PipelineProfiler)                             │
    │            [Main orchestrator, Step/Operation tracking]         │
    └──────────┬───────────────────────────────────┬──────────────────┘
               │ uses                              │ uses
    ┌──────────▼──────────────────┐  ┌─────────────▼─────────────────┐
    │   system_profiler.py        │  │   neo4j_profiler.py           │
    │   (SystemProfiler)          │  │   (Neo4jProfiler)             │
    │   [CPU, Memory, I/O]        │  │   [Heap, Page Cache]          │
    └──────────┬──────────────────┘  └─────────────┬─────────────────┘
               │ uses                              │ uses
    ┌──────────▼──────────────────────────────────▼──────────────────┐
    │                        base.py                                  │
    │   [CPUMetrics, MemoryMetrics, IOMetrics, Neo4jMetrics, etc.]   │
    └─────────────────────────────────────────────────────────────────┘
"""

# Base dataclasses and utilities
from .base import (
    # Utilities
    safe_numeric,
    bytes_to_mb,
    format_duration,
    
    # Metric dataclasses
    CPUMetrics,
    MemoryMetrics,
    IOMetrics,
    Neo4jMetrics,
    StepMetrics,
    OperationSnapshot,
    ProfilerReport,
    
    # Protocol for dependency injection
    ProfilerProtocol,
)

# System profiler (CPU, Memory, I/O)
from .system_profiler import (
    SystemProfiler,
    SystemProfileContext,
    PSUTIL_AVAILABLE,
)

# Neo4j profiler (Heap, Page Cache)
from .neo4j_profiler import (
    Neo4jProfiler,
    Neo4jSnapshot,
)

# Main pipeline profiler (orchestrator)
from .pipeline_profiler import (
    PipelineProfiler,
    ProfilerStepContext,
    ProfilerOperationContext,
)

# Entity tracking mixin (for import scripts)
from .entity_tracking import (
    ProfiledImporterMixin,
)


# Backward compatibility aliases
EnhancedProfiler = PipelineProfiler  # For experiment_runner_integrated.py
ProfilerContext = ProfilerOperationContext  # Legacy name


__all__ = [
    # Utilities
    'safe_numeric',
    'bytes_to_mb',
    'format_duration',
    
    # Metric dataclasses
    'CPUMetrics',
    'MemoryMetrics',
    'IOMetrics',
    'Neo4jMetrics',
    'StepMetrics',
    'OperationSnapshot',
    'ProfilerReport',
    'ProfilerProtocol',
    
    # System profiler
    'SystemProfiler',
    'SystemProfileContext',
    'PSUTIL_AVAILABLE',
    
    # Neo4j profiler
    'Neo4jProfiler',
    'Neo4jSnapshot',
    
    # Pipeline profiler (main)
    'PipelineProfiler',
    'ProfilerStepContext',
    'ProfilerOperationContext',
    
    # Entity tracking mixin
    'ProfiledImporterMixin',
    
    # Backward compatibility
    'EnhancedProfiler',
    'ProfilerContext',
]


__version__ = '2.0.0'
