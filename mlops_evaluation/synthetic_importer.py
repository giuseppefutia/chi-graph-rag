"""
Integrated Synthetic Data Importer

It orchestrates batch_people.py and batch_orgs.py

Usage:
    from mlops_evaluation.synthetic_importer import create_standalone_importer
    
    importer = create_standalone_importer(database="synthetic")
    importer.connect(uri, user, password)
    
    # Import integrated synthetic data
    importer.import_integrated_data(
        person_file="data/synthetic_person_records.csv",
        org_file="data/synthetic_org_records.csv",
        batch_day=0
    )
"""

import logging
from typing import Dict, Any, Optional

logging.basicConfig(level=logging.INFO)

# Suppress Neo4j deprecation warnings
logging.getLogger('neo4j.notifications').setLevel(logging.ERROR)
logging.getLogger('neo4j').setLevel(logging.WARNING)


def synthetic_importer_factory(base_importer_cls, backend: str):
    """
    Factory to create SyntheticImporter using batch importers.
    
    Args:
        base_importer_cls: Your BaseImporter class (with batch_store, _driver, etc.)
        backend: Backend identifier (e.g., "neo4j")
        
    Returns:
        SyntheticImporter class
    """
    
    class SyntheticImporter(base_importer_cls):
        """
        Orchestrator for synthetic data import.
        
        Delegates to batch_people and batch_orgs for actual import work.
        Handles cross-entity relationships.
        """
        
        def __init__(self, database: str = "synthetic", use_louvain: bool = True):
            super().__init__()
            self.backend = backend
            self._database = database
            self.use_louvain = use_louvain
            
            # Will be initialized after connect()
            self._people_importer = None
            self._orgs_importer = None
            
            # Aggregated stats from both importers
            self.import_stats = {
                'person_records_imported': 0,
                'org_records_imported': 0,
                'person_similarity_relationships': 0,
                'org_similarity_relationships': 0,
                'person_clusters_created': 0,
                'org_clusters_created': 0,
                'cross_entity_links': 0,
                'person_affected_records': 0,
                'org_affected_records': 0,
            }
        
        def connect(self, uri: str, user: str, password: str):
            """Connect to Neo4j and initialize batch importers."""
            super().connect(uri, user, password)
            self._init_batch_importers()
            logging.info(f"SyntheticImporter connected to {uri}, database={self._database}")
        
        def _init_batch_importers(self):
            """Initialize batch importers with shared driver."""
            if self._driver is None:
                raise RuntimeError("Driver not set. Call connect() or set _driver first.")
            
            # Import batch importer factories from factory_profiled folder (at project root)
            from factory_profiled.batch_people import chi_batch_people_importer_factory_profiled
            from factory_profiled.batch_orgs import chi_batch_orgs_importer_factory_profiled
            
            # Create batch importer classes using same base
            BatchPeopleImporter = chi_batch_people_importer_factory_profiled(
                self.__class__.__bases__[0], self.backend
            )
            BatchOrgsImporter = chi_batch_orgs_importer_factory_profiled(
                self.__class__.__bases__[0], self.backend
            )
            
            # Initialize batch importers with shared connection
            self._people_importer = BatchPeopleImporter()
            self._people_importer._driver = self._driver
            self._people_importer._database = self._database
            self._people_importer.use_louvain = self.use_louvain
            
            # Set Neo4j driver on profiler for heap metrics and start sampling
            if hasattr(self._people_importer, 'profiler'):
                if hasattr(self._people_importer.profiler, 'set_neo4j_driver'):
                    self._people_importer.profiler.set_neo4j_driver(self._driver, self._database)
                if hasattr(self._people_importer.profiler, 'start_neo4j_sampling'):
                    self._people_importer.profiler.start_neo4j_sampling()
            
            self._orgs_importer = BatchOrgsImporter()
            self._orgs_importer._driver = self._driver
            self._orgs_importer._database = self._database
            self._orgs_importer.use_louvain = self.use_louvain
            
            # Set Neo4j driver on profiler for heap metrics and start sampling
            if hasattr(self._orgs_importer, 'profiler'):
                if hasattr(self._orgs_importer.profiler, 'set_neo4j_driver'):
                    self._orgs_importer.profiler.set_neo4j_driver(self._driver, self._database)
                if hasattr(self._orgs_importer.profiler, 'start_neo4j_sampling'):
                    self._orgs_importer.profiler.start_neo4j_sampling()
            
            logging.info(f"Batch importers initialized (louvain={self.use_louvain})")
        
        # =====================================================================
        # PROFILER HELPER METHODS
        # =====================================================================
        
        def _safe_track_step_start(self, step_name: str):
            """Safely call _track_step_start if available (from ProfiledImporterMixin)."""
            if hasattr(self, '_track_step_start'):
                try:
                    self._track_step_start(step_name)
                except Exception:
                    pass
        
        def _safe_track_step_end(self, success: bool = True, error: Optional[str] = None):
            """Safely call _track_step_end if available (from ProfiledImporterMixin)."""
            if hasattr(self, '_track_step_end'):
                try:
                    self._track_step_end(success=success, error=error)
                except Exception:
                    pass
        
        # =====================================================================
        # INTEGRATED IMPORT (Main Entry Point)
        # =====================================================================
        
        def import_integrated_data(
            self,
            person_file: str,
            org_file: Optional[str] = None,
            batch_day: Optional[int] = None
        ) -> Dict[str, int]:
            """
            Import integrated synthetic data using batch importers.
            
            Args:
                person_file: Path to person records CSV
                org_file: Path to org records CSV (optional)
                batch_day: Day to import (None for all, 0 for initial, N for incremental)
            
            Returns:
                Aggregated import statistics
            """
            # Determine mode based on batch_day
            mode = "initial" if batch_day == 0 or batch_day is None else "incremental"
            day_str = "ALL" if batch_day is None else str(batch_day)
            
            logging.info(f"\n{'=' * 60}")
            logging.info(f"INTEGRATED IMPORT - Day {day_str} ({mode})")
            logging.info(f"{'=' * 60}")
            
            # Reset stats
            self.import_stats = {k: 0 for k in self.import_stats}
            
            # === IMPORT ORGANIZATIONS ===
            if org_file:
                logging.info(f"\n--- Importing Organizations (Day {day_str}) ---")
                self._safe_track_step_start("import_org_records")
                try:
                    self._orgs_importer.import_data(
                        filepath=org_file,
                        mode=mode,
                        source="SYNTHETIC",
                        batch_day=batch_day
                    )
                    org_stats = self._orgs_importer.get_import_stats()
                    self.import_stats['org_records_imported'] = org_stats.get('org_records_imported', 0)
                    self.import_stats['org_similarity_relationships'] = org_stats.get('org_similarity_relationships', 0)
                    self.import_stats['org_clusters_created'] = org_stats.get('org_clusters_created', 0)
                    self.import_stats['org_affected_records'] = org_stats.get('affected_records', 0)
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.error(f"Organization import failed: {e}")
                    raise
            
            # === IMPORT PERSONS ===
            logging.info(f"\n--- Importing Persons (Day {day_str}) ---")
            self._safe_track_step_start("import_person_records")
            try:
                self._people_importer.import_data(
                    filepath=person_file,
                    mode=mode,
                    source="SYNTHETIC",
                    batch_day=batch_day
                )
                person_stats = self._people_importer.get_import_stats()
                self.import_stats['person_records_imported'] = person_stats.get('person_records_imported', 0)
                self.import_stats['person_similarity_relationships'] = person_stats.get('person_similarity_relationships', 0)
                self.import_stats['person_clusters_created'] = person_stats.get('person_clusters_created', 0)
                self.import_stats['person_affected_records'] = person_stats.get('affected_records', 0)
                self._safe_track_step_end(success=True)
            except Exception as e:
                self._safe_track_step_end(success=False, error=str(e))
                logging.error(f"Person import failed: {e}")
                raise
            
            # === CROSS-ENTITY LINKS ===
            if org_file:
                logging.info(f"\n--- Creating Cross-Entity Links ---")
                self._safe_track_step_start("create_cross_entity_links")
                try:
                    links = self._create_cross_entity_links()
                    self.import_stats['cross_entity_links'] = links
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.warning(f"Cross-entity link creation failed: {e}")
            
            # === SUMMARY ===
            logging.info(f"\n{'=' * 60}")
            logging.info("IMPORT COMPLETE")
            logging.info(f"{'=' * 60}")
            for key, value in self.import_stats.items():
                if value > 0:
                    logging.info(f"  {key}: {value:,}")
            
            return self.import_stats
        
        # =====================================================================
        # CROSS-ENTITY RELATIONSHIPS
        # =====================================================================
        
        def _create_cross_entity_links(self) -> int:
            """
            Create relationships between Person and Organization entities.
            
            Links PersonRecords with employerId to their Organization.
            Uses trueEntityId matching since synthetic data has ground truth.
            """
            
            # Method 1: Direct link via employerId = org trueEntityId
            link_query = """
            MATCH (pr:PersonRecord)
            WHERE pr.employerId IS NOT NULL
            MATCH (o:Organization)
            WHERE o.trueEntityId = pr.employerId
            MATCH (pr)-[:RECORD_RESOLVED_TO]->(p:Person)
            
            MERGE (p)-[r:WORKS_FOR_ORG]->(o)
            
            RETURN count(r) as links
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(link_query).single()
                count = result['links'] if result else 0
            
            logging.info(f"  Created {count:,} Person->Organization links")
            return count
        
        # =====================================================================
        # PROFILER ACCESS (for experiment runner)
        # =====================================================================
        
        @property
        def profiler(self):
            """
            Return an aggregated profiler view for experiment_runner compatibility.
            
            Creates a wrapper that combines steps from both batch importers.
            """
            return self._get_aggregated_profiler()
        
        def _get_aggregated_profiler(self):
            """Create aggregated profiler from both batch importers."""
            
            class AggregatedProfiler:
                """Wrapper that aggregates profiler data from multiple importers."""
                
                def __init__(self, people_importer, orgs_importer):
                    self._people = people_importer
                    self._orgs = orgs_importer
                
                @property
                def _steps(self):
                    """Combine steps from both profilers."""
                    steps = []
                    
                    # Org steps first (they run first)
                    if self._orgs and hasattr(self._orgs, 'profiler') and self._orgs.profiler:
                        if hasattr(self._orgs.profiler, '_steps'):
                            for step in self._orgs.profiler._steps:
                                # Prefix step name if not already prefixed
                                if not step.step_name.startswith('org_'):
                                    step.step_name = f"org_{step.step_name}"
                                steps.append(step)
                    
                    # Person steps
                    if self._people and hasattr(self._people, 'profiler') and self._people.profiler:
                        if hasattr(self._people.profiler, '_steps'):
                            for step in self._people.profiler._steps:
                                # Prefix step name if not already prefixed
                                if not step.step_name.startswith('person_'):
                                    step.step_name = f"person_{step.step_name}"
                                steps.append(step)
                    
                    return steps
                
                @property 
                def steps(self):
                    """Alias for _steps."""
                    return self._steps
                
                def get_report(self):
                    """Generate aggregated report compatible with experiment_runner."""
                    try:
                        from .base import ProfilerReport
                    except ImportError:
                        from profilers.base import ProfilerReport
                    
                    all_steps = self._steps
                    
                    report = ProfilerReport(
                        script_name="SyntheticImporter_Aggregated",
                        entity_type="integrated",
                        steps=all_steps,
                        total_steps=len(all_steps),
                        failed_steps=sum(1 for s in all_steps if not s.success),
                    )
                    
                    # Calculate aggregates
                    if all_steps:
                        report.total_duration_sec = sum(s.duration_sec for s in all_steps)
                        report.total_cpu_time_sec = sum(s.cpu.cpu_time_total_sec for s in all_steps)
                        
                        total_weighted_cpu = sum(s.cpu.cpu_percent_avg * s.duration_sec for s in all_steps)
                        if report.total_duration_sec > 0:
                            report.avg_cpu_percent = total_weighted_cpu / report.total_duration_sec
                        
                        report.peak_memory_mb = max(s.memory.memory_rss_peak_mb for s in all_steps)
                        report.memory_delta_mb = sum(s.memory.memory_rss_delta_mb for s in all_steps)
                        
                        # Neo4j aggregates
                        neo4j_steps = [s for s in all_steps if s.neo4j.heap_used_start_mb > 0]
                        if neo4j_steps:
                            report.heap_used_start_mb = neo4j_steps[0].neo4j.heap_used_start_mb
                            report.heap_used_end_mb = neo4j_steps[-1].neo4j.heap_used_end_mb
                            report.heap_used_peak_mb = max(s.neo4j.heap_used_peak_mb for s in neo4j_steps)
                            report.heap_used_delta_mb = report.heap_used_end_mb - report.heap_used_start_mb
                    
                    return report
                
                def start_neo4j_sampling(self):
                    """Start sampling on both profilers."""
                    if self._orgs and hasattr(self._orgs, 'profiler') and self._orgs.profiler:
                        if hasattr(self._orgs.profiler, 'start_neo4j_sampling'):
                            self._orgs.profiler.start_neo4j_sampling()
                    if self._people and hasattr(self._people, 'profiler') and self._people.profiler:
                        if hasattr(self._people.profiler, 'start_neo4j_sampling'):
                            self._people.profiler.start_neo4j_sampling()
                
                def reset(self):
                    """Reset both profilers."""
                    if self._orgs and hasattr(self._orgs, 'profiler') and self._orgs.profiler:
                        if hasattr(self._orgs.profiler, 'reset'):
                            self._orgs.profiler.reset()
                    if self._people and hasattr(self._people, 'profiler') and self._people.profiler:
                        if hasattr(self._people.profiler, 'reset'):
                            self._people.profiler.reset()
            
            return AggregatedProfiler(self._people_importer, self._orgs_importer)
        
        def reset_profilers(self):
            """Reset profilers in both batch importers for a new day."""
            if self._orgs_importer and hasattr(self._orgs_importer, 'profiler'):
                if hasattr(self._orgs_importer.profiler, 'reset'):
                    self._orgs_importer.profiler.reset()
                # Reset Neo4j profiler snapshots if available
                if hasattr(self._orgs_importer.profiler, '_neo4j') and self._orgs_importer.profiler._neo4j:
                    self._orgs_importer.profiler._neo4j.snapshots = []
                    self._orgs_importer.profiler._neo4j.initial_snapshot = self._orgs_importer.profiler._neo4j._take_snapshot()
                # Also reset entity_metrics
                self._orgs_importer.entity_metrics = {k: 0 for k in self._orgs_importer.entity_metrics}
            
            if self._people_importer and hasattr(self._people_importer, 'profiler'):
                if hasattr(self._people_importer.profiler, 'reset'):
                    self._people_importer.profiler.reset()
                # Reset Neo4j profiler snapshots if available
                if hasattr(self._people_importer.profiler, '_neo4j') and self._people_importer.profiler._neo4j:
                    self._people_importer.profiler._neo4j.snapshots = []
                    self._people_importer.profiler._neo4j.initial_snapshot = self._people_importer.profiler._neo4j._take_snapshot()
                # Also reset entity_metrics
                self._people_importer.entity_metrics = {k: 0 for k in self._people_importer.entity_metrics}
            
            # Reset import_stats
            self.import_stats = {k: 0 for k in self.import_stats}
            
            logging.debug("Profilers and metrics reset for new day")
        
        @property
        def entity_metrics(self):
            """Return combined entity metrics from both importers."""
            metrics = {}
            if self._people_importer and hasattr(self._people_importer, 'entity_metrics'):
                metrics.update(self._people_importer.entity_metrics)
            if self._orgs_importer and hasattr(self._orgs_importer, 'entity_metrics'):
                # Prefix org metrics to avoid collision
                for k, v in self._orgs_importer.entity_metrics.items():
                    metrics[f'org_{k}'] = v
            return metrics
    
    return SyntheticImporter


# =============================================================================
# STANDALONE USAGE
# =============================================================================

class MinimalBaseImporter:
    """Minimal base importer for standalone usage."""
    
    def __init__(self):
        self._driver = None
        self._database = "neo4j"
        self.batch_size = 1000
    
    def connect(self, uri: str, user: str, password: str):
        from neo4j import GraphDatabase
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
    
    def close(self):
        if self._driver:
            self._driver.close()
    
    def batch_store(self, query: str, rows, size: int = None):
        """Execute batched writes."""
        batch = []
        total = 0
        
        with self._driver.session(database=self._database) as session:
            for row in rows:
                batch.append(row)
                if len(batch) >= self.batch_size:
                    session.run(query, batch=batch)
                    total += len(batch)
                    batch = []
            
            if batch:
                session.run(query, batch=batch)
                total += len(batch)
        
        return total


def create_standalone_importer(database: str = "synthetic", use_louvain: bool = True):
    """Create a standalone synthetic importer."""
    SyntheticImporter = synthetic_importer_factory(MinimalBaseImporter, "neo4j")
    return SyntheticImporter(database=database, use_louvain=use_louvain)


# =============================================================================
# CLI
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Synthetic Data Importer")
    parser.add_argument('--person-file', required=True, help="Path to person records CSV")
    parser.add_argument('--org-file', help="Path to org records CSV")
    parser.add_argument('--day', type=int, default=-1, help="Batch day (-1 for all)")
    parser.add_argument('--uri', default='bolt://localhost:7687')
    parser.add_argument('--user', default='neo4j')
    parser.add_argument('--password', required=True)
    parser.add_argument('--database', default='synthetic')
    parser.add_argument('--louvain', action='store_true', default=True)
    
    args = parser.parse_args()
    
    importer = create_standalone_importer(
        database=args.database, 
        use_louvain=args.louvain
    )
    importer.connect(args.uri, args.user, args.password)
    
    try:
        batch_day = None if args.day < 0 else args.day
        stats = importer.import_integrated_data(
            person_file=args.person_file,
            org_file=args.org_file,
            batch_day=batch_day
        )
        print(f"\nImport complete: {stats}")
    finally:
        importer.close()