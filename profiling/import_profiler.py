from datetime import datetime
import json
import logging
import os
import time
from numbers import Number
from typing import Any, Dict, Optional

import wandb
from .performance_profiler import ImporterProfiler


class ProfiledChicagoImporter:

    def _init_profiler(self, script_name: str, enable_wandb: bool = True):
        """Initialize profiler - call this in your __init__"""
        self.profiler = ImporterProfiler(script_name)
        self.enable_wandb = enable_wandb
        self.script_name = script_name

        # Entity-specific tracking
        self.entity_metrics = {
            "person_records_created": 0,
            "person_entities_created": 0,
            "resolution_matches": 0,
            "duplicate_records_found": 0,
            "similarity_relationships": 0,
            "clusters_created": 0,
        }

        if enable_wandb:
            wandb.init(
                project="chicago-person-entity-mlops",
                name=f"{script_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
                config={
                    "script": script_name,
                    "backend": getattr(self, "backend", "unknown"),
                    "batch_size": getattr(self, "batch_size", "default"),
                },
                tags=["chicago", "person-entities", "kg-construction"],
            )
            logging.info(f"W&B initialized: {wandb.run.name}")

    # ---------------------------------------------------------------------
    # Step tracking
    # ---------------------------------------------------------------------

    def _track_step_start(self, step_name: str):
        self.profiler.start_step(step_name)

    def _track_step_end(self, success: bool = True, error: Optional[str] = None):
        self.profiler.end_step(success=success, error=error)

    # ---------------------------------------------------------------------
    # Data ingestion tracking
    # ---------------------------------------------------------------------

    def _track_csv_load(self, file_path: str, record_count: int, source: str):
        if self.enable_wandb:
            wandb.log(
                {
                    f"data_ingestion/{source}/record_count": record_count,
                    f"data_ingestion/{source}/file": file_path,
                    "data_ingestion/timestamp": time.time(),
                }
            )
        logging.info(f"Loaded {record_count} records from {source}: {file_path}")

    # ---------------------------------------------------------------------
    # Entity tracking
    # ---------------------------------------------------------------------

    def _track_person_records(self, source: str, created: int, duplicates: int = 0):
        self.entity_metrics["person_records_created"] += created
        self.entity_metrics["duplicate_records_found"] += duplicates

        if self.enable_wandb:
            wandb.log(
                {
                    f"person_records/{source}/created": created,
                    f"person_records/{source}/duplicates": duplicates,
                    f"person_records/{source}/duplicate_rate": (
                        duplicates / created if created > 0 else 0
                    ),
                    "person_records/total": self.entity_metrics[
                        "person_records_created"
                    ],
                }
            )

    def _track_similarity_creation(self, relationships_created: int):
        self.entity_metrics["similarity_relationships"] = relationships_created

        if self.enable_wandb:
            wandb.log(
                {
                    "similarity/relationships_created": relationships_created,
                    "similarity/timestamp": time.time(),
                }
            )

    def _track_clustering(self, clusters_created: int, records_clustered: int):
        self.entity_metrics["clusters_created"] = clusters_created
        self.entity_metrics["person_entities_created"] = clusters_created
        self.entity_metrics["resolution_matches"] = records_clustered

        resolution_rate = (
            records_clustered / self.entity_metrics["person_records_created"]
            if self.entity_metrics["person_records_created"] > 0
            else 0
        )

        if self.enable_wandb:
            wandb.log(
                {
                    "clustering/clusters_created": clusters_created,
                    "clustering/records_clustered": records_clustered,
                    "clustering/resolution_rate": resolution_rate,
                    "clustering/avg_records_per_cluster": (
                        records_clustered / clusters_created
                        if clusters_created > 0
                        else 0
                    ),
                }
            )

    # ---------------------------------------------------------------------
    # Utilities
    # ---------------------------------------------------------------------

    @staticmethod
    def _num(value: Any, default: float = 0.0) -> float:
        """
        Normalize Neo4j nulls / unexpected values into safe numerics.
        Cypher aggregates (avg/max) return null when no rows exist.
        """
        if value is None:
            return default
        if isinstance(value, Number):
            return float(value)
        try:
            return float(value)
        except Exception:
            return default

    # ---------------------------------------------------------------------
    # Graph quality analysis
    # ---------------------------------------------------------------------

    def _analyze_graph_quality(self) -> Dict[str, Any]:
        with self._driver.session(database=self._database) as session:

            cluster_stats_query = """
            MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
            WITH p, count(pr) as record_count
            RETURN
                count(p) as total_entities,
                coalesce(avg(record_count), 0.0) as avg_records_per_entity,
                coalesce(max(record_count), 0) as max_records_per_entity,
                coalesce(sum(record_count), 0) as total_resolved_records
            """
            cluster_result = session.run(cluster_stats_query).single()

            orphan_query = """
            MATCH (pr:PersonRecord)
            WHERE NOT (pr)-[:RECORD_RESOLVED_TO]->(:Person)
            RETURN count(pr) as orphaned_records
            """
            orphan_result = session.run(orphan_query).single()

            name_query = """
            MATCH (p:Person)
            WHERE p.fullNames IS NOT NULL
            RETURN
                count(p) as entities_with_names,
                coalesce(avg(size(p.fullNames)), 0.0) as avg_name_variants
            """
            name_result = session.run(name_query).single()

            quality = {
                "total_entities": int(
                    (cluster_result and cluster_result["total_entities"]) or 0
                ),
                "avg_records_per_entity": self._num(
                    cluster_result["avg_records_per_entity"]
                    if cluster_result
                    else None
                ),
                "max_records_per_entity": int(
                    self._num(
                        cluster_result["max_records_per_entity"]
                        if cluster_result
                        else None
                    )
                ),
                "total_resolved_records": int(
                    self._num(
                        cluster_result["total_resolved_records"]
                        if cluster_result
                        else None
                    )
                ),
                "orphaned_records": int(
                    (orphan_result and orphan_result["orphaned_records"]) or 0
                ),
                "avg_name_variants": self._num(
                    name_result["avg_name_variants"] if name_result else None
                ),
            }

            if self.enable_wandb:
                wandb.log(
                    {
                        "graph_quality/total_entities": quality["total_entities"],
                        "graph_quality/avg_records_per_entity": quality[
                            "avg_records_per_entity"
                        ],
                        "graph_quality/orphaned_records": quality[
                            "orphaned_records"
                        ],
                        "graph_quality/resolution_completeness": (
                            1.0
                            - (
                                quality["orphaned_records"]
                                / self.entity_metrics["person_records_created"]
                            )
                            if self.entity_metrics["person_records_created"] > 0
                            else 0
                        ),
                    }
                )

            return quality

    # ---------------------------------------------------------------------
    # Finalization
    # ---------------------------------------------------------------------

    def _finalize_profiling(self):
        report = self.profiler.get_report()

        try:
            quality = self._analyze_graph_quality()
        except Exception as e:
            logging.warning(f"Could not analyze graph quality: {e}")
            quality = {}

        # Generate timestamp for report filename
        timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        
        # Ensure reports directory exists
        os.makedirs("./reports", exist_ok=True)
        
        report_path = f"./reports/report_{self.script_name}_{timestamp}.json"

        # Build consolidated report with all metrics
        consolidated_report = {
            "metadata": {
                "script_name": self.script_name,
                "timestamp": timestamp,
                "wandb_run_id": wandb.run.id if self.enable_wandb else None,
            },
            "performance": {
                "total_duration_sec": report.total_duration,
                "peak_memory_mb": report.total_memory_peak,
                "total_steps": len(report.steps),
                "failed_steps": sum(1 for s in report.steps if not s.success),
                "steps": [s.to_dict() for s in report.steps],
            },
            "entity_metrics": self.entity_metrics,
            "quality_metrics": quality,
        }

        # Save consolidated report locally
        with open(report_path, 'w') as f:
            json.dump(consolidated_report, f, indent=2, default=str)
        
        logging.info(f"Report saved to {report_path}")

        if self.enable_wandb:
            wandb.summary.update(
                {
                    # Performance
                    "total_duration_sec": report.total_duration,
                    "peak_memory_mb": report.total_memory_peak,
                    "total_steps": len(report.steps),
                    "failed_steps": sum(
                        1 for s in report.steps if not s.success
                    ),

                    # Entity metrics
                    "person_records_created": self.entity_metrics[
                        "person_records_created"
                    ],
                    "person_entities_created": self.entity_metrics[
                        "person_entities_created"
                    ],
                    "similarity_relationships": self.entity_metrics[
                        "similarity_relationships"
                    ],
                    "clusters_created": self.entity_metrics["clusters_created"],

                    # Quality metrics
                    **{f"quality_{k}": v for k, v in quality.items()},
                }
            )

            artifact = wandb.Artifact(
                name=f"profiling-report-{wandb.run.id}",
                type="report",
                description="Performance and quality profiling report",
            )

            artifact.add_file(report_path)
            wandb.log_artifact(artifact)
            wandb.finish()

        report.print_summary()

        if quality:
            print("\n" + "=" * 80)
            print("ENTITY QUALITY METRICS")
            print("=" * 80)
            print(
                f"PersonRecords created: {self.entity_metrics['person_records_created']}"
            )
            print(f"Person entities: {quality.get('total_entities', 0)}")
            print(
                f"Avg records per entity: "
                f"{self._num(quality.get('avg_records_per_entity')):.2f}"
            )
            print(f"Orphaned records: {quality.get('orphaned_records', 0)}")
            print("=" * 80 + "\n")
