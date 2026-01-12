from datetime import datetime
import json
import logging
import os
import time
from numbers import Number
from typing import Any, Dict, Optional

import wandb
from .performance_profiler import ImporterProfiler
from .neo4j_profiler import Neo4jProfiler


class ProfiledChicagoImporter:

    def _init_profiler(self, script_name: str, enable_wandb: bool = True):
        """Initialize profilers - call this in your __init__"""
        # Performance profiler (CPU, memory, step timing)
        self.profiler = ImporterProfiler(script_name)
        
        # Neo4j profiler (heap usage)
        self.neo4j_profiler = Neo4jProfiler(
            driver=self._driver,
            database=self._database,
            sampling_interval=1.0
        )
        self.neo4j_profiler.start_sampling()
        
        self.enable_wandb = enable_wandb
        self.script_name = script_name

        # Entity-specific tracking
        self.entity_metrics = {
            # Record metrics
            "person_records_created": 0,
            "person_records_processed": 0,
            "duplicate_records_found": 0,
            
            # Similarity metrics
            "similarity_relationships": 0,
            
            # WCC metrics
            "wcc_node_count": 0,
            "wcc_relationship_count": 0,
            "wcc_component_count": 0,
            
            # Cluster metrics
            "clusters_created": 0,
            "person_entities_created": 0,
            "resolution_matches": 0,
            "singleton_clusters": 0,
            "min_cluster_size": 0,
            "max_cluster_size": 0,
            "avg_cluster_size": 0.0,
            "median_cluster_size": 0.0,
            
            # Louvain metrics
            "louvain_node_count": 0,
            "louvain_relationship_count": 0,
            "louvain_communities": 0,
            "louvain_modularity": 0.0,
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
        self.neo4j_profiler.start_step(step_name)

    def _track_step_end(self, success: bool = True, error: Optional[str] = None):
        self.profiler.end_step(success=success, error=error)
        self.neo4j_profiler.end_step()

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
    # Record tracking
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
                    "person_records/total": self.entity_metrics["person_records_created"],
                }
            )

    def _track_records_processed(self, count: int):
        self.entity_metrics["person_records_processed"] = count

        if self.enable_wandb:
            wandb.log(
                {
                    "similarity/records_processed": count,
                    "similarity/timestamp": time.time(),
                }
            )
        logging.info(f"Processing {count} person records for similarity")

    # ---------------------------------------------------------------------
    # Similarity tracking
    # ---------------------------------------------------------------------

    def _track_similarity_relationships(self, count: int):
        self.entity_metrics["similarity_relationships"] = count

        if self.enable_wandb:
            wandb.log(
                {
                    "similarity/relationships_created": count,
                    "similarity/relationships_per_record": (
                        count / self.entity_metrics["person_records_processed"]
                        if self.entity_metrics["person_records_processed"] > 0 else 0
                    ),
                    "similarity/timestamp": time.time(),
                }
            )
        logging.info(f"Created {count} similarity relationships")

    def _count_similarity_relationships(self) -> int:
        query = """
        MATCH ()-[r:IS_SIMILAR_TO]->()
        RETURN count(r) as count
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query).single()
            return result["count"] if result else 0

    # ---------------------------------------------------------------------
    # WCC tracking
    # ---------------------------------------------------------------------

    def _track_wcc_projection(self, node_count: int, relationship_count: int):
        self.entity_metrics["wcc_node_count"] = node_count
        self.entity_metrics["wcc_relationship_count"] = relationship_count

        if self.enable_wandb:
            wandb.log(
                {
                    "wcc_projection/node_count": node_count,
                    "wcc_projection/relationship_count": relationship_count,
                    "wcc_projection/avg_degree": (
                        relationship_count / node_count if node_count > 0 else 0
                    ),
                    "wcc_projection/timestamp": time.time(),
                }
            )
        logging.info(f"WCC projection: {node_count} nodes, {relationship_count} relationships")

    def _track_wcc_results(self, component_count: int, nodes_written: int):
        self.entity_metrics["wcc_component_count"] = component_count
        self.entity_metrics["clusters_created"] = component_count
        self.entity_metrics["person_entities_created"] = component_count
        self.entity_metrics["resolution_matches"] = nodes_written

        resolution_rate = (
            nodes_written / self.entity_metrics["person_records_processed"]
            if self.entity_metrics["person_records_processed"] > 0 else 0
        )

        if self.enable_wandb:
            wandb.log(
                {
                    "wcc/component_count": component_count,
                    "wcc/nodes_written": nodes_written,
                    "wcc/resolution_rate": resolution_rate,
                    "wcc/avg_nodes_per_component": (
                        nodes_written / component_count if component_count > 0 else 0
                    ),
                    "wcc/timestamp": time.time(),
                }
            )
        logging.info(f"WCC results: {component_count} components, {nodes_written} nodes written")

    # ---------------------------------------------------------------------
    # Cluster distribution tracking
    # ---------------------------------------------------------------------

    def _track_cluster_distribution(self) -> Dict[str, Any]:
        query = """
        MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
        WITH p, count(pr) as size
        RETURN 
            min(size) as min_cluster_size,
            max(size) as max_cluster_size,
            avg(size) as avg_cluster_size,
            percentileCont(size, 0.5) as median_cluster_size,
            count(p) as total_clusters,
            sum(CASE WHEN size = 1 THEN 1 ELSE 0 END) as singleton_clusters
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query).single()
            
            if result:
                self.entity_metrics["min_cluster_size"] = self._num(result['min_cluster_size'])
                self.entity_metrics["max_cluster_size"] = self._num(result['max_cluster_size'])
                self.entity_metrics["avg_cluster_size"] = self._num(result['avg_cluster_size'])
                self.entity_metrics["median_cluster_size"] = self._num(result['median_cluster_size'])
                self.entity_metrics["singleton_clusters"] = int(self._num(result['singleton_clusters']))

                total_clusters = self._num(result['total_clusters'])
                singleton_rate = (
                    self.entity_metrics["singleton_clusters"] / total_clusters
                    if total_clusters > 0 else 0
                )

                if self.enable_wandb:
                    wandb.log(
                        {
                            "cluster_distribution/min_size": self.entity_metrics["min_cluster_size"],
                            "cluster_distribution/max_size": self.entity_metrics["max_cluster_size"],
                            "cluster_distribution/avg_size": self.entity_metrics["avg_cluster_size"],
                            "cluster_distribution/median_size": self.entity_metrics["median_cluster_size"],
                            "cluster_distribution/singleton_clusters": self.entity_metrics["singleton_clusters"],
                            "cluster_distribution/singleton_rate": singleton_rate,
                            "cluster_distribution/total_clusters": total_clusters,
                            "cluster_distribution/timestamp": time.time(),
                        }
                    )
                logging.info(
                    f"Cluster distribution: min={self.entity_metrics['min_cluster_size']}, "
                    f"max={self.entity_metrics['max_cluster_size']}, "
                    f"avg={self.entity_metrics['avg_cluster_size']:.2f}, "
                    f"singletons={self.entity_metrics['singleton_clusters']}"
                )
                return dict(result)
            
            return {}

    # ---------------------------------------------------------------------
    # Louvain tracking
    # ---------------------------------------------------------------------

    def _track_louvain_projection(self, node_count: int, relationship_count: int):
        self.entity_metrics["louvain_node_count"] = node_count
        self.entity_metrics["louvain_relationship_count"] = relationship_count

        if self.enable_wandb:
            wandb.log(
                {
                    "louvain_projection/node_count": node_count,
                    "louvain_projection/relationship_count": relationship_count,
                    "louvain_projection/timestamp": time.time(),
                }
            )
        logging.info(f"Louvain projection: {node_count} nodes, {relationship_count} relationships")

    def _track_louvain_results(self, community_count: int, modularity: float):
        self.entity_metrics["louvain_communities"] = community_count
        self.entity_metrics["louvain_modularity"] = modularity

        if self.enable_wandb:
            wandb.log(
                {
                    "louvain/community_count": community_count,
                    "louvain/modularity": modularity,
                    "louvain/avg_nodes_per_community": (
                        self.entity_metrics["louvain_node_count"] / community_count
                        if community_count > 0 else 0
                    ),
                    "louvain/timestamp": time.time(),
                }
            )
        logging.info(f"Louvain results: {community_count} communities, modularity={modularity:.4f}")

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
                        "graph_quality/avg_records_per_entity": quality["avg_records_per_entity"],
                        "graph_quality/orphaned_records": quality["orphaned_records"],
                        "graph_quality/resolution_completeness": (
                            1.0 - (
                                quality["orphaned_records"]
                                / self.entity_metrics["person_records_processed"]
                            )
                            if self.entity_metrics["person_records_processed"] > 0
                            else 0
                        ),
                    }
                )

            return quality

    # ---------------------------------------------------------------------
    # Finalization
    # ---------------------------------------------------------------------

    def _finalize_profiling(self):
        # Stop Neo4j sampling
        self.neo4j_profiler.stop_sampling()

        # Get reports from both profilers
        perf_report = self.profiler.get_report()
        neo4j_report = self.neo4j_profiler.get_report()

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
                "total_duration_sec": perf_report.total_duration,
                "peak_memory_mb": perf_report.total_memory_peak,
                "total_steps": len(perf_report.steps),
                "failed_steps": sum(1 for s in perf_report.steps if not s.success),
                "steps": [s.to_dict() for s in perf_report.steps],
            },
            "neo4j": neo4j_report.to_dict(),
            "entity_metrics": self.entity_metrics,
            "quality_metrics": quality,
        }

        # Save consolidated report locally
        with open(report_path, 'w') as f:
            json.dump(consolidated_report, f, indent=2, default=str)
        
        logging.info(f"Report saved to {report_path}")

        if self.enable_wandb:
            # Log Neo4j metrics to wandb
            neo4j_summary = neo4j_report.to_dict()["summary"]
            wandb.log(
                {
                    "neo4j/heap_max_mb": neo4j_summary["heap_max_mb"],
                    "neo4j/heap_used_initial_mb": neo4j_summary["heap_used_initial_mb"],
                    "neo4j/heap_used_final_mb": neo4j_summary["heap_used_final_mb"],
                    "neo4j/heap_used_peak_mb": neo4j_summary["heap_used_peak_mb"],
                    "neo4j/heap_used_delta_mb": neo4j_summary["heap_used_delta_mb"],
                }
            )

            wandb.summary.update(
                {
                    # Performance
                    "total_duration_sec": perf_report.total_duration,
                    "peak_memory_mb": perf_report.total_memory_peak,
                    "total_steps": len(perf_report.steps),
                    "failed_steps": sum(1 for s in perf_report.steps if not s.success),

                    # Neo4j
                    "neo4j_heap_max_mb": neo4j_summary["heap_max_mb"],
                    "neo4j_heap_used_peak_mb": neo4j_summary["heap_used_peak_mb"],
                    "neo4j_heap_used_delta_mb": neo4j_summary["heap_used_delta_mb"],

                    # Entity metrics
                    **{f"entity_{k}": v for k, v in self.entity_metrics.items()},

                    # Quality metrics
                    **{f"quality_{k}": v for k, v in quality.items()},
                }
            )

            artifact = wandb.Artifact(
                name=f"profiling-report-{wandb.run.id}",
                type="report",
                description="Performance, Neo4j, and quality profiling report",
            )

            artifact.add_file(report_path)
            wandb.log_artifact(artifact)
            wandb.finish()

        # Print summaries
        perf_report.print_summary()
        neo4j_report.print_summary()

        if quality:
            print("\n" + "=" * 80)
            print("ENTITY QUALITY METRICS")
            print("=" * 80)
            print(f"Records processed: {self.entity_metrics['person_records_processed']}")
            print(f"Similarity relationships: {self.entity_metrics['similarity_relationships']}")
            print(f"WCC components: {self.entity_metrics['wcc_component_count']}")
            print(f"Person entities: {quality.get('total_entities', 0)}")
            print(f"Avg records per entity: {self._num(quality.get('avg_records_per_entity')):.2f}")
            print(f"Orphaned records: {quality.get('orphaned_records', 0)}")
            print(f"Singleton clusters: {self.entity_metrics['singleton_clusters']}")
            print(f"Louvain communities: {self.entity_metrics['louvain_communities']}")
            print(f"Louvain modularity: {self.entity_metrics['louvain_modularity']:.4f}")
            print("=" * 80 + "\n")