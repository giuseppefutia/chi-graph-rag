from datetime import datetime
import json
import logging
import os
import time
from numbers import Number
from typing import Any, Dict, List, Optional

import wandb
from .performance_profiler import ImporterProfiler
from .neo4j_profiler import Neo4jProfiler


class ProfiledChicagoImporter:
    """
    Extended profiler supporting multiple entity types:
    - Person records (employees, owners)
    - Contract records
    - License records
    - Organization clustering
    - Department clustering
    """

    def _init_profiler(
        self,
        script_name: str,
        enable_wandb: bool = True,
        entity_type: str = "person",
        tags: Optional[List[str]] = None,
    ):
        """
        Initialize profilers - call this in your __init__
        
        Args:
            script_name: Name of the script being profiled
            enable_wandb: Whether to enable W&B logging
            entity_type: Type of entity being processed (person, contract, license, organization, department)
            tags: Additional W&B tags
        """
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
        self.entity_type = entity_type

        # Entity-specific tracking - extended for all entity types
        self.entity_metrics = {
            # Generic record metrics
            "records_created": 0,
            "records_processed": 0,
            "duplicate_records_found": 0,
            
            # Person-specific metrics (backward compatibility)
            "person_records_created": 0,
            "person_records_processed": 0,
            
            # Contract-specific metrics
            "contract_records_created": 0,
            "contracts_created": 0,
            "vendors_created": 0,
            "departments_linked": 0,
            
            # License-specific metrics
            "license_records_created": 0,
            "license_types_created": 0,
            "organizations_created": 0,
            
            # Similarity metrics
            "similarity_relationships": 0,
            
            # WCC metrics
            "wcc_node_count": 0,
            "wcc_relationship_count": 0,
            "wcc_component_count": 0,
            
            # Cluster metrics
            "clusters_created": 0,
            "person_entities_created": 0,
            "organization_groups_created": 0,
            "department_groups_created": 0,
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
            default_tags = ["chicago", f"{entity_type}-entities", "kg-construction"]
            if tags:
                default_tags.extend(tags)
            
            wandb.init(
                project="chicago-entity-mlops",
                name=f"{script_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
                config={
                    "script": script_name,
                    "entity_type": entity_type,
                    "backend": getattr(self, "backend", "unknown"),
                    "batch_size": getattr(self, "batch_size", "default"),
                },
                tags=default_tags,
            )
            logging.info(f"W&B initialized: {wandb.run.name}")

    # -------------------------------------------------------------------------
    # Step tracking
    # -------------------------------------------------------------------------

    def _track_step_start(self, step_name: str):
        self.profiler.start_step(step_name)
        self.neo4j_profiler.start_step(step_name)

    def _track_step_end(self, success: bool = True, error: Optional[str] = None):
        self.profiler.end_step(success=success, error=error)
        self.neo4j_profiler.end_step()

    # -------------------------------------------------------------------------
    # Data ingestion tracking
    # -------------------------------------------------------------------------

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

    # -------------------------------------------------------------------------
    # Generic record tracking
    # -------------------------------------------------------------------------

    def _track_records(
        self,
        entity_type: str,
        source: str,
        created: int,
        duplicates: int = 0
    ):
        """
        Generic record tracking for any entity type.
        
        Args:
            entity_type: Type of record (contract, license, organization, department, person)
            source: Data source identifier
            created: Number of records created
            duplicates: Number of duplicate records found
        """
        self.entity_metrics["records_created"] += created
        self.entity_metrics["records_processed"] += created
        self.entity_metrics["duplicate_records_found"] += duplicates
        
        # Also update entity-specific counters
        key = f"{entity_type}_records_created"
        if key in self.entity_metrics:
            self.entity_metrics[key] += created

        if self.enable_wandb:
            wandb.log(
                {
                    f"{entity_type}_records/{source}/created": created,
                    f"{entity_type}_records/{source}/duplicates": duplicates,
                    f"{entity_type}_records/{source}/duplicate_rate": (
                        duplicates / created if created > 0 else 0
                    ),
                    f"{entity_type}_records/total": self.entity_metrics["records_created"],
                }
            )
        logging.info(f"Tracked {created} {entity_type} records from {source}")

    # -------------------------------------------------------------------------
    # Person record tracking (backward compatibility)
    # -------------------------------------------------------------------------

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
        self.entity_metrics["records_processed"] = count

        if self.enable_wandb:
            wandb.log(
                {
                    "similarity/records_processed": count,
                    "similarity/timestamp": time.time(),
                }
            )
        logging.info(f"Processing {count} records for similarity")

    # -------------------------------------------------------------------------
    # Contract-specific tracking
    # -------------------------------------------------------------------------

    def _track_contract_records(self, source: str, created: int):
        """Track contract record creation."""
        self.entity_metrics["contract_records_created"] += created
        self.entity_metrics["records_created"] += created

        if self.enable_wandb:
            wandb.log(
                {
                    f"contract_records/{source}/created": created,
                    "contract_records/total": self.entity_metrics["contract_records_created"],
                }
            )
        logging.info(f"Created {created} contract records from {source}")

    def _track_contracts_and_vendors(self, contracts: int, vendors: int):
        """Track contract and vendor entity creation."""
        self.entity_metrics["contracts_created"] = contracts
        self.entity_metrics["vendors_created"] = vendors

        if self.enable_wandb:
            wandb.log(
                {
                    "contracts/total": contracts,
                    "vendors/total": vendors,
                    "contracts/timestamp": time.time(),
                }
            )
        logging.info(f"Created {contracts} contracts, {vendors} vendors")

    def _track_departments_linked(self, count: int):
        """Track departments linked to contracts."""
        self.entity_metrics["departments_linked"] = count

        if self.enable_wandb:
            wandb.log(
                {
                    "departments/linked_to_contracts": count,
                }
            )
        logging.info(f"Linked {count} departments to contracts")

    def _count_contracts_and_vendors(self) -> Dict[str, int]:
        """Count contracts and vendors in the graph."""
        query = """
        MATCH (c:Contract) WITH count(c) as contracts
        MATCH (o:Organization) WITH contracts, count(o) as vendors
        RETURN contracts, vendors
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query).single()
            return {
                "contracts": result["contracts"] if result else 0,
                "vendors": result["vendors"] if result else 0,
            }

    def _count_departments_with_contracts(self) -> int:
        """Count departments that have assigned contracts."""
        query = """
        MATCH (d:Department)-[:ASSIGNS_CONTRACT]->(:Contract)
        RETURN count(DISTINCT d) as count
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query).single()
            return result["count"] if result else 0

    # -------------------------------------------------------------------------
    # License-specific tracking
    # -------------------------------------------------------------------------

    def _track_license_records(self, source: str, created: int):
        """Track license record creation."""
        self.entity_metrics["license_records_created"] += created
        self.entity_metrics["records_created"] += created

        if self.enable_wandb:
            wandb.log(
                {
                    f"license_records/{source}/created": created,
                    "license_records/total": self.entity_metrics["license_records_created"],
                }
            )
        logging.info(f"Created {created} license records from {source}")

    def _track_license_types(self, count: int):
        """Track license type creation."""
        self.entity_metrics["license_types_created"] = count

        if self.enable_wandb:
            wandb.log(
                {
                    "license_types/total": count,
                }
            )
        logging.info(f"Created {count} license types")

    def _track_organizations(self, count: int):
        """Track organization creation."""
        self.entity_metrics["organizations_created"] = count

        if self.enable_wandb:
            wandb.log(
                {
                    "organizations/total": count,
                }
            )
        logging.info(f"Created {count} organizations")

    def _count_license_entities(self) -> Dict[str, int]:
        """Count license-related entities in the graph."""
        query = """
        MATCH (lr:LicenseRecord) WITH count(lr) as license_records
        MATCH (lt:LicenseType) WITH license_records, count(lt) as license_types
        MATCH (o:Organization) WITH license_records, license_types, count(o) as organizations
        RETURN license_records, license_types, organizations
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query).single()
            return {
                "license_records": result["license_records"] if result else 0,
                "license_types": result["license_types"] if result else 0,
                "organizations": result["organizations"] if result else 0,
            }

    # -------------------------------------------------------------------------
    # Similarity tracking
    # -------------------------------------------------------------------------

    def _track_similarity_relationships(self, count: int):
        self.entity_metrics["similarity_relationships"] = count

        if self.enable_wandb:
            records_processed = self.entity_metrics.get("records_processed", 0)
            wandb.log(
                {
                    "similarity/relationships_created": count,
                    "similarity/relationships_per_record": (
                        count / records_processed if records_processed > 0 else 0
                    ),
                    "similarity/timestamp": time.time(),
                }
            )
        logging.info(f"Created {count} similarity relationships")

    def _count_similarity_relationships(self, rel_type: str = "IS_SIMILAR_TO") -> int:
        query = f"""
        MATCH ()-[r:{rel_type}]->()
        RETURN count(r) as count
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query).single()
            return result["count"] if result else 0

    # -------------------------------------------------------------------------
    # WCC tracking
    # -------------------------------------------------------------------------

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
        self.entity_metrics["resolution_matches"] = nodes_written

        records_processed = self.entity_metrics.get("records_processed", 0)
        resolution_rate = (
            nodes_written / records_processed if records_processed > 0 else 0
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

    # -------------------------------------------------------------------------
    # Generic cluster distribution tracking
    # -------------------------------------------------------------------------

    def _track_cluster_distribution(
        self,
        record_label: str = "PersonRecord",
        cluster_label: str = "Person",
        relationship_type: str = "RECORD_RESOLVED_TO"
    ) -> Dict[str, Any]:
        """
        Track cluster size distribution for any entity type.
        
        Args:
            record_label: Label of the record nodes
            cluster_label: Label of the cluster/entity nodes
            relationship_type: Relationship type connecting records to clusters
        """
        query = f"""
        MATCH (pr:{record_label})-[:{relationship_type}]->(p:{cluster_label})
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

    def _track_organization_clusters(self, count: int):
        """Track organization group/cluster creation."""
        self.entity_metrics["organization_groups_created"] = count
        self.entity_metrics["clusters_created"] = count

        if self.enable_wandb:
            wandb.log(
                {
                    "organization_clusters/total": count,
                }
            )
        logging.info(f"Created {count} organization clusters")

    def _track_department_clusters(self, count: int):
        """Track department group/cluster creation."""
        self.entity_metrics["department_groups_created"] = count
        self.entity_metrics["clusters_created"] = count

        if self.enable_wandb:
            wandb.log(
                {
                    "department_clusters/total": count,
                }
            )
        logging.info(f"Created {count} department clusters")

    # -------------------------------------------------------------------------
    # Louvain tracking
    # -------------------------------------------------------------------------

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

    # -------------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------------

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

    # -------------------------------------------------------------------------
    # Graph quality analysis - Generic
    # -------------------------------------------------------------------------

    def _analyze_graph_quality(self) -> Dict[str, Any]:
        """Analyze graph quality - delegates to entity-specific method."""
        if self.entity_type == "person":
            return self._analyze_person_graph_quality()
        elif self.entity_type == "contract":
            return self._analyze_contract_graph_quality()
        elif self.entity_type == "license":
            return self._analyze_license_graph_quality()
        elif self.entity_type == "organization":
            return self._analyze_organization_graph_quality()
        elif self.entity_type == "department":
            return self._analyze_department_graph_quality()
        else:
            return self._analyze_generic_graph_quality()

    def _analyze_person_graph_quality(self) -> Dict[str, Any]:
        """Analyze person entity resolution quality."""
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
                                / self.entity_metrics["records_processed"]
                            )
                            if self.entity_metrics["records_processed"] > 0
                            else 0
                        ),
                    }
                )

            return quality

    def _analyze_contract_graph_quality(self) -> Dict[str, Any]:
        """Analyze contract import quality."""
        with self._driver.session(database=self._database) as session:
            stats_query = """
            MATCH (cr:ContractRecord)
            OPTIONAL MATCH (cr)-[:INCLUDED_IN_CONTRACT]->(c:Contract)
            OPTIONAL MATCH (cr)-[:HAS_VENDOR]->(o:Organization)
            OPTIONAL MATCH (c)<-[:ASSIGNS_CONTRACT]-(d:Department)
            WITH 
                count(DISTINCT cr) as total_records,
                count(DISTINCT c) as total_contracts,
                count(DISTINCT o) as total_vendors,
                count(DISTINCT d) as total_departments
            RETURN total_records, total_contracts, total_vendors, total_departments
            """
            result = session.run(stats_query).single()

            orphan_query = """
            MATCH (cr:ContractRecord)
            WHERE NOT (cr)-[:INCLUDED_IN_CONTRACT]->(:Contract)
            RETURN count(cr) as orphaned_records
            """
            orphan_result = session.run(orphan_query).single()

            quality = {
                "total_records": result["total_records"] if result else 0,
                "total_contracts": result["total_contracts"] if result else 0,
                "total_vendors": result["total_vendors"] if result else 0,
                "total_departments": result["total_departments"] if result else 0,
                "orphaned_records": orphan_result["orphaned_records"] if orphan_result else 0,
            }

            if self.enable_wandb:
                wandb.log(
                    {
                        "graph_quality/total_records": quality["total_records"],
                        "graph_quality/total_contracts": quality["total_contracts"],
                        "graph_quality/total_vendors": quality["total_vendors"],
                        "graph_quality/total_departments": quality["total_departments"],
                        "graph_quality/orphaned_records": quality["orphaned_records"],
                    }
                )

            return quality

    def _analyze_license_graph_quality(self) -> Dict[str, Any]:
        """Analyze license import quality."""
        with self._driver.session(database=self._database) as session:
            stats_query = """
            MATCH (lr:LicenseRecord)
            OPTIONAL MATCH (lr)-[:HAS_LICENSE_TYPE]->(lt:LicenseType)
            OPTIONAL MATCH (o:Organization)-[:ORG_HAS_LICENSE]->(lr)
            WITH 
                count(DISTINCT lr) as total_records,
                count(DISTINCT lt) as total_license_types,
                count(DISTINCT o) as total_organizations
            RETURN total_records, total_license_types, total_organizations
            """
            result = session.run(stats_query).single()

            orphan_query = """
            MATCH (lr:LicenseRecord)
            WHERE NOT (:Organization)-[:ORG_HAS_LICENSE]->(lr)
            RETURN count(lr) as orphaned_records
            """
            orphan_result = session.run(orphan_query).single()

            quality = {
                "total_records": result["total_records"] if result else 0,
                "total_license_types": result["total_license_types"] if result else 0,
                "total_organizations": result["total_organizations"] if result else 0,
                "orphaned_records": orphan_result["orphaned_records"] if orphan_result else 0,
            }

            if self.enable_wandb:
                wandb.log(
                    {
                        "graph_quality/total_records": quality["total_records"],
                        "graph_quality/total_license_types": quality["total_license_types"],
                        "graph_quality/total_organizations": quality["total_organizations"],
                        "graph_quality/orphaned_records": quality["orphaned_records"],
                    }
                )

            return quality

    def _analyze_organization_graph_quality(self) -> Dict[str, Any]:
        """Analyze organization clustering quality."""
        with self._driver.session(database=self._database) as session:
            cluster_stats_query = """
            MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(g:OrganizationGroup)
            WITH g, count(o) as org_count
            RETURN
                count(g) as total_clusters,
                coalesce(avg(org_count), 0.0) as avg_orgs_per_cluster,
                coalesce(max(org_count), 0) as max_orgs_per_cluster,
                coalesce(sum(org_count), 0) as total_clustered_orgs,
                sum(CASE WHEN org_count = 1 THEN 1 ELSE 0 END) as singleton_clusters
            """
            cluster_result = session.run(cluster_stats_query).single()

            orphan_query = """
            MATCH (o:Organization)
            WHERE NOT (o)-[:BELONGS_TO_ORG_GROUP]->(:OrganizationGroup)
            RETURN count(o) as orphaned_orgs
            """
            orphan_result = session.run(orphan_query).single()

            total_orgs_query = """
            MATCH (o:Organization)
            RETURN count(o) as total_orgs
            """
            total_result = session.run(total_orgs_query).single()

            quality = {
                "total_organizations": total_result["total_orgs"] if total_result else 0,
                "total_clusters": cluster_result["total_clusters"] if cluster_result else 0,
                "avg_orgs_per_cluster": self._num(
                    cluster_result["avg_orgs_per_cluster"] if cluster_result else None
                ),
                "max_orgs_per_cluster": int(
                    self._num(cluster_result["max_orgs_per_cluster"] if cluster_result else None)
                ),
                "singleton_clusters": int(
                    self._num(cluster_result["singleton_clusters"] if cluster_result else None)
                ),
                "orphaned_organizations": orphan_result["orphaned_orgs"] if orphan_result else 0,
            }

            if self.enable_wandb:
                wandb.log(
                    {
                        "graph_quality/total_organizations": quality["total_organizations"],
                        "graph_quality/total_clusters": quality["total_clusters"],
                        "graph_quality/avg_orgs_per_cluster": quality["avg_orgs_per_cluster"],
                        "graph_quality/singleton_clusters": quality["singleton_clusters"],
                        "graph_quality/orphaned_organizations": quality["orphaned_organizations"],
                    }
                )

            return quality

    def _analyze_department_graph_quality(self) -> Dict[str, Any]:
        """Analyze department clustering quality."""
        with self._driver.session(database=self._database) as session:
            cluster_stats_query = """
            MATCH (d:Department)-[:BELONGS_TO_ORG_GROUP]->(g:DepartmentGroup)
            WITH g, count(d) as dept_count
            RETURN
                count(g) as total_clusters,
                coalesce(avg(dept_count), 0.0) as avg_depts_per_cluster,
                coalesce(max(dept_count), 0) as max_depts_per_cluster,
                coalesce(sum(dept_count), 0) as total_clustered_depts,
                sum(CASE WHEN dept_count = 1 THEN 1 ELSE 0 END) as singleton_clusters
            """
            cluster_result = session.run(cluster_stats_query).single()

            orphan_query = """
            MATCH (d:Department)
            WHERE NOT (d)-[:BELONGS_TO_ORG_GROUP]->(:DepartmentGroup)
            RETURN count(d) as orphaned_depts
            """
            orphan_result = session.run(orphan_query).single()

            total_depts_query = """
            MATCH (d:Department)
            RETURN count(d) as total_depts
            """
            total_result = session.run(total_depts_query).single()

            quality = {
                "total_departments": total_result["total_depts"] if total_result else 0,
                "total_clusters": cluster_result["total_clusters"] if cluster_result else 0,
                "avg_depts_per_cluster": self._num(
                    cluster_result["avg_depts_per_cluster"] if cluster_result else None
                ),
                "max_depts_per_cluster": int(
                    self._num(cluster_result["max_depts_per_cluster"] if cluster_result else None)
                ),
                "singleton_clusters": int(
                    self._num(cluster_result["singleton_clusters"] if cluster_result else None)
                ),
                "orphaned_departments": orphan_result["orphaned_depts"] if orphan_result else 0,
            }

            if self.enable_wandb:
                wandb.log(
                    {
                        "graph_quality/total_departments": quality["total_departments"],
                        "graph_quality/total_clusters": quality["total_clusters"],
                        "graph_quality/avg_depts_per_cluster": quality["avg_depts_per_cluster"],
                        "graph_quality/singleton_clusters": quality["singleton_clusters"],
                        "graph_quality/orphaned_departments": quality["orphaned_departments"],
                    }
                )

            return quality

    def _analyze_generic_graph_quality(self) -> Dict[str, Any]:
        """Fallback generic quality analysis."""
        return {
            "records_processed": self.entity_metrics.get("records_processed", 0),
            "clusters_created": self.entity_metrics.get("clusters_created", 0),
        }

    # -------------------------------------------------------------------------
    # Finalization
    # -------------------------------------------------------------------------

    def _finalize_profiling(self):
        """Finalize profiling, generate reports, and log to W&B."""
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
                "entity_type": self.entity_type,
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
                description=f"Performance, Neo4j, and quality profiling report for {self.entity_type}",
            )

            artifact.add_file(report_path)
            wandb.log_artifact(artifact)
            wandb.finish()

        # Print summaries
        perf_report.print_summary()
        neo4j_report.print_summary()

        self._print_entity_quality_summary(quality)

    def _print_entity_quality_summary(self, quality: Dict[str, Any]):
        """Print entity-specific quality summary."""
        if not quality:
            return

        print("\n" + "=" * 80)
        print(f"ENTITY QUALITY METRICS ({self.entity_type.upper()})")
        print("=" * 80)

        if self.entity_type == "person":
            print(f"Records processed: {self.entity_metrics['records_processed']}")
            print(f"Similarity relationships: {self.entity_metrics['similarity_relationships']}")
            print(f"WCC components: {self.entity_metrics['wcc_component_count']}")
            print(f"Person entities: {quality.get('total_entities', 0)}")
            print(f"Avg records per entity: {self._num(quality.get('avg_records_per_entity')):.2f}")
            print(f"Orphaned records: {quality.get('orphaned_records', 0)}")
            print(f"Singleton clusters: {self.entity_metrics['singleton_clusters']}")
            print(f"Louvain communities: {self.entity_metrics['louvain_communities']}")
            print(f"Louvain modularity: {self.entity_metrics['louvain_modularity']:.4f}")

        elif self.entity_type == "contract":
            print(f"Contract records: {quality.get('total_records', 0)}")
            print(f"Contracts created: {quality.get('total_contracts', 0)}")
            print(f"Vendors created: {quality.get('total_vendors', 0)}")
            print(f"Departments linked: {quality.get('total_departments', 0)}")
            print(f"Orphaned records: {quality.get('orphaned_records', 0)}")

        elif self.entity_type == "license":
            print(f"License records: {quality.get('total_records', 0)}")
            print(f"License types: {quality.get('total_license_types', 0)}")
            print(f"Organizations: {quality.get('total_organizations', 0)}")
            print(f"Orphaned records: {quality.get('orphaned_records', 0)}")

        elif self.entity_type == "organization":
            print(f"Total organizations: {quality.get('total_organizations', 0)}")
            print(f"Organization clusters: {quality.get('total_clusters', 0)}")
            print(f"Avg orgs per cluster: {self._num(quality.get('avg_orgs_per_cluster')):.2f}")
            print(f"Max orgs per cluster: {quality.get('max_orgs_per_cluster', 0)}")
            print(f"Singleton clusters: {quality.get('singleton_clusters', 0)}")
            print(f"Orphaned organizations: {quality.get('orphaned_organizations', 0)}")
            print(f"Similarity relationships: {self.entity_metrics['similarity_relationships']}")

        elif self.entity_type == "department":
            print(f"Total departments: {quality.get('total_departments', 0)}")
            print(f"Department clusters: {quality.get('total_clusters', 0)}")
            print(f"Avg depts per cluster: {self._num(quality.get('avg_depts_per_cluster')):.2f}")
            print(f"Max depts per cluster: {quality.get('max_depts_per_cluster', 0)}")
            print(f"Singleton clusters: {quality.get('singleton_clusters', 0)}")
            print(f"Orphaned departments: {quality.get('orphaned_departments', 0)}")

        else:
            for key, value in quality.items():
                print(f"{key}: {value}")

        print("=" * 80 + "\n")
