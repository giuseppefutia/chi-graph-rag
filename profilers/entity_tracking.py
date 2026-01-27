"""
Entity Tracking Mixin Module

Provides entity-specific metric tracking for knowledge graph pipelines.
Designed to be used as a mixin class with optional W&B integration.

Supports:
- Person records/entities
- Contract records/entities
- License records/entities
- Organization clustering
- Department clustering
- Generic record tracking

Usage:
    from profilers import ProfiledImporterMixin
    
    class MyImporter(ProfiledImporterMixin, BaseImporter):
        def __init__(self):
            super().__init__()
            self._init_profiler("MyImporter", entity_type="person")
        
        def do_work(self):
            self._track_step_start("Load data")
            # ... work ...
            self._track_step_end()
            self._finalize_profiling()
"""

import json
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from .base import safe_numeric, ProfilerReport
from .pipeline_profiler import PipelineProfiler


class ProfiledImporterMixin:
    """
    Mixin class that adds profiling capabilities to importers.
    
    This is the consolidated replacement for:
    - import_profiler.ProfiledChicagoImporter
    - import_profiler_extended.ProfiledChicagoImporter
    
    Provides:
    - Step tracking (start/end)
    - Entity-specific metrics
    - W&B integration (optional)
    - Neo4j profiling
    - Comprehensive reporting
    """
    
    # These should be set by the inheriting class
    _driver = None
    _database: str = "neo4j"
    
    def _init_profiler(
        self,
        script_name: str,
        enable_wandb: bool = False,
        entity_type: str = "generic",
        tags: Optional[List[str]] = None,
    ) -> None:
        """
        Initialize profilers.
        
        Args:
            script_name: Name of the script being profiled
            enable_wandb: Whether to enable W&B logging
            entity_type: Type of entity (person, contract, license, organization, department)
            tags: Additional W&B tags
        """
        self.script_name = script_name
        self.entity_type = entity_type
        self.enable_wandb = enable_wandb
        
        # Initialize pipeline profiler
        self.profiler = PipelineProfiler(
            script_name=script_name,
            neo4j_driver=getattr(self, '_driver', None),
            database=getattr(self, '_database', 'neo4j'),
        )
        
        # Start Neo4j background sampling
        self.profiler.start_neo4j_sampling()
        
        # Entity-specific tracking metrics
        self.entity_metrics: Dict[str, Any] = {
            # Generic record metrics
            "records_created": 0,
            "records_processed": 0,
            "duplicate_records_found": 0,
            
            # Person-specific metrics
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
            
            # Batch/incremental specific
            "new_records_imported": 0,
            "affected_records": 0,
            "disconnected_relationships": 0,
            "orphaned_clusters_deleted": 0,
            "new_similarity_edges": 0,
        }
        
        # Initialize W&B if enabled
        if enable_wandb:
            try:
                import wandb
                
                default_tags = [f"{entity_type}-entities", "kg-construction"]
                if tags:
                    default_tags.extend(tags)
                
                wandb.init(
                    project="kg-entity-mlops",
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
            except ImportError:
                logging.warning("wandb not available, disabling W&B logging")
                self.enable_wandb = False
            except Exception as e:
                logging.warning(f"W&B initialization failed: {e}")
                self.enable_wandb = False
        
        logging.info(f"Profiler initialized for: {script_name} ({entity_type})")
    
    # =========================================================================
    # STEP TRACKING
    # =========================================================================
    
    def _track_step_start(self, step_name: str) -> None:
        """Start profiling a step."""
        self.profiler.start_step(step_name)
    
    def _track_step_end(self, success: bool = True, error: Optional[str] = None) -> None:
        """End profiling the current step."""
        self.profiler.end_step(success=success, error=error)
    
    # =========================================================================
    # DATA INGESTION TRACKING
    # =========================================================================
    
    def _track_csv_load(self, file_path: str, record_count: int, source: str) -> None:
        """Track CSV data loading."""
        if self.enable_wandb:
            import wandb
            wandb.log({
                f"data_ingestion/{source}/record_count": record_count,
                f"data_ingestion/{source}/file": file_path,
                "data_ingestion/timestamp": time.time(),
            })
        logging.info(f"Loaded {record_count} records from {source}: {file_path}")
    
    # =========================================================================
    # GENERIC RECORD TRACKING
    # =========================================================================
    
    def _track_records(
        self,
        entity_type: str,
        source: str,
        created: int,
        duplicates: int = 0
    ) -> None:
        """Track generic record creation."""
        self.entity_metrics["records_created"] += created
        self.entity_metrics["records_processed"] += created
        self.entity_metrics["duplicate_records_found"] += duplicates
        
        # Update entity-specific counter
        key = f"{entity_type}_records_created"
        if key in self.entity_metrics:
            self.entity_metrics[key] += created
        
        if self.enable_wandb:
            import wandb
            wandb.log({
                f"{entity_type}_records/{source}/created": created,
                f"{entity_type}_records/{source}/duplicates": duplicates,
                f"{entity_type}_records/{source}/duplicate_rate": (
                    duplicates / created if created > 0 else 0
                ),
                f"{entity_type}_records/total": self.entity_metrics["records_created"],
            })
        logging.info(f"Tracked {created} {entity_type} records from {source}")
    
    def _track_records_processed(self, count: int) -> None:
        """Track total records being processed."""
        self.entity_metrics["records_processed"] = count
        self.entity_metrics["person_records_processed"] = count
        
        if self.enable_wandb:
            import wandb
            wandb.log({
                "similarity/records_processed": count,
                "similarity/timestamp": time.time(),
            })
        logging.info(f"Processing {count} records for similarity")
    
    # =========================================================================
    # PERSON-SPECIFIC TRACKING
    # =========================================================================
    
    def _track_person_records(self, source: str, created: int, duplicates: int = 0) -> None:
        """Track person record creation."""
        self.entity_metrics["person_records_created"] += created
        self.entity_metrics["duplicate_records_found"] += duplicates
        
        if self.enable_wandb:
            import wandb
            wandb.log({
                f"person_records/{source}/created": created,
                f"person_records/{source}/duplicates": duplicates,
                f"person_records/{source}/duplicate_rate": (
                    duplicates / created if created > 0 else 0
                ),
                "person_records/total": self.entity_metrics["person_records_created"],
            })
    
    # =========================================================================
    # CONTRACT-SPECIFIC TRACKING
    # =========================================================================
    
    def _track_contract_records(self, source: str, created: int) -> None:
        """Track contract record creation."""
        self.entity_metrics["contract_records_created"] += created
        self.entity_metrics["records_created"] += created
        
        if self.enable_wandb:
            import wandb
            wandb.log({
                f"contract_records/{source}/created": created,
                "contract_records/total": self.entity_metrics["contract_records_created"],
            })
        logging.info(f"Created {created} contract records from {source}")
    
    def _track_contracts_and_vendors(self, contracts: int, vendors: int) -> None:
        """Track contract and vendor entity creation."""
        self.entity_metrics["contracts_created"] = contracts
        self.entity_metrics["vendors_created"] = vendors
        
        if self.enable_wandb:
            import wandb
            wandb.log({
                "contracts/total": contracts,
                "vendors/total": vendors,
                "contracts/timestamp": time.time(),
            })
        logging.info(f"Created {contracts} contracts, {vendors} vendors")
    
    def _track_departments_linked(self, count: int) -> None:
        """Track departments linked to contracts."""
        self.entity_metrics["departments_linked"] = count
        
        if self.enable_wandb:
            import wandb
            wandb.log({"departments/linked_to_contracts": count})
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
    
    # =========================================================================
    # LICENSE-SPECIFIC TRACKING
    # =========================================================================
    
    def _track_license_records(self, source: str, created: int) -> None:
        """Track license record creation."""
        self.entity_metrics["license_records_created"] += created
        self.entity_metrics["records_created"] += created
        
        if self.enable_wandb:
            import wandb
            wandb.log({
                f"license_records/{source}/created": created,
                "license_records/total": self.entity_metrics["license_records_created"],
            })
        logging.info(f"Created {created} license records from {source}")
    
    def _track_license_types(self, count: int) -> None:
        """Track license type creation."""
        self.entity_metrics["license_types_created"] = count
        
        if self.enable_wandb:
            import wandb
            wandb.log({"license_types/total": count})
        logging.info(f"Created {count} license types")
    
    def _track_organizations(self, count: int) -> None:
        """Track organization creation."""
        self.entity_metrics["organizations_created"] = count
        
        if self.enable_wandb:
            import wandb
            wandb.log({"organizations/total": count})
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
    
    # =========================================================================
    # SIMILARITY TRACKING
    # =========================================================================
    
    def _track_similarity_relationships(self, count: int) -> None:
        """Track similarity relationships created."""
        self.entity_metrics["similarity_relationships"] = count
        
        if self.enable_wandb:
            import wandb
            records_processed = self.entity_metrics.get("records_processed", 0)
            wandb.log({
                "similarity/relationships_created": count,
                "similarity/relationships_per_record": (
                    count / records_processed if records_processed > 0 else 0
                ),
                "similarity/timestamp": time.time(),
            })
        logging.info(f"Created {count} similarity relationships")
    
    def _count_similarity_relationships(self, rel_type: str = "IS_SIMILAR_TO") -> int:
        """Count similarity relationships in the graph."""
        query = f"""
        MATCH ()-[r:{rel_type}]->()
        RETURN count(r) as count
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query).single()
            return result["count"] if result else 0
    
    # =========================================================================
    # WCC TRACKING
    # =========================================================================
    
    def _track_wcc_projection(self, node_count: int, relationship_count: int) -> None:
        """Track WCC graph projection."""
        self.entity_metrics["wcc_node_count"] = node_count
        self.entity_metrics["wcc_relationship_count"] = relationship_count
        
        if self.enable_wandb:
            import wandb
            wandb.log({
                "wcc_projection/node_count": node_count,
                "wcc_projection/relationship_count": relationship_count,
                "wcc_projection/avg_degree": (
                    relationship_count / node_count if node_count > 0 else 0
                ),
                "wcc_projection/timestamp": time.time(),
            })
        logging.info(f"WCC projection: {node_count} nodes, {relationship_count} relationships")
    
    def _track_wcc_results(self, component_count: int, nodes_written: int) -> None:
        """Track WCC algorithm results."""
        self.entity_metrics["wcc_component_count"] = component_count
        self.entity_metrics["clusters_created"] = component_count
        self.entity_metrics["resolution_matches"] = nodes_written
        
        records_processed = self.entity_metrics.get("records_processed", 0)
        resolution_rate = (
            nodes_written / records_processed if records_processed > 0 else 0
        )
        
        if self.enable_wandb:
            import wandb
            wandb.log({
                "wcc/component_count": component_count,
                "wcc/nodes_written": nodes_written,
                "wcc/resolution_rate": resolution_rate,
                "wcc/avg_nodes_per_component": (
                    nodes_written / component_count if component_count > 0 else 0
                ),
                "wcc/timestamp": time.time(),
            })
        logging.info(f"WCC results: {component_count} components, {nodes_written} nodes written")
    
    # =========================================================================
    # CLUSTER TRACKING
    # =========================================================================
    
    def _track_cluster_distribution(
        self,
        record_label: str = "PersonRecord",
        cluster_label: str = "Person",
        relationship_type: str = "RECORD_RESOLVED_TO"
    ) -> Dict[str, Any]:
        """Track cluster size distribution."""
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
                self.entity_metrics["min_cluster_size"] = safe_numeric(result['min_cluster_size'])
                self.entity_metrics["max_cluster_size"] = safe_numeric(result['max_cluster_size'])
                self.entity_metrics["avg_cluster_size"] = safe_numeric(result['avg_cluster_size'])
                self.entity_metrics["median_cluster_size"] = safe_numeric(result['median_cluster_size'])
                self.entity_metrics["singleton_clusters"] = int(safe_numeric(result['singleton_clusters']))
                
                total_clusters = safe_numeric(result['total_clusters'])
                singleton_rate = (
                    self.entity_metrics["singleton_clusters"] / total_clusters
                    if total_clusters > 0 else 0
                )
                
                if self.enable_wandb:
                    import wandb
                    wandb.log({
                        "cluster_distribution/min_size": self.entity_metrics["min_cluster_size"],
                        "cluster_distribution/max_size": self.entity_metrics["max_cluster_size"],
                        "cluster_distribution/avg_size": self.entity_metrics["avg_cluster_size"],
                        "cluster_distribution/median_size": self.entity_metrics["median_cluster_size"],
                        "cluster_distribution/singleton_clusters": self.entity_metrics["singleton_clusters"],
                        "cluster_distribution/singleton_rate": singleton_rate,
                        "cluster_distribution/total_clusters": total_clusters,
                        "cluster_distribution/timestamp": time.time(),
                    })
                
                logging.info(
                    f"Cluster distribution: min={self.entity_metrics['min_cluster_size']}, "
                    f"max={self.entity_metrics['max_cluster_size']}, "
                    f"avg={self.entity_metrics['avg_cluster_size']:.2f}, "
                    f"singletons={self.entity_metrics['singleton_clusters']}"
                )
                return dict(result)
            
            return {}
    
    def _track_organization_clusters(self, count: int) -> None:
        """Track organization cluster creation."""
        self.entity_metrics["organization_groups_created"] = count
        self.entity_metrics["clusters_created"] = count
        
        if self.enable_wandb:
            import wandb
            wandb.log({"organization_clusters/total": count})
        logging.info(f"Created {count} organization clusters")
    
    def _track_department_clusters(self, count: int) -> None:
        """Track department cluster creation."""
        self.entity_metrics["department_groups_created"] = count
        self.entity_metrics["clusters_created"] = count
        
        if self.enable_wandb:
            import wandb
            wandb.log({"department_clusters/total": count})
        logging.info(f"Created {count} department clusters")
    
    # =========================================================================
    # LOUVAIN TRACKING
    # =========================================================================
    
    def _track_louvain_projection(self, node_count: int, relationship_count: int) -> None:
        """Track Louvain graph projection."""
        self.entity_metrics["louvain_node_count"] = node_count
        self.entity_metrics["louvain_relationship_count"] = relationship_count
        
        if self.enable_wandb:
            import wandb
            wandb.log({
                "louvain_projection/node_count": node_count,
                "louvain_projection/relationship_count": relationship_count,
                "louvain_projection/timestamp": time.time(),
            })
        logging.info(f"Louvain projection: {node_count} nodes, {relationship_count} relationships")
    
    def _track_louvain_results(self, community_count: int, modularity: float) -> None:
        """Track Louvain algorithm results."""
        self.entity_metrics["louvain_communities"] = community_count
        self.entity_metrics["louvain_modularity"] = modularity
        
        if self.enable_wandb:
            import wandb
            wandb.log({
                "louvain/community_count": community_count,
                "louvain/modularity": modularity,
                "louvain/avg_nodes_per_community": (
                    self.entity_metrics["louvain_node_count"] / community_count
                    if community_count > 0 else 0
                ),
                "louvain/timestamp": time.time(),
            })
        logging.info(f"Louvain results: {community_count} communities, modularity={modularity:.4f}")
    
    # =========================================================================
    # GRAPH QUALITY ANALYSIS
    # =========================================================================
    
    def _analyze_graph_quality(self) -> Dict[str, Any]:
        """Analyze graph quality - delegates to entity-specific method."""
        method_map = {
            "person": self._analyze_person_graph_quality,
            "contract": self._analyze_contract_graph_quality,
            "license": self._analyze_license_graph_quality,
            "organization": self._analyze_organization_graph_quality,
            "department": self._analyze_department_graph_quality,
        }
        
        analyze_method = method_map.get(self.entity_type, self._analyze_generic_graph_quality)
        return analyze_method()
    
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
            
            quality = {
                "total_entities": int(safe_numeric(cluster_result["total_entities"]) if cluster_result else 0),
                "avg_records_per_entity": safe_numeric(cluster_result["avg_records_per_entity"] if cluster_result else None),
                "max_records_per_entity": int(safe_numeric(cluster_result["max_records_per_entity"] if cluster_result else None)),
                "total_resolved_records": int(safe_numeric(cluster_result["total_resolved_records"] if cluster_result else None)),
                "orphaned_records": int(safe_numeric(orphan_result["orphaned_records"]) if orphan_result else 0),
            }
            
            if self.enable_wandb:
                import wandb
                wandb.log({
                    "graph_quality/total_entities": quality["total_entities"],
                    "graph_quality/avg_records_per_entity": quality["avg_records_per_entity"],
                    "graph_quality/orphaned_records": quality["orphaned_records"],
                    "graph_quality/resolution_completeness": (
                        1.0 - (quality["orphaned_records"] / self.entity_metrics["records_processed"])
                        if self.entity_metrics["records_processed"] > 0 else 0
                    ),
                })
            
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
            
            quality = {
                "total_records": result["total_records"] if result else 0,
                "total_contracts": result["total_contracts"] if result else 0,
                "total_vendors": result["total_vendors"] if result else 0,
                "total_departments": result["total_departments"] if result else 0,
            }
            
            if self.enable_wandb:
                import wandb
                wandb.log({f"graph_quality/{k}": v for k, v in quality.items()})
            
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
            
            quality = {
                "total_records": result["total_records"] if result else 0,
                "total_license_types": result["total_license_types"] if result else 0,
                "total_organizations": result["total_organizations"] if result else 0,
            }
            
            if self.enable_wandb:
                import wandb
                wandb.log({f"graph_quality/{k}": v for k, v in quality.items()})
            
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
                sum(CASE WHEN org_count = 1 THEN 1 ELSE 0 END) as singleton_clusters
            """
            cluster_result = session.run(cluster_stats_query).single()
            
            total_orgs_query = "MATCH (o:Organization) RETURN count(o) as total_orgs"
            total_result = session.run(total_orgs_query).single()
            
            quality = {
                "total_organizations": total_result["total_orgs"] if total_result else 0,
                "total_clusters": cluster_result["total_clusters"] if cluster_result else 0,
                "avg_orgs_per_cluster": safe_numeric(cluster_result["avg_orgs_per_cluster"] if cluster_result else None),
                "max_orgs_per_cluster": int(safe_numeric(cluster_result["max_orgs_per_cluster"] if cluster_result else None)),
                "singleton_clusters": int(safe_numeric(cluster_result["singleton_clusters"] if cluster_result else None)),
            }
            
            if self.enable_wandb:
                import wandb
                wandb.log({f"graph_quality/{k}": v for k, v in quality.items()})
            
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
                sum(CASE WHEN dept_count = 1 THEN 1 ELSE 0 END) as singleton_clusters
            """
            cluster_result = session.run(cluster_stats_query).single()
            
            total_depts_query = "MATCH (d:Department) RETURN count(d) as total_depts"
            total_result = session.run(total_depts_query).single()
            
            quality = {
                "total_departments": total_result["total_depts"] if total_result else 0,
                "total_clusters": cluster_result["total_clusters"] if cluster_result else 0,
                "avg_depts_per_cluster": safe_numeric(cluster_result["avg_depts_per_cluster"] if cluster_result else None),
                "max_depts_per_cluster": int(safe_numeric(cluster_result["max_depts_per_cluster"] if cluster_result else None)),
                "singleton_clusters": int(safe_numeric(cluster_result["singleton_clusters"] if cluster_result else None)),
            }
            
            if self.enable_wandb:
                import wandb
                wandb.log({f"graph_quality/{k}": v for k, v in quality.items()})
            
            return quality
    
    def _analyze_generic_graph_quality(self) -> Dict[str, Any]:
        """Fallback generic quality analysis."""
        return {
            "records_processed": self.entity_metrics.get("records_processed", 0),
            "clusters_created": self.entity_metrics.get("clusters_created", 0),
        }
    
    # =========================================================================
    # FINALIZATION
    # =========================================================================
    
    def _finalize_profiling(self) -> None:
        """Finalize profiling, generate reports, and log to W&B."""
        # Stop Neo4j sampling
        self.profiler.stop_neo4j_sampling()
        
        # Get reports
        perf_report = self.profiler.get_report()
        neo4j_report = self.profiler.get_neo4j_report()
        
        # Analyze graph quality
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
        
        # Build consolidated report
        consolidated_report = {
            "metadata": {
                "script_name": self.script_name,
                "entity_type": self.entity_type,
                "timestamp": timestamp,
                "wandb_run_id": None,
            },
            "performance": perf_report.to_dict(),
            "neo4j": neo4j_report if neo4j_report else {},
            "entity_metrics": self.entity_metrics,
            "quality_metrics": quality,
        }
        
        # Save report locally
        with open(report_path, 'w') as f:
            json.dump(consolidated_report, f, indent=2, default=str)
        
        logging.info(f"Report saved to {report_path}")
        
        # W&B logging
        if self.enable_wandb:
            import wandb
            
            consolidated_report["metadata"]["wandb_run_id"] = wandb.run.id
            
            # Log Neo4j metrics
            if neo4j_report:
                neo4j_summary = neo4j_report.get("summary", {})
                wandb.log({
                    "neo4j/heap_max_mb": neo4j_summary.get("heap_max_mb", 0),
                    "neo4j/heap_used_peak_mb": neo4j_summary.get("heap_used_peak_mb", 0),
                    "neo4j/heap_used_delta_mb": neo4j_summary.get("heap_used_delta_mb", 0),
                })
            
            # Update summary
            summary = perf_report.to_dict().get("summary", {})
            wandb.summary.update({
                "total_duration_sec": summary.get("total_duration_sec", 0),
                "peak_memory_mb": summary.get("peak_memory_mb", 0),
                "total_steps": summary.get("total_steps", 0),
                "failed_steps": summary.get("failed_steps", 0),
                **{f"entity_{k}": v for k, v in self.entity_metrics.items()},
                **{f"quality_{k}": v for k, v in quality.items()},
            })
            
            # Create and log artifact
            artifact = wandb.Artifact(
                name=f"profiling-report-{wandb.run.id}",
                type="report",
                description=f"Profiling report for {self.entity_type}",
            )
            artifact.add_file(report_path)
            wandb.log_artifact(artifact)
            wandb.finish()
        
        # Print summaries
        perf_report.print_summary()
        
        self._print_entity_quality_summary(quality)
    
    def _print_entity_quality_summary(self, quality: Dict[str, Any]) -> None:
        """Print entity-specific quality summary."""
        if not quality:
            return
        
        print("\n" + "=" * 80)
        print(f"ENTITY QUALITY METRICS ({self.entity_type.upper()})")
        print("=" * 80)
        
        for key, value in quality.items():
            if isinstance(value, float):
                print(f"{key}: {value:.2f}")
            else:
                print(f"{key}: {value}")
        
        print("=" * 80 + "\n")
