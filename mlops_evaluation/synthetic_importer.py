"""
Integrated Synthetic Data Importer

Updated to support output from integrated_synthetic_generator.py:
- PersonRecord nodes (from synthetic_person_records.csv)
- Organization nodes (from synthetic_org_records.csv)  
- Cross-entity relationships (Person → Organization via employerId)

Two import modes:
1. Full import (day 0) - imports all records and creates clusters
2. Incremental import (day N) - imports new records and re-clusters affected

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

import csv
import logging
from typing import Iterator, Dict, Any, List, Optional

logging.basicConfig(level=logging.INFO)

# Suppress Neo4j deprecation warnings
logging.getLogger('neo4j.notifications').setLevel(logging.ERROR)
logging.getLogger('neo4j').setLevel(logging.WARNING)


def synthetic_importer_factory(base_importer_cls, backend: str):
    """
    Factory to create SyntheticImporter using your base importer class.
    
    Args:
        base_importer_cls: Your BaseImporter class (with batch_store, _driver, etc.)
        backend: Backend identifier (e.g., "neo4j")
        
    Returns:
        SyntheticImporter class
    """
    
    class SyntheticImporter(base_importer_cls):
        """
        Importer for synthetic data supporting:
        - PersonRecord nodes
        - Organization nodes (NEW)
        - Cross-entity relationships (NEW)
        """
        
        def __init__(self, database: str = "synthetic", use_louvain: bool = True):
            super().__init__()
            self.backend = backend
            self._database = database
            self.use_louvain = use_louvain
            
            self.import_stats = {
                'person_records_imported': 0,
                'org_records_imported': 0,
                'person_similarity_relationships': 0,
                'org_similarity_relationships': 0,
                'person_clusters_created': 0,
                'org_clusters_created': 0,
                'cross_entity_links': 0,
            }
        
        # =====================================================================
        # PROFILER HELPER METHODS
        # =====================================================================
        
        def _safe_track_step_start(self, step_name: str):
            """Safely call _track_step_start if available (from ProfiledImporterMixin)."""
            if hasattr(self, '_track_step_start'):
                try:
                    self._track_step_start(step_name)
                except Exception as e:
                    logging.debug(f"Could not track step start: {e}")
        
        def _safe_track_step_end(self, success: bool = True, error: Optional[str] = None):
            """Safely call _track_step_end if available (from ProfiledImporterMixin)."""
            if hasattr(self, '_track_step_end'):
                try:
                    self._track_step_end(success=success, error=error)
                except Exception as e:
                    logging.debug(f"Could not track step end: {e}")
        
        # =====================================================================
        # CSV READING
        # =====================================================================
        
        @staticmethod
        def get_csv_size(filepath: str, batch_day: Optional[int] = None) -> int:
            """Count records, optionally filtered by batch day."""
            count = 0
            with open(filepath, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if batch_day is None or int(row.get('BATCH_DAY', 0)) == batch_day:
                        count += 1
            return count
        
        @staticmethod
        def get_rows(
            filepath: str, 
            batch_day: Optional[int] = None
        ) -> Iterator[Dict[str, Any]]:
            """Yield rows from CSV, optionally filtered by batch day."""
            with open(filepath, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if batch_day is None or int(row.get('BATCH_DAY', 0)) == batch_day:
                        yield row
        
        def get_rows_up_to_day(
            self, 
            filepath: str, 
            max_day: int
        ) -> Iterator[Dict[str, Any]]:
            """Yield all rows from day 0 to max_day (inclusive)."""
            with open(filepath, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if int(row.get('BATCH_DAY', 0)) <= max_day:
                        yield row
        
        # =====================================================================
        # INTEGRATED IMPORT (People + Orgs + Cross-Links)
        # =====================================================================
        
        def import_integrated_data(
            self,
            person_file: str,
            org_file: Optional[str] = None,
            batch_day: Optional[int] = None
        ) -> Dict[str, int]:
            """
            Import integrated synthetic data with cross-entity relationships.
            
            Args:
                person_file: Path to synthetic_person_records.csv
                org_file: Path to synthetic_org_records.csv (optional)
                batch_day: Day to import (None for all days, 0 for initial load)
                
            Returns:
                Dict with import statistics
            """
            day_str = "ALL" if batch_day is None else str(batch_day)
            logging.info(f"=" * 60)
            logging.info(f"IMPORTING INTEGRATED SYNTHETIC DATA (Day {day_str})")
            logging.info(f"=" * 60)
            
            # Step 1: Import organizations FIRST (so people can reference them)
            if org_file:
                logging.info("\n--- Step 1: Import Organization Records ---")
                
                # 1a: Import org records
                self._safe_track_step_start("import_org_records")
                try:
                    self._import_org_records(org_file, batch_day)
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    raise
                
                # 1b: Create org similarity
                self._safe_track_step_start("create_org_similarity")
                try:
                    logging.info("  Creating org similarity relationships...")
                    org_sim_count = self._create_org_similarity()
                    self.import_stats['org_similarity_relationships'] = org_sim_count
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    raise
                
                # 1c: Run org clustering
                self._safe_track_step_start("run_org_clustering")
                try:
                    logging.info("  Running org clustering...")
                    self._run_clustering(node_label="Organization", graph_name="orgCluster", use_louvain=self.use_louvain)
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    raise
                
                # 1d: Create org clusters
                self._safe_track_step_start("create_org_clusters")
                try:
                    logging.info("  Creating Organization entities...")
                    org_cluster_count = self._create_org_clusters()
                    self.import_stats['org_clusters_created'] = org_cluster_count
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    raise
            
            # Step 2: Import person records
            logging.info("\n--- Step 2: Import Person Records ---")
            
            # 2a: Import person records
            self._safe_track_step_start("import_person_records")
            try:
                self._import_person_records(person_file, batch_day)
                self._safe_track_step_end(success=True)
            except Exception as e:
                self._safe_track_step_end(success=False, error=str(e))
                raise
            
            # 2b: Create person similarity
            self._safe_track_step_start("create_person_similarity")
            try:
                logging.info("  Creating person similarity relationships...")
                person_sim_count = self._create_person_similarity()
                self.import_stats['person_similarity_relationships'] = person_sim_count
                self._safe_track_step_end(success=True)
            except Exception as e:
                self._safe_track_step_end(success=False, error=str(e))
                raise
            
            # 2c: Run person clustering
            self._safe_track_step_start("run_person_clustering")
            try:
                logging.info("  Running person clustering...")
                self._run_clustering(node_label="PersonRecord", graph_name="personCluster", use_louvain=self.use_louvain)
                self._safe_track_step_end(success=True)
            except Exception as e:
                self._safe_track_step_end(success=False, error=str(e))
                raise
            
            # 2d: Create person clusters
            self._safe_track_step_start("create_person_clusters")
            try:
                logging.info("  Creating Person entities...")
                person_cluster_count = self._create_person_clusters()
                self.import_stats['person_clusters_created'] = person_cluster_count
                self._safe_track_step_end(success=True)
            except Exception as e:
                self._safe_track_step_end(success=False, error=str(e))
                raise
            
            # Step 3: Create cross-entity relationships (Person → Organization)
            if org_file:
                logging.info("\n--- Step 3: Create Cross-Entity Links ---")
                self._safe_track_step_start("create_cross_entity_links")
                try:
                    cross_links = self._create_cross_entity_links()
                    self.import_stats['cross_entity_links'] = cross_links
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    raise
            
            logging.info(f"\n{'=' * 60}")
            logging.info("IMPORT COMPLETE")
            logging.info(f"{'=' * 60}")
            for key, value in self.import_stats.items():
                logging.info(f"  {key}: {value:,}")
            
            return self.import_stats
        
        # =====================================================================
        # PERSON RECORD IMPORT (Updated field names)
        # =====================================================================
        
        def _import_person_records(
            self, 
            filepath: str, 
            batch_day: Optional[int] = None
        ):
            """
            Import PersonRecord nodes from CSV.
            
            Uses NEW field names from integrated_synthetic_generator.py:
            - RECORD_ID, TRUE_ENTITY_ID
            - FIRST_NAME, MIDDLE_NAME, LAST_NAME, FULL_NAME
            - DATA_SOURCE, EMPLOYER_ID, TITLE, BATCH_DAY
            """
            
            import_query = """
            UNWIND $batch as item
            MERGE (n:PersonRecord {id: item.RECORD_ID})
            SET n.firstName = CASE WHEN item.FIRST_NAME = '' THEN NULL 
                                   ELSE item.FIRST_NAME END
            SET n.lastName = CASE WHEN item.LAST_NAME = '' THEN NULL 
                                  ELSE item.LAST_NAME END
            SET n.middleName = CASE WHEN item.MIDDLE_NAME = '' THEN NULL 
                                    ELSE item.MIDDLE_NAME END
            SET n.fullName = CASE WHEN item.FULL_NAME = '' THEN NULL 
                                  ELSE item.FULL_NAME END
            SET n.source = item.DATA_SOURCE
            SET n.employerId = CASE WHEN item.EMPLOYER_ID = '' THEN NULL 
                                    ELSE item.EMPLOYER_ID END
            SET n.title = CASE WHEN item.TITLE = '' THEN NULL 
                               ELSE item.TITLE END
            SET n.trueEntityId = item.TRUE_ENTITY_ID
            SET n.batchDay = toInteger(item.BATCH_DAY)
            """
            
            size = self.get_csv_size(filepath, batch_day)
            rows = self.get_rows(filepath, batch_day)
            self.batch_store(import_query, rows, size=size)
            self.import_stats['person_records_imported'] = size
            logging.info(f"  Imported {size:,} person records")
        
        # =====================================================================
        # ORGANIZATION RECORD IMPORT (NEW)
        # =====================================================================
        
        def _import_org_records(
            self, 
            filepath: str, 
            batch_day: Optional[int] = None
        ):
            """
            Import Organization nodes from CSV.
            
            Uses field names from integrated_synthetic_generator.py:
            - RECORD_ID, TRUE_ENTITY_ID
            - ORG_NAME, DBA_NAME, ADDRESS, BUSINESS_ID
            - DATA_SOURCE, BATCH_DAY
            - LICENSE_CODE, DEPARTMENT, VENDOR_ID (source-specific)
            """
            
            import_query = """
            UNWIND $batch as item
            MERGE (n:Organization {id: item.RECORD_ID})
            SET n.orgName = CASE WHEN item.ORG_NAME = '' THEN NULL 
                                 ELSE item.ORG_NAME END
            SET n.dbaName = CASE WHEN item.DBA_NAME = '' THEN NULL 
                                 ELSE item.DBA_NAME END
            SET n.legalName = CASE WHEN item.ORG_NAME = '' THEN NULL 
                                   ELSE item.ORG_NAME END
            SET n.address = CASE WHEN item.ADDRESS = '' THEN NULL 
                                 ELSE item.ADDRESS END
            SET n.businessId = CASE WHEN item.BUSINESS_ID = '' THEN NULL 
                                    ELSE item.BUSINESS_ID END
            SET n.source = item.DATA_SOURCE
            SET n.trueEntityId = item.TRUE_ENTITY_ID
            SET n.batchDay = toInteger(item.BATCH_DAY)
            SET n.licenseCode = CASE WHEN item.LICENSE_CODE = '' THEN NULL 
                                     ELSE item.LICENSE_CODE END
            SET n.department = CASE WHEN item.DEPARTMENT = '' THEN NULL 
                                    ELSE item.DEPARTMENT END
            SET n.vendorId = CASE WHEN item.VENDOR_ID = '' THEN NULL 
                                  ELSE item.VENDOR_ID END
            """
            
            size = self.get_csv_size(filepath, batch_day)
            rows = self.get_rows(filepath, batch_day)
            self.batch_store(import_query, rows, size=size)
            self.import_stats['org_records_imported'] = size
            logging.info(f"  Imported {size:,} org records")
        
        # =====================================================================
        # SIMILARITY RELATIONSHIPS
        # =====================================================================
        
        def _create_person_similarity(self) -> int:
            """Create IS_SIMILAR_TO relationships for PersonRecords."""
            self._ensure_fulltext_index("PersonRecord", "fullName", "person_record_fullName")
            
            similarity_query = """
            MATCH (p:PersonRecord)
            WHERE p.fullName IS NOT NULL AND p.fullName <> '' AND p.fullName <> ' '
            WITH p, p.fullName as name
            WITH p, name, [x IN split(name, ' ') WHERE trim(x) <> '' | trim(x) + '~0.65'] as name_words
            WHERE size(name_words) > 0
            CALL db.index.fulltext.queryNodes(
                'person_record_fullName',
                apoc.text.join(name_words, ' AND ')
            ) YIELD node, score
            WHERE node <> p AND id(node) > id(p)
            WITH p, node, apoc.text.sorensenDiceSimilarity(name, node.fullName) as simil
            WHERE simil > 0.695
            MERGE (p)-[r:IS_SIMILAR_TO]-(node)
            SET r.score = simil
            RETURN count(r) as created
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(similarity_query).single()
                count = result['created'] if result else 0
                logging.info(f"    Created {count:,} person similarity edges")
                return count
        
        def _create_org_similarity(self) -> int:
            """Create IS_SIMILAR_TO relationships for Organizations."""
            self._ensure_fulltext_index("Organization", "orgName", "organization_orgName")
            
            similarity_query = """
            MATCH (o:Organization)
            WHERE o.orgName IS NOT NULL AND o.orgName <> ''
            WITH o, o.orgName as name
            WITH o, name, [x IN split(name, ' ') WHERE trim(x) <> '' | trim(x) + '~0.65'] as name_words
            WHERE size(name_words) > 0
            CALL db.index.fulltext.queryNodes(
                'organization_orgName',
                apoc.text.join(name_words, ' AND ')
            ) YIELD node, score
            WHERE node <> o AND id(node) > id(o)
            WITH o, node, apoc.text.sorensenDiceSimilarity(name, node.orgName) as simil
            WHERE simil > 0.695
            MERGE (o)-[r:IS_SIMILAR_TO]-(node)
            SET r.score = simil
            RETURN count(r) as created
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(similarity_query).single()
                count = result['created'] if result else 0
                logging.info(f"    Created {count:,} org similarity edges")
                return count
        
        def _ensure_fulltext_index(self, label: str, property: str, index_name: str):
            """Create fulltext index if it doesn't exist."""
            with self._driver.session(database=self._database) as session:
                session.run(f"""
                    CREATE FULLTEXT INDEX {index_name} IF NOT EXISTS
                    FOR (n:{label}) ON EACH [n.{property}]
                """)
        
        # =====================================================================
        # CLUSTERING
        # =====================================================================
        
        def _run_clustering(
            self, 
            node_label: str = "PersonRecord",
            graph_name: str = "clusterGraph",
            use_louvain: bool = True
        ):
            """Run clustering algorithm on specified node type."""
            # Project graph - returns False if no edges
            has_edges = self._project_graph(node_label, graph_name)
            
            if not has_edges:
                logging.info(f"    Skipping clustering for {node_label} - no similarity edges")
                return
            
            # Run algorithm
            if use_louvain:
                self._run_louvain(graph_name, node_label)
            else:
                self._run_wcc(graph_name, node_label)
            
            # Clean up
            self._delete_projection(graph_name)
        
        def _project_graph(self, node_label: str, graph_name: str) -> bool:
            """Project graph for GDS algorithms. Returns True if projection succeeded."""
            # Drop existing projection
            try:
                with self._driver.session(database=self._database) as session:
                    session.run(f"CALL gds.graph.drop('{graph_name}', false)")
            except Exception:
                pass
            
            # Check for edges
            check_query = f"""
            MATCH (n:{node_label})-[:IS_SIMILAR_TO]-()
            RETURN count(n) as count LIMIT 1
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(check_query).single()
                has_edges = result['count'] > 0 if result else False
            
            if not has_edges:
                logging.warning(f"    No {node_label} nodes with IS_SIMILAR_TO edges")
                return False
            
            # Project with edge weights for Louvain
            project_query = f"""
            CALL gds.graph.project(
                '{graph_name}',
                '{node_label}',
                {{
                    IS_SIMILAR_TO: {{
                        orientation: 'UNDIRECTED',
                        properties: ['score']
                    }}
                }}
            )
            """
            with self._driver.session(database=self._database) as session:
                session.run(project_query)
            return True
        
        def _run_louvain(self, graph_name: str, node_label: str):
            """Run Louvain community detection with edge weights."""
            louvain_query = f"""
            CALL gds.louvain.stream('{graph_name}', {{
                relationshipWeightProperty: 'score'
            }})
            YIELD nodeId, communityId
            WITH gds.util.asNode(nodeId) as n, communityId
            SET n.componentId = toString(communityId)
            """
            with self._driver.session(database=self._database) as session:
                session.run(louvain_query)
            logging.info(f"    Ran Louvain clustering for {node_label}")
        
        def _run_wcc(self, graph_name: str, node_label: str):
            """Run Weakly Connected Components."""
            wcc_query = f"""
            CALL gds.wcc.stream('{graph_name}')
            YIELD nodeId, componentId
            WITH gds.util.asNode(nodeId) as n, componentId
            SET n.componentId = toString(componentId)
            """
            with self._driver.session(database=self._database) as session:
                session.run(wcc_query)
            logging.info(f"    Ran WCC clustering for {node_label}")
        
        def _delete_projection(self, graph_name: str):
            """Delete GDS projection."""
            try:
                with self._driver.session(database=self._database) as session:
                    session.run(f"CALL gds.graph.drop('{graph_name}', false)")
            except Exception:
                pass
        
        # =====================================================================
        # CLUSTER CREATION
        # =====================================================================
        
        def _create_person_clusters(self) -> int:
            """Create Person entities from clustered PersonRecords."""
            
            # Handle records with componentId (clustered)
            clustered_query = """
            MATCH (pr:PersonRecord)
            WHERE pr.componentId IS NOT NULL
            WITH pr.componentId as clusterId, collect(pr) as records
            
            MERGE (p:Person {clusterId: clusterId})
            SET p.recordCount = size(records)
            
            WITH p, records
            UNWIND records as pr
            MERGE (pr)-[:RECORD_RESOLVED_TO]->(p)
            
            RETURN count(DISTINCT p) as clusters
            """
            
            # Handle singletons (no componentId)
            singleton_query = """
            MATCH (pr:PersonRecord)
            WHERE pr.componentId IS NULL
              AND NOT (pr)-[:RECORD_RESOLVED_TO]->()
            
            CREATE (p:Person {clusterId: 'singleton_' + pr.id, recordCount: 1})
            CREATE (pr)-[:RECORD_RESOLVED_TO]->(p)
            
            RETURN count(p) as singletons
            """
            
            with self._driver.session(database=self._database) as session:
                result1 = session.run(clustered_query).single()
                clusters = result1['clusters'] if result1 else 0
                
                result2 = session.run(singleton_query).single()
                singletons = result2['singletons'] if result2 else 0
            
            total = clusters + singletons
            logging.info(f"    Created {total:,} Person entities ({clusters:,} clusters, {singletons:,} singletons)")
            return total
        
        def _create_org_clusters(self) -> int:
            """Create OrganizationGroup entities from clustered Organizations."""
            
            # Handle records with componentId (clustered)
            clustered_query = """
            MATCH (o:Organization)
            WHERE o.componentId IS NOT NULL
            WITH o.componentId as clusterId, collect(o) as records
            
            MERGE (og:OrganizationGroup {clusterId: clusterId})
            SET og.recordCount = size(records)
            
            WITH og, records
            UNWIND records as o
            MERGE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
            
            RETURN count(DISTINCT og) as clusters
            """
            
            # Handle singletons
            singleton_query = """
            MATCH (o:Organization)
            WHERE o.componentId IS NULL
              AND NOT (o)-[:BELONGS_TO_ORG_GROUP]->()
            
            CREATE (og:OrganizationGroup {clusterId: 'singleton_' + o.id, recordCount: 1})
            CREATE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
            
            RETURN count(og) as singletons
            """
            
            with self._driver.session(database=self._database) as session:
                result1 = session.run(clustered_query).single()
                clusters = result1['clusters'] if result1 else 0
                
                result2 = session.run(singleton_query).single()
                singletons = result2['singletons'] if result2 else 0
            
            total = clusters + singletons
            logging.info(f"    Created {total:,} OrganizationGroup entities ({clusters:,} clusters, {singletons:,} singletons)")
            return total
        
        # =====================================================================
        # CROSS-ENTITY RELATIONSHIPS (NEW)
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
        # BACKWARD COMPATIBILITY - Original import methods
        # =====================================================================
        
        def import_initial_load(self, filepath: str) -> Dict[str, int]:
            """
            Import day 0 records (initial load) - PEOPLE ONLY.
            
            For integrated import with orgs, use import_integrated_data() instead.
            """
            logging.info("Starting initial load (day 0) - People only...")
            
            self._safe_track_step_start("import_person_records_legacy")
            try:
                self._import_person_records_legacy(filepath, batch_day=0)
                self._safe_track_step_end(success=True)
            except Exception as e:
                self._safe_track_step_end(success=False, error=str(e))
                raise
            
            self._safe_track_step_start("create_person_similarity")
            try:
                sim_count = self._create_person_similarity()
                self.import_stats['person_similarity_relationships'] = sim_count
                self._safe_track_step_end(success=True)
            except Exception as e:
                self._safe_track_step_end(success=False, error=str(e))
                raise
            
            self._safe_track_step_start("run_person_clustering")
            try:
                self._run_clustering(node_label="PersonRecord", graph_name="personCluster", use_louvain=self.use_louvain)
                self._safe_track_step_end(success=True)
            except Exception as e:
                self._safe_track_step_end(success=False, error=str(e))
                raise
            
            self._safe_track_step_start("create_person_clusters")
            try:
                cluster_count = self._create_person_clusters()
                self.import_stats['person_clusters_created'] = cluster_count
                self._safe_track_step_end(success=True)
            except Exception as e:
                self._safe_track_step_end(success=False, error=str(e))
                raise
            
            logging.info(f"Initial load complete: {self.import_stats}")
            return self.import_stats
        
        def _import_person_records_legacy(
            self, 
            filepath: str, 
            batch_day: Optional[int] = None
        ):
            """
            Import PersonRecord nodes using LEGACY field names.
            
            Supports old synthetic_data_generator.py output format:
            - Owner First Name, Owner Last Name, Owner Middle Initial
            - Account Number, Title, DATA_SOURCE
            """
            
            import_query = """
            UNWIND $batch as item
            MERGE (n:PersonRecord {id: item.RECORD_ID})
            SET n.firstName = CASE WHEN item.`Owner First Name` = '' THEN NULL 
                                   ELSE item.`Owner First Name` END
            SET n.lastName = CASE WHEN item.`Owner Last Name` = '' THEN NULL 
                                  ELSE item.`Owner Last Name` END
            SET n.middleName = CASE WHEN item.`Owner Middle Initial` = '' THEN NULL 
                                    ELSE item.`Owner Middle Initial` END
            SET n.fullName = CASE
                WHEN trim(coalesce(item.`Owner First Name`, '') + ' ' +
                         coalesce(item.`Owner Middle Initial`, '') + ' ' +
                         coalesce(item.`Owner Last Name`, '')) IN ['', ' '] THEN NULL
                ELSE trim(
                    coalesce(item.`Owner First Name`, '') + ' ' +
                    coalesce(item.`Owner Middle Initial`, '') + ' ' +
                    coalesce(item.`Owner Last Name`, '')
                )
            END
            SET n.source = item.DATA_SOURCE
            SET n.employerId = item.`Account Number`
            SET n.title = item.Title
            SET n.trueEntityId = item.TRUE_ENTITY_ID
            SET n.batchDay = toInteger(item.BATCH_DAY)
            """
            
            size = self.get_csv_size(filepath, batch_day)
            rows = self.get_rows(filepath, batch_day)
            self.batch_store(import_query, rows, size=size)
            self.import_stats['person_records_imported'] = size
        
        # =====================================================================
        # EVALUATION HELPERS
        # =====================================================================
        
        def get_person_clusters(self) -> Dict[str, List[str]]:
            """Get current Person clusters for evaluation."""
            clusters = {}
            
            query = """
            MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
            RETURN p.clusterId as cluster_id, collect(pr.id) as record_ids
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(query)
                for record in result:
                    clusters[record['cluster_id']] = record['record_ids']
            
            return clusters
        
        def get_org_clusters(self) -> Dict[str, List[str]]:
            """Get current Organization clusters for evaluation."""
            clusters = {}
            
            query = """
            MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
            RETURN og.clusterId as cluster_id, collect(o.id) as record_ids
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(query)
                for record in result:
                    clusters[record['cluster_id']] = record['record_ids']
            
            return clusters
        
        def get_cross_entity_links(self) -> Dict[str, str]:
            """Get Person→Organization links."""
            links = {}
            
            query = """
            MATCH (p:Person)-[:WORKS_FOR_ORG]->(o:Organization)
            RETURN p.clusterId as person_id, o.id as org_id
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(query)
                for record in result:
                    links[record['person_id']] = record['org_id']
            
            return links
        
        def get_clusters_by_true_entity(self, entity_type: str = "Person") -> Dict[str, List[str]]:
            """Get clusters grouped by TRUE_ENTITY_ID for debugging."""
            if entity_type == "Person":
                query = """
                MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
                RETURN pr.trueEntityId as true_entity, collect(DISTINCT p.clusterId) as clusters
                """
            else:
                query = """
                MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
                RETURN o.trueEntityId as true_entity, collect(DISTINCT og.clusterId) as clusters
                """
            
            result_map = {}
            with self._driver.session(database=self._database) as session:
                result = session.run(query)
                for record in result:
                    result_map[record['true_entity']] = record['clusters']
            
            return result_map
        
        def clear_all_data(self):
            """Clear all data from synthetic database."""
            with self._driver.session(database=self._database) as session:
                session.run("MATCH (n) DETACH DELETE n")
            logging.info("Cleared all data from database")
    
    return SyntheticImporter


# =============================================================================
# STANDALONE USAGE
# =============================================================================

class MinimalBaseImporter:
    """Minimal base importer for standalone testing."""
    
    def __init__(self):
        self._driver = None
        self._database = "synthetic"
        self._batch_size = 1000
    
    def connect(self, uri: str, user: str, password: str):
        from neo4j import GraphDatabase
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
    
    def close(self):
        if self._driver:
            self._driver.close()
    
    def batch_store(self, query: str, rows: Iterator, size: int = 0):
        """Simple batch store implementation."""
        batch = []
        
        with self._driver.session(database=self._database) as session:
            for row in rows:
                batch.append(row)
                
                if len(batch) >= self._batch_size:
                    session.run(query, {'batch': batch})
                    batch = []
            
            if batch:
                session.run(query, {'batch': batch})


def create_standalone_importer(database: str = "synthetic", use_louvain: bool = True):
    """Create importer using minimal base for testing."""
    SyntheticImporter = synthetic_importer_factory(MinimalBaseImporter, "neo4j")
    importer = SyntheticImporter(database=database, use_louvain=use_louvain)
    return importer


# =============================================================================
# MAIN / CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Import integrated synthetic data")
    parser.add_argument('--person-file', required=True, help='Path to synthetic_person_records.csv')
    parser.add_argument('--org-file', help='Path to synthetic_org_records.csv (optional)')
    parser.add_argument('--uri', default='bolt://localhost:7687')
    parser.add_argument('--user', default='neo4j')
    parser.add_argument('--password', required=True)
    parser.add_argument('--database', default='synthetic')
    parser.add_argument('--day', type=int, default=-1, help='Batch day to import (-1 for all days)')
    parser.add_argument('--clear', action='store_true', help='Clear database before import')
    
    args = parser.parse_args()
    
    # Create importer
    importer = create_standalone_importer(database=args.database)
    importer.connect(args.uri, args.user, args.password)
    
    try:
        if args.clear:
            importer.clear_all_data()
        
        # Convert -1 to None for "all days"
        batch_day = None if args.day < 0 else args.day
        
        # Import integrated data
        stats = importer.import_integrated_data(
            person_file=args.person_file,
            org_file=args.org_file,
            batch_day=batch_day
        )
        
        print(f"\n{'=' * 60}")
        print("IMPORT SUMMARY")
        print(f"{'=' * 60}")
        
        # Show cluster summary
        person_clusters = importer.get_person_clusters()
        print(f"Person clusters: {len(person_clusters)}")
        
        if args.org_file:
            org_clusters = importer.get_org_clusters()
            print(f"Organization clusters: {len(org_clusters)}")
            
            cross_links = importer.get_cross_entity_links()
            print(f"Cross-entity links: {len(cross_links)}")
        
    finally:
        importer.close()