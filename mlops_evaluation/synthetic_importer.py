"""
Synthetic Data Importer for Experiments

This module provides importers for synthetic data that mirror the patterns
in your existing owners.py, employees.py, and batch_owners.py.

Two importers are provided:
1. SyntheticFullImporter - Full load (like owners.py)
2. SyntheticBatchImporter - Incremental updates (like batch_owners.py)

Usage:
    from mlops_evaluation.synthetic_importer import synthetic_importer_factory
    
    # Create importer using your base class
    SyntheticImporter = synthetic_importer_factory(YourBaseImporter, "neo4j")
    importer = SyntheticImporter()
    
    # Import day 0 (initial load)
    importer.import_initial_load("data/synthetic/synthetic_records.csv")
    
    # Import day N (incremental)
    importer.import_day("data/synthetic/synthetic_records.csv", day=5)
"""

import csv
import logging
from typing import Iterator, Dict, Any, List, Optional

logging.basicConfig(level=logging.INFO)


def synthetic_importer_factory(base_importer_cls, backend: str):
    """
    Factory to create SyntheticImporter using your base importer class.
    
    Mirrors the pattern in your batch_owners.py:
        chi_people_batch_importer_factory(base_importer_cls, backend)
    
    Args:
        base_importer_cls: Your BaseImporter class (with batch_store, _driver, etc.)
        backend: Backend identifier (e.g., "neo4j")
        
    Returns:
        SyntheticImporter class
    """
    
    class SyntheticImporter(base_importer_cls):
        """
        Importer for synthetic data that supports both full and incremental loads.
        
        Combines patterns from:
        - owners.py (full import with batch_store)
        - batch_owners.py (incremental with NewRecord labels and affected tracking)
        """
        
        def __init__(self, database: str = "synthetic", use_louvain: bool = True):
            super().__init__()
            self.backend = backend
            self._database = database  # Use separate database for experiments
            self.use_louvain = use_louvain  # Clustering algorithm: True=Louvain, False=WCC
            
            # Track import statistics
            self.import_stats = {
                'records_imported': 0,
                'similarity_relationships': 0,
                'clusters_created': 0,
                'affected_records': 0,
            }
        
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
            """
            Yield rows from CSV, optionally filtered by batch day.
            
            Args:
                filepath: Path to synthetic_records.csv
                batch_day: If provided, only yield records for this day
            """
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
        # FULL IMPORT (Day 0 / Initial Load)
        # =====================================================================
        
        def import_initial_load(self, filepath: str) -> Dict[str, int]:
            """
            Import day 0 records (initial load).
            
            Mirrors owners.py pattern: full import with batch_store.
            
            Args:
                filepath: Path to synthetic_records.csv
                
            Returns:
                Dict with import statistics
            """
            logging.info("Starting initial load (day 0)...")
            
            # Step 1: Import PersonRecord nodes
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Import PersonRecord nodes")
            try:
                logging.info("  Importing PersonRecord nodes...")
                self._import_person_records(filepath, batch_day=0)
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 2: Create similarity relationships
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Create similarity relationships")
            try:
                logging.info("  Creating similarity relationships...")
                sim_count = self._create_all_similarity()
                self.import_stats['similarity_relationships'] = sim_count
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 3: Run clustering (Louvain with edge weights)
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Run clustering")
            try:
                logging.info("  Running clustering...")
                self._run_clustering(node_label="PersonRecord", use_louvain=self.use_louvain)
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 4: Create Person clusters
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Create Person clusters")
            try:
                logging.info("  Creating Person clusters...")
                cluster_count = self._create_person_clusters()
                self.import_stats['clusters_created'] = cluster_count
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            logging.info(f"Initial load complete: {self.import_stats}")
            return self.import_stats
        
        def _import_person_records(
            self, 
            filepath: str, 
            batch_day: Optional[int] = None
        ):
            """Import PersonRecord nodes from CSV."""
            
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
            self.import_stats['records_imported'] = size
        
        def _create_all_similarity(self) -> int:
            """
            Create IS_SIMILAR_TO relationships for all records.
            
            Uses full-text search + Sørensen-Dice similarity.
            Mirrors people_cluster.py logic.
            """
            # First, ensure fulltext index exists
            self._ensure_fulltext_index()
            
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
                return result['created'] if result else 0
        
        def _ensure_fulltext_index(self):
            """Create fulltext index if it doesn't exist."""
            with self._driver.session(database=self._database) as session:
                session.run("""
                    CREATE FULLTEXT INDEX person_record_fullName IF NOT EXISTS
                    FOR (pr:PersonRecord) ON EACH [pr.fullName]
                """)
        
        def _project_wcc_graph(self, node_label: str = "PersonRecord"):
            """Project graph for WCC algorithm."""
            # First, drop existing projection if it exists
            try:
                with self._driver.session(database=self._database) as session:
                    session.run("CALL gds.graph.drop('personWcc', false)")
            except Exception:
                pass  # Projection doesn't exist, that's fine
            
            # Check if there are any nodes with edges to project
            check_query = f"""
            MATCH (n:{node_label})-[:IS_SIMILAR_TO]-()
            RETURN count(n) as count LIMIT 1
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(check_query).single()
                has_edges = result['count'] > 0 if result else False
            
            if not has_edges:
                raise ValueError(f"No {node_label} nodes with IS_SIMILAR_TO edges to project")
            
            project_query = f"""
            CALL gds.graph.project(
                'personWcc',
                '{node_label}',
                {{
                    IS_SIMILAR_TO: {{
                        orientation: 'UNDIRECTED'
                    }}
                }}
            )
            """
            with self._driver.session(database=self._database) as session:
                session.run(project_query)
        
        def _run_wcc(self):
            """Run Weakly Connected Components."""
            wcc_query = """
            CALL gds.wcc.stream('personWcc', {})
            YIELD nodeId, componentId
            WITH gds.util.asNode(nodeId) as n, componentId
            SET n.componentId = toString(componentId)
            """
            with self._driver.session(database=self._database) as session:
                session.run(wcc_query)
        
        def _delete_wcc_projection(self):
            """Delete GDS projection."""
            with self._driver.session(database=self._database) as session:
                session.run("CALL gds.graph.drop('personWcc', false)")
        
        def _run_wcc_for_affected_records(self):
            """Run WCC for affected records during incremental update."""
            try:
                self._project_wcc_graph(node_label="AffectedPersonRecord")
                wcc_query = """
                WITH apoc.date.currentTimestamp() as timestamp
                CALL gds.wcc.stream('personWcc', {})
                YIELD nodeId, componentId
                WITH gds.util.asNode(nodeId) as n, componentId, timestamp
                WITH n, apoc.text.join([toString(componentId), toString(timestamp)], '___') as component
                SET n.componentId = component
                """
                with self._driver.session(database=self._database) as session:
                    session.run(wcc_query)
                self._delete_wcc_projection()
                logging.info("    Used WCC clustering for affected records")
            except Exception as e:
                logging.warning(f"    WCC failed: {e}")
        
        # =====================================================================
        # LOUVAIN CLUSTERING (Alternative to WCC - better for weighted graphs)
        # =====================================================================
        
        def _project_louvain_graph(self, node_label: str = "PersonRecord"):
            """
            Project graph for Louvain algorithm WITH edge weights.
            
            This mirrors people_cluster.py project_louvain_graph().
            """
            # First, drop existing projection if it exists
            try:
                with self._driver.session(database=self._database) as session:
                    session.run("CALL gds.graph.drop('personLouvain', false)")
            except Exception:
                pass
            
            # Use cypher projection to include edge weights
            project_query = f"""
            MATCH (source:{node_label})-[r:IS_SIMILAR_TO]->(target:{node_label})
            WITH gds.graph.project(
                'personLouvain',
                source,
                target,
                {{ relationshipProperties: r {{ .score }} }},
                {{ undirectedRelationshipTypes: ['*'] }}
            ) AS g
            RETURN g.graphName AS graphName, g.nodeCount AS nodeCount, g.relationshipCount AS relationshipCount
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(project_query).single()
                if result:
                    logging.info(f"  Louvain projection: {result['nodeCount']} nodes, "
                                f"{result['relationshipCount']} relationships")
        
        def _run_louvain(self):
            """
            Run Louvain community detection with edge weights.
            
            This mirrors people_cluster.py run_louvain().
            Uses relationship weights (similarity scores) for better clustering.
            """
            louvain_query = """
            CALL gds.louvain.stream('personLouvain', {
                relationshipWeightProperty: 'score'
            })
            YIELD nodeId, communityId
            WITH gds.util.asNode(nodeId) as n, communityId
            SET n.componentId = toString(communityId)
            RETURN count(*) as nodesProcessed
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(louvain_query).single()
                if result:
                    logging.info(f"  Louvain assigned communities to {result['nodesProcessed']} nodes")
        
        def _delete_louvain_projection(self):
            """Delete Louvain GDS projection."""
            with self._driver.session(database=self._database) as session:
                session.run("CALL gds.graph.drop('personLouvain', false)")
        
        def _run_clustering(self, node_label: str = "PersonRecord", use_louvain: bool = True):
            """
            Run clustering algorithm (Louvain or WCC).
            
            Args:
                node_label: Label of nodes to cluster
                use_louvain: If True, use Louvain (weighted). If False, use WCC.
            """
            if use_louvain:
                logging.info("  Using Louvain clustering (weighted)...")
                try:
                    self._project_louvain_graph(node_label)
                    self._run_louvain()
                    self._delete_louvain_projection()
                except Exception as e:
                    logging.warning(f"  Louvain failed ({e}), falling back to WCC")
                    self._project_wcc_graph(node_label)
                    self._run_wcc()
                    self._delete_wcc_projection()
            else:
                logging.info("  Using WCC clustering...")
                self._project_wcc_graph(node_label)
                self._run_wcc()
                self._delete_wcc_projection()
        
        def _create_person_clusters(self) -> int:
            """Create Person nodes from WCC components."""
            cluster_query = """
            MATCH (n:PersonRecord)
            WHERE n.componentId IS NOT NULL
            WITH n.componentId as component, collect(n) as records
            MERGE (p:Person {clusterId: component})
            WITH p, records
            UNWIND records as n
            MERGE (n)-[:RECORD_RESOLVED_TO]->(p)
            WITH p, collect(n.fullName) as names, collect(n.employerId) as employers
            SET p.fullNames = names,
                p.employerIds = employers,
                p.name = head([x IN names WHERE x IS NOT NULL])
            RETURN count(DISTINCT p) as clusters
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(cluster_query).single()
                return result['clusters'] if result else 0
        
        # =====================================================================
        # INCREMENTAL IMPORT (Days 1-N)
        # Mirrors batch_owners.py pattern
        # =====================================================================
        
        def import_day(self, filepath: str, day: int) -> Dict[str, int]:
            """
            Import records for a specific day (incremental update).
            
            Mirrors batch_owners.py pattern:
            1. Import new records with NewRecord label
            2. Create similarity for new records only
            3. Label affected nodes
            4. Re-cluster affected subgraph
            
            Args:
                filepath: Path to synthetic_records.csv
                day: Day number (1-30)
                
            Returns:
                Dict with import statistics
            """
            logging.info(f"Starting incremental import for day {day}...")
            
            # Reset stats
            self.import_stats = {
                'records_imported': 0,
                'similarity_relationships': 0,
                'clusters_created': 0,
                'affected_records': 0,
            }
            
            # Step 1: Import as NewRecord
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Import new PersonRecord nodes")
            try:
                logging.info("  Importing new PersonRecord nodes...")
                self._import_person_records_as_new(filepath, day)
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 2: Create similarity for new records only
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Create similarity for new records")
            try:
                logging.info("  Creating similarity for new records...")
                sim_count = self._create_new_record_similarity()
                self.import_stats['similarity_relationships'] = sim_count
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 3: Label affected nodes
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Label affected nodes")
            try:
                logging.info("  Labeling affected nodes...")
                affected = self._label_affected_nodes()
                self.import_stats['affected_records'] = affected
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 4: Re-cluster affected
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Re-cluster affected records")
            try:
                logging.info("  Re-clustering affected records...")
                clusters = self._resolve_affected_records()
                self.import_stats['clusters_created'] = clusters
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 5: Cleanup labels
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Cleanup temporary labels")
            try:
                logging.info("  Cleaning up temporary labels...")
                self._cleanup_labels()
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            logging.info(f"Day {day} import complete: {self.import_stats}")
            return self.import_stats
        
        def _import_person_records_as_new(self, filepath: str, batch_day: int):
            """Import records with NewRecord label."""
            
            import_query = """
            UNWIND $batch as item
            MERGE (n:PersonRecord:NewRecord {id: item.RECORD_ID})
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
            self.import_stats['records_imported'] = size
        
        def _create_new_record_similarity(self) -> int:
            """
            Create similarity relationships for NewRecord nodes only.
            
            Only compares new records against all records (not all pairs).
            """
            similarity_query = """
            MATCH (p:PersonRecord:NewRecord)
            WHERE p.fullName IS NOT NULL AND p.fullName <> ''
            WITH p, p.fullName as name
            WITH p, name, [x IN split(name, ' ') WHERE trim(x) <> '' | trim(x) + '~0.65'] as name_words
            WHERE size(name_words) > 0
            CALL db.index.fulltext.queryNodes(
                'person_record_fullName',
                apoc.text.join(name_words, ' AND ')
            ) YIELD node, score
            WHERE node <> p
            WITH p, node, apoc.text.sorensenDiceSimilarity(name, node.fullName) as simil
            WHERE simil > 0.695
            MERGE (p)-[r:IS_SIMILAR_TO]-(node)
            SET r.score = simil
            RETURN count(r) as created
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(similarity_query).single()
                return result['created'] if result else 0
        
        def _label_affected_nodes(self) -> int:
            """
            Label nodes affected by new records.
            
            Affected = existing records that are similar to new records,
            plus their current Person clusters.
            
            Also labels NewRecords that have ANY similarity match (including
            to other NewRecords) so they get processed by WCC.
            """
            # Step 1: Label NewRecords that have ANY similarity match as AffectedPersonRecord
            label_new_with_matches = """
            MATCH (n:NewRecord)-[:IS_SIMILAR_TO]-()
            SET n:AffectedPersonRecord
            RETURN count(n) as count
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(label_new_with_matches).single()
                new_with_matches = result['count'] if result else 0
            
            # Step 2: Label existing records similar to NewRecords, plus their clusters
            label_query = """
            MATCH (n:NewRecord)-[:IS_SIMILAR_TO]-(m:PersonRecord)
            WHERE NOT m:NewRecord
            OPTIONAL MATCH (m)-[:RECORD_RESOLVED_TO]->(p:Person)
            OPTIONAL MATCH (p)<-[:RECORD_RESOLVED_TO]-(x:PersonRecord)
            SET m:AffectedPersonRecord,
                x:AffectedPersonRecord,
                p:AffectedPerson,
                p:OldCluster
            RETURN count(DISTINCT m) + count(DISTINCT x) as affected
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(label_query).single()
                affected_existing = result['affected'] if result else 0
            
            logging.info(f"    Labeled {new_with_matches} new records with matches, "
                        f"{affected_existing} existing affected records")
            
            return affected_existing
        
        def _resolve_affected_records(self) -> int:
            """
            Re-cluster affected records.
            
            Mirrors batch_owners.py resolve_new_records().
            
            Handles three cases:
            1. NewRecords with similarity matches -> re-cluster with WCC
            2. NewRecords without any matches -> create singleton clusters
            3. Existing affected records -> re-cluster with WCC
            """
            # First: Assign componentId to singleton NewRecords (no similarity matches)
            # These won't be in WCC so need manual assignment
            singleton_query = """
            MATCH (n:PersonRecord:NewRecord)
            WHERE NOT (n)-[:IS_SIMILAR_TO]-()
            WITH n, 'singleton_' + n.id + '_' + toString(timestamp()) as component
            SET n.componentId = component
            RETURN count(n) as singletons
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(singleton_query).single()
                singleton_count = result['singletons'] if result else 0
            
            if singleton_count > 0:
                logging.info(f"    Assigned componentId to {singleton_count} singleton new records")
            
            # Check if we have any affected records to cluster
            check_query = """
            MATCH (n:AffectedPersonRecord)
            WHERE (n)-[:IS_SIMILAR_TO]-()
            RETURN count(n) as count
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(check_query).single()
                affected_with_edges = result['count'] if result else 0
            
            if affected_with_edges > 0:
                if self.use_louvain:
                    # Use Louvain clustering (weighted)
                    try:
                        # Drop existing projection
                        try:
                            with self._driver.session(database=self._database) as session:
                                session.run("CALL gds.graph.drop('personLouvainIncr', false)")
                        except Exception:
                            pass
                        
                        # Project with edge weights for Louvain
                        project_query = """
                        MATCH (source:AffectedPersonRecord)-[r:IS_SIMILAR_TO]->(target:AffectedPersonRecord)
                        WITH gds.graph.project(
                            'personLouvainIncr',
                            source,
                            target,
                            { relationshipProperties: r { .score } },
                            { undirectedRelationshipTypes: ['*'] }
                        ) AS g
                        RETURN g.graphName AS graphName, g.nodeCount AS nodeCount
                        """
                        with self._driver.session(database=self._database) as session:
                            session.run(project_query)
                        
                        # Run Louvain with timestamp to ensure unique component IDs
                        louvain_query = """
                        WITH apoc.date.currentTimestamp() as timestamp
                        CALL gds.louvain.stream('personLouvainIncr', {
                            relationshipWeightProperty: 'score'
                        })
                        YIELD nodeId, communityId
                        WITH gds.util.asNode(nodeId) as n, communityId, timestamp
                        WITH n, apoc.text.join([toString(communityId), toString(timestamp)], '___') as component
                        SET n.componentId = component
                        """
                        
                        with self._driver.session(database=self._database) as session:
                            session.run(louvain_query)
                        
                        # Drop projection
                        with self._driver.session(database=self._database) as session:
                            session.run("CALL gds.graph.drop('personLouvainIncr', false)")
                        
                        logging.info("    Used Louvain clustering for affected records")
                        
                    except Exception as e:
                        logging.warning(f"    Louvain failed ({e}), falling back to WCC")
                        # Fallback to WCC
                        self._run_wcc_for_affected_records()
                else:
                    # Use WCC clustering
                    self._run_wcc_for_affected_records()
            else:
                logging.info("    No affected records with edges to re-cluster")
            
            # Create new Person clusters for ALL records that have componentId
            cluster_query = """
            MATCH (n:PersonRecord)
            WHERE (n:AffectedPersonRecord OR n:NewRecord) AND n.componentId IS NOT NULL
            WITH n, n.componentId as component
            MERGE (p:Person:NewCluster {clusterId: component})
            MERGE (n)-[:RECORD_RESOLVED_TO]->(p)
            WITH p, collect(n.fullName) as names, collect(n.employerId) as employers
            SET p.fullNames = names,
                p.employerIds = employers,
                p.name = head([x IN names WHERE x IS NOT NULL])
            RETURN count(DISTINCT p) as clusters
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(cluster_query).single()
                clusters = result['clusters'] if result else 0
            
            # Connect new clusters to old clusters (for provenance)
            connect_query = """
            MATCH (old:Person:OldCluster)<-[rOld:RECORD_RESOLVED_TO]-(n:AffectedPersonRecord)
                  -[:RECORD_RESOLVED_TO]->(new:Person:NewCluster)
            WHERE old <> new
            MERGE (new)-[:REPLACES]->(old)
            DELETE rOld
            """
            
            with self._driver.session(database=self._database) as session:
                session.run(connect_query)
            
            return clusters
        
        def _cleanup_labels(self):
            """Remove temporary labels after incremental update."""
            cleanup_query = """
            MATCH (n:NewRecord) REMOVE n:NewRecord;
            """
            with self._driver.session(database=self._database) as session:
                session.run(cleanup_query)
            
            cleanup_query = """
            MATCH (n:AffectedPersonRecord) REMOVE n:AffectedPersonRecord;
            """
            with self._driver.session(database=self._database) as session:
                session.run(cleanup_query)
            
            cleanup_query = """
            MATCH (p:AffectedPerson) REMOVE p:AffectedPerson;
            """
            with self._driver.session(database=self._database) as session:
                session.run(cleanup_query)
            
            cleanup_query = """
            MATCH (p:OldCluster) REMOVE p:OldCluster;
            """
            with self._driver.session(database=self._database) as session:
                session.run(cleanup_query)
            
            cleanup_query = """
            MATCH (p:NewCluster) REMOVE p:NewCluster;
            """
            with self._driver.session(database=self._database) as session:
                session.run(cleanup_query)
        
        # =====================================================================
        # FULL REBUILD (Alternative to incremental)
        # =====================================================================
        
        def full_rebuild_up_to_day(self, filepath: str, day: int) -> Dict[str, int]:
            """
            Full rebuild including all records up to given day.
            
            Use this for baseline comparison (rebuild strategy).
            
            Args:
                filepath: Path to synthetic_records.csv
                day: Include all records from day 0 to this day
                
            Returns:
                Dict with import statistics
            """
            logging.info(f"Starting full rebuild up to day {day}...")
            
            # Step 1: Clear existing data
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Clear existing data")
            try:
                self._clear_all_data()
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 2: Import all records up to day
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Import PersonRecord nodes")
            try:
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
                
                # Count records up to day
                size = 0
                for row in self.get_rows_up_to_day(filepath, day):
                    size += 1
                
                rows = self.get_rows_up_to_day(filepath, day)
                self.batch_store(import_query, rows, size=size)
                self.import_stats['records_imported'] = size
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 3: Create similarity
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Create similarity relationships")
            try:
                sim_count = self._create_all_similarity()
                self.import_stats['similarity_relationships'] = sim_count
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 4: Run clustering (Louvain with edge weights)
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Run clustering")
            try:
                self._run_clustering(node_label="PersonRecord", use_louvain=self.use_louvain)
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 5: Create clusters
            if hasattr(self, '_track_step_start'):
                self._track_step_start("Create Person clusters")
            try:
                cluster_count = self._create_person_clusters()
                self.import_stats['clusters_created'] = cluster_count
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=True)
            except Exception as e:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=False, error=str(e))
                raise
            
            logging.info(f"Full rebuild complete: {self.import_stats}")
            return self.import_stats
        
        def _clear_all_data(self):
            """Clear all data from synthetic database."""
            with self._driver.session(database=self._database) as session:
                session.run("MATCH (n) DETACH DELETE n")
        
        # =====================================================================
        # EVALUATION HELPERS
        # =====================================================================
        
        def get_current_clusters(self) -> Dict[str, List[str]]:
            """
            Get current clusters for evaluation against ground truth.
            
            Returns:
                Dict mapping cluster_id to list of record_ids
            """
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
        
        def get_clusters_by_true_entity(self) -> Dict[str, List[str]]:
            """
            Get clusters grouped by TRUE_ENTITY_ID for debugging.
            
            Returns:
                Dict mapping true_entity_id to list of cluster_ids the records ended up in
            """
            query = """
            MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
            RETURN pr.trueEntityId as true_entity, collect(DISTINCT p.clusterId) as clusters
            """
            
            result_map = {}
            with self._driver.session(database=self._database) as session:
                result = session.run(query)
                for record in result:
                    result_map[record['true_entity']] = record['clusters']
            
            return result_map
    
    return SyntheticImporter


# =============================================================================
# STANDALONE USAGE (for testing without your base importer)
# =============================================================================

class MinimalBaseImporter:
    """
    Minimal base importer for standalone testing.
    Replace with your actual base importer in production.
    """
    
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


# Factory for standalone testing
def create_standalone_importer(database: str = "synthetic", use_louvain: bool = True):
    """
    Create importer using minimal base for testing.
    
    Args:
        database: Neo4j database name
        use_louvain: If True, use Louvain clustering. If False, use WCC.
    """
    SyntheticImporter = synthetic_importer_factory(MinimalBaseImporter, "neo4j")
    importer = SyntheticImporter(database=database, use_louvain=use_louvain)
    return importer


# =============================================================================
# MAIN / EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Import synthetic data")
    parser.add_argument('--data', required=True, help='Path to synthetic_records.csv')
    parser.add_argument('--uri', default='bolt://localhost:7687')
    parser.add_argument('--user', default='neo4j')
    parser.add_argument('--password', required=True)
    parser.add_argument('--database', default='synthetic')
    parser.add_argument('--day', type=int, default=0, help='Day to import (0 for initial load)')
    parser.add_argument('--mode', choices=['initial', 'incremental', 'rebuild'], 
                        default='initial', help='Import mode')
    
    args = parser.parse_args()
    
    # Create importer
    importer = create_standalone_importer(database=args.database)
    importer.connect(args.uri, args.user, args.password)
    
    try:
        if args.mode == 'initial':
            stats = importer.import_initial_load(args.data)
        elif args.mode == 'incremental':
            stats = importer.import_day(args.data, args.day)
        elif args.mode == 'rebuild':
            stats = importer.full_rebuild_up_to_day(args.data, args.day)
        
        print(f"\nImport complete: {stats}")
        
        # Show cluster summary
        clusters = importer.get_current_clusters()
        print(f"Total clusters: {len(clusters)}")
        
    finally:
        importer.close()