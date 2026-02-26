"""
Batch People Entity Resolution - Multi-DB Version

Runs entity resolution clustering on existing PersonRecord nodes in the graph.
Does NOT import data - works on data already imported by owners.py, employees.py, etc.

Supports: Neo4j, Memgraph, FalkorDB, TuringDB (with Python fallback)

Data Model:
- PersonRecord: Record layer (already in graph)
- Person: Resolved entity (created by this script)
- Relationship: PersonRecord-[:RECORD_RESOLVED_TO]->Person

Algorithm support by backend:
- Neo4j: Exact match + GDS WCC (or Louvain with --no-wcc)
- Memgraph: Exact match + MAGE WCC (or Louvain with --no-wcc)  
- FalkorDB: Exact match (or jaroWinkler if FLEX installed) + algo.wcc (or labelPropagation)
- TuringDB: Python NetworkX fallback (slower)

For fair benchmarking, use --use-wcc (default) on all backends.

Usage:
    # First import data
    python -m factory_multidb.owners --backend memgraph --file owners.csv
    python -m factory_multidb.employees --backend memgraph --file employees.csv
    
    # Then run entity resolution
    python -m factory_multidb.batch_people --backend memgraph
    python -m factory_multidb.batch_people --backend falkordb --threshold 0.90
"""

import logging
from typing import Dict, Any, Tuple

from util.backend_adapter import get_adapter, BackendAdapter
from profilers.timing_profiler import TimingProfilerMixin


def chi_batch_people_factory(base_cls, backend: str):
    """
    Factory function that creates a ChicagoBatchPeopleResolver class
    configured for the specified backend.
    
    This class runs entity resolution on existing PersonRecord nodes,
    it does NOT import data from files.
    """
    
    adapter = get_adapter(backend)

    class ChicagoBatchPeopleResolver(TimingProfilerMixin, base_cls):
        """
        Entity resolution for PersonRecord nodes.
        Runs on existing graph data - does NOT import from files.
        """
        
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.adapter: BackendAdapter = adapter
            
            # Configuration
            self.similarity_threshold = 0.85  # Default, can be overridden
            self.use_louvain = False  # WCC by default (fair benchmark); set True for Louvain/LabelProp
            
            # Initialize timing profiler
            self._init_timing_profiler("ChicagoBatchPeopleResolver")
            
            # Metrics tracking
            self.entity_metrics = {
                "records_in_graph": 0,
                "similarity_edges": 0,
                "clusters_created": 0,
                "singleton_clusters": 0,
            }

        # =====================================================================
        # Graph Queries
        # =====================================================================
        
        def get_record_count(self) -> int:
            """Count PersonRecord nodes in the graph."""
            if self.backend in ("neo4j", "memgraph"):
                session_args = {}
                if self.backend == "neo4j":
                    session_args['database'] = getattr(self, '_database', None)
                with self._driver.session(**session_args) as session:
                    result = session.run("MATCH (p:PersonRecord) RETURN count(p) as cnt").single()
                    return result['cnt'] if result else 0
            elif self.backend == "falkordb":
                result = self._graph.query("MATCH (p:PersonRecord) RETURN count(p) as cnt")
                return result.result_set[0][0] if result.result_set else 0
            elif self.backend == "turingdb":
                df = self._client.query("MATCH (p:PersonRecord) RETURN count(p) as cnt")
                return int(df['cnt'].iloc[0]) if not df.empty else 0
            return 0

        def _cleanup_old_resolution(self) -> None:
            """Remove old entity resolution data before re-running."""
            logging.info("Cleaning up old entity resolution data...")
            
            if self.backend in ("neo4j", "memgraph"):
                session_args = {}
                if self.backend == "neo4j":
                    session_args['database'] = getattr(self, '_database', None)
                with self._driver.session(**session_args) as session:
                    # Delete old Person nodes and relationships
                    session.run("MATCH (p:Person) DETACH DELETE p")
                    # Delete old similarity edges
                    session.run("MATCH ()-[r:IS_SIMILAR_TO]-() DELETE r")
                    # Remove old componentId
                    session.run("MATCH (pr:PersonRecord) REMOVE pr.componentId")
                    
            elif self.backend == "falkordb":
                # Delete old Person nodes and relationships
                self._graph.query("MATCH (p:Person) DETACH DELETE p")
                # Delete old similarity edges
                self._graph.query("MATCH ()-[r:IS_SIMILAR_TO]-() DELETE r")
                # Remove old componentId
                self._graph.query("MATCH (pr:PersonRecord) SET pr.componentId = NULL")
                
            elif self.backend == "turingdb":
                change = self.new_change()
                self.checkout(change=change)
                self._client.query("MATCH (p:Person) DETACH DELETE p")
                self._client.query("MATCH ()-[r:IS_SIMILAR_TO]-() DELETE r")
                self._client.query("MATCH (pr:PersonRecord) REMOVE pr.componentId")
                self._client.query("COMMIT")
                self._client.query("CHANGE SUBMIT")
                self.checkout()
            
            logging.info("  Cleanup complete")

        # =====================================================================
        # Schema Setup (Backend-Aware)
        # =====================================================================
        
        def set_constraints(self) -> None:
            """Create constraints and indexes for Person entities and clustering."""
            queries = [
                # Person entity constraints
                self.adapter.unique_constraint("Person", "clusterId", "person_cluster_id"),
                
                # Index for componentId (used in clustering)
                self.adapter.index("PersonRecord", "componentId", "person_record_component_id"),
            ]
            
            # Memgraph needs explicit indexes for constraint properties
            if self.backend == "memgraph":
                queries.append(self.adapter.index("Person", "clusterId"))
            
            # Fulltext index for similarity search (Neo4j/FalkorDB)
            if self.adapter.supports_fulltext():
                queries.append(
                    self.adapter.fulltext_index("PersonRecord", ["fullName"], "person_record_fullName")
                )
            
            self._execute_schema_queries(queries)

        def _execute_schema_queries(self, queries: list) -> None:
            """Execute schema queries based on backend type."""
            queries = [q for q in queries if q and q.strip()]
            
            if not queries:
                logging.info("No schema queries for this backend.")
                return

            if self.backend == "turingdb":
                try:
                    change = self.new_change()
                    self.checkout(change=change)
                    for query in queries:
                        try:
                            self._client.query(query)
                        except Exception as e:
                            logging.warning(f"Schema query failed: {e}")
                    self._client.query("COMMIT")
                    self._client.query("CHANGE SUBMIT")
                    self.checkout()
                except Exception as e:
                    logging.error(f"Schema setup failed: {e}")
                    
            elif self.backend == "neo4j":
                with self._driver.session(database=getattr(self, '_database', None)) as session:
                    for query in queries:
                        try:
                            session.run(query)
                        except Exception as e:
                            logging.warning(f"Schema query failed: {e}")

            elif self.backend == "memgraph":
                with self._driver.session() as session:
                    for query in queries:
                        try:
                            session.run(query)
                        except Exception as e:
                            logging.warning(f"Schema query failed: {e}")
                            
            elif self.backend == "falkordb":
                for query in queries:
                    try:
                        self._graph.query(query)
                    except Exception as e:
                        logging.warning(f"Schema query failed: {e}")

        # =====================================================================
        # Similarity Edge Creation (Backend-Specific)
        # =====================================================================
        
        def create_similarity_edges(self) -> int:
            """Create IS_SIMILAR_TO relationships based on name similarity."""
            logging.info(f"Creating similarity edges (exact name match)...")
            
            if self.backend == "neo4j":
                return self._create_similarity_neo4j()
            elif self.backend == "memgraph":
                return self._create_similarity_memgraph()
            elif self.backend == "falkordb":
                return self._create_similarity_falkordb()
            elif self.backend == "turingdb":
                return self._create_similarity_python()
            else:
                raise ValueError(f"Unsupported backend: {self.backend}")

        def _create_similarity_neo4j(self) -> int:
            """Create similarity edges using exact fullName match."""
            query = """
            MATCH (p1:PersonRecord), (p2:PersonRecord)
            WHERE p1.fullName IS NOT NULL 
              AND p2.fullName IS NOT NULL
              AND id(p1) < id(p2)
              AND p1.fullName = p2.fullName
            MERGE (p1)-[r:IS_SIMILAR_TO]-(p2)
            SET r.score = 1.0
            RETURN count(r) as created
            """
            
            with self._driver.session(database=getattr(self, '_database', None)) as session:
                result = session.run(query).single()
                count = result['created'] if result else 0
                
            self.entity_metrics["similarity_edges"] = count
            logging.info(f"  Created {count:,} similarity edges (Neo4j exact match)")
            return count

        def _create_similarity_memgraph(self) -> int:
            """Create similarity edges using Cypher-based comparison."""
            # Memgraph: exact match + substring matching as approximation
            query = """
            MATCH (p1:PersonRecord), (p2:PersonRecord)
            WHERE p1.fullName IS NOT NULL 
              AND p2.fullName IS NOT NULL
              AND id(p1) < id(p2)
              AND p1.fullName = p2.fullName
            MERGE (p1)-[r:IS_SIMILAR_TO]-(p2)
            SET r.score = 1.0
            RETURN count(r) as created
            """
            
            with self._driver.session() as session:
                result = session.run(query).single()
                count = result['created'] if result else 0
            
            self.entity_metrics["similarity_edges"] = count
            logging.info(f"  Created {count:,} similarity edges (Memgraph exact match)")
            return count

        def _create_similarity_falkordb(self) -> int:
            """Create similarity edges using FalkorDB."""
            # First, try FLEX text.jaroWinkler (if installed)
            try:
                query = f"""
                MATCH (p1:PersonRecord), (p2:PersonRecord)
                WHERE p1.fullName IS NOT NULL 
                  AND p2.fullName IS NOT NULL
                  AND id(p1) < id(p2)
                WITH p1, p2, text.jaroWinkler(p1.fullName, p2.fullName) as simil
                WHERE simil > {self.similarity_threshold}
                MERGE (p1)-[r:IS_SIMILAR_TO]-(p2)
                SET r.score = simil
                RETURN count(r) as created
                """
                
                result = self._graph.query(query)
                count = result.result_set[0][0] if result.result_set else 0
                
                self.entity_metrics["similarity_edges"] = count
                logging.info(f"  Created {count:,} similarity edges (FalkorDB jaroWinkler)")
                return count
                
            except Exception as e:
                if "Unknown function" in str(e):
                    logging.warning(f"  FLEX library not installed: {e}")
                    logging.info("  Falling back to exact match...")
                    return self._create_similarity_falkordb_exact()
                else:
                    raise

        def _create_similarity_falkordb_exact(self) -> int:
            """Fallback: Create similarity edges using exact fullName match."""
            query = """
            MATCH (p1:PersonRecord), (p2:PersonRecord)
            WHERE p1.fullName IS NOT NULL 
              AND p2.fullName IS NOT NULL
              AND id(p1) < id(p2)
              AND toLower(p1.fullName) = toLower(p2.fullName)
            MERGE (p1)-[r:IS_SIMILAR_TO]-(p2)
            SET r.score = 1.0
            RETURN count(r) as created
            """
            
            result = self._graph.query(query)
            count = result.result_set[0][0] if result.result_set else 0
            
            self.entity_metrics["similarity_edges"] = count
            logging.info(f"  Created {count:,} similarity edges (FalkorDB exact match)")
            return count

        def _create_similarity_python(self) -> int:
            """Create similarity edges using Python (TuringDB fallback)."""
            from difflib import SequenceMatcher
            
            logging.info("  Using Python fallback for similarity...")
            
            # Fetch all records with fullName
            df = self._client.query("""
                MATCH (p:PersonRecord)
                WHERE p.fullName IS NOT NULL
                RETURN p.id as id, p.fullName as name
            """)
            
            if df.empty:
                return 0
            
            records = df.to_dict('records')
            edges = []
            
            # Compare all pairs (O(n^2) - slow for large datasets)
            total_pairs = len(records) * (len(records) - 1) // 2
            logging.info(f"  Comparing {total_pairs:,} pairs...")
            
            for i, r1 in enumerate(records):
                for r2 in records[i+1:]:
                    ratio = SequenceMatcher(None, r1['name'], r2['name']).ratio()
                    if ratio > self.similarity_threshold:
                        edges.append((r1['id'], r2['id'], ratio))
            
            # Create edges in TuringDB
            if edges:
                change = self.new_change()
                self.checkout(change=change)
                
                for id1, id2, score in edges:
                    self._client.query(f"""
                        MATCH (p1:PersonRecord {{id: {id1}}}), (p2:PersonRecord {{id: {id2}}})
                        CREATE (p1)-[:IS_SIMILAR_TO {{score: {score}}}]->(p2)
                    """)
                
                self._client.query("COMMIT")
                self._client.query("CHANGE SUBMIT")
                self.checkout()
            
            count = len(edges)
            self.entity_metrics["similarity_edges"] = count
            logging.info(f"  Created {count:,} similarity edges (Python SequenceMatcher)")
            return count

        # =====================================================================
        # Clustering (Backend-Specific)
        # =====================================================================
        
        def run_clustering(self) -> None:
            """Run community detection clustering."""
            logging.info("Running clustering algorithm...")
            
            if self.backend == "neo4j":
                self._run_clustering_neo4j()
            elif self.backend == "memgraph":
                self._run_clustering_memgraph()
            elif self.backend == "falkordb":
                self._run_clustering_falkordb()
            elif self.backend == "turingdb":
                self._run_clustering_python()
            else:
                raise ValueError(f"Unsupported backend: {self.backend}")

        def _run_clustering_neo4j(self) -> None:
            """Run WCC or Louvain clustering using Neo4j GDS."""
            graph_name = 'peopleGraph'
            
            with self._driver.session(database=getattr(self, '_database', None)) as session:
                # Drop existing projection if any
                try:
                    session.run(f"CALL gds.graph.drop('{graph_name}', false)")
                except:
                    pass
                
                # Check if there are edges to cluster
                result = session.run("""
                    MATCH (:PersonRecord)-[:IS_SIMILAR_TO]-(:PersonRecord)
                    RETURN count(*) as cnt LIMIT 1
                """).single()
                
                if not result or result['cnt'] == 0:
                    logging.info("  No similarity edges to cluster")
                    return
                
                # Create graph projection
                session.run(f"""
                    CALL gds.graph.project('{graph_name}', 'PersonRecord',
                    {{ IS_SIMILAR_TO: {{ orientation: 'UNDIRECTED', properties: ['score'] }} }})
                """)
                
                if getattr(self, 'use_louvain', False):
                    # Louvain (weighted)
                    session.run(f"""
                        CALL gds.louvain.stream('{graph_name}', {{ relationshipWeightProperty: 'score' }})
                        YIELD nodeId, communityId
                        WITH gds.util.asNode(nodeId) as n, communityId
                        SET n.componentId = toString(communityId)
                    """)
                    algo = 'Louvain'
                else:
                    # WCC (default for fair benchmarking)
                    session.run(f"""
                        CALL gds.wcc.stream('{graph_name}')
                        YIELD nodeId, componentId
                        WITH gds.util.asNode(nodeId) as n, componentId
                        SET n.componentId = toString(componentId)
                    """)
                    algo = 'WCC'
                
                # Cleanup
                session.run(f"CALL gds.graph.drop('{graph_name}', false)")
                
            logging.info(f"  Completed {algo} clustering (Neo4j GDS)")

        def _run_clustering_memgraph(self) -> None:
            """Run clustering using Memgraph MAGE."""
            with self._driver.session() as session:
                # Check for edges
                result = session.run("""
                    MATCH (:PersonRecord)-[:IS_SIMILAR_TO]-(:PersonRecord)
                    RETURN count(*) as cnt LIMIT 1
                """).single()
                
                if not result or result['cnt'] == 0:
                    logging.info("  No similarity edges to cluster")
                    return
                
                # Choose algorithm based on use_louvain flag
                if getattr(self, 'use_louvain', False):
                    self._run_louvain_memgraph(session)
                else:
                    self._run_wcc_memgraph(session)

        def _run_louvain_memgraph(self, session) -> None:
            """Run Louvain community detection on Memgraph."""
            try:
                # Use project(p) with path variable - correct Memgraph syntax
                session.run("""
                    MATCH p = (a:PersonRecord)-[e:IS_SIMILAR_TO]-(b:PersonRecord)
                    WITH project(p) AS subgraph
                    CALL community_detection.get(subgraph)
                    YIELD node, community_id
                    SET node.componentId = toString(community_id)
                """)
                logging.info("  Completed Louvain clustering (Memgraph MAGE)")
            except Exception as e:
                logging.warning(f"  MAGE community_detection failed: {e}")
                logging.info("  Falling back to WCC...")
                self._run_wcc_memgraph(session)

        def _run_wcc_memgraph(self, session) -> None:
            """Run WCC on Memgraph."""
            try:
                # Use project(p) with path variable - correct Memgraph syntax
                session.run("""
                    MATCH p = (a:PersonRecord)-[e:IS_SIMILAR_TO]-(b:PersonRecord)
                    WITH project(p) AS subgraph
                    CALL weakly_connected_components.get(subgraph)
                    YIELD node, component_id
                    SET node.componentId = toString(component_id)
                """)
                logging.info("  Completed WCC clustering (Memgraph MAGE)")
            except Exception as e:
                logging.warning(f"  MAGE WCC failed: {e}")
                # Final fallback: NetworkX
                logging.info("  Falling back to Python/NetworkX clustering...")
                self._run_clustering_python_memgraph()

        def _run_clustering_falkordb(self) -> None:
            """Run clustering using FalkorDB."""
            # Check for edges
            result = self._graph.query("""
                MATCH (:PersonRecord)-[:IS_SIMILAR_TO]-(:PersonRecord)
                RETURN count(*) as cnt LIMIT 1
            """)
            
            if not result.result_set or result.result_set[0][0] == 0:
                logging.info("  No similarity edges to cluster")
                return
            
            # Choose algorithm based on use_louvain flag
            if getattr(self, 'use_louvain', False):
                self._run_labelprop_falkordb()
            else:
                self._run_wcc_falkordb()

        def _run_labelprop_falkordb(self) -> None:
            """Run Label Propagation on FalkorDB."""
            try:
                self._graph.query("""
                    CALL algo.labelPropagation({
                        nodeLabels: ['PersonRecord'],
                        relationshipTypes: ['IS_SIMILAR_TO']
                    })
                    YIELD node, communityId
                    SET node.componentId = toString(communityId)
                """)
                logging.info("  Completed Label Propagation (FalkorDB)")
            except Exception as e:
                logging.warning(f"  Label Propagation failed: {e}")
                logging.info("  Falling back to WCC...")
                self._run_wcc_falkordb()

        def _run_wcc_falkordb(self) -> None:
            """Run WCC on FalkorDB."""
            try:
                self._graph.query("""
                    CALL algo.wcc({
                        nodeLabels: ['PersonRecord'],
                        relationshipTypes: ['IS_SIMILAR_TO']
                    })
                    YIELD node, componentId
                    SET node.componentId = toString(componentId)
                """)
                logging.info("  Completed WCC clustering (FalkorDB)")
            except Exception as e:
                logging.error(f"  WCC failed: {e}")

        def _run_clustering_python(self) -> None:
            """Run Louvain clustering using NetworkX (TuringDB fallback)."""
            try:
                import networkx as nx
                from networkx.algorithms.community import louvain_communities
            except ImportError:
                logging.error("NetworkX required. Install with: pip install networkx")
                return
            
            logging.info("  Using NetworkX for clustering...")
            
            # Fetch edges
            df = self._client.query("""
                MATCH (p1:PersonRecord)-[r:IS_SIMILAR_TO]->(p2:PersonRecord)
                RETURN p1.id as source, p2.id as target, r.score as weight
            """)
            
            if df.empty:
                logging.info("  No similarity edges to cluster")
                return
            
            # Build NetworkX graph
            G = nx.Graph()
            for _, row in df.iterrows():
                G.add_edge(row['source'], row['target'], weight=row['weight'])
            
            logging.info(f"  Built graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            
            # Run Louvain
            communities = louvain_communities(G, weight='weight', seed=42)
            
            # Assign component IDs back to TuringDB
            change = self.new_change()
            self.checkout(change=change)
            
            for idx, community in enumerate(communities):
                for node_id in community:
                    self._client.query(f"""
                        MATCH (p:PersonRecord {{id: {node_id}}})
                        SET p.componentId = '{idx}'
                    """)
            
            self._client.query("COMMIT")
            self._client.query("CHANGE SUBMIT")
            self.checkout()
            
            logging.info(f"  Completed Louvain (NetworkX): {len(communities)} communities")

        def _run_clustering_python_memgraph(self) -> None:
            """Run Louvain clustering using NetworkX for Memgraph fallback."""
            try:
                import networkx as nx
                from networkx.algorithms.community import louvain_communities
            except ImportError:
                logging.error("NetworkX required. Install with: pip install networkx")
                return
            
            logging.info("  Using NetworkX for Memgraph clustering...")
            
            # Fetch similarity edges from Memgraph
            with self._driver.session() as session:
                result = session.run("""
                    MATCH (p1:PersonRecord)-[r:IS_SIMILAR_TO]-(p2:PersonRecord)
                    WHERE id(p1) < id(p2)
                    RETURN p1.id as source, p2.id as target, 
                           coalesce(r.score, 1.0) as weight
                """)
                edges = [(r['source'], r['target'], r['weight']) for r in result]
            
            if not edges:
                logging.info("  No similarity edges to cluster")
                return
            
            # Build NetworkX graph
            G = nx.Graph()
            for src, tgt, wt in edges:
                G.add_edge(src, tgt, weight=wt)
            
            logging.info(f"  Built graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            
            # Run Louvain
            communities = louvain_communities(G, weight='weight', seed=42)
            logging.info(f"  Found {len(communities)} communities")
            
            # Write component IDs back to Memgraph
            with self._driver.session() as session:
                for idx, community in enumerate(communities):
                    for node_id in community:
                        session.run("""
                            MATCH (p:PersonRecord {id: $nid})
                            SET p.componentId = $cid
                        """, {'nid': node_id, 'cid': str(idx)})
            
            logging.info(f"  Completed Louvain (NetworkX): {len(communities)} communities")

        # =====================================================================
        # Create Person Clusters
        # =====================================================================
        
        def create_person_clusters(self) -> Tuple[int, int]:
            """Create Person entities from clustered PersonRecords."""
            logging.info("Creating Person clusters...")
            
            if self.backend in ("neo4j", "memgraph"):
                return self._create_clusters_bolt()
            elif self.backend == "falkordb":
                return self._create_clusters_falkordb()
            elif self.backend == "turingdb":
                return self._create_clusters_turingdb()
            else:
                raise ValueError(f"Unsupported backend: {self.backend}")

        def _create_clusters_bolt(self) -> Tuple[int, int]:
            """Create Person clusters for Bolt-based backends.
            
            Split into two phases to avoid OOM on Neo4j:
            1. Multi-record clusters (WHERE size > 1) — bounded, fits in memory
            2. Remaining unresolved nodes as singletons — batched with LIMIT
            
            This handles all clustering algorithms uniformly:
            - GDS/FalkorDB: every node gets componentId (many single-member "clusters")
            - Memgraph project(p): only connected nodes get componentId (rest are NULL)
            Both are caught by the NOT RECORD_RESOLVED_TO check in step 2.
            """
            session_args = {}
            if self.backend == "neo4j":
                session_args['database'] = getattr(self, '_database', None)
            
            with self._driver.session(**session_args) as session:
                # Step 1: Multi-record clusters only (bounded, safe for memory)
                r1 = session.run("""
                    MATCH (pr:PersonRecord) WHERE pr.componentId IS NOT NULL
                    WITH pr.componentId as cid, collect(pr) as records
                    WHERE size(records) > 1
                    MERGE (p:Person {clusterId: cid})
                    SET p.recordCount = size(records)
                    WITH p, records
                    UNWIND records as pr
                    MERGE (pr)-[:RECORD_RESOLVED_TO]->(p)
                    RETURN count(DISTINCT p) as clusters
                """).single()
                clusters = r1['clusters'] if r1 else 0
                
                # Step 2: Everything not yet resolved → singletons (batched)
                # Catches both: NULL componentId (Memgraph) + single-member clusters (GDS)
                singletons = 0
                while True:
                    r2 = session.run("""
                        MATCH (pr:PersonRecord)
                        WHERE NOT (pr)-[:RECORD_RESOLVED_TO]->()
                        WITH pr LIMIT 5000
                        CREATE (p:Person {clusterId: 'singleton_' + toString(pr.id), recordCount: 1})
                        CREATE (pr)-[:RECORD_RESOLVED_TO]->(p)
                        RETURN count(p) as batch_count
                    """).single()
                    batch_count = r2['batch_count'] if r2 else 0
                    if batch_count == 0:
                        break
                    singletons += batch_count
                    logging.info(f"    Singletons batch: {batch_count:,} (total: {singletons:,})")
            
            self.entity_metrics["clusters_created"] = clusters
            self.entity_metrics["singleton_clusters"] = singletons
            logging.info(f"  Clusters: {clusters:,}, Singletons: {singletons:,}")
            
            return clusters, singletons

        def _create_clusters_falkordb(self) -> Tuple[int, int]:
            """Create Person clusters for FalkorDB.
            
            Same split approach as bolt: multi-record clusters first,
            then singletons for remaining unresolved nodes.
            """
            # Step 1: Multi-record clusters only
            result = self._graph.query("""
                MATCH (pr:PersonRecord) WHERE pr.componentId IS NOT NULL
                WITH pr.componentId as cid, collect(pr) as records
                WHERE size(records) > 1
                MERGE (p:Person {clusterId: cid})
                SET p.recordCount = size(records)
                WITH p, records
                UNWIND records as pr
                MERGE (pr)-[:RECORD_RESOLVED_TO]->(p)
                RETURN count(DISTINCT p) as clusters
            """)
            clusters = result.result_set[0][0] if result.result_set else 0
            
            # Step 2: Everything not yet resolved → singletons
            result2 = self._graph.query("""
                MATCH (pr:PersonRecord)
                WHERE NOT (pr)-[:RECORD_RESOLVED_TO]->()
                CREATE (p:Person {clusterId: 'singleton_' + toString(pr.id), recordCount: 1})
                CREATE (pr)-[:RECORD_RESOLVED_TO]->(p)
                RETURN count(p) as singletons
            """)
            singletons = result2.result_set[0][0] if result2.result_set else 0
            
            self.entity_metrics["clusters_created"] = clusters
            self.entity_metrics["singleton_clusters"] = singletons
            logging.info(f"  Clusters: {clusters:,}, Singletons: {singletons:,}")
            
            return clusters, singletons

        def _create_clusters_turingdb(self) -> Tuple[int, int]:
            """Create Person clusters for TuringDB."""
            # Get unique componentIds
            df = self._client.query("""
                MATCH (pr:PersonRecord)
                WHERE pr.componentId IS NOT NULL
                RETURN DISTINCT pr.componentId as cid
            """)
            
            clusters = 0
            if not df.empty:
                change = self.new_change()
                self.checkout(change=change)
                
                for _, row in df.iterrows():
                    cid = row['cid']
                    # Count records in cluster
                    df_cnt = self._client.query(f"""
                        MATCH (pr:PersonRecord {{componentId: '{cid}'}})
                        RETURN count(pr) as cnt
                    """)
                    cnt = df_cnt['cnt'].iloc[0] if not df_cnt.empty else 1
                    
                    # Create Person
                    self._client.query(f"""
                        CREATE (p:Person {{clusterId: '{cid}', recordCount: {cnt}}})
                    """)
                    
                    # Link records
                    self._client.query(f"""
                        MATCH (pr:PersonRecord {{componentId: '{cid}'}}), (p:Person {{clusterId: '{cid}'}})
                        CREATE (pr)-[:RECORD_RESOLVED_TO]->(p)
                    """)
                    clusters += 1
                
                self._client.query("COMMIT")
                self._client.query("CHANGE SUBMIT")
                self.checkout()
            
            # Get singletons
            df2 = self._client.query("""
                MATCH (pr:PersonRecord)
                WHERE pr.componentId IS NULL
                RETURN pr.id as id
            """)
            
            singletons = 0
            if not df2.empty:
                change = self.new_change()
                self.checkout(change=change)
                
                for _, row in df2.iterrows():
                    pid = row['id']
                    self._client.query(f"""
                        CREATE (p:Person {{clusterId: 'singleton_{pid}', recordCount: 1}})
                    """)
                    self._client.query(f"""
                        MATCH (pr:PersonRecord {{id: {pid}}}), (p:Person {{clusterId: 'singleton_{pid}'}})
                        CREATE (pr)-[:RECORD_RESOLVED_TO]->(p)
                    """)
                    singletons += 1
                
                self._client.query("COMMIT")
                self._client.query("CHANGE SUBMIT")
                self.checkout()
            
            self.entity_metrics["clusters_created"] = clusters
            self.entity_metrics["singleton_clusters"] = singletons
            logging.info(f"  Clusters: {clusters:,}, Singletons: {singletons:,}")
            
            return clusters, singletons

        # =====================================================================
        # Main Entry Point
        # =====================================================================
        
        def run_entity_resolution(self) -> Dict[str, Any]:
            """
            Main method - runs entity resolution pipeline on existing PersonRecord nodes.
            
            Steps:
            1. Cleanup old entity resolution data
            2. Setup schema (constraints/indexes for Person, similarity edges)
            3. Count existing PersonRecords
            4. Create similarity edges
            5. Run clustering algorithm
            6. Create Person entities
            """
            # Get record count
            record_count = self.get_record_count()
            if record_count == 0:
                logging.error("No PersonRecord nodes found in graph. Import data first.")
                return self.entity_metrics
            
            self.entity_metrics["records_in_graph"] = record_count
            logging.info(f"Found {record_count:,} PersonRecord nodes in graph")
            
            # Memgraph: Switch to analytical mode
            if self.backend == "memgraph":
                with self._track_step("Switch to ANALYTICAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_ANALYTICAL;")
            
            # Step 0: Cleanup old data
            with self._track_step("Cleanup old entity resolution"):
                self._cleanup_old_resolution()
            
            # Step 1: Schema for Person nodes and similarity
            with self._track_step("Set constraints and indexes"):
                self.set_constraints()
            
            # Step 2: Create similarity edges
            with self._track_step("Create similarity edges", record_count=record_count):
                self.create_similarity_edges()
            
            # Step 3: Clustering
            with self._track_step("Run clustering"):
                self.run_clustering()
            
            # Step 4: Create Person entities
            with self._track_step("Create Person clusters"):
                self.create_person_clusters()
            
            # Memgraph: Switch back
            if self.backend == "memgraph":
                with self._track_step("Switch to TRANSACTIONAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_TRANSACTIONAL;")
            
            # Print summary
            self._print_timing_summary()
            
            # Print entity metrics
            print("\n--- Entity Resolution Metrics ---")
            for key, value in self.entity_metrics.items():
                print(f"  {key}: {value:,}")
            print()
            
            return self.entity_metrics

        # Keep import_data as alias for compatibility
        def import_data(self, filepath: str = None, source: str = None) -> Dict[str, Any]:
            """Alias for run_entity_resolution (ignores file parameters)."""
            if filepath:
                logging.warning("batch_people does not import files. Use owners.py or employees.py first.")
            return self.run_entity_resolution()

        def apply_updates(self) -> None:
            """Placeholder for incremental updates."""
            logging.info("Incremental updates not implemented in multi-db version.")
            pass

    return ChicagoBatchPeopleResolver


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == '__main__':
    import argparse
    import sys
    
    # Import backend mapping
    from importer.graph_importer import (
        Neo4jBaseImporter,
        MemgraphBaseImporter, 
        TuringDBBaseImporter,
        FalkorDBBaseImporter,
    )
    
    BACKEND_MAP = {
        "neo4j": Neo4jBaseImporter,
        "memgraph": MemgraphBaseImporter,
        "turingdb": TuringDBBaseImporter,
        "falkordb": FalkorDBBaseImporter,
    }
    
    parser = argparse.ArgumentParser(
        description="Entity Resolution for PersonRecord nodes (runs on existing graph data)"
    )
    parser.add_argument("--backend", choices=list(BACKEND_MAP.keys()), required=True,
                        help="Which database backend to use")
    parser.add_argument("--threshold", type=float, default=0.85,
                        help="Similarity threshold 0.0-1.0 (default: 0.85)")
    parser.add_argument("--use-wcc", action="store_true", default=True,
                        help="Use WCC for clustering (default: True)")
    parser.add_argument("--use-louvain", action="store_true",
                        help="Use Louvain/LabelProp instead of WCC")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Get resolver class
    base_cls = BACKEND_MAP[args.backend]
    ResolverClass = chi_batch_people_factory(base_cls, args.backend)
    
    # Create and configure resolver
    resolver = ResolverClass()
    resolver.similarity_threshold = args.threshold
    resolver.use_louvain = args.use_louvain
    
    algo_name = 'Louvain/LabelProp' if args.use_louvain else 'WCC'
    logging.info(f"Running entity resolution on {args.backend}...")
    logging.info(f"Similarity threshold: {args.threshold}")
    logging.info(f"Algorithm: {algo_name}")
    
    # Run entity resolution
    resolver.run_entity_resolution()
    resolver.close()