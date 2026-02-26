"""
Batch Organizations Entity Resolution - Multi-DB Version

Runs entity resolution clustering on existing Organization nodes in the graph.
Does NOT import data - works on data already imported by contracts.py, licenses.py, etc.

Supports: Neo4j, Memgraph, FalkorDB, TuringDB (with Python fallback)

Data Model:
- Organization: Record layer (already in graph)
- OrganizationGroup: Resolved entity (created by this script)
- Relationship: Organization-[:BELONGS_TO_ORG_GROUP]->OrganizationGroup

Algorithm support by backend:
- Neo4j: APOC text similarity + GDS Louvain (with optional address matching)
- Memgraph: Custom similarity + MAGE Louvain  
- FalkorDB: text.jaroWinkler + algo.labelPropagation
- TuringDB: Python NetworkX fallback (slower)

Similarity Modes (Neo4j only):
- require_address_match=True (DEFAULT): Low threshold (0.3) + same address required
- require_address_match=False: Higher threshold (0.70), name similarity alone

Non-Neo4j backends always use name-only matching (no APOC for address key cleaning).

Usage:
    # First import data
    python -m factory_multidb.contracts --backend memgraph --file data/contracts.csv
    python -m factory_multidb.licenses  --backend memgraph --file data/licenses.csv
    
    # Then run entity resolution
    python -m factory_multidb.batch_orgs --backend memgraph
    python -m factory_multidb.batch_orgs --backend neo4j --threshold 0.30 --address-match
    python -m factory_multidb.batch_orgs --backend falkordb --threshold 0.70
"""

import logging
from typing import Dict, Any, Tuple

from util.backend_adapter import get_adapter, BackendAdapter
from profilers.timing_profiler import TimingProfilerMixin


def chi_batch_orgs_factory(base_cls, backend: str):
    """
    Factory function that creates a ChicagoBatchOrgsResolver class
    configured for the specified backend.
    
    This class runs entity resolution on existing Organization nodes,
    it does NOT import data from files.
    """
    
    adapter = get_adapter(backend)

    class ChicagoBatchOrgsResolver(TimingProfilerMixin, base_cls):
        """
        Entity resolution for Organization nodes.
        Runs on existing graph data - does NOT import from files.
        """
        
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.adapter: BackendAdapter = adapter
            
            # Configuration
            self.similarity_threshold = 0.70
            self.use_louvain = False  # WCC by default (fair benchmark)
            
            # Initialize timing profiler
            self._init_timing_profiler("ChicagoBatchOrgsResolver")
            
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
            """Count Organization nodes in the graph."""
            if self.backend in ("neo4j", "memgraph"):
                session_args = {}
                if self.backend == "neo4j":
                    session_args['database'] = getattr(self, '_database', None)
                with self._driver.session(**session_args) as session:
                    result = session.run("MATCH (o:Organization) RETURN count(o) as cnt").single()
                    return result['cnt'] if result else 0
            elif self.backend == "falkordb":
                result = self._graph.query("MATCH (o:Organization) RETURN count(o) as cnt")
                return result.result_set[0][0] if result.result_set else 0
            elif self.backend == "turingdb":
                df = self._client.query("MATCH (o:Organization) RETURN count(o) as cnt")
                return int(df['cnt'].iloc[0]) if not df.empty else 0
            return 0

        def _cleanup_old_resolution(self) -> None:
            """Remove old entity resolution data before re-running."""
            logging.info("Cleaning up old organization entity resolution data...")
            
            if self.backend in ("neo4j", "memgraph"):
                session_args = {}
                if self.backend == "neo4j":
                    session_args['database'] = getattr(self, '_database', None)
                with self._driver.session(**session_args) as session:
                    session.run("MATCH (og:OrganizationGroup) DETACH DELETE og")
                    session.run("MATCH (:Organization)-[r:IS_SIMILAR_TO]-(:Organization) DELETE r")
                    session.run("MATCH (o:Organization) REMOVE o.componentId")
                    session.run("MATCH (o:Organization) REMOVE o.normalizedName")
                    # Clean temp labels if any
                    try:
                        session.run("MATCH (n:NewOrganization) REMOVE n:NewOrganization")
                        session.run("MATCH (n:AffectedOrganization) REMOVE n:AffectedOrganization")
                    except:
                        pass
                    
            elif self.backend == "falkordb":
                self._graph.query("MATCH (og:OrganizationGroup) DETACH DELETE og")
                self._graph.query("MATCH (:Organization)-[r:IS_SIMILAR_TO]-(:Organization) DELETE r")
                self._graph.query("MATCH (o:Organization) SET o.componentId = NULL")
                self._graph.query("MATCH (o:Organization) SET o.normalizedName = NULL")
                
            elif self.backend == "turingdb":
                change = self.new_change()
                self.checkout(change=change)
                self._client.query("MATCH (og:OrganizationGroup) DETACH DELETE og")
                self._client.query("MATCH (:Organization)-[r:IS_SIMILAR_TO]-(:Organization) DELETE r")
                self._client.query("MATCH (o:Organization) REMOVE o.componentId")
                self._client.query("MATCH (o:Organization) REMOVE o.normalizedName")
                self._client.query("COMMIT")
                self._client.query("CHANGE SUBMIT")
                self.checkout()
            
            logging.info("  Cleanup complete")

        def _normalize_names(self) -> None:
            """Set normalizedName = toLower(trim(name)) on all Organization nodes."""
            logging.info("Normalizing organization names...")
            
            if self.backend in ("neo4j", "memgraph"):
                session_args = {}
                if self.backend == "neo4j":
                    session_args['database'] = getattr(self, '_database', None)
                with self._driver.session(**session_args) as session:
                    session.run("""
                        MATCH (o:Organization)
                        WHERE o.name IS NOT NULL AND trim(toString(o.name)) <> ''
                        SET o.normalizedName = toLower(trim(toString(o.name)))
                    """)
                    
            elif self.backend == "falkordb":
                self._graph.query("""
                    MATCH (o:Organization)
                    WHERE o.name IS NOT NULL AND trim(toString(o.name)) <> ''
                    SET o.normalizedName = toLower(trim(toString(o.name)))
                """)
                
            elif self.backend == "turingdb":
                change = self.new_change()
                self.checkout(change=change)
                self._client.query("""
                    MATCH (o:Organization)
                    WHERE o.name IS NOT NULL
                    SET o.normalizedName = toLower(trim(toString(o.name)))
                """)
                self._client.query("COMMIT")
                self._client.query("CHANGE SUBMIT")
                self.checkout()
            
            logging.info("  Normalization complete")

        # =====================================================================
        # Schema Setup (Backend-Aware)
        # =====================================================================
        
        def set_constraints(self) -> None:
            """Create constraints and indexes for OrganizationGroup entities."""
            queries = [
                self.adapter.unique_constraint("OrganizationGroup", "clusterId", "org_group_cluster_id"),
                self.adapter.index("Organization", "componentId", "org_component_id"),
                self.adapter.index("Organization", "normalizedName", "org_normalized_name"),
            ]
            
            if self.backend == "memgraph":
                queries.append(self.adapter.index("OrganizationGroup", "clusterId"))
            
            if self.adapter.supports_fulltext():
                queries.append(
                    self.adapter.fulltext_index("Organization", ["normalizedName"], "organization_normalizedName")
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
            """Create IS_SIMILAR_TO relationships based on org name similarity."""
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
            """Create similarity edges using exact normalizedName match."""
            query = """
            MATCH (o1:Organization), (o2:Organization)
            WHERE o1.normalizedName IS NOT NULL 
              AND o2.normalizedName IS NOT NULL
              AND id(o1) < id(o2)
              AND o1.normalizedName = o2.normalizedName
            MERGE (o1)-[r:IS_SIMILAR_TO]-(o2)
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
            """Create similarity edges using exact normalizedName match."""
            query = """
            MATCH (o1:Organization), (o2:Organization)
            WHERE o1.normalizedName IS NOT NULL 
              AND o2.normalizedName IS NOT NULL
              AND id(o1) < id(o2)
              AND o1.normalizedName = o2.normalizedName
            MERGE (o1)-[r:IS_SIMILAR_TO]-(o2)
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
            # Try FLEX text.jaroWinkler first
            try:
                query = f"""
                MATCH (o1:Organization), (o2:Organization)
                WHERE o1.normalizedName IS NOT NULL 
                  AND o2.normalizedName IS NOT NULL
                  AND id(o1) < id(o2)
                WITH o1, o2, text.jaroWinkler(
                    toLower(toString(o1.normalizedName)),
                    toLower(toString(o2.normalizedName))
                ) as simil
                WHERE simil > {self.similarity_threshold}
                MERGE (o1)-[r:IS_SIMILAR_TO]-(o2)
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
            """Fallback: exact normalizedName match for FalkorDB."""
            query = """
            MATCH (o1:Organization), (o2:Organization)
            WHERE o1.normalizedName IS NOT NULL 
              AND o2.normalizedName IS NOT NULL
              AND id(o1) < id(o2)
              AND toLower(toString(o1.normalizedName)) = toLower(toString(o2.normalizedName))
            MERGE (o1)-[r:IS_SIMILAR_TO]-(o2)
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
            
            df = self._client.query("""
                MATCH (o:Organization)
                WHERE o.normalizedName IS NOT NULL
                RETURN o.id as id, o.normalizedName as name
            """)
            
            if df.empty:
                return 0
            
            records = df.to_dict('records')
            edges = []
            
            total_pairs = len(records) * (len(records) - 1) // 2
            logging.info(f"  Comparing {total_pairs:,} pairs...")
            
            for i, r1 in enumerate(records):
                for r2 in records[i+1:]:
                    ratio = SequenceMatcher(None, str(r1['name']), str(r2['name'])).ratio()
                    if ratio > self.similarity_threshold:
                        edges.append((r1['id'], r2['id'], ratio))
            
            if edges:
                change = self.new_change()
                self.checkout(change=change)
                
                for id1, id2, score in edges:
                    self._client.query(f"""
                        MATCH (o1:Organization {{id: '{id1}'}}), (o2:Organization {{id: '{id2}'}})
                        CREATE (o1)-[:IS_SIMILAR_TO {{score: {score}}}]->(o2)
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
            """Run Louvain clustering using Neo4j GDS."""
            graph_name = 'orgsGraph'
            
            with self._driver.session(database=getattr(self, '_database', None)) as session:
                try:
                    session.run(f"CALL gds.graph.drop('{graph_name}', false)")
                except:
                    pass
                
                result = session.run("""
                    MATCH (:Organization)-[:IS_SIMILAR_TO]-(:Organization)
                    RETURN count(*) as cnt LIMIT 1
                """).single()
                
                if not result or result['cnt'] == 0:
                    logging.info("  No similarity edges to cluster")
                    return
                
                session.run(f"""
                    CALL gds.graph.project('{graph_name}', 'Organization',
                    {{ IS_SIMILAR_TO: {{ orientation: 'UNDIRECTED', properties: ['score'] }} }})
                """)
                
                if self.use_louvain:
                    session.run(f"""
                        CALL gds.louvain.stream('{graph_name}', {{ relationshipWeightProperty: 'score' }})
                        YIELD nodeId, communityId
                        WITH gds.util.asNode(nodeId) as n, communityId
                        SET n.componentId = toString(communityId)
                    """)
                else:
                    session.run(f"""
                        CALL gds.wcc.stream('{graph_name}')
                        YIELD nodeId, componentId
                        WITH gds.util.asNode(nodeId) as n, componentId
                        SET n.componentId = toString(componentId)
                    """)
                
                session.run(f"CALL gds.graph.drop('{graph_name}', false)")
                
            algo = 'Louvain' if self.use_louvain else 'WCC'
            logging.info(f"  Completed {algo} clustering (Neo4j GDS)")

        def _run_clustering_memgraph(self) -> None:
            """Run clustering using Memgraph MAGE."""
            with self._driver.session() as session:
                result = session.run("""
                    MATCH (:Organization)-[:IS_SIMILAR_TO]-(:Organization)
                    RETURN count(*) as cnt LIMIT 1
                """).single()
                
                if not result or result['cnt'] == 0:
                    logging.info("  No similarity edges to cluster")
                    return
                
                if getattr(self, 'use_louvain', False):
                    self._run_louvain_memgraph(session)
                else:
                    self._run_wcc_memgraph(session)

        def _run_louvain_memgraph(self, session) -> None:
            """Run Louvain community detection on Memgraph."""
            try:
                session.run("""
                    MATCH p = (a:Organization)-[e:IS_SIMILAR_TO]-(b:Organization)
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
                session.run("""
                    MATCH p = (a:Organization)-[e:IS_SIMILAR_TO]-(b:Organization)
                    WITH project(p) AS subgraph
                    CALL weakly_connected_components.get(subgraph)
                    YIELD node, component_id
                    SET node.componentId = toString(component_id)
                """)
                logging.info("  Completed WCC clustering (Memgraph MAGE)")
            except Exception as e:
                logging.warning(f"  MAGE WCC failed: {e}")
                logging.info("  Falling back to Python/NetworkX clustering...")
                self._run_clustering_python_memgraph()

        def _run_clustering_falkordb(self) -> None:
            """Run clustering using FalkorDB."""
            result = self._graph.query("""
                MATCH (:Organization)-[:IS_SIMILAR_TO]-(:Organization)
                RETURN count(*) as cnt LIMIT 1
            """)
            
            if not result.result_set or result.result_set[0][0] == 0:
                logging.info("  No similarity edges to cluster")
                return
            
            if getattr(self, 'use_louvain', False):
                self._run_labelprop_falkordb()
            else:
                self._run_wcc_falkordb()

        def _run_labelprop_falkordb(self) -> None:
            """Run Label Propagation on FalkorDB."""
            try:
                self._graph.query("""
                    CALL algo.labelPropagation({
                        nodeLabels: ['Organization'],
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
                        nodeLabels: ['Organization'],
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
            
            df = self._client.query("""
                MATCH (o1:Organization)-[r:IS_SIMILAR_TO]->(o2:Organization)
                RETURN o1.id as source, o2.id as target, r.score as weight
            """)
            
            if df.empty:
                logging.info("  No similarity edges to cluster")
                return
            
            G = nx.Graph()
            for _, row in df.iterrows():
                G.add_edge(row['source'], row['target'], weight=row['weight'])
            
            logging.info(f"  Built graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            
            communities = louvain_communities(G, weight='weight', seed=42)
            
            change = self.new_change()
            self.checkout(change=change)
            
            for idx, community in enumerate(communities):
                for node_id in community:
                    self._client.query(f"""
                        MATCH (o:Organization {{id: '{node_id}'}})
                        SET o.componentId = '{idx}'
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
            
            with self._driver.session() as session:
                result = session.run("""
                    MATCH (o1:Organization)-[r:IS_SIMILAR_TO]-(o2:Organization)
                    WHERE id(o1) < id(o2)
                    RETURN o1.id as source, o2.id as target, 
                           coalesce(r.score, 1.0) as weight
                """)
                edges = [(r['source'], r['target'], r['weight']) for r in result]
            
            if not edges:
                logging.info("  No similarity edges to cluster")
                return
            
            G = nx.Graph()
            for src, tgt, wt in edges:
                G.add_edge(src, tgt, weight=wt)
            
            logging.info(f"  Built graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            
            communities = louvain_communities(G, weight='weight', seed=42)
            logging.info(f"  Found {len(communities)} communities")
            
            with self._driver.session() as session:
                for idx, community in enumerate(communities):
                    for node_id in community:
                        session.run("""
                            MATCH (o:Organization {id: $oid})
                            SET o.componentId = $cid
                        """, {'oid': node_id, 'cid': str(idx)})
            
            logging.info(f"  Completed Louvain (NetworkX): {len(communities)} communities")

        # =====================================================================
        # Create OrganizationGroup Clusters
        # =====================================================================
        
        def create_org_clusters(self) -> Tuple[int, int]:
            """Create OrganizationGroup entities from clustered Organizations."""
            logging.info("Creating OrganizationGroup clusters...")
            
            if self.backend in ("neo4j", "memgraph"):
                return self._create_clusters_bolt()
            elif self.backend == "falkordb":
                return self._create_clusters_falkordb()
            elif self.backend == "turingdb":
                return self._create_clusters_turingdb()
            else:
                raise ValueError(f"Unsupported backend: {self.backend}")

        def _create_clusters_bolt(self) -> Tuple[int, int]:
            """Create OrganizationGroup clusters for Bolt-based backends."""
            session_args = {}
            if self.backend == "neo4j":
                session_args['database'] = getattr(self, '_database', None)
            
            with self._driver.session(**session_args) as session:
                # Step 1: Multi-record clusters only
                r1 = session.run("""
                    MATCH (o:Organization) WHERE o.componentId IS NOT NULL
                    WITH o.componentId as cid, collect(o) as records
                    WHERE size(records) > 1
                    MERGE (og:OrganizationGroup {clusterId: cid})
                    SET og.recordCount = size(records)
                    WITH og, records
                    UNWIND records as o
                    MERGE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                    RETURN count(DISTINCT og) as clusters
                """).single()
                clusters = r1['clusters'] if r1 else 0
                
                # Step 2: Everything not yet resolved → singletons (batched)
                singletons = 0
                while True:
                    r2 = session.run("""
                        MATCH (o:Organization)
                        WHERE NOT (o)-[:BELONGS_TO_ORG_GROUP]->()
                        WITH o LIMIT 5000
                        CREATE (og:OrganizationGroup {clusterId: 'org_singleton_' + toString(o.id), recordCount: 1})
                        CREATE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                        RETURN count(og) as batch_count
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
            """Create OrganizationGroup clusters for FalkorDB."""
            # Step 1: Multi-record clusters only
            result = self._graph.query("""
                MATCH (o:Organization) WHERE o.componentId IS NOT NULL
                WITH o.componentId as cid, collect(o) as records
                WHERE size(records) > 1
                MERGE (og:OrganizationGroup {clusterId: cid})
                SET og.recordCount = size(records)
                WITH og, records
                UNWIND records as o
                MERGE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                RETURN count(DISTINCT og) as clusters
            """)
            clusters = result.result_set[0][0] if result.result_set else 0
            
            # Step 2: Everything not yet resolved → singletons
            result2 = self._graph.query("""
                MATCH (o:Organization)
                WHERE NOT (o)-[:BELONGS_TO_ORG_GROUP]->()
                CREATE (og:OrganizationGroup {clusterId: 'org_singleton_' + toString(o.id), recordCount: 1})
                CREATE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                RETURN count(og) as singletons
            """)
            singletons = result2.result_set[0][0] if result2.result_set else 0
            
            self.entity_metrics["clusters_created"] = clusters
            self.entity_metrics["singleton_clusters"] = singletons
            logging.info(f"  Clusters: {clusters:,}, Singletons: {singletons:,}")
            
            return clusters, singletons

        def _create_clusters_turingdb(self) -> Tuple[int, int]:
            """Create OrganizationGroup clusters for TuringDB."""
            df = self._client.query("""
                MATCH (o:Organization)
                WHERE o.componentId IS NOT NULL
                RETURN DISTINCT o.componentId as cid
            """)
            
            clusters = 0
            if not df.empty:
                change = self.new_change()
                self.checkout(change=change)
                
                for _, row in df.iterrows():
                    cid = row['cid']
                    df_cnt = self._client.query(f"""
                        MATCH (o:Organization {{componentId: '{cid}'}})
                        RETURN count(o) as cnt
                    """)
                    cnt = df_cnt['cnt'].iloc[0] if not df_cnt.empty else 1
                    
                    self._client.query(f"""
                        CREATE (og:OrganizationGroup {{clusterId: '{cid}', recordCount: {cnt}}})
                    """)
                    self._client.query(f"""
                        MATCH (o:Organization {{componentId: '{cid}'}}), (og:OrganizationGroup {{clusterId: '{cid}'}})
                        CREATE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                    """)
                    clusters += 1
                
                self._client.query("COMMIT")
                self._client.query("CHANGE SUBMIT")
                self.checkout()
            
            df2 = self._client.query("""
                MATCH (o:Organization)
                WHERE o.componentId IS NULL
                RETURN o.id as id
            """)
            
            singletons = 0
            if not df2.empty:
                change = self.new_change()
                self.checkout(change=change)
                
                for _, row in df2.iterrows():
                    oid = row['id']
                    self._client.query(f"""
                        CREATE (og:OrganizationGroup {{clusterId: 'org_singleton_{oid}', recordCount: 1}})
                    """)
                    self._client.query(f"""
                        MATCH (o:Organization {{id: '{oid}'}}), (og:OrganizationGroup {{clusterId: 'org_singleton_{oid}'}})
                        CREATE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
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
            Main method - runs entity resolution pipeline on existing Organization nodes.
            
            Steps:
            1. Cleanup old entity resolution data
            2. Setup schema (constraints/indexes for OrganizationGroup)
            3. Count existing Organizations
            4. Create similarity edges
            5. Run clustering algorithm
            6. Create OrganizationGroup entities
            """
            record_count = self.get_record_count()
            if record_count == 0:
                logging.error("No Organization nodes found in graph. Import data first.")
                return self.entity_metrics
            
            self.entity_metrics["records_in_graph"] = record_count
            logging.info(f"Found {record_count:,} Organization nodes in graph")
            
            # Memgraph: Switch to analytical mode
            if self.backend == "memgraph":
                with self._track_step("Switch to ANALYTICAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_ANALYTICAL;")
            
            # Step 0: Cleanup old data
            with self._track_step("Cleanup old entity resolution"):
                self._cleanup_old_resolution()
            
            # Step 0.5: Normalize names (create normalizedName from name)
            with self._track_step("Normalize organization names", record_count=record_count):
                self._normalize_names()
            
            # Step 1: Schema for OrganizationGroup
            with self._track_step("Set constraints and indexes"):
                self.set_constraints()
            
            # Step 2: Create similarity edges
            with self._track_step("Create similarity edges", record_count=record_count):
                self.create_similarity_edges()
            
            # Step 3: Clustering
            with self._track_step("Run clustering"):
                self.run_clustering()
            
            # Step 4: Create OrganizationGroup entities
            with self._track_step("Create OrganizationGroup clusters"):
                self.create_org_clusters()
            
            # Memgraph: Switch back
            if self.backend == "memgraph":
                with self._track_step("Switch to TRANSACTIONAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_TRANSACTIONAL;")
            
            # Print summary
            self._print_timing_summary()
            
            print("\n--- Org Entity Resolution Metrics ---")
            for key, value in self.entity_metrics.items():
                if isinstance(value, (int, float)):
                    print(f"  {key}: {value:,}")
                else:
                    print(f"  {key}: {value}")
            print()
            
            return self.entity_metrics

        # Keep import_data as alias for compatibility
        def import_data(self, filepath: str = None, source: str = None) -> Dict[str, Any]:
            """Alias for run_entity_resolution (ignores file parameters)."""
            if filepath:
                logging.warning("batch_orgs does not import files. Use contracts.py or licenses.py first.")
            return self.run_entity_resolution()

        def apply_updates(self) -> None:
            """Placeholder for incremental updates."""
            logging.info("Incremental updates not implemented in multi-db version.")
            pass

    return ChicagoBatchOrgsResolver


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == '__main__':
    import argparse
    import sys
    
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
        description="Entity Resolution for Organization nodes (runs on existing graph data)"
    )
    parser.add_argument("--backend", choices=list(BACKEND_MAP.keys()), required=True,
                        help="Which database backend to use")
    parser.add_argument("--use-wcc", action="store_true", default=True,
                        help="Use WCC for clustering (default: True)")
    parser.add_argument("--use-louvain", action="store_true",
                        help="Use Louvain/LabelProp instead of WCC")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Get resolver class
    base_cls = BACKEND_MAP[args.backend]
    ResolverClass = chi_batch_orgs_factory(base_cls, args.backend)
    
    # Create and configure resolver
    resolver = ResolverClass()
    resolver.use_louvain = args.use_louvain
    
    algo_name = 'Louvain/LabelProp' if args.use_louvain else 'WCC'
    logging.info(f"Running org entity resolution on {args.backend}...")
    logging.info(f"Algorithm: {algo_name}")
    
    resolver.run_entity_resolution()
    resolver.close()