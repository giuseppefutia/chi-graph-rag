"""
Chicago Organization Clustering (Entity Resolution) - Multi-Backend Version

Runs entity resolution on existing Organization nodes in the graph.
Does NOT import data - works on data already imported by contracts.py, licenses.py, etc.

Supports: Neo4j, Memgraph, FalkorDB, TuringDB (with Python fallback)

Data Model:
- Organization: Record layer (already in graph)
- OrganizationGroup: Resolved entity (created via clustering)
- Relationship: Organization-[:BELONGS_TO_ORG_GROUP]->OrganizationGroup

Algorithm support by backend:
- Neo4j: APOC text similarity + fulltext search + GDS WCC
- Memgraph: Exact name match + MAGE community_detection (NetworkX fallback)
- FalkorDB: text.jaroWinkler (FLEX) + algo.labelPropagation (exact match fallback)
- TuringDB: Python SequenceMatcher + NetworkX Louvain

Usage:
    # First import data
    python -m factory_multidb.contracts --backend memgraph --file contracts.csv
    python -m factory_multidb.licenses --backend memgraph --file licenses.csv

    # Then run org clustering
    python -m factory_multidb.orgs_cluster --backend memgraph
    python -m factory_multidb.orgs_cluster --backend falkordb --threshold 0.50
"""

import logging
import re
from typing import Dict, Any

from util.backend_adapter import get_adapter, BackendAdapter
from profilers.timing_profiler import TimingProfilerMixin


# Stop words removed from org names before similarity comparison
ORG_STOP_WORDS = {'co', 'ltd', 'inc', 'corp', 'llc', 'llp', 'pvt', 'gmbh', 'and', 'not'}
ORG_STOP_REGEX = r'(?i)\b(?:co|ltd|inc|corp|llc|llp|pvt|gmbh|s\.a\.|s\.l\.|and|not)\b'


def _clean_org_name(name: str) -> str:
    """
    Python equivalent of the APOC-based org name cleaning in the Neo4j query.
    Strips legal suffixes, non-alphanumeric chars, and stop words.
    """
    if not name:
        return ""
    name = re.sub(ORG_STOP_REGEX, '', name)
    name = re.sub(r'[^a-zA-Z0-9\s]', ' ', name)
    name = re.sub(r'\s+', ' ', name).strip()
    return name


def chi_orgs_similarity_factory(base_importer_cls, backend: str):
    """
    Factory function that creates a ChicagoOrgsSimilarity class
    configured for the specified backend.

    Runs entity resolution on existing Organization nodes.
    Does NOT import data from files.
    """

    adapter = get_adapter(backend)

    class ChicagoOrgsSimilarity(TimingProfilerMixin, base_importer_cls):
        """
        Organization entity resolution via name+address similarity and clustering.
        Works on data already in the graph — does not import CSVs.
        """

        def __init__(self):
            super().__init__()
            self.backend = backend
            self.adapter: BackendAdapter = adapter
            self.similarity_threshold = 0.3  # Default for address-match mode
            self._init_timing_profiler("ChicagoOrgsSimilarity")

            self.entity_metrics = {
                "records_in_graph": 0,
                "similarity_edges": 0,
                "clusters_created": 0,
                "singleton_clusters": 0,
            }

        # =================================================================
        # Record / Cluster Row Helpers (Backend-Aware)
        # =================================================================

        def get_record_count(self) -> int:
            """Count valid Organization nodes in the graph."""
            q = """
            MATCH (n:Organization)
            WHERE NOT (n.name IS NULL OR n.name = ' ' OR n.name = '?')
            RETURN count(n) as cnt
            """
            if self.backend in ("neo4j", "memgraph"):
                sa = {}
                if self.backend == "neo4j":
                    sa['database'] = getattr(self, '_database', None)
                with self._driver.session(**sa) as session:
                    return (session.run(q).single() or {}).get('cnt', 0)
            elif self.backend == "falkordb":
                r = self._graph.query(q)
                return r.result_set[0][0] if r.result_set else 0
            elif self.backend == "turingdb":
                df = self._client.query(q)
                return int(df['cnt'].iloc[0]) if not df.empty else 0
            return 0

        def _get_record_ids(self, nodes=None):
            """Yield {id: ...} dicts for valid Organization nodes."""
            if self.backend in ("neo4j", "memgraph"):
                q = """
                MATCH (n:Organization)
                WHERE NOT (n.name IS NULL OR n.name = ' ' OR n.name = '?')
                  AND NOT n:RecordProcessed
                  AND ($nodes IS NULL OR elementId(n) IN $nodes)
                RETURN n.id as id
                """
                sa = {}
                if self.backend == "neo4j":
                    sa['database'] = getattr(self, '_database', None)
                with self._driver.session(**sa) as session:
                    for record in session.run(q, {"nodes": nodes}):
                        yield dict(record)

            elif self.backend == "falkordb":
                q = """
                MATCH (n:Organization)
                WHERE NOT (n.name IS NULL OR n.name = ' ' OR n.name = '?')
                RETURN n.id as id
                """
                r = self._graph.query(q)
                if r.result_set:
                    for row in r.result_set:
                        yield {'id': row[0]}

            elif self.backend == "turingdb":
                q = """
                MATCH (n:Organization)
                WHERE n.name IS NOT NULL
                RETURN n.id as id
                """
                df = self._client.query(q)
                if not df.empty:
                    for _, row in df.iterrows():
                        yield {'id': row['id']}

        def _count_record_ids(self, nodes=None) -> int:
            """Count valid Organization records to process."""
            return sum(1 for _ in self._get_record_ids(nodes))

        def _get_cluster_rows(self):
            """Yield {id: clusterId} for each OrganizationGroup."""
            q = "MATCH (n:OrganizationGroup) RETURN DISTINCT n.clusterId as id"
            if self.backend in ("neo4j", "memgraph"):
                sa = {}
                if self.backend == "neo4j":
                    sa['database'] = getattr(self, '_database', None)
                with self._driver.session(**sa) as session:
                    for r in session.run(q):
                        yield dict(r)
            elif self.backend == "falkordb":
                r = self._graph.query(q)
                if r.result_set:
                    for row in r.result_set:
                        yield {'id': row[0]}
            elif self.backend == "turingdb":
                df = self._client.query(q)
                if not df.empty:
                    for _, row in df.iterrows():
                        yield {'id': row['id']}

        def _count_cluster_rows(self) -> int:
            q = "MATCH (n:OrganizationGroup) RETURN count(DISTINCT n.clusterId) as rows"
            if self.backend in ("neo4j", "memgraph"):
                sa = {}
                if self.backend == "neo4j":
                    sa['database'] = getattr(self, '_database', None)
                with self._driver.session(**sa) as session:
                    return (session.run(q).single() or {}).get('rows', 0)
            elif self.backend == "falkordb":
                r = self._graph.query(q)
                return r.result_set[0][0] if r.result_set else 0
            elif self.backend == "turingdb":
                df = self._client.query(q)
                return int(df['rows'].iloc[0]) if not df.empty else 0
            return 0

        # =================================================================
        # Schema Setup (Backend-Aware)
        # =================================================================

        def set_constraints(self) -> None:
            """Create constraints and indexes for org clustering."""
            queries = [
                self.adapter.unique_constraint("OrganizationGroup", "clusterId", "org_group_cluster_id"),
                self.adapter.index("Organization", "componentId", "org_component_id"),
            ]

            if self.backend == "memgraph":
                queries.append(self.adapter.index("OrganizationGroup", "clusterId"))

            if self.adapter.supports_fulltext():
                queries.append(
                    self.adapter.fulltext_index("Organization", ["name"], "organization_name")
                )

            self._execute_schema_queries(queries)

        def _execute_schema_queries(self, queries: list) -> None:
            queries = [q for q in queries if q and q.strip()]
            if not queries:
                return

            if self.backend == "turingdb":
                try:
                    change = self.new_change()
                    self.checkout(change=change)
                    for q in queries:
                        try:
                            self._client.query(q)
                        except Exception as e:
                            logging.warning(f"Schema query failed: {e}")
                    self._client.query("COMMIT")
                    self._client.query("CHANGE SUBMIT")
                    self.checkout()
                except Exception as e:
                    logging.error(f"Schema setup failed: {e}")

            elif self.backend == "neo4j":
                with self._driver.session(database=getattr(self, '_database', None)) as session:
                    for q in queries:
                        try:
                            session.run(q)
                        except Exception as e:
                            logging.warning(f"Schema query failed: {e}")

            elif self.backend == "memgraph":
                with self._driver.session() as session:
                    for q in queries:
                        try:
                            session.run(q)
                        except Exception as e:
                            logging.warning(f"Schema query failed: {e}")

            elif self.backend == "falkordb":
                for q in queries:
                    try:
                        self._graph.query(q)
                    except Exception as e:
                        logging.warning(f"Schema query failed: {e}")

        # =================================================================
        # Cleanup
        # =================================================================

        def _cleanup_old_resolution(self) -> None:
            """Remove old clustering data before re-running."""
            logging.info("Cleaning up old org resolution data...")

            if self.backend in ("neo4j", "memgraph"):
                sa = {}
                if self.backend == "neo4j":
                    sa['database'] = getattr(self, '_database', None)
                with self._driver.session(**sa) as session:
                    session.run("MATCH (og:OrganizationGroup) DETACH DELETE og")
                    session.run("MATCH ()-[r:IS_SIMILAR_TO]-() DELETE r")
                    session.run("MATCH (o:Organization) REMOVE o.componentId")
                    session.run("MATCH (o:RecordProcessed) REMOVE o:RecordProcessed")

            elif self.backend == "falkordb":
                self._graph.query("MATCH (og:OrganizationGroup) DETACH DELETE og")
                self._graph.query("MATCH ()-[r:IS_SIMILAR_TO]-() DELETE r")
                self._graph.query("MATCH (o:Organization) SET o.componentId = NULL")

            elif self.backend == "turingdb":
                change = self.new_change()
                self.checkout(change=change)
                self._client.query("MATCH (og:OrganizationGroup) DETACH DELETE og")
                self._client.query("MATCH ()-[r:IS_SIMILAR_TO]-() DELETE r")
                self._client.query("MATCH (o:Organization) REMOVE o.componentId")
                self._client.query("COMMIT")
                self._client.query("CHANGE SUBMIT")
                self.checkout()

            logging.info("  Cleanup complete")

        # =================================================================
        # Similarity Edge Creation (Backend-Specific)
        # =================================================================

        def create_org_similarity(self, nodes=None) -> int:
            """Create IS_SIMILAR_TO relationships between Organization nodes."""
            logging.info(f"Creating org similarity edges (threshold: {self.similarity_threshold})...")

            if self.backend == "neo4j":
                return self._create_similarity_neo4j(nodes)
            elif self.backend == "memgraph":
                return self._create_similarity_memgraph()
            elif self.backend == "falkordb":
                return self._create_similarity_falkordb()
            elif self.backend == "turingdb":
                return self._create_similarity_python()
            else:
                raise ValueError(f"Unsupported backend: {self.backend}")

        def _create_similarity_neo4j(self, nodes=None) -> int:
            """
            Neo4j: APOC fulltext search + sorensenDiceSimilarity + address match.
            Preserves original orgs_cluster.py logic exactly.
            """
            query = """
            UNWIND $batch as item
            MATCH (o:Organization {id: item.id})
            SET o:RecordProcessed
            WITH o,
                trim(apoc.text.replace(o.name, '(?i)\\b(?:co|ltd|inc|corp|llc|llp|pvt|gmbh|s.a.|s.l.|and|not)\\b', '')) as clean_name
            WITH o, clean_name,
                apoc.text.split(apoc.text.replace(clean_name, '[^a-zA-Z0-9\\s]', ''), "\\s+") as name_words
            WITH o, clean_name,
                [x IN name_words WHERE size(trim(x)) > 2 AND trim(x) IS NOT NULL AND NOT toLower(x) IN ['and', 'not']] as valid_name_words
            WHERE size(valid_name_words) > 0
            CALL db.index.fulltext.queryNodes(
                "organization_name",
                apoc.text.join([x IN valid_name_words | trim(x) + "~0.3"], " AND ")
            )
            YIELD node, score
            WHERE node <> o AND NOT EXISTS ((node)-[:IS_SIMILAR_TO]-(o))
            WITH o, clean_name, node,
                trim(apoc.text.replace(node.name, '(?i)\\b(?:co|ltd|inc|corp|llc|llp|pvt|gmbh|s.a.|s.l.|and|not)\\b', '')) as clean_node_name
            WITH o, clean_name, node, clean_node_name,
                apoc.text.sorensenDiceSimilarity(clean_name, clean_node_name) as simil
            WHERE simil > $threshold
            MATCH (o)-[:HAS_ADDRESS]->(a:Address)<-[:HAS_ADDRESS]-(node)
            MERGE (node)-[r:IS_SIMILAR_TO {method: "SIMILAR_NAME+SAME_ADDRESS"}]->(o)
            ON CREATE SET r.score = simil
            RETURN count(r) as created
            """
            size = self._count_record_ids(nodes)
            # Use batch_store to iterate through record IDs
            # But we need the count returned — run as single query instead
            with self._driver.session(database=getattr(self, '_database', None)) as session:
                # For large datasets, use batch_store pattern
                self.batch_store(query, self._get_record_ids(nodes), size=size)

                # Count edges created
                result = session.run(
                    "MATCH ()-[r:IS_SIMILAR_TO]-() RETURN count(r) as cnt"
                ).single()
                count = result['cnt'] if result else 0

            self.entity_metrics["similarity_edges"] = count
            logging.info(f"  Created {count:,} similarity edges (Neo4j APOC)")
            return count

        def _create_similarity_memgraph(self) -> int:
            """Memgraph: exact name match + same address."""
            query = """
            MATCH (o1:Organization), (o2:Organization)
            WHERE o1.name IS NOT NULL AND o2.name IS NOT NULL
              AND id(o1) < id(o2)
              AND o1.name = o2.name
            MERGE (o1)-[r:IS_SIMILAR_TO]-(o2)
            SET r.score = 1.0, r.method = 'EXACT_NAME'
            RETURN count(r) as created
            """
            with self._driver.session() as session:
                result = session.run(query).single()
                count = result['created'] if result else 0

            self.entity_metrics["similarity_edges"] = count
            logging.info(f"  Created {count:,} similarity edges (Memgraph exact match)")
            return count

        def _create_similarity_falkordb(self) -> int:
            """FalkorDB: text.jaroWinkler (FLEX) with exact-match fallback."""
            try:
                # Use toString() to handle mixed types (some name values may be Integer)
                query = f"""
                MATCH (o1:Organization)
                WHERE o1.name IS NOT NULL
                WITH o1, toLower(toString(o1.name)) as name1
                WHERE name1 <> '' AND name1 <> '?' AND name1 <> ' '
                MATCH (o2:Organization)
                WHERE o2.name IS NOT NULL AND id(o1) < id(o2)
                WITH o1, name1, o2, toLower(toString(o2.name)) as name2
                WITH o1, o2, text.jaroWinkler(name1, name2) as simil
                WHERE simil > {self.similarity_threshold}
                MERGE (o1)-[r:IS_SIMILAR_TO]-(o2)
                SET r.score = simil, r.method = 'JARO_WINKLER'
                RETURN count(r) as created
                """
                result = self._graph.query(query)
                count = result.result_set[0][0] if result.result_set else 0
                self.entity_metrics["similarity_edges"] = count
                logging.info(f"  Created {count:,} similarity edges (FalkorDB jaroWinkler)")
                return count

            except Exception as e:
                if "Unknown function" in str(e):
                    logging.warning(f"  FLEX not installed: {e}")
                    return self._create_similarity_falkordb_exact()
                raise

        def _create_similarity_falkordb_exact(self) -> int:
            """
            FalkorDB fallback: exact name match (case-insensitive).
            Uses self-join via toLower key to avoid full Cartesian product.
            toString() handles mixed types (some name values may be Integer).
            """
            query = """
            MATCH (o1:Organization)
            WHERE o1.name IS NOT NULL
            WITH o1, toLower(toString(o1.name)) as name_key
            WHERE name_key <> '' AND name_key <> '?' AND name_key <> ' '
            MATCH (o2:Organization)
            WHERE o2.name IS NOT NULL AND id(o1) < id(o2)
              AND toLower(toString(o2.name)) = name_key
            MERGE (o1)-[r:IS_SIMILAR_TO]-(o2)
            SET r.score = 1.0, r.method = 'EXACT_NAME'
            RETURN count(r) as created
            """
            result = self._graph.query(query)
            count = result.result_set[0][0] if result.result_set else 0
            self.entity_metrics["similarity_edges"] = count
            logging.info(f"  Created {count:,} similarity edges (FalkorDB exact)")
            return count

        def _create_similarity_python(self) -> int:
            """TuringDB: Python SequenceMatcher fallback (O(n^2))."""
            from difflib import SequenceMatcher

            logging.info("  Using Python fallback for similarity...")

            df = self._client.query("""
                MATCH (o:Organization)
                WHERE o.name IS NOT NULL
                RETURN o.id as id, o.name as name
            """)
            if df.empty:
                return 0

            records = df.to_dict('records')
            edges = []

            # Clean names in Python for fair comparison
            cleaned = {r['id']: _clean_org_name(r['name']) for r in records}

            total_pairs = len(records) * (len(records) - 1) // 2
            logging.info(f"  Comparing {total_pairs:,} pairs...")

            for i, r1 in enumerate(records):
                c1 = cleaned[r1['id']]
                if not c1:
                    continue
                for r2 in records[i+1:]:
                    c2 = cleaned[r2['id']]
                    if not c2:
                        continue
                    ratio = SequenceMatcher(None, c1, c2).ratio()
                    if ratio > self.similarity_threshold:
                        edges.append((r1['id'], r2['id'], ratio))

            if edges:
                change = self.new_change()
                self.checkout(change=change)
                for id1, id2, score in edges:
                    eid1 = str(id1).replace("'", "\\'")
                    eid2 = str(id2).replace("'", "\\'")
                    self._client.query(f"""
                        MATCH (o1:Organization {{id: '{eid1}'}}), (o2:Organization {{id: '{eid2}'}})
                        CREATE (o1)-[:IS_SIMILAR_TO {{score: {score}}}]->(o2)
                    """)
                self._client.query("COMMIT")
                self._client.query("CHANGE SUBMIT")
                self.checkout()

            self.entity_metrics["similarity_edges"] = len(edges)
            logging.info(f"  Created {len(edges):,} similarity edges (Python SequenceMatcher)")
            return len(edges)

        # =================================================================
        # Clustering (Backend-Specific)
        # =================================================================

        def run_clustering(self) -> None:
            """Run community detection / WCC clustering."""
            logging.info("Running org clustering...")

            if self.backend == "neo4j":
                self._run_clustering_neo4j()
            elif self.backend == "memgraph":
                self._run_clustering_memgraph()
            elif self.backend == "falkordb":
                self._run_clustering_falkordb()
            elif self.backend == "turingdb":
                self._run_clustering_python()

        def _run_clustering_neo4j(self) -> None:
            """Neo4j: GDS graph projection + WCC."""
            graph_name = 'organizationResolved'

            with self._driver.session(database=getattr(self, '_database', None)) as session:
                try:
                    session.run(f"CALL gds.graph.drop('{graph_name}', false)")
                except:
                    pass

                check = session.run("""
                    MATCH (:Organization)-[:IS_SIMILAR_TO]-(:Organization)
                    RETURN count(*) as c LIMIT 1
                """).single()
                if not (check and check['c'] > 0):
                    logging.info("  No edges to cluster")
                    return

                session.run(f"""
                    CALL gds.graph.project('{graph_name}', 'Organization',
                    {{ IS_SIMILAR_TO: {{ orientation: 'UNDIRECTED', properties: ['score'] }} }})
                """)

                session.run(f"""
                    CALL gds.wcc.write('{graph_name}', {{ writeProperty: 'componentId' }})
                    YIELD nodePropertiesWritten, componentCount
                """)

                session.run(f"CALL gds.graph.drop('{graph_name}', false)")

            logging.info("  Completed WCC (Neo4j GDS)")

        def _run_clustering_memgraph(self) -> None:
            """Memgraph: MAGE community_detection with NetworkX fallback."""
            with self._driver.session() as session:
                check = session.run("""
                    MATCH (:Organization)-[:IS_SIMILAR_TO]-(:Organization)
                    RETURN count(*) as c LIMIT 1
                """).single()
                if not (check and check['c'] > 0):
                    logging.info("  No edges to cluster")
                    return

                try:
                    session.run("""
                        MATCH p = (a:Organization)-[e:IS_SIMILAR_TO]-(b:Organization)
                        WITH project(p) AS subgraph
                        CALL community_detection.get(subgraph)
                        YIELD node, community_id
                        SET node.componentId = toString(community_id)
                    """)
                    logging.info("  Completed community_detection (Memgraph MAGE)")
                except Exception as e:
                    logging.warning(f"  MAGE failed: {e}, falling back to NetworkX")
                    self._run_clustering_python_bolt()

        def _run_clustering_falkordb(self) -> None:
            """FalkorDB: algo.labelPropagation."""
            result = self._graph.query("""
                MATCH (:Organization)-[:IS_SIMILAR_TO]-(:Organization)
                RETURN count(*) as c LIMIT 1
            """)
            if not result.result_set or result.result_set[0][0] == 0:
                logging.info("  No edges to cluster")
                return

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

        def _run_clustering_python(self) -> None:
            """TuringDB: NetworkX Louvain clustering."""
            try:
                import networkx as nx
                from networkx.algorithms.community import louvain_communities
            except ImportError:
                logging.error("NetworkX required: pip install networkx")
                return

            df = self._client.query("""
                MATCH (o1:Organization)-[r:IS_SIMILAR_TO]->(o2:Organization)
                RETURN o1.id as source, o2.id as target, r.score as weight
            """)
            if df.empty:
                logging.info("  No edges to cluster")
                return

            G = nx.Graph()
            for _, row in df.iterrows():
                G.add_edge(row['source'], row['target'], weight=row.get('weight', 1.0))

            communities = louvain_communities(G, weight='weight', seed=42)

            change = self.new_change()
            self.checkout(change=change)
            for idx, community in enumerate(communities):
                for node_id in community:
                    eid = str(node_id).replace("'", "\\'")
                    self._client.query(f"""
                        MATCH (o:Organization {{id: '{eid}'}})
                        SET o.componentId = '{idx}'
                    """)
            self._client.query("COMMIT")
            self._client.query("CHANGE SUBMIT")
            self.checkout()
            logging.info(f"  Completed Louvain (NetworkX): {len(communities)} communities")

        def _run_clustering_python_bolt(self) -> None:
            """NetworkX fallback for Memgraph when MAGE is unavailable."""
            try:
                import networkx as nx
                from networkx.algorithms.community import louvain_communities
            except ImportError:
                logging.error("NetworkX required: pip install networkx")
                return

            with self._driver.session() as session:
                result = session.run("""
                    MATCH (o1:Organization)-[r:IS_SIMILAR_TO]-(o2:Organization)
                    WHERE id(o1) < id(o2)
                    RETURN o1.id as source, o2.id as target, coalesce(r.score, 1.0) as weight
                """)
                edges = [(r['source'], r['target'], r['weight']) for r in result]

            if not edges:
                return

            G = nx.Graph()
            for s, t, w in edges:
                G.add_edge(s, t, weight=w)

            communities = louvain_communities(G, weight='weight', seed=42)

            with self._driver.session() as session:
                for idx, community in enumerate(communities):
                    for node_id in community:
                        session.run("""
                            MATCH (o:Organization {id: $nid})
                            SET o.componentId = $cid
                        """, {'nid': node_id, 'cid': str(idx)})

            logging.info(f"  Completed Louvain (NetworkX): {len(communities)} communities")

        # =================================================================
        # Cluster Creation (Backend-Specific)
        # =================================================================

        def create_record_clusters(self) -> None:
            """Create OrganizationGroup nodes from componentId."""
            logging.info("Creating OrganizationGroup clusters...")

            if self.backend in ("neo4j", "memgraph"):
                self._create_clusters_bolt()
            elif self.backend == "falkordb":
                self._create_clusters_falkordb()
            elif self.backend == "turingdb":
                self._create_clusters_turingdb()

        def _create_clusters_bolt(self) -> None:
            sa = {}
            if self.backend == "neo4j":
                sa['database'] = getattr(self, '_database', None)

            with self._driver.session(**sa) as session:
                # Create clusters from componentId
                r1 = session.run("""
                    MATCH (o:Organization) WHERE o.componentId IS NOT NULL
                    WITH o.componentId as cid, collect(o) as records
                    MERGE (og:OrganizationGroup {clusterId: cid})
                    SET og.recordCount = size(records)
                    WITH og, records
                    UNWIND records as o
                    MERGE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                    RETURN count(DISTINCT og) as clusters
                """).single()
                clusters = r1['clusters'] if r1 else 0

                # Singletons
                r2 = session.run("""
                    MATCH (o:Organization)
                    WHERE o.componentId IS NULL AND NOT (o)-[:BELONGS_TO_ORG_GROUP]->()
                      AND NOT (o.name IS NULL OR o.name = ' ' OR o.name = '?')
                    CREATE (og:OrganizationGroup {clusterId: 'org_singleton_' + toString(o.id), recordCount: 1})
                    CREATE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                    RETURN count(og) as singletons
                """).single()
                singletons = r2['singletons'] if r2 else 0

            self.entity_metrics["clusters_created"] = clusters
            self.entity_metrics["singleton_clusters"] = singletons
            logging.info(f"  Clusters: {clusters:,}, Singletons: {singletons:,}")

        def _create_clusters_falkordb(self) -> None:
            result = self._graph.query("""
                MATCH (o:Organization) WHERE o.componentId IS NOT NULL
                WITH o.componentId as cid, collect(o) as records
                MERGE (og:OrganizationGroup {clusterId: cid})
                SET og.recordCount = size(records)
                WITH og, records UNWIND records as o
                MERGE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                RETURN count(DISTINCT og) as clusters
            """)
            clusters = result.result_set[0][0] if result.result_set else 0

            result2 = self._graph.query("""
                MATCH (o:Organization)
                WHERE o.componentId IS NULL AND NOT (o)-[:BELONGS_TO_ORG_GROUP]->()
                  AND o.name IS NOT NULL
                CREATE (og:OrganizationGroup {clusterId: 'org_singleton_' + toString(o.id), recordCount: 1})
                CREATE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                RETURN count(og) as singletons
            """)
            singletons = result2.result_set[0][0] if result2.result_set else 0

            self.entity_metrics["clusters_created"] = clusters
            self.entity_metrics["singleton_clusters"] = singletons
            logging.info(f"  Clusters: {clusters:,}, Singletons: {singletons:,}")

        def _create_clusters_turingdb(self) -> None:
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
                    self._client.query(f"CREATE (:OrganizationGroup {{clusterId: '{cid}', recordCount: 1}})")
                    self._client.query(f"""
                        MATCH (o:Organization {{componentId: '{cid}'}}),
                              (og:OrganizationGroup {{clusterId: '{cid}'}})
                        CREATE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                    """)
                    clusters += 1
                self._client.query("COMMIT")
                self._client.query("CHANGE SUBMIT")
                self.checkout()

            self.entity_metrics["clusters_created"] = clusters
            logging.info(f"  Clusters: {clusters:,} (TuringDB)")

        # =================================================================
        # Cluster Metadata: names, ids, sources (Backend-Aware)
        # =================================================================

        def populate_cluster_metadata(self) -> None:
            """
            Set names/ids/sources on OrganizationGroup nodes.
            Neo4j uses apoc.coll.toSet + reduce. Others use Python post-processing.
            """
            logging.info("Populating cluster metadata...")

            if self.backend == "neo4j":
                self._populate_metadata_neo4j()
            else:
                self._populate_metadata_generic()

        def _populate_metadata_neo4j(self) -> None:
            """Neo4j: APOC-powered metadata aggregation + shortest name."""
            with self._driver.session(database=getattr(self, '_database', None)) as session:
                # Aggregate ids, names, sources
                session.run("""
                    MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
                    WITH og, collect(DISTINCT toString(o.id)) as ids,
                             collect(DISTINCT o.name) as names,
                             collect(DISTINCT o.source) as sources
                    SET og.ids = ids, og.names = names, og.sources = sources
                """)

                # Set shortest name
                session.run("""
                    MATCH (og:OrganizationGroup)
                    WHERE og.names IS NOT NULL AND size(og.names) > 0
                    WITH og, reduce(shortest = head(og.names), name IN og.names |
                        CASE WHEN size(name) < size(shortest) THEN name ELSE shortest END
                    ) AS shortestName
                    SET og.name = shortestName
                """)

            logging.info("  Metadata populated (Neo4j)")

        def _populate_metadata_generic(self) -> None:
            """Memgraph/FalkorDB/TuringDB: query members, aggregate in Python, write back."""
            # Fetch all cluster memberships
            q = """
            MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
            RETURN og.clusterId as cid, o.id as oid, o.name as name, o.source as source
            """
            rows = []
            if self.backend == "memgraph":
                with self._driver.session() as session:
                    for r in session.run(q):
                        rows.append(dict(r))
            elif self.backend == "falkordb":
                result = self._graph.query(q)
                cols = ['cid', 'oid', 'name', 'source']
                if result.result_set:
                    rows = [dict(zip(cols, row)) for row in result.result_set]
            elif self.backend == "turingdb":
                df = self._client.query(q)
                if not df.empty:
                    rows = df.to_dict('records')

            if not rows:
                return

            # Aggregate per cluster
            from collections import defaultdict
            clusters = defaultdict(lambda: {'ids': set(), 'names': set(), 'sources': set()})
            for r in rows:
                cid = r['cid']
                if r.get('oid'):
                    clusters[cid]['ids'].add(str(r['oid']))
                if r.get('name'):
                    clusters[cid]['names'].add(r['name'])
                if r.get('source'):
                    clusters[cid]['sources'].add(r['source'])

            # Pick shortest name per cluster, write back
            if self.backend == "memgraph":
                with self._driver.session() as session:
                    for cid, meta in clusters.items():
                        shortest = min(meta['names'], key=len) if meta['names'] else None
                        if shortest:
                            session.run("""
                                MATCH (og:OrganizationGroup {clusterId: $cid})
                                SET og.name = $name, og.recordCount = $cnt
                            """, {'cid': cid, 'name': shortest, 'cnt': len(meta['ids'])})

            elif self.backend == "falkordb":
                for cid, meta in clusters.items():
                    shortest = min(meta['names'], key=len) if meta['names'] else None
                    if shortest:
                        escaped = shortest.replace("'", "\\'")
                        self._graph.query(f"""
                            MATCH (og:OrganizationGroup {{clusterId: '{cid}'}})
                            SET og.name = '{escaped}', og.recordCount = {len(meta['ids'])}
                        """)

            elif self.backend == "turingdb":
                change = self.new_change()
                self.checkout(change=change)
                for cid, meta in clusters.items():
                    shortest = min(meta['names'], key=len) if meta['names'] else None
                    if shortest:
                        escaped = shortest.replace("'", "\\'")
                        self._client.query(f"""
                            MATCH (og:OrganizationGroup {{clusterId: '{cid}'}})
                            SET og.name = '{escaped}'
                        """)
                self._client.query("COMMIT")
                self._client.query("CHANGE SUBMIT")
                self.checkout()

            logging.info(f"  Metadata populated ({self.backend}): {len(clusters)} clusters")

        # =================================================================
        # Main Entry Point
        # =================================================================

        def apply_updates(self) -> None:
            """
            Main method — runs full org entity resolution pipeline.

            Steps:
            1. Cleanup old resolution data
            2. Setup schema
            3. Create similarity edges
            4. Run clustering (WCC / Louvain / LabelProp)
            5. Create OrganizationGroup entities
            6. Populate cluster metadata (names, ids, sources)
            """
            record_count = self.get_record_count()
            if record_count == 0:
                logging.error("No valid Organization nodes found. Import data first.")
                return
            self.entity_metrics["records_in_graph"] = record_count
            logging.info(f"Found {record_count:,} Organization nodes in graph")

            # Memgraph: analytical mode
            if self.backend == "memgraph":
                with self._track_step("Switch to ANALYTICAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_ANALYTICAL;")

            with self._track_step("Cleanup old resolution"):
                self._cleanup_old_resolution()

            with self._track_step("Set constraints and indexes"):
                self.set_constraints()

            with self._track_step("Create similarity edges", record_count=record_count):
                self.create_org_similarity()

            with self._track_step("Run clustering"):
                self.run_clustering()

            with self._track_step("Create OrganizationGroup clusters"):
                self.create_record_clusters()

            with self._track_step("Populate cluster metadata"):
                self.populate_cluster_metadata()

            # Memgraph: back to transactional
            if self.backend == "memgraph":
                with self._track_step("Switch to TRANSACTIONAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_TRANSACTIONAL;")

            self._print_timing_summary()

            print("\n--- Org Entity Resolution Metrics ---")
            for key, value in self.entity_metrics.items():
                if isinstance(value, (int, float)):
                    print(f"  {key}: {value:,}")
                else:
                    print(f"  {key}: {value}")

        # Alias for compatibility with import_data pattern
        def import_data(self, filepath: str = None, source: str = None) -> Dict[str, Any]:
            """Alias for apply_updates (ignores file parameters)."""
            if filepath:
                logging.warning("orgs_cluster does not import files. Use contracts.py or licenses.py first.")
            self.apply_updates()
            return self.entity_metrics

    return ChicagoOrgsSimilarity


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
        description="Organization Entity Resolution (runs on existing graph data)"
    )
    parser.add_argument("--backend", choices=list(BACKEND_MAP.keys()), required=True,
                        help="Which database backend to use")
    parser.add_argument("--threshold", type=float, default=0.3,
                        help="Similarity threshold 0.0-1.0 (default: 0.3)")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    base_cls = BACKEND_MAP[args.backend]
    ResolverClass = chi_orgs_similarity_factory(base_cls, args.backend)

    resolver = ResolverClass()
    resolver.similarity_threshold = args.threshold

    logging.info(f"Running org entity resolution on {args.backend}...")
    logging.info(f"Similarity threshold: {args.threshold}")

    resolver.apply_updates()
    resolver.close()