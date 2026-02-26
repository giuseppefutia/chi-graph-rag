"""
DEPRECATED: Use batch_people.py instead.

This script is kept for reference only. The batch scripts provide:
- Incremental update support
- Configurable clustering (WCC/Louvain)
- Better profiling integration
- Cross-entity relationship handling
- Affected record detection and subgraph re-clustering

Migration:
    # Old (this script)
    python people_cluster.py --password PWD
    
    # New (batch script) - Initial load
    python -m factory_profiled.batch_people --mode initial --password PWD
    
    # New (batch script) - Incremental update
    python -m factory_profiled.batch_people --mode incremental --password PWD
    
    # New (batch script) - With Louvain (default)
    python -m factory_profiled.batch_people --mode initial --password PWD
    
    # New (batch script) - With WCC
    # Set importer.use_louvain = False before import

Key Differences:
    - This script runs BOTH WCC and Louvain sequentially (for comparison)
    - batch_people.py runs ONE algorithm (configurable via use_louvain flag)
    - batch_people.py supports incremental updates with affected-record detection
    - batch_people.py has better profiling integration

Similarity Configuration (SAME in both):
    - Threshold: 0.695 (Sørensen-Dice)
    - Fulltext fuzzy: ~0.65

===============================================================================
ORIGINAL DOCSTRING:
===============================================================================
Chicago People Clustering (Entity Resolution) - Profiled Version
===============================================================================
"""

import warnings
warnings.warn(
    "people_cluster.py is DEPRECATED. Use batch_people.py instead. "
    "The similarity threshold (0.695) and matching logic are preserved.",
    DeprecationWarning,
    stacklevel=2
)


def chi_people_similarity_factory_profiled(base_importer_cls, backend: str):
    """
    DEPRECATED: Use chi_batch_people_importer_factory_profiled from batch_people.py instead.
    
    This factory is kept for backward compatibility only.
    
    Note: This script runs BOTH WCC and Louvain for comparison purposes.
    The batch script runs only one algorithm (configurable).
    """
    warnings.warn(
        "chi_people_similarity_factory_profiled is deprecated. "
        "Use chi_batch_people_importer_factory_profiled from batch_people.py instead.",
        DeprecationWarning,
        stacklevel=2
    )
    
    import logging
    from profilers import ProfiledImporterMixin

    class ChicagoPeopleSimilarity(ProfiledImporterMixin, base_importer_cls):
        
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.batch_size = 500
            self._init_profiler(
                "ChicagoPeopleSimilarity",
                enable_wandb=True,
                entity_type="person",
                tags=["clustering", "entity-resolution", "wcc", "louvain", "DEPRECATED"]
            )
            logging.warning("⚠️  Using DEPRECATED people_cluster.py - migrate to batch_people.py")

        def get_record_rows(self, nodes=None):
            query = """
            MATCH (n:PersonRecord)
            WHERE NOT (n.fullName IS NULL OR n.fullName = " " OR n.fullName = "?") AND
                  NOT n:RecordProcessed AND
                  ($nodes IS NULL OR elementId(n) in $nodes)
            RETURN n.id as id
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(query, {"nodes": nodes})
                for record in iter(result):
                    yield dict(record)

        def count_record_rows(self, nodes=None):
            query = """
            MATCH (n:PersonRecord)
            WHERE NOT (n.fullName IS NULL OR n.fullName = " " OR n.fullName = "?") AND
                  NOT n:RecordProcessed AND
                  ($nodes IS NULL OR elementId(n) in $nodes)
            RETURN COUNT(*) as rows
            """
            with self._driver.session(database=self._database) as session:
                return session.run(query, {"nodes": nodes}).single()["rows"]

        def get_cluster_rows(self):
            query = """MATCH (n:Person) RETURN DISTINCT n.clusterId as id"""
            with self._driver.session(database=self._database) as session:
                result = session.run(query)
                for record in iter(result):
                    yield dict(record)

        def count_cluster_rows(self):
            query = """MATCH (n:Person) RETURN COUNT(DISTINCT n.clusterId) as rows"""
            with self._driver.session(database=self._database) as session:
                return session.run(query).single()["rows"]

        def create_people_similarity(self, nodes=None):
            """
            Create similarity edges using threshold=0.695.
            This is the SAME threshold used in batch_people.py.
            """
            query = """
            UNWIND $batch as item
            MATCH (p:PersonRecord {id: item.id})
            SET p:RecordProcessed
            WITH p, p.fullName as name,
                 apoc.text.split(apoc.text.replace(p.fullName ,'[^a-zA-Z0-9\\s]', ''), "\\s+") as name_words
            WHERE size(name_words) > 0
            CALL db.index.fulltext.queryNodes(
                "person_record_fullName",
                apoc.text.join([x IN name_words | trim(x) + "~0.65"], " AND ")
            )
            YIELD node, score
            WITH p, name, node
            WHERE p <> node
            WITH p, node, apoc.text.sorensenDiceSimilarity(name, node.fullName) as simil
            WHERE simil > 0.695
            MERGE (node)-[r:IS_SIMILAR_TO {method: "SIMILAR_NAME"}]->(p)
            ON CREATE SET r.score = simil
            """
            size = self.count_record_rows(nodes)
            self._track_records_processed(size)
            self.batch_store(query, self.get_record_rows(nodes), size=size)
            
            # Count and track created relationships
            rel_count = self._count_similarity_relationships()
            self._track_similarity_relationships(rel_count)

        def project_wcc_graph(self, node_label="PersonRecord"):
            query = """
            CALL gds.graph.project('personWcc', [$node_label], ['IS_SIMILAR_TO'])
            YIELD graphName, nodeCount, relationshipCount
            RETURN graphName, nodeCount, relationshipCount
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(query, {"node_label": node_label}).single()
                if result:
                    self._track_wcc_projection(
                        node_count=result['nodeCount'],
                        relationship_count=result['relationshipCount']
                    )

        def run_wcc(self):
            query = """
            CALL gds.wcc.write('personWcc', { writeProperty: 'componentId' })
            YIELD nodePropertiesWritten, componentCount
            RETURN nodePropertiesWritten, componentCount
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(query).single()
                if result:
                    self._track_wcc_results(
                        component_count=result['componentCount'],
                        nodes_written=result['nodePropertiesWritten']
                    )

        def delete_wcc_projection(self):
            query = "CALL gds.graph.drop('personWcc')"
            with self._driver.session(database=self._database) as session:
                session.run(query)

        def create_record_clusters(self):
            query = """
            CALL apoc.periodic.iterate(
                "MATCH (n:PersonRecord) RETURN DISTINCT n.componentId as id",
                "MERGE (n:Person {clusterId: id})",
                {batchSize:10000})
            YIELD batches, total RETURN batches, total
            """
            with self._driver.session(database=self._database) as session:
                session.run(query)

        def create_connections_to_clusters(self):
            query = """
            UNWIND $batch as item
            MATCH (p:PersonRecord {componentId: item.id})
            MATCH (c:Person {clusterId: item.id})
            MERGE (p)-[:RECORD_RESOLVED_TO]->(c)
            SET c.fullNames = coalesce(c.fullNames, []) + p.fullName,
                c.employerIds = coalesce(c.employerIds, []) + p.employerId,
                c.titles = coalesce(c.titles, []) + p.title
            """
            size = self.count_cluster_rows()
            self.batch_store(query, self.get_cluster_rows(), size=size)

        def create_final_names_of_clusters(self):
            query = """
            UNWIND $batch as item
            MATCH (c:Person {clusterId: item.id})
            WITH c, reduce(shortest = head(c.fullNames), name IN c.fullNames |
                           CASE WHEN size(name) < size(shortest) THEN name ELSE shortest END) AS shortestName
            SET c.name = shortestName
            """
            size = self.count_cluster_rows()
            self.batch_store(query, self.get_cluster_rows(), size=size)

        def project_louvain_graph(self):
            query = """
            MATCH (source:PersonRecord)-[r:IS_SIMILAR_TO]->(target:PersonRecord)
            WITH gds.graph.project(
                'personLouvain',
                source,
                target,
                { relationshipProperties: r { .score } },
                { undirectedRelationshipTypes: ['*'] }
            ) AS g
            RETURN g.graphName AS graphName, g.nodeCount AS nodeCount, g.relationshipCount AS relationshipCount
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(query).single()
                if result:
                    self._track_louvain_projection(
                        node_count=result['nodeCount'],
                        relationship_count=result['relationshipCount']
                    )

        def run_louvain(self):
            query = """
            CALL gds.louvain.write('personLouvain', {
                relationshipWeightProperty: 'score',
                writeProperty: 'louvainIntermediateCommunities',
                includeIntermediateCommunities: true
            })
            YIELD communityCount, modularity, modularities
            RETURN communityCount, modularity, modularities
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(query).single()
                if result:
                    self._track_louvain_results(
                        community_count=result['communityCount'],
                        modularity=result['modularity']
                    )

        def set_louvain_cluster(self):
            query = """
            MATCH (p:PersonRecord)
            SET p.louvain = toIntegerList(p.louvainIntermediateCommunities)[0]
            """
            with self._driver.session(database=self._database) as session:
                session.run(query)

        def delete_louvain_projection(self):
            query = "CALL gds.graph.drop('personLouvain')"
            with self._driver.session(database=self._database) as session:
                session.run(query)

        def apply_updates(self):
            """
            DEPRECATED: Runs BOTH WCC and Louvain sequentially.
            
            Note: batch_people.py runs only ONE algorithm (configurable).
            This behavior was for comparison purposes only.
            """
            logging.warning("⚠️  Running DEPRECATED people_cluster.py - migrate to batch_people.py")
            logging.warning("⚠️  This script runs BOTH WCC and Louvain. batch_people.py runs only one.")
            
            # Step 1: Create similarity relationships
            self._track_step_start("Create similarity relationships")
            try:
                logging.info("Creating similarity IS_SIMILAR_TO relationships...")
                self.create_people_similarity()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 2: Project WCC graph
            self._track_step_start("Project WCC graph")
            try:
                logging.info("Creating WCC graph projection...")
                self.project_wcc_graph()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 3: Run WCC algorithm
            self._track_step_start("Run WCC algorithm")
            try:
                logging.info("Running WCC algorithm...")
                self.run_wcc()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 4: Delete WCC projection
            self._track_step_start("Delete WCC projection")
            try:
                logging.info("Deleting WCC projection...")
                self.delete_wcc_projection()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 5: Create person clusters
            self._track_step_start("Create person clusters")
            try:
                logging.info("Creating person clusters...")
                self.create_record_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 6: Create connections to clusters
            self._track_step_start("Create connections to clusters")
            try:
                logging.info("Creating connections to clusters...")
                self.create_connections_to_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 7: Create cluster names
            self._track_step_start("Create cluster names")
            try:
                logging.info("Creating cluster names...")
                self.create_final_names_of_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 8: Track cluster distribution
            self._track_step_start("Analyze cluster distribution")
            try:
                logging.info("Analyzing cluster distribution...")
                self._track_cluster_distribution()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 9: Project Louvain graph
            self._track_step_start("Project Louvain graph")
            try:
                logging.info("Creating Louvain projection...")
                self.project_louvain_graph()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 10: Run Louvain algorithm
            self._track_step_start("Run Louvain algorithm")
            try:
                logging.info("Running Louvain algorithm...")
                self.run_louvain()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 11: Set Louvain cluster
            self._track_step_start("Set Louvain cluster")
            try:
                logging.info("Set Louvain cluster...")
                self.set_louvain_cluster()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 12: Delete Louvain projection
            self._track_step_start("Delete Louvain projection")
            try:
                logging.info("Deleting Louvain projection...")
                self.delete_louvain_projection()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Finalize profiling and save report
            self._finalize_profiling()

    return ChicagoPeopleSimilarity


if __name__ == '__main__':
    print("=" * 70)
    print("⚠️  DEPRECATION WARNING")
    print("=" * 70)
    print("people_cluster.py is DEPRECATED.")
    print("")
    print("Please use batch_people.py instead:")
    print("  python -m factory_profiled.batch_people --mode initial --password PWD")
    print("")
    print("Key differences:")
    print("  - This script runs BOTH WCC and Louvain (for comparison)")
    print("  - batch_people.py runs ONE algorithm (configurable)")
    print("  - batch_people.py supports incremental updates")
    print("=" * 70)
    
    from util.cli_entry import run_backend_importer

    run_backend_importer(
        chi_people_similarity_factory_profiled,
        description="[DEPRECATED] Run Chicago People Similarity pipeline - USE batch_people.py INSTEAD",
        file_help="No file needed.",
        default_base_path="./data/",
        require_file=False
    )