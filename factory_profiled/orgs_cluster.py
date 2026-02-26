"""
DEPRECATED: Use batch_orgs.py instead.

This script is kept for reference only. The batch scripts provide:
- Incremental update support
- Configurable clustering (WCC/Louvain)  
- Better profiling integration
- Cross-entity relationship handling
- DBA name matching
- Configurable similarity modes (address-match vs name-only)

Migration:
    # Old (this script)
    python orgs_cluster.py --password PWD
    
    # New (batch script) - Default uses same address-match logic
    python -m factory_profiled.batch_orgs --mode initial --password PWD
    
    # New (batch script) - Explicit address matching (same as this script)
    python -m factory_profiled.batch_orgs --mode initial --password PWD
    # (address matching is enabled by default with threshold=0.3)
    
    # New (batch script) - Name-only matching (higher threshold)
    python -m factory_profiled.batch_orgs --mode initial --password PWD --no-address-match

Similarity Configuration in batch_orgs.py:
    - require_address_match=True (DEFAULT): threshold=0.3 + same address required
      → Equivalent to this script's behavior
    - require_address_match=False: threshold=0.70, name similarity only

Original script functionality has been preserved in batch_orgs.py with:
    importer.set_address_matching(True)  # This is the default

===============================================================================
ORIGINAL DOCSTRING:
===============================================================================
Chicago Organization Clustering (Entity Resolution) - Profiled Version
===============================================================================
"""

import warnings
warnings.warn(
    "orgs_cluster.py is DEPRECATED. Use batch_orgs.py instead. "
    "The default address-matching behavior (threshold=0.3 + same address) "
    "has been preserved in batch_orgs.py.",
    DeprecationWarning,
    stacklevel=2
)


def chi_orgs_similarity_factory_profiled(base_importer_cls, backend: str):
    """
    DEPRECATED: Use chi_batch_orgs_importer_factory_profiled from batch_orgs.py instead.
    
    This factory is kept for backward compatibility only.
    """
    warnings.warn(
        "chi_orgs_similarity_factory_profiled is deprecated. "
        "Use chi_batch_orgs_importer_factory_profiled from batch_orgs.py instead.",
        DeprecationWarning,
        stacklevel=2
    )
    
    import logging
    from profilers import ProfiledImporterMixin
    
    class ChicagoOrgsSimilarity(ProfiledImporterMixin, base_importer_cls):
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.batch_size = 500
            self._init_profiler(
                "ChicagoOrgsSimilarity",
                enable_wandb=True,
                entity_type="organization",
                tags=["organizations", "clustering", "entity-resolution", "DEPRECATED"]
            )
            logging.warning("⚠️  Using DEPRECATED orgs_cluster.py - migrate to batch_orgs.py")

        def get_record_rows(self, nodes=None):
            query = """
            MATCH (n:Organization)
            WHERE NOT (n.name IS NULL OR n.name = " " OR n.name = "?") AND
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
            MATCH (n:Organization)
            WHERE NOT (n.name IS NULL OR n.name = " " OR n.name = "?") AND
                  NOT n:RecordProcessed AND
                  ($nodes IS NULL OR elementId(n) in $nodes)
            RETURN COUNT(*) as rows
            """
            with self._driver.session(database=self._database) as session:
                return session.run(query, {"nodes": nodes}).single()["rows"]

        def get_cluster_rows(self):
            query = "MATCH (n:OrganizationGroup) RETURN DISTINCT n.clusterId as id"
            with self._driver.session(database=self._database) as session:
                result = session.run(query)
                for record in iter(result):
                    yield dict(record)

        def count_cluster_rows(self):
            query = "MATCH (n:OrganizationGroup) RETURN COUNT(DISTINCT n.clusterId) as rows"
            with self._driver.session(database=self._database) as session:
                return session.run(query).single()["rows"]

        def create_org_similarity_by_address(self, nodes=None):
            """
            DEPRECATED similarity method using threshold=0.3 + address matching.
            This behavior is now the DEFAULT in batch_orgs.py.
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
            WHERE simil > 0.3
            MATCH (o)-[:HAS_ADDRESS]->(a:Address)<-[:HAS_ADDRESS]-(node)
            MERGE (node)-[r:IS_SIMILAR_TO {method: "SIMILAR_NAME+SAME_ADDRESS"}]->(o)
            ON CREATE SET r.score = simil
            """
            size = self.count_record_rows(nodes)
            self._track_records_processed(size)
            self.batch_store(query, self.get_record_rows(nodes), size=size)
            
            # Count and track created relationships
            rel_count = self._count_similarity_relationships()
            self._track_similarity_relationships(rel_count)

        def project_graph(self, node_label='Organization'):
            query = """
            CALL gds.graph.project(
                'organizationResolved',
                [$node_label],
                ['IS_SIMILAR_TO']
            )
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
            CALL gds.wcc.write('organizationResolved', { writeProperty: 'componentId' })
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

        def delete_projection(self):
            query = "CALL gds.graph.drop('organizationResolved')"
            with self._driver.session(database=self._database) as session:
                session.run(query)

        def create_record_clusters(self):
            query = """
            CALL apoc.periodic.iterate(
                "MATCH (n:Organization) RETURN DISTINCT n.componentId as id",
                "MERGE (n:OrganizationGroup {clusterId: id})",
                {batchSize:10000})
            YIELD batches, total RETURN batches, total
            """
            with self._driver.session(database=self._database) as session:
                session.run(query)

        def create_connections_to_clusters(self):
            query = """
            UNWIND $batch as item
            MATCH (p:Organization {componentId: item.id})
            MATCH (c:OrganizationGroup {clusterId: item.id})
            MERGE (p)-[:BELONGS_TO_ORG_GROUP]->(c)
            SET c.ids = apoc.coll.toSet(coalesce(c.ids, []) + coalesce(toString(p.id), [])),
                c.names = apoc.coll.toSet(coalesce(c.names, []) + coalesce(p.name, [])),
                c.sources = apoc.coll.toSet(coalesce(c.sources, []) + coalesce(p.source, []))
            """
            size = self.count_cluster_rows()
            self.batch_store(query, self.get_cluster_rows(), size=size)

        def create_final_names_of_clusters(self):
            query = """
            UNWIND $batch as item
            MATCH (c:OrganizationGroup {clusterId: item.id})
            WITH c, reduce(shortest = head(c.names), name IN c.names | CASE WHEN size(name) < size(shortest) THEN name ELSE shortest END) AS shortestName
            SET c.name = shortestName
            """
            size = self.count_cluster_rows()
            self.batch_store(query, self.get_cluster_rows(), size=size)
        
        def apply_updates(self):
            logging.warning("⚠️  Running DEPRECATED orgs_cluster.py - migrate to batch_orgs.py")
            
            # STEP 1: Create similarity relationships
            self._track_step_start("Create similarity relationships")
            try:
                logging.info("Creating similarity IS_SIMILAR_TO relationships...")
                self.create_org_similarity_by_address()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # STEP 2: Create graph projection
            self._track_step_start("Project WCC graph")
            try:
                logging.info("Creating graph projection...")
                self.project_graph()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # STEP 3: Run WCC algorithm
            self._track_step_start("Run WCC algorithm")
            try:
                logging.info("Running WCC algorithm...")
                self.run_wcc()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # STEP 4: Delete projection
            self._track_step_start("Delete WCC projection")
            try:
                logging.info("Deleting projection...")
                self.delete_projection()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # STEP 5: Create organization clusters
            self._track_step_start("Create organization clusters")
            try:
                logging.info("Creating organization clusters...")
                self.create_record_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # STEP 6: Create connections to clusters
            self._track_step_start("Create connections to clusters")
            try:
                logging.info("Creating connections to clusters...")
                self.create_connections_to_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # STEP 7: Create cluster names
            self._track_step_start("Create cluster names")
            try:
                logging.info("Creating cluster names...")
                self.create_final_names_of_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # STEP 8: Track cluster distribution
            self._track_step_start("Analyze cluster distribution")
            try:
                logging.info("Analyzing cluster distribution...")
                cluster_count = self.count_cluster_rows()
                self._track_organization_clusters(cluster_count)
                self._track_cluster_distribution(
                    record_label="Organization",
                    cluster_label="OrganizationGroup",
                    relationship_type="BELONGS_TO_ORG_GROUP"
                )
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # FINALIZE: Generate report
            self._finalize_profiling()

    return ChicagoOrgsSimilarity


if __name__ == '__main__':
    print("=" * 70)
    print("⚠️  DEPRECATION WARNING")
    print("=" * 70)
    print("orgs_cluster.py is DEPRECATED.")
    print("")
    print("Please use batch_orgs.py instead:")
    print("  python -m factory_profiled.batch_orgs --mode initial --password PWD")
    print("")
    print("The default address-matching behavior (threshold=0.3 + same address)")
    print("has been preserved in batch_orgs.py.")
    print("=" * 70)
    
    from util.cli_entry import run_backend_importer

    run_backend_importer(
        chi_orgs_similarity_factory_profiled,
        description="[DEPRECATED] Run Chicago Organization Similarity pipeline - USE batch_orgs.py INSTEAD",
        file_help="No file needed.",
        default_base_path="./data/",
        require_file=False
    )