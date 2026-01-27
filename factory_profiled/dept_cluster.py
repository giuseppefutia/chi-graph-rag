"""
Chicago Department Clustering - Profiled Version
"""


def manual_match_factory_profiled(base_importer_cls, backend: str):
    """Profiled version of manual_match_factory (Department Clustering)"""
    import logging
    from profilers import ProfiledImporterMixin

    class ManualDepartmentMatcher(ProfiledImporterMixin, base_importer_cls):
        def __init__(self):
            super().__init__()
            self.backend = backend
            self._init_profiler(
                "ManualDepartmentMatcher",
                enable_wandb=True,
                entity_type="department",
                tags=["departments", "clustering", "manual-matching"]
            )
        
        def get_cluster_rows(self):
            query = "MATCH (n:DepartmentGroup) RETURN DISTINCT n.clusterId as id"
            with self._driver.session(database=self._database) as session:
                result = session.run(query)
                for record in iter(result):
                    yield dict(record)

        def count_cluster_rows(self):
            query = "MATCH (n:DepartmentGroup) RETURN COUNT(DISTINCT n.clusterId) as rows"
            with self._driver.session(database=self._database) as session:
                return session.run(query).single()["rows"]

        def count_departments(self):
            query = "MATCH (n:Department) RETURN COUNT(n) as rows"
            with self._driver.session(database=self._database) as session:
                return session.run(query).single()["rows"]

        def expand_department_pairs(self):
            raw_pairs = [
                ("DEPARTMENT OF BUILDINGS", "DEPARTMENT OF CONSTRUCTION AND PERMITS"),
                ("CHICAGO DEPARTMENT OF TRANSPORTATION", "DEPT OF FLEET MGMT|DEPT OF FLEET AND FACILITY MANAGEMENT"),
                ("DEPARTMENT OF FINANCE", "FINANCE GENERAL"),
                ("OFFICE OF THE MAYOR", "MAYORS OFFICE OF WORKFORCE DEVELOPMENT"),
                ("DEPARTMENT OF HOUSING", "DEPARTMENT OF ZONING"),
                ("DEPARTMENT OF LAW", "DEPT OF LAW"),
                ("OFFICE OF BUDGET & MANAGEMENT", "DEPARTMENT OF REVENUE"),
                ("DEPARTMENT OF CULTURAL AFFAIRS AND SPECIAL EVENTS", "DEPARTMENT OF SPECIAL EVENTS|OFFICE OF SPECIAL EVENTS|DEPARTMENT OF CULTURAL AFFAIRS"),
                ("OFFICE OF INSPECTOR GENERAL", "DEPT OF GENERAL SERVICES"),
                ("OFFICE OF PUBLIC SAFETY ADMINISTRATION", ""),
                ("DEPARTMENT OF HUMAN RESOURCES", "DEPARTMENT OF HUMAN SERVICES"),
                ("DEPARTMENT OF ENVIRONMENT", "DEPARTMENT OF ENVIROMENT"),
                ("CHICAGO POLICE DEPARTMENT", "POLICE BOARD"),
                ("CHICAGO DEPARTMENT OF PUBLIC HEALTH", "DEPARTMENT OF HEALTH"),
                ("CHICAGO DEPARTMENT OF AVIATION", "DEPT OF AVIATION"),
                ("CHICAGO FIRE DEPARTMENT", "FIRE DEPARTMENT"),
                ("DEPARTMENT OF STREETS AND SANITATION", "DEPT OF STREETS & SANITATION"),
                ("DEPARTMENT OF FAMILY AND SUPPORT SERVICES", "DEPT OF FAMILY AND SUPPORT SERVICES"),
                ("DEPARTMENT OF FLEET AND FACILITY MANAGEMENT", "DEPT OF FLEET MGMT|DEPT OF FLEET AND FACILITY MANAGEMENT"),
                ("OFFICE OF EMERGENCY MANAGEMENT AND COMMUNICATIONS", "OFFICE OF EMERGENCY COMMUNICATION"),
                ("CIVILIAN OFFICE OF POLICE ACCOUNTABILITY", "INDEPENDENT POLICE REVIEW AUTHORITY"),
                ("DEPARTMENT OF BUSINESS AFFAIRS AND CONSUMER PROTECTION", "DEPT OF BUSINESS AFFAIRS & CONSUMER PROTECTION"),
                ("BOARD OF ELECTION COMMISSIONERS", "BOARD OF ELECTION COMMISSIONER"),
                ("DEPARTMENT OF TECHNOLOGY AND INNOVATION", "DEPT OF INNOVATION & TECHNOLOGY"),
                ("DEPARTMENT OF PLANNING AND DEVELOPMENT", "PLANNING & DEVELOPMENT"),
                ("COMMUNITY COMMISSION FOR PUBLIC SAFETY AND ACCOUNTABILITY", "OFFICE FOR PEOPLE WITH DISABILITIES"),
                ("OFFICE OF CITY CLERK", "CITY CLERK"),
                ("CHICAGO ANIMAL CARE AND CONTROL", "COMM ON ANIMAL CARE & CONTROL"),
                ("DEPARTMENT OF PROCUREMENT SERVICES", "DEPT OF PROCUREMENT SERVICES"),
                ("MAYORS OFFICE FOR PEOPLE WITH DISABILITIES", "OFFICE OF CABLE COMMUNICATION ADM"),
                ("CHICAGO COMMISSION ON HUMAN RELATIONS", "COMMISSION ON HUMAN RELATIONS"),
                ("CITY TREASURER'S OFFICE", "CITY TREASURER"),
                ("DEPARTMENT OF ADMINISTRATIVE HEARING", "DEPARTMENT OF ADMINISTRATIVE HEARINGS"),
                ("CHICAGO POLICE BOARD", "POLICE BOARD"),
            ]
            pair_count = 0
            for source, targets in raw_pairs:
                if not source or not targets:
                    continue
                for target in targets.split('|'):
                    pair_count += 1
                    yield{
                        "source": source.strip(),
                        "target": target.strip()
                    }
            logging.info(f"Expanded {pair_count} department pairs from manual matching rules")

        def create_manual_similarity_relationships(self):
            query = """
            UNWIND $batch as item
            MATCH (a:Department) WHERE a.id = item.source
            MATCH (b:Department) WHERE b.id = item.target AND a <> b
            MERGE (a)-[r:IS_SIMILAR_TO {method: "MANUAL_MATCH"}]->(b)
            ON CREATE SET r.score = 1.0
            """
            self.batch_store(query, self.expand_department_pairs())
            
            # Track similarity relationships created
            rel_count = self._count_similarity_relationships()
            self._track_similarity_relationships(rel_count)
        
        def project_graph(self, node_label='Department'):
            query = """
            CALL gds.graph.project(
                'departmentResolved',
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
            CALL gds.wcc.write('departmentResolved', { writeProperty: 'componentId' })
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
            query = "CALL gds.graph.drop('departmentResolved')"
            with self._driver.session(database=self._database) as session:
                session.run(query)

        def create_record_clusters(self):
            query = """
            CALL apoc.periodic.iterate(
                "MATCH (n:Department) RETURN DISTINCT n.componentId as id",
                "MERGE (n:DepartmentGroup {clusterId: id})",
                {batchSize:10000})
            YIELD batches, total RETURN batches, total
            """
            with self._driver.session(database=self._database) as session:
                session.run(query)

        def create_connections_to_clusters(self):
            query = """
            UNWIND $batch as item
            MATCH (p:Department {componentId: item.id})
            MATCH (c:DepartmentGroup {clusterId: item.id})
            MERGE (p)-[:BELONGS_TO_ORG_GROUP]->(c)
            SET c.ids = apoc.coll.toSet(coalesce(c.ids, []) + coalesce(toString(p.id), [])),
                c.sources = apoc.coll.toSet(coalesce(c.sources, []) + coalesce(p.source, []))
            """
            size = self.count_cluster_rows()
            self.batch_store(query, self.get_cluster_rows(), size=size)

        def create_final_names_of_clusters(self):
            query = """
            UNWIND $batch as item
            MATCH (c:DepartmentGroup {clusterId: item.id})
            WITH c, reduce(shortest = head(c.ids), name IN c.ids | CASE WHEN size(name) < size(shortest) THEN name ELSE shortest END) AS shortestName
            SET c.name = shortestName
            """
            size = self.count_cluster_rows()
            self.batch_store(query, self.get_cluster_rows(), size=size)

        def apply_updates(self):
            # Track initial department count
            dept_count = self.count_departments()
            self.entity_metrics["records_processed"] = dept_count
            logging.info(f"Processing {dept_count} departments for clustering")
            
            # STEP 1: Create manual similarity relationships
            self._track_step_start("Create manual similarity relationships")
            try:
                logging.info("Creating manual similarity relationships from hardcoded pairs...")
                self.create_manual_similarity_relationships()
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
            
            # STEP 5: Create department clusters
            self._track_step_start("Create department clusters")
            try:
                logging.info("Creating department clusters...")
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
                self._track_department_clusters(cluster_count)
                self._track_cluster_distribution(
                    record_label="Department",
                    cluster_label="DepartmentGroup",
                    relationship_type="BELONGS_TO_ORG_GROUP"
                )
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # FINALIZE: Generate report
            self._finalize_profiling()

    return ManualDepartmentMatcher


if __name__ == '__main__':
    from util.cli_entry import run_backend_importer

    run_backend_importer(
        manual_match_factory_profiled,
        description="Manually link department pairs with IS_SIMILAR_TO relationships (PROFILED).",
        file_help="No file needed.",
        default_base_path="./data/chicago/",
        require_file=False
    )
