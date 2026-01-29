"""
Batch Organizations Importer - Profiled Production Version

Unified incremental importer for Organization nodes from all sources (contracts, licenses).

Data Model:
- Organization: Record layer (merged on business ID at import)
- OrganizationGroup: Resolved entity (created via clustering)
- Relationship: Organization-[:BELONGS_TO_ORG_GROUP]->OrganizationGroup

Usage:
    # Initial load
    python batch_orgs.py --file data/contracts.csv --mode initial --password PWD
    
    # Incremental update
    python batch_orgs.py --file data/contracts_day5.csv --mode incremental --source CONTRACTS --password PWD
    
    # With batch_day filtering (for synthetic data)
    importer.import_data(filepath, mode="incremental", source="SYNTHETIC", batch_day=3)
"""


def chi_batch_orgs_importer_factory_profiled(base_importer_cls, backend: str):
    """
    Profiled factory for batch organizations importer.
    """
    import logging
    import re
    from profilers import ProfiledImporterMixin
    
    class ChicagoBatchOrgsImporter(ProfiledImporterMixin, base_importer_cls):
        """
        Unified batch importer for Organization nodes from all sources.
        
        Supports both initial load and incremental updates with
        affected-record detection and subgraph re-clustering.
        """
        
        SUFFIX_PATTERNS = [
            (r'\bINCORPORATED\b', 'INC'),
            (r'\bCORPORATION\b', 'CORP'),
            (r'\bCOMPANY\b', 'CO'),
            (r'\bLIMITED\b', 'LTD'),
            (r'\bL\.?L\.?C\.?\b', 'LLC'),
            (r'\bL\.?L\.?P\.?\b', 'LLP'),
        ]
        
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.batch_size = 1000
            self.similarity_threshold = 0.70
            self.use_louvain = True
            
            self._init_profiler(
                "ChicagoBatchOrgsImporter",
                enable_wandb=False,
                entity_type="organization",
                tags=["batch", "incremental", "organizations", "entity-resolution"]
            )
            
            self.entity_metrics.update({
                "new_records_imported": 0,
                "affected_records": 0,
                "dba_matches": 0,
                "disconnected_relationships": 0,
                "orphaned_clusters_deleted": 0,
                "new_similarity_edges": 0,
                "clusters_created": 0,
                "singleton_clusters": 0,
                "affected_people_count": 0,
            })
        
        # =====================================================================
        # CSV READING - UPDATED WITH batch_day SUPPORT
        # =====================================================================
        
        @staticmethod
        def get_csv_size(filepath, encoding="utf-8", batch_day=None):
            """Count records, optionally filtered by batch day."""
            import pandas as pd
            df = pd.read_csv(filepath, low_memory=False)
            if batch_day is not None and 'BATCH_DAY' in df.columns:
                df = df[df['BATCH_DAY'] == batch_day]
            return len(df)
        
        @staticmethod
        def get_rows(filepath, source="CONTRACTS", batch_day=None):
            """Yield rows from CSV with source tagging and optional day filter."""
            import pandas as pd
            import numpy as np
            
            df = pd.read_csv(filepath, low_memory=False)
            df['DATA_SOURCE'] = source
            
            # Filter by batch_day if specified
            if batch_day is not None and 'BATCH_DAY' in df.columns:
                df = df[df['BATCH_DAY'] == batch_day]
            
            if 'RECORD_ID' not in df.columns:
                prefix = 5000000 if source == "CONTRACTS" else 6000000
                df.insert(0, 'RECORD_ID', range(prefix, prefix + len(df)))
            
            df.replace({np.nan: None}, inplace=True)
            
            for _, row in df.iterrows():
                yield row.to_dict()
        
        def _normalize_org_name(self, name: str) -> str:
            """Normalize organization name for better matching."""
            if not name:
                return ''
            
            normalized = name.upper().strip()
            
            for pattern, replacement in self.SUFFIX_PATTERNS:
                normalized = re.sub(pattern, replacement, normalized)
            
            normalized = re.sub(r'[^\w\s\']', ' ', normalized)
            normalized = ' '.join(normalized.split())
            
            return normalized
        
        # =====================================================================
        # CONSTRAINTS AND INDEXES
        # =====================================================================
        
        def set_constraints(self):
            """Set up constraints and indexes for Organization nodes."""
            queries = [
                "CREATE CONSTRAINT org_group_id IF NOT EXISTS FOR (node:OrganizationGroup) REQUIRE node.clusterId IS UNIQUE",
                "CREATE CONSTRAINT organization_id IF NOT EXISTS FOR (node:Organization) REQUIRE node.id IS UNIQUE",
                "CREATE INDEX organization_component_id IF NOT EXISTS FOR (node:Organization) ON (node.componentId)",
                "CREATE INDEX organization_vendor_id IF NOT EXISTS FOR (node:Organization) ON (node.vendorId)",
                "CREATE FULLTEXT INDEX organization_normalizedName IF NOT EXISTS FOR (node:Organization) ON EACH [node.normalizedName]"
            ]
            for query in queries:
                with self._driver.session(database=self._database) as session:
                    session.run(query)
        
        # =====================================================================
        # INITIAL LOAD (Day 0) - UPDATED WITH batch_day SUPPORT
        # =====================================================================
        
        def import_initial_load(self, filepath: str, source: str = "CONTRACTS", batch_day=None):
            """Import initial load with full clustering."""
            day_info = f" (Day {batch_day})" if batch_day is not None else ""
            logging.info("=" * 70)
            logging.info(f"INITIAL LOAD - Organizations ({source}){day_info}")
            logging.info("=" * 70)
            
            self._track_step_start("org_set_constraints")
            try:
                self.set_constraints()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._track_step_start("org_import_records")
            try:
                self._import_org_records(filepath, source, batch_day=batch_day)
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._track_step_start("org_create_similarity")
            try:
                self._create_all_similarity()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._track_step_start("org_run_clustering")
            try:
                self._run_full_clustering()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._track_step_start("org_create_clusters")
            try:
                self._create_org_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._finalize_profiling()
        
        def _import_org_records(self, filepath: str, source: str, batch_day=None):
            """Import Organization nodes from CSV with normalization."""
            import pandas as pd
            df = pd.read_csv(filepath, low_memory=False)
            columns = df.columns.tolist()
            
            # Detect format and build appropriate query
            if 'Vendor Name' in columns or 'VENDOR_NAME' in columns:
                name_col = 'Vendor Name' if 'Vendor Name' in columns else 'VENDOR_NAME'
                query = f"""
                UNWIND $batch as item
                MERGE (n:Organization {{id: item.RECORD_ID}})
                SET n.orgName = item.`{name_col}`,
                    n.normalizedName = item._normalizedName,
                    n.address = coalesce(item.`Address 1`, item.ADDRESS),
                    n.vendorId = coalesce(item.`Vendor ID`, item.VENDOR_ID),
                    n.department = item.Department,
                    n.source = item.DATA_SOURCE
                """
            elif 'LEGAL NAME' in columns or 'Legal Name' in columns:
                legal_col = 'LEGAL NAME' if 'LEGAL NAME' in columns else 'Legal Name'
                dba_col = 'DOING BUSINESS AS NAME' if 'DOING BUSINESS AS NAME' in columns else 'DBA Name'
                query = f"""
                UNWIND $batch as item
                MERGE (n:Organization {{id: item.RECORD_ID}})
                SET n.orgName = coalesce(item.`{legal_col}`, item.`{dba_col}`),
                    n.legalName = item.`{legal_col}`,
                    n.dbaName = item.`{dba_col}`,
                    n.normalizedName = item._normalizedName,
                    n.address = item.ADDRESS,
                    n.accountNumber = coalesce(item.`ACCOUNT NUMBER`, item.`Account Number`),
                    n.licenseCode = coalesce(item.`LICENSE CODE`, item.`License Code`),
                    n.source = item.DATA_SOURCE
                """
            else:
                # Synthetic/integrated format
                query = """
                UNWIND $batch as item
                MERGE (n:Organization {id: item.RECORD_ID})
                SET n.orgName = item.ORG_NAME,
                    n.normalizedName = item._normalizedName,
                    n.dbaName = item.DBA_NAME,
                    n.address = item.ADDRESS,
                    n.businessId = item.BUSINESS_ID,
                    n.vendorId = item.VENDOR_ID,
                    n.licenseCode = item.LICENSE_CODE,
                    n.department = item.DEPARTMENT,
                    n.source = item.DATA_SOURCE,
                    n.trueEntityId = item.TRUE_ENTITY_ID
                """
            
            def rows_with_normalized():
                for row in self.get_rows(filepath, source, batch_day=batch_day):
                    # Add normalized name
                    name = (row.get('Vendor Name') or row.get('VENDOR_NAME') or 
                           row.get('LEGAL NAME') or row.get('Legal Name') or 
                           row.get('ORG_NAME') or '')
                    row['_normalizedName'] = self._normalize_org_name(name)
                    yield row
            
            size = self.get_csv_size(filepath, batch_day=batch_day)
            self._track_csv_load(filepath, size, source.lower())
            self.batch_store(query, rows_with_normalized(), size=size)
            self._track_contract_records(source.lower(), size)
            self.entity_metrics["new_records_imported"] = size
        
        # =====================================================================
        # INCREMENTAL UPDATE (Day N > 0) - UPDATED WITH batch_day SUPPORT
        # =====================================================================
        
        def import_incremental(self, filepath: str, source: str = "CONTRACTS", batch_day=None):
            """Import incremental update with affected-record re-clustering."""
            day_info = f" (Day {batch_day})" if batch_day is not None else ""
            logging.info("=" * 70)
            logging.info(f"INCREMENTAL UPDATE - Organizations ({source}){day_info}")
            logging.info("=" * 70)
            
            self._track_step_start("org_import_new_records")
            try:
                new_count = self._import_new_records(filepath, source, batch_day=batch_day)
                self.entity_metrics["new_records_imported"] = new_count
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            if new_count == 0:
                logging.info("No new records to process")
                self._finalize_profiling()
                return
            
            self._track_step_start("org_find_affected")
            try:
                affected = self._find_affected_records()
                self.entity_metrics["affected_records"] = affected
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._track_step_start("org_disconnect_affected")
            try:
                self._disconnect_affected_records()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._track_step_start("org_create_similarity")
            try:
                sim_count = self._create_affected_similarity()
                self.entity_metrics["new_similarity_edges"] = sim_count
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._track_step_start("org_run_clustering")
            try:
                self._run_affected_clustering()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._track_step_start("org_create_clusters")
            try:
                self._create_affected_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._track_step_start("org_cleanup_labels")
            try:
                self._cleanup_labels()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._track_step_start("org_check_cross_entity")
            try:
                self._check_cross_entity_impact()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._finalize_profiling()
        
        def _import_new_records(self, filepath: str, source: str, batch_day=None) -> int:
            """Import new records with NewOrganization label."""
            query = """
            UNWIND $batch as item
            MERGE (n:Organization:NewOrganization {id: item.RECORD_ID})
            SET n.orgName = item.orgName,
                n.normalizedName = item.normalizedName,
                n.dbaName = item.dbaName,
                n.legalName = item.legalName,
                n.address = item.address,
                n.source = item.DATA_SOURCE,
                n.trueEntityId = item.trueEntityId,
                n.importedAt = datetime()
            """
            
            import pandas as pd
            df = pd.read_csv(filepath, low_memory=False)
            columns = df.columns.tolist()
            
            def rows_normalized():
                for row in self.get_rows(filepath, source, batch_day=batch_day):
                    name = (row.get('Vendor Name') or row.get('VENDOR_NAME') or 
                           row.get('LEGAL NAME') or row.get('Legal Name') or 
                           row.get('ORG_NAME') or '')
                    dba = (row.get('DOING BUSINESS AS NAME') or row.get('DBA Name') or 
                          row.get('DBA_NAME') or '')
                    
                    yield {
                        'RECORD_ID': row.get('RECORD_ID'),
                        'orgName': name,
                        'normalizedName': self._normalize_org_name(name),
                        'dbaName': dba,
                        'legalName': row.get('LEGAL NAME') or row.get('Legal Name') or row.get('ORG_NAME'),
                        'address': row.get('Address 1') or row.get('ADDRESS'),
                        'trueEntityId': row.get('TRUE_ENTITY_ID'),
                        'DATA_SOURCE': source,
                    }
            
            size = self.get_csv_size(filepath, batch_day=batch_day)
            self._track_csv_load(filepath, size, f"{source.lower()}_incremental")
            self.batch_store(query, rows_normalized(), size=size)
            logging.info(f"  Imported {size:,} new records")
            return size
        
        def _find_affected_records(self) -> int:
            """Find existing records affected by new records (including DBA matches)."""
            # Direct similarity
            direct_query = """
            MATCH (new:NewOrganization)
            WHERE new.normalizedName IS NOT NULL AND new.normalizedName <> ''
            WITH new, new.normalizedName as name
            WITH new, name, [x IN split(name, ' ') WHERE trim(x) <> '' AND size(trim(x)) > 2 | trim(x) + '~0.6'] as words
            WHERE size(words) > 0
            CALL db.index.fulltext.queryNodes('organization_normalizedName', apoc.text.join(words, ' AND '))
            YIELD node
            WHERE node <> new AND NOT node:NewOrganization
              AND apoc.text.sorensenDiceSimilarity(name, node.normalizedName) > $threshold
            SET node:AffectedOrganization
            RETURN count(DISTINCT node) as direct
            """
            
            # DBA matching
            dba_query = """
            MATCH (new:NewOrganization)
            WHERE new.dbaName IS NOT NULL AND new.dbaName <> ''
            MATCH (existing:Organization)
            WHERE NOT existing:NewOrganization AND NOT existing:AffectedOrganization
              AND (existing.dbaName = new.dbaName OR existing.legalName = new.dbaName OR existing.orgName = new.dbaName)
            SET existing:AffectedOrganization
            RETURN count(existing) as dba
            """
            
            # Cluster expansion
            cluster_query = """
            MATCH (affected:AffectedOrganization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
            MATCH (other:Organization)-[:BELONGS_TO_ORG_GROUP]->(og)
            WHERE NOT other:AffectedOrganization AND NOT other:NewOrganization
            SET other:AffectedOrganization
            RETURN count(other) as expanded
            """
            
            # Mark new
            mark_query = """
            MATCH (new:NewOrganization) SET new:AffectedOrganization RETURN count(new) as marked
            """
            
            with self._driver.session(database=self._database) as session:
                r1 = session.run(direct_query, {'threshold': self.similarity_threshold}).single()
                direct = r1['direct'] if r1 else 0
                
                r2 = session.run(dba_query).single()
                dba = r2['dba'] if r2 else 0
                self.entity_metrics["dba_matches"] = dba
                
                r3 = session.run(cluster_query).single()
                expanded = r3['expanded'] if r3 else 0
                
                r4 = session.run(mark_query).single()
                marked = r4['marked'] if r4 else 0
                
                logging.info(f"  Direct: {direct:,}, DBA: {dba:,}, Expanded: {expanded:,}, New: {marked:,}")
                return direct + dba + expanded + marked
        
        def _disconnect_affected_records(self):
            """Disconnect affected records from old clusters."""
            with self._driver.session(database=self._database) as session:
                r1 = session.run("""
                    MATCH (o:AffectedOrganization)-[r:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
                    DELETE r RETURN count(r) as disconnected
                """).single()
                self.entity_metrics["disconnected_relationships"] = r1['disconnected'] if r1 else 0
                
                # Use DETACH DELETE to also remove any other relationships
                r2 = session.run("""
                    MATCH (og:OrganizationGroup) WHERE NOT (og)<-[:BELONGS_TO_ORG_GROUP]-()
                    DETACH DELETE og RETURN count(og) as deleted
                """).single()
                self.entity_metrics["orphaned_clusters_deleted"] = r2['deleted'] if r2 else 0
                
                logging.info(f"  Disconnected: {self.entity_metrics['disconnected_relationships']:,}")
        
        def _create_affected_similarity(self) -> int:
            """Create similarity edges for affected subgraph."""
            with self._driver.session(database=self._database) as session:
                session.run("MATCH (or:AffectedOrganization)-[r:IS_SIMILAR_TO]-() DELETE r")
                
                result = session.run("""
                    MATCH (o:AffectedOrganization)
                    WHERE o.normalizedName IS NOT NULL AND o.normalizedName <> ''
                    WITH o, o.normalizedName as name
                    WITH o, name, [x IN split(name, ' ') WHERE trim(x) <> '' AND size(trim(x)) > 2 | trim(x) + '~0.6'] as words
                    WHERE size(words) > 0
                    CALL db.index.fulltext.queryNodes('organization_normalizedName', apoc.text.join(words, ' AND '))
                    YIELD node
                    WHERE node <> o AND id(node) > id(o)
                    WITH o, node, apoc.text.sorensenDiceSimilarity(name, node.normalizedName) as simil
                    WHERE simil > $threshold
                    MERGE (o)-[r:IS_SIMILAR_TO]-(node) SET r.score = simil
                    RETURN count(r) as created
                """, {'threshold': self.similarity_threshold}).single()
                
                count = result['created'] if result else 0
                logging.info(f"  Created {count:,} similarity edges")
                return count
        
        def _run_affected_clustering(self):
            """Run clustering on affected subgraph."""
            graph_name = 'affectedOrgsGraph'
            
            try:
                with self._driver.session(database=self._database) as session:
                    session.run(f"CALL gds.graph.drop('{graph_name}', false)")
            except:
                pass
            
            with self._driver.session(database=self._database) as session:
                result = session.run("""
                    MATCH (n:AffectedOrganization)-[:IS_SIMILAR_TO]-() RETURN count(n) as c LIMIT 1
                """).single()
                if not (result and result['c'] > 0):
                    logging.info("  No edges to cluster")
                    return
                
                session.run(f"""
                    CALL gds.graph.project('{graph_name}', 'AffectedOrganization',
                    {{ IS_SIMILAR_TO: {{ orientation: 'UNDIRECTED', properties: ['score'] }} }})
                """)
                
                if self.use_louvain:
                    session.run(f"""
                        CALL gds.louvain.stream('{graph_name}', {{ relationshipWeightProperty: 'score' }})
                        YIELD nodeId, communityId
                        WITH gds.util.asNode(nodeId) as n, communityId
                        SET n.newComponentId = 'org_affected_' + toString(communityId) + '_' + toString(timestamp())
                    """)
                else:
                    session.run(f"""
                        CALL gds.wcc.stream('{graph_name}')
                        YIELD nodeId, componentId
                        WITH gds.util.asNode(nodeId) as n, componentId
                        SET n.newComponentId = 'org_affected_' + toString(componentId) + '_' + toString(timestamp())
                    """)
                
                session.run(f"CALL gds.graph.drop('{graph_name}', false)")
                logging.info(f"  Ran {'Louvain' if self.use_louvain else 'WCC'} clustering")
        
        def _create_affected_clusters(self):
            """Create OrganizationGroup entities from affected Organization records."""
            with self._driver.session(database=self._database) as session:
                r1 = session.run("""
                    MATCH (o:AffectedOrganization) WHERE o.newComponentId IS NOT NULL
                    WITH o.newComponentId as cid, collect(o) as records
                    MERGE (og:OrganizationGroup {clusterId: cid})
                    SET og.recordCount = size(records), og.updatedAt = datetime()
                    WITH og, records UNWIND records as o
                    MERGE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                    REMOVE o.newComponentId
                    RETURN count(DISTINCT og) as clusters
                """).single()
                clusters = r1['clusters'] if r1 else 0
                
                r2 = session.run("""
                    MATCH (o:AffectedOrganization)
                    WHERE o.newComponentId IS NULL AND NOT (o)-[:BELONGS_TO_ORG_GROUP]->()
                    CREATE (og:OrganizationGroup {clusterId: 'org_singleton_' + o.id + '_' + toString(timestamp()), recordCount: 1})
                    CREATE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                    RETURN count(og) as singletons
                """).single()
                singletons = r2['singletons'] if r2 else 0
                
                self.entity_metrics["clusters_created"] = clusters + singletons
                self.entity_metrics["singleton_clusters"] = singletons
                logging.info(f"  Clusters: {clusters:,}, Singletons: {singletons:,}")
        
        def _cleanup_labels(self):
            """Remove temporary labels."""
            with self._driver.session(database=self._database) as session:
                session.run("MATCH (n:NewOrganization) REMOVE n:NewOrganization")
                session.run("MATCH (n:AffectedOrganization) REMOVE n:AffectedOrganization")
            logging.info("  Cleaned up labels")
        
        def _check_cross_entity_impact(self):
            """Check if PersonRecords are affected by org changes."""
            query = """
            MATCH (og:OrganizationGroup)
            WHERE og.updatedAt > datetime() - duration('PT1H')
            MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(og)
            MATCH (pr:PersonRecord)
            WHERE pr.employerId = o.trueEntityId OR pr.employerId = o.id
            RETURN count(DISTINCT pr) as affected
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(query).single()
                affected = result['affected'] if result else 0
                self.entity_metrics["affected_people_count"] = affected
                
                if affected > 0:
                    logging.warning(f"  ⚠️  {affected:,} PersonRecords may need WORKS_FOR updates")
        
        # =====================================================================
        # FULL CLUSTERING HELPERS
        # =====================================================================
        
        def _create_all_similarity(self):
            """Create similarity for all Organization nodes."""
            with self._driver.session(database=self._database) as session:
                result = session.run("""
                    MATCH (o:Organization)
                    WHERE o.normalizedName IS NOT NULL AND o.normalizedName <> ''
                    WITH o, o.normalizedName as name
                    WITH o, name, [x IN split(name, ' ') WHERE trim(x) <> '' AND size(trim(x)) > 2 | trim(x) + '~0.6'] as words
                    WHERE size(words) > 0
                    CALL db.index.fulltext.queryNodes('organization_normalizedName', apoc.text.join(words, ' AND '))
                    YIELD node WHERE node <> o AND id(node) > id(o)
                    WITH o, node, apoc.text.sorensenDiceSimilarity(name, node.normalizedName) as simil
                    WHERE simil > $threshold
                    MERGE (o)-[r:IS_SIMILAR_TO]-(node) SET r.score = simil
                    RETURN count(r) as created
                """, {'threshold': self.similarity_threshold}).single()
                count = result['created'] if result else 0
                logging.info(f"  Created {count:,} similarity edges")
        
        def _run_full_clustering(self):
            """Run clustering on entire org graph."""
            graph_name = 'orgsGraph'
            try:
                with self._driver.session(database=self._database) as session:
                    session.run(f"CALL gds.graph.drop('{graph_name}', false)")
            except:
                pass
            
            with self._driver.session(database=self._database) as session:
                check = session.run("""
                    MATCH (n:Organization)-[:IS_SIMILAR_TO]-() RETURN count(n) as c LIMIT 1
                """).single()
                if not (check and check['c'] > 0):
                    logging.info("  No edges to cluster")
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
        
        def _create_org_clusters(self):
            """Create OrganizationGroup entities from clustered Organization nodes."""
            with self._driver.session(database=self._database) as session:
                r1 = session.run("""
                    MATCH (o:Organization) WHERE o.componentId IS NOT NULL
                    WITH o.componentId as cid, collect(o) as records
                    MERGE (og:OrganizationGroup {clusterId: cid}) SET og.recordCount = size(records)
                    WITH og, records UNWIND records as o
                    MERGE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                    RETURN count(DISTINCT og) as clusters
                """).single()
                clusters = r1['clusters'] if r1 else 0
                
                r2 = session.run("""
                    MATCH (o:Organization)
                    WHERE o.componentId IS NULL AND NOT (o)-[:BELONGS_TO_ORG_GROUP]->()
                    CREATE (og:OrganizationGroup {clusterId: 'org_singleton_' + o.id, recordCount: 1})
                    CREATE (o)-[:BELONGS_TO_ORG_GROUP]->(og)
                    RETURN count(og) as singletons
                """).single()
                singletons = r2['singletons'] if r2 else 0
                
                self.entity_metrics["clusters_created"] = clusters + singletons
                self.entity_metrics["singleton_clusters"] = singletons
                logging.info(f"  Clusters: {clusters:,}, Singletons: {singletons:,}")
        
        # =====================================================================
        # PUBLIC API
        # =====================================================================
        
        def import_data(self, filepath: str, mode: str = "initial", source: str = "CONTRACTS", batch_day=None):
            """Main entry point matching other importers."""
            if mode == "initial":
                self.import_initial_load(filepath, source, batch_day=batch_day)
            else:
                self.import_incremental(filepath, source, batch_day=batch_day)
            
            return self.entity_metrics
        
        def get_import_stats(self) -> dict:
            """Return import statistics for external callers (e.g., synthetic_importer)."""
            return {
                'org_records_imported': self.entity_metrics.get('new_records_imported', 0),
                'org_similarity_relationships': self.entity_metrics.get('similarity_relationships', 0),
                'org_clusters_created': self.entity_metrics.get('clusters_created', 0),
                'affected_records': self.entity_metrics.get('affected_records', 0),
                'wcc_component_count': self.entity_metrics.get('wcc_component_count', 0),
            }
    
    return ChicagoBatchOrgsImporter


if __name__ == '__main__':
    from util.cli_entry import run_backend_importer
    import argparse
    import sys
    
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--mode', choices=['initial', 'incremental'], default='initial')
    parser.add_argument('--source', choices=['CONTRACTS', 'LICENSES', 'SYNTHETIC'], default='CONTRACTS')
    parser.add_argument('--batch-day', type=int, default=None, help="Filter by batch day (for synthetic data)")
    args, remaining = parser.parse_known_args()
    
    def wrapped_factory(base_cls, backend):
        Cls = chi_batch_orgs_importer_factory_profiled(base_cls, backend)
        orig_init = Cls.__init__
        def new_init(self):
            orig_init(self)
            self._mode = args.mode
            self._source = args.source
            self._batch_day = args.batch_day
        Cls.__init__ = new_init
        
        def import_data(self, filepath):
            if self._mode == "initial":
                self.import_initial_load(filepath, self._source, batch_day=self._batch_day)
            else:
                self.import_incremental(filepath, self._source, batch_day=self._batch_day)
        Cls.import_data = import_data
        return Cls
    
    sys.argv = [sys.argv[0]] + remaining
    
    run_backend_importer(
        wrapped_factory,
        description=f"Batch Orgs Importer - Mode: {args.mode}, Source: {args.source}",
        file_help="Path to CSV file",
        default_base_path="./data/"
    )