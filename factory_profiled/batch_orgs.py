"""
Batch Organizations Importer - Profiled Production Version

Unified incremental importer for Organization nodes from all sources (contracts, licenses).

Data Model:
- Organization: Record layer (merged on business ID at import)
- OrganizationGroup: Resolved entity (created via clustering)
- Relationship: Organization-[:BELONGS_TO_ORG_GROUP]->OrganizationGroup

Similarity Modes:
- require_address_match=True (DEFAULT): Low threshold (0.3) + same address required
  → Higher precision, requires address data (aligned with orgs_cluster.py)
- require_address_match=False: Higher threshold (0.70), no address requirement
  → Works without address data, relies on name similarity alone

Usage:
    # Initial load (default: address matching enabled)
    python batch_orgs.py --file data/contracts.csv --mode initial --password PWD
    
    # Without address matching (name-only similarity)
    python batch_orgs.py --file data/contracts.csv --mode initial --password PWD --no-address-match
    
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
        
        Similarity Configuration:
        - require_address_match=True (default): threshold=0.3, requires same address
        - require_address_match=False: threshold=0.70, name similarity only
        """
        
        SUFFIX_PATTERNS = [
            (r'\bINCORPORATED\b', 'INC'),
            (r'\bCORPORATION\b', 'CORP'),
            (r'\bCOMPANY\b', 'CO'),
            (r'\bLIMITED\b', 'LTD'),
            (r'\bL\.?L\.?C\.?\b', 'LLC'),
            (r'\bL\.?L\.?P\.?\b', 'LLP'),
        ]
        
        # Threshold configurations
        THRESHOLD_WITH_ADDRESS = 0.3      # Lower threshold when address confirms match
        THRESHOLD_WITHOUT_ADDRESS = 0.70  # Higher threshold for name-only matching
        
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.batch_size = 1000
            self.use_louvain = True
            self.require_address_match = True
            self._update_threshold()
            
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
                "similarity_mode": "address_match" if self.require_address_match else "name_only",
            })
        
        def _update_threshold(self):
            """Update similarity threshold based on address matching mode."""
            if self.require_address_match:
                self.similarity_threshold = self.THRESHOLD_WITH_ADDRESS
            else:
                self.similarity_threshold = self.THRESHOLD_WITHOUT_ADDRESS
        
        def set_address_matching(self, require_address: bool):
            """
            Configure similarity mode.
            
            Args:
                require_address: If True, use low threshold + address matching (default)
                                If False, use high threshold + name-only matching
            """
            self.require_address_match = require_address
            self._update_threshold()
            mode = "address_match" if require_address else "name_only"
            self.entity_metrics["similarity_mode"] = mode
            logging.info(f"Similarity mode: {mode} (threshold={self.similarity_threshold})")
        
        # =====================================================================
        # CSV READING - UPDATED WITH batch_day SUPPORT
        # =====================================================================
        
        @staticmethod
        def get_csv_size(filepath, encoding="utf-8", batch_day=None, batch_day_max=None):
            """Count records, optionally filtered by batch day or day range."""
            import pandas as pd
            df = pd.read_csv(filepath, low_memory=False)
            if batch_day is not None and 'BATCH_DAY' in df.columns:
                df = df[df['BATCH_DAY'] == batch_day]
            elif batch_day_max is not None and 'BATCH_DAY' in df.columns:
                df = df[df['BATCH_DAY'] <= batch_day_max]
            return len(df)

        @staticmethod
        def get_rows(filepath, source="CONTRACTS", batch_day=None, batch_day_max=None):
            """Yield rows from CSV with source tagging and optional day filter."""
            import pandas as pd
            import numpy as np

            df = pd.read_csv(filepath, low_memory=False)
            df['DATA_SOURCE'] = source

            # Filter by batch_day (exact) or batch_day_max (range); exact takes precedence
            if batch_day is not None and 'BATCH_DAY' in df.columns:
                df = df[df['BATCH_DAY'] == batch_day]
            elif batch_day_max is not None and 'BATCH_DAY' in df.columns:
                df = df[df['BATCH_DAY'] <= batch_day_max]
            
            if 'RECORD_ID' not in df.columns:
                prefix = 5000000 if source == "CONTRACTS" else 6000000
                df.insert(0, 'RECORD_ID', range(prefix, prefix + len(df)))
            
            df.replace({np.nan: None}, inplace=True)
            
            for _, row in df.iterrows():
                yield row.to_dict()
        
        def _normalize_org_name(self, name: str) -> str:
            """Normalize organization name for matching."""
            if not name:
                return ""
            
            name = name.upper().strip()
            
            # Apply suffix standardization
            for pattern, replacement in self.SUFFIX_PATTERNS:
                name = re.sub(pattern, replacement, name)
            
            # Remove extra whitespace
            name = re.sub(r'\s+', ' ', name)
            
            return name
        
        # =====================================================================
        # INITIAL LOAD (Day 0)
        # =====================================================================
        
        def import_initial_load(self, filepath: str, source: str = "CONTRACTS", batch_day=None, batch_day_max=None):
            """Full import with clustering for initial load."""
            day_info = f" (Day {batch_day})" if batch_day is not None else (f" (Days 0-{batch_day_max})" if batch_day_max is not None else "")
            logging.info("=" * 70)
            logging.info(f"INITIAL LOAD - Organizations ({source}){day_info}")
            logging.info(f"Similarity mode: {'address_match' if self.require_address_match else 'name_only'} (threshold={self.similarity_threshold})")
            logging.info("=" * 70)
            
            # Step 1: Set constraints
            self._track_step_start("org_set_constraints")
            try:
                self._set_constraints()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 2: Import records
            self._track_step_start("org_import_records")
            try:
                self._import_records(filepath, source, batch_day=batch_day, batch_day_max=batch_day_max)
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 3: Create similarity
            self._track_step_start("org_create_similarity")
            try:
                self._create_all_similarity()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 4: Run clustering
            self._track_step_start("org_run_clustering")
            try:
                self._run_full_clustering()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 5: Create clusters
            self._track_step_start("org_create_clusters")
            try:
                self._create_org_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._finalize_profiling()
        
        def _set_constraints(self):
            """Set database constraints and indexes."""
            with self._driver.session(database=self._database) as session:
                session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (n:Organization) REQUIRE n.id IS UNIQUE")
                session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (n:OrganizationGroup) REQUIRE n.clusterId IS UNIQUE")
                session.run("CREATE INDEX IF NOT EXISTS FOR (n:Organization) ON (n.normalizedName)")
                session.run("CREATE INDEX IF NOT EXISTS FOR (n:Organization) ON (n.dbaName)")
                session.run("CREATE INDEX IF NOT EXISTS FOR (n:Organization) ON (n.trueEntityId)")
                session.run("CREATE INDEX IF NOT EXISTS FOR (n:Address) ON (n.key)")
                
                # Create fulltext index for fuzzy matching
                try:
                    session.run("""
                        CREATE FULLTEXT INDEX organization_normalizedName IF NOT EXISTS
                        FOR (n:Organization) ON EACH [n.normalizedName]
                    """)
                except:
                    pass
        
        def _import_records(self, filepath: str, source: str, batch_day=None, batch_day_max=None):
            """Import organization records from CSV."""
            import pandas as pd
            df_sample = pd.read_csv(filepath, nrows=1)
            columns = df_sample.columns.tolist()
            
            # Detect CSV format and build appropriate query
            if 'Vendor Name' in columns:  # Contracts format
                query = """
                UNWIND $batch as item
                MERGE (n:Organization {id: coalesce(item.`Vendor ID`, item.RECORD_ID)})
                SET n.orgName = item.`Vendor Name`,
                    n.normalizedName = apoc.text.clean(item.`Vendor Name`),
                    n.address1 = item.`Address 1`,
                    n.city = item.City,
                    n.state = item.State,
                    n.zip = item.Zip,
                    n.source = item.DATA_SOURCE
                """
            elif 'LEGAL NAME' in columns:  # Licenses format
                query = """
                UNWIND $batch as item
                MERGE (n:Organization {id: coalesce(item.`ACCOUNT NUMBER`, item.RECORD_ID)})
                SET n.legalName = item.`LEGAL NAME`,
                    n.dbaName = item.`DOING BUSINESS AS NAME`,
                    n.normalizedName = apoc.text.clean(coalesce(item.`LEGAL NAME`, item.`DOING BUSINESS AS NAME`)),
                    n.address1 = item.ADDRESS,
                    n.city = item.CITY,
                    n.state = item.STATE,
                    n.zip = item.`ZIP CODE`,
                    n.source = item.DATA_SOURCE
                """
            else:  # Synthetic format - single ADDRESS field
                query = """
                UNWIND $batch as item
                MERGE (n:Organization {id: item.RECORD_ID})
                SET n.orgName = item.ORG_NAME,
                    n.normalizedName = apoc.text.clean(item.ORG_NAME),
                    n.dbaName = item.DBA_NAME,
                    n.address1 = item.ADDRESS,
                    n.addressFull = item.ADDRESS,
                    n.businessId = item.BUSINESS_ID,
                    n.source = item.DATA_SOURCE,
                    n.trueEntityId = item.TRUE_ENTITY_ID
                """
            
            size = self.get_csv_size(filepath, batch_day=batch_day, batch_day_max=batch_day_max)
            logging.info(f"Loaded {size:,} records from {source}: {filepath}")
            self.batch_store(query, self.get_rows(filepath, source, batch_day=batch_day, batch_day_max=batch_day_max), size=size)
            self.entity_metrics["new_records_imported"] = size
            logging.info(f"Created {size:,} contract records from {source.lower()}")
            
            # Create Address nodes and relationships if address matching is enabled
            if self.require_address_match:
                self._create_address_nodes()
        
        def _create_address_nodes(self):
            """
            Create Address nodes and link to Organizations (for address-based matching).
            
            Handles both:
            - Production data: address1 + city + state + zip
            - Synthetic data: single addressFull field
            """
            with self._driver.session(database=self._database) as session:
                # First, handle production data with separate address components
                result1 = session.run("""
                    MATCH (o:Organization)
                    WHERE o.address1 IS NOT NULL AND o.city IS NOT NULL
                    WITH o, 
                         apoc.text.clean(coalesce(o.address1, '') + ' ' + 
                                        coalesce(o.city, '') + ' ' + 
                                        coalesce(o.state, '') + ' ' + 
                                        coalesce(o.zip, '')) as addrKey
                    WHERE addrKey <> ''
                    MERGE (a:Address {key: addrKey})
                    ON CREATE SET a.address1 = o.address1,
                                  a.city = o.city,
                                  a.state = o.state,
                                  a.zip = o.zip
                    MERGE (o)-[:HAS_ADDRESS]->(a)
                    RETURN count(DISTINCT a) as addresses, count(*) as links
                """).single()
                
                prod_addresses = result1['addresses'] if result1 else 0
                prod_links = result1['links'] if result1 else 0
                
                # Second, handle synthetic data with single address field
                result2 = session.run("""
                    MATCH (o:Organization)
                    WHERE o.addressFull IS NOT NULL AND o.addressFull <> ''
                      AND NOT (o)-[:HAS_ADDRESS]->()
                    WITH o, apoc.text.clean(o.addressFull) as addrKey
                    WHERE addrKey <> ''
                    MERGE (a:Address {key: addrKey})
                    ON CREATE SET a.addressFull = o.addressFull
                    MERGE (o)-[:HAS_ADDRESS]->(a)
                    RETURN count(DISTINCT a) as addresses, count(*) as links
                """).single()
                
                synth_addresses = result2['addresses'] if result2 else 0
                synth_links = result2['links'] if result2 else 0
                
                total_addresses = prod_addresses + synth_addresses
                total_links = prod_links + synth_links
                
                logging.info(f"Created {total_addresses:,} Address nodes, {total_links:,} links")
        
        # =====================================================================
        # SIMILARITY METHODS - CONFIGURABLE ADDRESS MATCHING
        # =====================================================================
        
        def _create_all_similarity(self):
            """Create similarity for all Organization nodes."""
            if self.require_address_match:
                self._create_all_similarity_with_address()
            else:
                self._create_all_similarity_name_only()
        
        def _create_all_similarity_with_address(self):
            """
            Create similarity edges using LOW threshold + address matching.
            (Aligned with orgs_cluster.py behavior)
            """
            with self._driver.session(database=self._database) as session:
                # Clean org names for matching (same as orgs_cluster.py)
                result = session.run("""
                    MATCH (o:Organization)
                    WHERE o.normalizedName IS NOT NULL AND o.normalizedName <> ''
                    WITH o,
                        trim(apoc.text.replace(o.normalizedName, 
                            '(?i)\\b(?:co|ltd|inc|corp|llc|llp|pvt|gmbh|s.a.|s.l.|and|not)\\b', '')) as clean_name
                    WITH o, clean_name,
                        apoc.text.split(apoc.text.replace(clean_name, '[^a-zA-Z0-9\\s]', ''), "\\s+") as name_words
                    WITH o, clean_name,
                        [x IN name_words WHERE size(trim(x)) > 2 AND trim(x) IS NOT NULL 
                         AND NOT toLower(x) IN ['and', 'not']] as valid_name_words
                    WHERE size(valid_name_words) > 0
                    CALL db.index.fulltext.queryNodes(
                        "organization_normalizedName",
                        apoc.text.join([x IN valid_name_words | trim(x) + "~0.3"], " AND ")
                    )
                    YIELD node, score
                    WHERE node <> o AND id(node) > id(o) AND NOT EXISTS ((node)-[:IS_SIMILAR_TO]-(o))
                    WITH o, clean_name, node,
                        trim(apoc.text.replace(node.normalizedName, 
                            '(?i)\\b(?:co|ltd|inc|corp|llc|llp|pvt|gmbh|s.a.|s.l.|and|not)\\b', '')) as clean_node_name
                    WITH o, clean_name, node, clean_node_name,
                        apoc.text.sorensenDiceSimilarity(clean_name, clean_node_name) as simil
                    WHERE simil > $threshold
                    MATCH (o)-[:HAS_ADDRESS]->(a:Address)<-[:HAS_ADDRESS]-(node)
                    MERGE (node)-[r:IS_SIMILAR_TO {method: "SIMILAR_NAME+SAME_ADDRESS"}]->(o)
                    ON CREATE SET r.score = simil
                    RETURN count(r) as created
                """, {'threshold': self.similarity_threshold}).single()
                
                count = result['created'] if result else 0
                self._track_similarity_relationships(count)
                logging.info(f"  Created {count:,} similarity edges (address-matched)")
        
        def _create_all_similarity_name_only(self):
            """
            Create similarity edges using HIGH threshold + name-only matching.
            (Original batch_orgs.py behavior)
            """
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
                    MERGE (o)-[r:IS_SIMILAR_TO {method: "SIMILAR_NAME"}]-(node) 
                    SET r.score = simil
                    RETURN count(r) as created
                """, {'threshold': self.similarity_threshold}).single()
                
                count = result['created'] if result else 0
                self._track_similarity_relationships(count)
                logging.info(f"  Created {count:,} similarity edges (name-only)")
        
        # =====================================================================
        # CONTRACT CO-OCCURRENCE SIGNAL
        # =====================================================================
        
        def create_contract_cooccurrence_similarity(self):
            """Create additional similarity edges from shared contract relationships.
            
            Two Organizations that appear as vendors on the same Contract are
            likely the same entity (or closely related). This is a pure graph 
            topology signal that catches cases where name+address matching fails.
            
            Path: (o1)<-[:HAS_VENDOR]-(cr1)-[:INCLUDED_IN_CONTRACT]->(c)
                  <-[:INCLUDED_IN_CONTRACT]-(cr2)-[:HAS_VENDOR]->(o2)
            
            Requires name similarity > 0.3 (very low threshold since the contract
            relationship provides strong structural confirmation).
            """
            contract_threshold = 0.3  # Low threshold â€” contract confirms identity
            
            with self._driver.session(database=self._database) as session:
                result = session.run("""
                    MATCH (o1:Organization)<-[:HAS_VENDOR]-(cr1:ContractRecord)
                          -[:INCLUDED_IN_CONTRACT]->(c:Contract)
                          <-[:INCLUDED_IN_CONTRACT]-(cr2:ContractRecord)
                          -[:HAS_VENDOR]->(o2:Organization)
                    WHERE id(o1) < id(o2)
                      AND NOT (o1)-[:IS_SIMILAR_TO]-(o2)
                    WITH DISTINCT o1, o2
                    WITH o1, o2,
                         apoc.text.sorensenDiceSimilarity(
                             COALESCE(o1.normalizedName, o1.name),
                             COALESCE(o2.normalizedName, o2.name)
                         ) as simil
                    WHERE simil > $threshold
                    MERGE (o1)-[r:IS_SIMILAR_TO {method: "CONTRACT_COOCCURRENCE+SIMILAR_NAME"}]->(o2)
                    ON CREATE SET r.score = simil
                    RETURN count(r) as created
                """, {'threshold': contract_threshold}).single()
                
                count = result['created'] if result else 0
                logging.info(f"  Contract co-occurrence: created {count:,} additional similarity edges")
                return count
        
        # =====================================================================
        # INCREMENTAL UPDATE (Day N > 0)
        # =====================================================================
        
        def import_incremental(self, filepath: str, source: str = "CONTRACTS", batch_day=None, batch_day_max=None):
            """Import incremental update with affected-record re-clustering."""
            day_info = f" (Day {batch_day})" if batch_day is not None else ""
            logging.info("=" * 70)
            logging.info(f"INCREMENTAL UPDATE - Organizations ({source}){day_info}")
            logging.info(f"Similarity mode: {'address_match' if self.require_address_match else 'name_only'} (threshold={self.similarity_threshold})")
            logging.info("=" * 70)
            
            # Step 1: Import new records
            self._track_step_start("org_import_new_records")
            try:
                new_count = self._import_new_records(filepath, source, batch_day=batch_day, batch_day_max=batch_day_max)
                self.entity_metrics["new_records_imported"] = new_count
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            if new_count == 0:
                logging.info("No new records to process")
                self._finalize_profiling()
                return

            # Step 2: Find affected records
            self._track_step_start("org_find_affected")
            try:
                affected = self._find_affected_records()
                self.entity_metrics["affected_records"] = affected
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 3: Disconnect affected
            self._track_step_start("org_disconnect_affected")
            try:
                self._disconnect_affected_records()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 4: Create similarity for affected
            self._track_step_start("org_create_similarity")
            try:
                sim_count = self._create_affected_similarity()
                self.entity_metrics["new_similarity_edges"] = sim_count
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 5: Run clustering
            self._track_step_start("org_run_clustering")
            try:
                self._run_affected_clustering()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 6: Create clusters
            self._track_step_start("org_create_clusters")
            try:
                self._create_affected_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 7: Cleanup
            self._track_step_start("org_cleanup_labels")
            try:
                self._cleanup_labels()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 8: Check cross-entity impact
            self._track_step_start("org_check_cross_entity")
            try:
                self._check_cross_entity_impact()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._finalize_profiling()
        
        # =====================================================================
        # FULL REBUILD (Decision engine triggered)
        # =====================================================================
        
        def import_rebuild(self, filepath: str, source: str = "CONTRACTS", batch_day=None, batch_day_max=None):
            """
            Full rebuild: import new day's records, then re-cluster entire org graph.
            
            Deletes all existing OrganizationGroup clusters, similarity edges,
            and cluster assignments, then recomputes from scratch.
            """
            day_info = f" (Day {batch_day})" if batch_day is not None else ""
            logging.info("=" * 70)
            logging.info(f"FULL REBUILD - Organizations ({source}){day_info}")
            logging.info(f"Similarity mode: {'address_match' if self.require_address_match else 'name_only'} (threshold={self.similarity_threshold})")
            logging.info("=" * 70)
            
            # Step 1: Import new records for this day
            self._track_step_start("org_import_records")
            try:
                new_count = self._import_new_records(filepath, source, batch_day=batch_day, batch_day_max=batch_day_max)
                self.entity_metrics["new_records_imported"] = new_count
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 2: Delete existing clusters, relationships, and similarity edges
            self._track_step_start("org_rebuild_cleanup")
            try:
                self._rebuild_cleanup()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 3: Re-create ALL similarity edges from scratch
            self._track_step_start("org_create_similarity")
            try:
                self._create_all_similarity()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 4: Re-run FULL clustering on entire graph
            self._track_step_start("org_run_clustering")
            try:
                self._run_full_clustering()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 5: Re-create ALL OrganizationGroup cluster entities
            self._track_step_start("org_create_clusters")
            try:
                self._create_org_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._finalize_profiling()
        
        def _rebuild_cleanup(self):
            """
            Delete existing org clusters, cluster relationships, and similarity edges.
            
            After cleanup, only bare Organization nodes remain with their
            properties intact. All graph structure is removed for rebuild.
            """
            with self._driver.session(database=self._database) as session:
                # Delete cluster assignments
                r1 = session.run("""
                    MATCH (o:Organization)-[r:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
                    DELETE r
                    RETURN count(r) as deleted
                """).single()
                logging.info(f"  Deleted {r1['deleted']:,} BELONGS_TO_ORG_GROUP relationships")
                
                # Delete OrganizationGroup entity nodes
                r2 = session.run("""
                    MATCH (og:OrganizationGroup) DELETE og
                    RETURN count(og) as deleted
                """).single()
                logging.info(f"  Deleted {r2['deleted']:,} OrganizationGroup nodes")
                
                # Delete similarity edges
                r3 = session.run("""
                    MATCH (o1:Organization)-[r:IS_SIMILAR_TO]-(o2:Organization)
                    DELETE r
                    RETURN count(r) as deleted
                """).single()
                logging.info(f"  Deleted {r3['deleted']:,} IS_SIMILAR_TO edges")
                
                # Clear componentId from all records
                session.run("MATCH (o:Organization) REMOVE o.componentId")
                
                # Remove temporary labels
                session.run("MATCH (n:NewOrganization) REMOVE n:NewOrganization")
                session.run("MATCH (n:AffectedOrganization) REMOVE n:AffectedOrganization")
                
                logging.info("  Rebuild cleanup complete — org graph structure cleared")
        
        def _import_new_records(self, filepath: str, source: str, batch_day=None, batch_day_max=None) -> int:
            """Import new records with NewOrganization label."""
            import pandas as pd
            df_sample = pd.read_csv(filepath, nrows=1)
            columns = df_sample.columns.tolist()
            
            if 'Vendor Name' in columns:
                query = """
                UNWIND $batch as item
                MERGE (n:Organization:NewOrganization {id: coalesce(item.`Vendor ID`, item.RECORD_ID)})
                SET n.orgName = item.`Vendor Name`,
                    n.normalizedName = apoc.text.clean(item.`Vendor Name`),
                    n.address1 = item.`Address 1`,
                    n.city = item.City,
                    n.state = item.State,
                    n.zip = item.Zip,
                    n.source = item.DATA_SOURCE
                """
            elif 'LEGAL NAME' in columns:
                query = """
                UNWIND $batch as item
                MERGE (n:Organization:NewOrganization {id: coalesce(item.`ACCOUNT NUMBER`, item.RECORD_ID)})
                SET n.legalName = item.`LEGAL NAME`,
                    n.dbaName = item.`DOING BUSINESS AS NAME`,
                    n.normalizedName = apoc.text.clean(coalesce(item.`LEGAL NAME`, item.`DOING BUSINESS AS NAME`)),
                    n.address1 = item.ADDRESS,
                    n.city = item.CITY,
                    n.state = item.STATE,
                    n.zip = item.`ZIP CODE`,
                    n.source = item.DATA_SOURCE
                """
            else:  # Synthetic format
                query = """
                UNWIND $batch as item
                MERGE (n:Organization:NewOrganization {id: item.RECORD_ID})
                SET n.orgName = item.ORG_NAME,
                    n.normalizedName = apoc.text.clean(item.ORG_NAME),
                    n.dbaName = item.DBA_NAME,
                    n.address1 = item.ADDRESS,
                    n.addressFull = item.ADDRESS,
                    n.businessId = item.BUSINESS_ID,
                    n.source = item.DATA_SOURCE,
                    n.trueEntityId = item.TRUE_ENTITY_ID
                """
            
            size = self.get_csv_size(filepath, batch_day=batch_day, batch_day_max=batch_day_max)
            logging.info(f"Loaded {size:,} records from {source}_incremental: {filepath}")
            self.batch_store(query, self.get_rows(filepath, source, batch_day=batch_day, batch_day_max=batch_day_max), size=size)
            logging.info(f"  Imported {size:,} new records")
            
            # Create Address nodes for new records if address matching is enabled
            if self.require_address_match:
                self._create_address_nodes_for_new()
            
            return size
        
        def _create_address_nodes_for_new(self):
            """Create Address nodes for newly imported organizations."""
            with self._driver.session(database=self._database) as session:
                # Production data with separate fields
                session.run("""
                    MATCH (o:NewOrganization)
                    WHERE o.address1 IS NOT NULL AND o.city IS NOT NULL
                    WITH o, 
                         apoc.text.clean(coalesce(o.address1, '') + ' ' + 
                                        coalesce(o.city, '') + ' ' + 
                                        coalesce(o.state, '') + ' ' + 
                                        coalesce(o.zip, '')) as addrKey
                    WHERE addrKey <> ''
                    MERGE (a:Address {key: addrKey})
                    ON CREATE SET a.address1 = o.address1,
                                  a.city = o.city,
                                  a.state = o.state,
                                  a.zip = o.zip
                    MERGE (o)-[:HAS_ADDRESS]->(a)
                """)
                
                # Synthetic data with single address field
                session.run("""
                    MATCH (o:NewOrganization)
                    WHERE o.addressFull IS NOT NULL AND o.addressFull <> ''
                      AND NOT (o)-[:HAS_ADDRESS]->()
                    WITH o, apoc.text.clean(o.addressFull) as addrKey
                    WHERE addrKey <> ''
                    MERGE (a:Address {key: addrKey})
                    ON CREATE SET a.addressFull = o.addressFull
                    MERGE (o)-[:HAS_ADDRESS]->(a)
                """)
        
        def _find_affected_records(self) -> int:
            """Find records affected by new imports."""
            
            # Direct similarity matching (different query based on address mode)
            if self.require_address_match:
                direct_query = """
                MATCH (new:NewOrganization)
                WHERE new.normalizedName IS NOT NULL
                WITH new,
                    trim(apoc.text.replace(new.normalizedName, 
                        '(?i)\\b(?:co|ltd|inc|corp|llc|llp|pvt|gmbh|s.a.|s.l.|and|not)\\b', '')) as name
                MATCH (node:Organization)
                WHERE node <> new AND NOT node:NewOrganization
                  AND apoc.text.sorensenDiceSimilarity(name, node.normalizedName) > $threshold
                MATCH (new)-[:HAS_ADDRESS]->(a:Address)<-[:HAS_ADDRESS]-(node)
                SET node:AffectedOrganization
                RETURN count(DISTINCT node) as direct
                """
            else:
                direct_query = """
                MATCH (new:NewOrganization)
                WHERE new.normalizedName IS NOT NULL
                WITH new, new.normalizedName as name
                MATCH (node:Organization)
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
            if self.require_address_match:
                return self._create_affected_similarity_with_address()
            else:
                return self._create_affected_similarity_name_only()
        
        def _create_affected_similarity_with_address(self) -> int:
            """Create similarity for affected orgs using address matching."""
            with self._driver.session(database=self._database) as session:
                session.run("MATCH (o:AffectedOrganization)-[r:IS_SIMILAR_TO]-() DELETE r")
                
                result = session.run("""
                    MATCH (o:AffectedOrganization)
                    WHERE o.normalizedName IS NOT NULL AND o.normalizedName <> ''
                    WITH o,
                        trim(apoc.text.replace(o.normalizedName, 
                            '(?i)\\b(?:co|ltd|inc|corp|llc|llp|pvt|gmbh|s.a.|s.l.|and|not)\\b', '')) as clean_name
                    WITH o, clean_name,
                        [x IN split(clean_name, ' ') WHERE trim(x) <> '' AND size(trim(x)) > 2 | trim(x) + '~0.3'] as words
                    WHERE size(words) > 0
                    CALL db.index.fulltext.queryNodes('organization_normalizedName', apoc.text.join(words, ' AND '))
                    YIELD node
                    WHERE node <> o AND id(node) > id(o)
                    WITH o, clean_name, node,
                        trim(apoc.text.replace(node.normalizedName, 
                            '(?i)\\b(?:co|ltd|inc|corp|llc|llp|pvt|gmbh|s.a.|s.l.|and|not)\\b', '')) as clean_node_name
                    WITH o, node, apoc.text.sorensenDiceSimilarity(clean_name, clean_node_name) as simil
                    WHERE simil > $threshold
                    MATCH (o)-[:HAS_ADDRESS]->(a:Address)<-[:HAS_ADDRESS]-(node)
                    MERGE (o)-[r:IS_SIMILAR_TO {method: "SIMILAR_NAME+SAME_ADDRESS"}]-(node) 
                    SET r.score = simil
                    RETURN count(r) as created
                """, {'threshold': self.similarity_threshold}).single()
                
                count = result['created'] if result else 0
                logging.info(f"  Created {count:,} similarity edges (address-matched)")
                return count
        
        def _create_affected_similarity_name_only(self) -> int:
            """Create similarity for affected orgs using name-only matching."""
            with self._driver.session(database=self._database) as session:
                session.run("MATCH (o:AffectedOrganization)-[r:IS_SIMILAR_TO]-() DELETE r")
                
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
                    MERGE (o)-[r:IS_SIMILAR_TO {method: "SIMILAR_NAME"}]-(node) 
                    SET r.score = simil
                    RETURN count(r) as created
                """, {'threshold': self.similarity_threshold}).single()
                
                count = result['created'] if result else 0
                logging.info(f"  Created {count:,} similarity edges (name-only)")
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
        
        def recluster(self):
            """Re-run clustering after additional similarity edges (e.g., contract co-occurrence).
            
            Drops existing OrganizationGroup nodes and BELONGS_TO_ORG_GROUP relationships,
            then re-runs clustering and recreates groups using the full edge set.
            """
            logging.info("  Re-clustering organizations with augmented similarity edges...")
            
            with self._driver.session(database=self._database) as session:
                # Drop existing org groups
                session.run("""
                    MATCH (o:Organization)-[r:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
                    DELETE r
                """)
                session.run("""
                    MATCH (og:OrganizationGroup) WHERE NOT (og)<-[:BELONGS_TO_ORG_GROUP]-()
                    DELETE og
                """)
                # Clear componentIds
                session.run("MATCH (o:Organization) REMOVE o.componentId")
            
            logging.info("    Cleared existing clusters")
            
            # Re-run clustering on full edge set
            self._run_full_clustering()
            
            # Recreate org groups
            self._create_org_clusters()
            
            logging.info("  Re-clustering complete")
        
        def import_data(self, filepath: str, mode: str = "initial", source: str = "CONTRACTS", batch_day=None, batch_day_max=None):
            """Main entry point matching other importers."""
            if mode == "initial":
                self.import_initial_load(filepath, source, batch_day=batch_day, batch_day_max=batch_day_max)
            elif mode == "rebuild":
                self.import_rebuild(filepath, source, batch_day=batch_day, batch_day_max=batch_day_max)
            else:
                self.import_incremental(filepath, source, batch_day=batch_day, batch_day_max=batch_day_max)
            
            return self.entity_metrics
        
        def get_import_stats(self) -> dict:
            """Return import statistics for external callers (e.g., synthetic_importer)."""
            return {
                'org_records_imported': self.entity_metrics.get('new_records_imported', 0),
                'org_similarity_relationships': self.entity_metrics.get('similarity_relationships', 0),
                'org_clusters_created': self.entity_metrics.get('clusters_created', 0),
                'affected_records': self.entity_metrics.get('affected_records', 0),
                'similarity_mode': self.entity_metrics.get('similarity_mode', 'unknown'),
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
    parser.add_argument('--no-address-match', action='store_true', 
                        help="Disable address matching (use higher name-only threshold)")
    args, remaining = parser.parse_known_args()
    
    def wrapped_factory(base_cls, backend):
        Cls = chi_batch_orgs_importer_factory_profiled(base_cls, backend)
        orig_init = Cls.__init__
        def new_init(self):
            orig_init(self)
            self._mode = args.mode
            self._source = args.source
            self._batch_day = args.batch_day
            # Configure address matching based on CLI flag
            if args.no_address_match:
                self.set_address_matching(False)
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
        description=f"Batch Orgs Importer - Mode: {args.mode}, Source: {args.source}, Address Match: {not args.no_address_match}",
        file_help="Path to CSV file",
        default_base_path="./data/"
    )