"""
Batch People Importer - Profiled Production Version

Unified incremental importer for PersonRecord nodes from all sources (owners, employees).

Data Model:
- PersonRecord: Record layer (one per CSV row)
- Person: Resolved entity (created via clustering)
- Relationship: PersonRecord-[:RECORD_RESOLVED_TO]->Person

Usage:
    # Initial load
    python batch_people.py --file data/owners.csv --mode initial --password PWD
    
    # Incremental update
    python batch_people.py --file data/owners_day5.csv --mode incremental --source OWNERS --password PWD
    
    # With batch_day filtering (for synthetic data)
    importer.import_data(filepath, mode="incremental", source="SYNTHETIC", batch_day=3)
"""


def chi_batch_people_importer_factory_profiled(base_importer_cls, backend: str):
    """
    Profiled factory for batch people importer.
    
    Follows the same pattern as:
    - chi_people_importer_factory_profiled (owners.py)
    - chi_employees_importer_factory_profiled (employees.py)
    """
    import logging
    from profilers import ProfiledImporterMixin
    
    class ChicagoBatchPeopleImporter(ProfiledImporterMixin, base_importer_cls):
        """
        Unified batch importer for PersonRecord nodes from all sources.
        
        Supports both initial load and incremental updates with
        affected-record detection and subgraph re-clustering.
        """
        
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.batch_size = 1000
            self.similarity_threshold = None  # REQUIRED: must be set before use (e.g. 0.90 for evaluation, 0.695 for production)
            self.same_employer_threshold = 0.60  # Lower threshold when employer confirms match (hardcoded, not varied in experiments)
            self.diff_employer_threshold = 999.0  # Threshold for different employers (999.0 = blocked, 0.95 = strict match)
            self.similarity_method = "dice"  # "dice", "jaro_winkler", "levenshtein", or "component"
            self.nickname_expansion = False  # Normalize names with nickname dictionary before similarity
            self.first_last_retrieval = False  # Use only first+last name for fulltext candidate retrieval (skip middle words)
            self.use_louvain = True
            self.enable_cascading_resolution = True  # Can be toggled off for ablation
            
            self._init_profiler(
                "ChicagoBatchPeopleImporter",
                enable_wandb=False,
                entity_type="person",
                tags=["batch", "incremental", "entity-resolution"]
            )
            
            self.entity_metrics.update({
                "new_records_imported": 0,
                "affected_records": 0,
                "disconnected_relationships": 0,
                "orphaned_clusters_deleted": 0,
                "new_similarity_edges": 0,
                "clusters_created": 0,
                "singleton_clusters": 0,
            })
        
        # Common nicknames -> canonical form (uppercase)
        NICKNAME_MAP = {
            'MIKE': 'MICHAEL', 'MICK': 'MICHAEL',
            'BILL': 'WILLIAM', 'BILLY': 'WILLIAM', 'WILL': 'WILLIAM', 'WILLY': 'WILLIAM',
            'BOB': 'ROBERT', 'BOBBY': 'ROBERT', 'ROB': 'ROBERT',
            'JIM': 'JAMES', 'JIMMY': 'JAMES', 'JAMIE': 'JAMES',
            'DICK': 'RICHARD', 'RICK': 'RICHARD', 'RICH': 'RICHARD',
            'CHRIS': 'CHRISTOPHER',
            'TONY': 'ANTHONY',
            'STEVE': 'STEVEN', 'STEPHEN': 'STEVEN',
            'DAVE': 'DAVID',
            'TOM': 'THOMAS', 'TOMMY': 'THOMAS',
            'DAN': 'DANIEL', 'DANNY': 'DANIEL',
            'MATT': 'MATTHEW',
            'NICK': 'NICHOLAS',
            'LARRY': 'LAWRENCE',
            'ED': 'EDWARD', 'EDDIE': 'EDWARD',
            'JEFF': 'JEFFREY',
            'JOE': 'JOSEPH', 'JOEY': 'JOSEPH',
            'JENNY': 'JENNIFER', 'JEN': 'JENNIFER',
            'KATE': 'KATHERINE', 'KATHY': 'KATHERINE', 'KATIE': 'KATHERINE',
            'BETH': 'ELIZABETH', 'LIZ': 'ELIZABETH', 'LIZZY': 'ELIZABETH',
            'SUE': 'SUSAN', 'SUZY': 'SUSAN',
            'PAT': 'PATRICIA', 'PATTY': 'PATRICIA',
            'PEGGY': 'MARGARET', 'MEG': 'MARGARET',
            'ALEX': 'ALEXANDER',
            'BEN': 'BENJAMIN',
            'CHARLIE': 'CHARLES',
            'FRED': 'FREDERICK',
            'HARRY': 'HAROLD',
            'JACK': 'JOHN',
            'JERRY': 'GERALD',
            'RAY': 'RAYMOND',
            'SAM': 'SAMUEL',
            'TED': 'THEODORE',
        }

        def _similarity_cypher_expr(self, var_a: str, var_b: str) -> str:
            """Return the Cypher expression for computing similarity between two name strings.

            Methods:
            - dice: Sorensen-Dice on full name string
            - jaro_winkler: Jaro-Winkler distance (1 - distance) on full name
            - levenshtein: Levenshtein similarity on full name
            - component: Compare first and last names separately, ignore middle names.
                         Handles partial names (single word = last name match only).
                         Score = 0.5 * first_sim + 0.5 * last_sim (or just last_sim for partials).
            """
            if self.similarity_method == "jaro_winkler":
                return f"(1.0 - apoc.text.jaroWinklerDistance({var_a}, {var_b}))"
            elif self.similarity_method == "levenshtein":
                return f"apoc.text.levenshteinSimilarity({var_a}, {var_b})"
            elif self.similarity_method == "component":
                # Split both names into words, extract first and last.
                # For partial names (1 word), try matching against both first and last
                # of the other name and take the best match.
                # For multi-word names, compare first vs first + last vs last, ignoring middle.
                return f"""CASE
                    // Both single-word: compare directly
                    WHEN size(split({var_a}, ' ')) = 1 AND size(split({var_b}, ' ')) = 1
                        THEN apoc.text.sorensenDiceSimilarity({var_a}, {var_b})
                    // A is single-word: try against first and last of B, take max
                    WHEN size(split({var_a}, ' ')) = 1
                        THEN CASE
                            WHEN apoc.text.sorensenDiceSimilarity({var_a}, split({var_b}, ' ')[0])
                               > apoc.text.sorensenDiceSimilarity({var_a}, split({var_b}, ' ')[size(split({var_b}, ' '))-1])
                            THEN apoc.text.sorensenDiceSimilarity({var_a}, split({var_b}, ' ')[0])
                            ELSE apoc.text.sorensenDiceSimilarity({var_a}, split({var_b}, ' ')[size(split({var_b}, ' '))-1])
                        END
                    // B is single-word: try against first and last of A, take max
                    WHEN size(split({var_b}, ' ')) = 1
                        THEN CASE
                            WHEN apoc.text.sorensenDiceSimilarity(split({var_a}, ' ')[0], {var_b})
                               > apoc.text.sorensenDiceSimilarity(split({var_a}, ' ')[size(split({var_a}, ' '))-1], {var_b})
                            THEN apoc.text.sorensenDiceSimilarity(split({var_a}, ' ')[0], {var_b})
                            ELSE apoc.text.sorensenDiceSimilarity(split({var_a}, ' ')[size(split({var_a}, ' '))-1], {var_b})
                        END
                    // Both multi-word: compare first vs first, last vs last, average
                    ELSE (
                        apoc.text.sorensenDiceSimilarity(
                            split({var_a}, ' ')[0],
                            split({var_b}, ' ')[0])
                        + apoc.text.sorensenDiceSimilarity(
                            split({var_a}, ' ')[size(split({var_a}, ' '))-1],
                            split({var_b}, ' ')[size(split({var_b}, ' '))-1])
                    ) / 2.0
                END"""
            else:  # default: dice
                return f"apoc.text.sorensenDiceSimilarity({var_a}, {var_b})"

        def _normalize_names_cypher(self):
            """Set normalizedName on all PersonRecord nodes.

            Normalization steps (executed in Cypher):
            1. Uppercase + trim
            2. Remove single-character middle initials (e.g. 'J', 'P')
            3. Remove trailing dots from abbreviations (e.g. 'J.' -> removed)
            4. Expand nicknames to canonical forms
            """
            # Build Cypher CASE expression for nickname expansion
            cases = "\n".join(
                f"                        WHEN w = '{nick}' THEN '{canon}'"
                for nick, canon in self.NICKNAME_MAP.items()
            )
            query = f"""
                MATCH (p:PersonRecord)
                WHERE p.fullName IS NOT NULL AND p.fullName <> ''
                WITH p, toUpper(trim(p.fullName)) as name
                WITH p, [w IN split(name, ' ')
                         WHERE trim(w) <> ''
                         | trim(apoc.text.replace(w, '\\\\.', ''))
                        ] as words
                WITH p, [w IN words WHERE size(w) > 1 |
                    CASE
{cases}
                        ELSE w
                    END
                ] as normalized_words
                SET p.normalizedName = apoc.text.join(normalized_words, ' ')
                RETURN count(p) as updated
            """
            with self._driver.session(database=self._database) as session:
                result = session.run(query).single()
                count = result["updated"]
                logging.info(f"  Normalized {count} person names (nicknames + initials)")
                return count

        @property
        def _name_field(self):
            """The node property to use for similarity comparison."""
            return "normalizedName" if self.nickname_expansion else "fullName"

        @property
        def _name_index(self):
            """The fulltext index to use for candidate retrieval."""
            return "person_record_normalizedName" if self.nickname_expansion else "person_record_fullName"

        def _fulltext_words_cypher(self, name_var: str, record_var: str) -> str:
            """Return Cypher lines that produce a `words` variable for fulltext search.

            When first_last_retrieval=True, uses only the first and last words
            (skipping middle names) for broader candidate retrieval.
            When False (default), uses all words — preserving original behavior.
            """
            if self.first_last_retrieval:
                return f"""WITH {record_var}, {name_var}, [x IN split({name_var}, ' ') WHERE trim(x) <> '' | trim(x)] as all_words
            WITH {record_var}, {name_var}, CASE WHEN size(all_words) > 2 THEN [all_words[0], all_words[size(all_words)-1]] ELSE all_words END as search_words
            WITH {record_var}, {name_var}, [w IN search_words | w + '~0.65'] as words"""
            else:
                return f"WITH {record_var}, {name_var}, [x IN split({name_var}, ' ') WHERE trim(x) <> '' | trim(x) + '~0.65'] as words"

        def _validate_threshold(self):
            """Ensure similarity_threshold has been explicitly set before use."""
            if self.similarity_threshold is None:
                raise ValueError(
                    "similarity_threshold must be set before running similarity queries. "
                    "Set it explicitly (e.g. importer.similarity_threshold = 0.90) or pass it "
                    "through the experiment runner via --person-threshold."
                )
        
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
        def get_rows(filepath, source="OWNERS", batch_day=None, batch_day_max=None):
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
                prefix = 3000000 if source == "OWNERS" else 4000000
                df.insert(0, 'RECORD_ID', range(prefix, prefix + len(df)))
            
            df.replace({np.nan: None}, inplace=True)
            
            for _, row in df.iterrows():
                yield row.to_dict()
        
        def set_constraints(self):
            queries = [
                "CREATE CONSTRAINT person_id IF NOT EXISTS FOR (node:Person) REQUIRE node.clusterId IS UNIQUE",
                "CREATE CONSTRAINT person_record_id IF NOT EXISTS FOR (node:PersonRecord) REQUIRE node.id IS UNIQUE",
                "CREATE INDEX person_record_component_id IF NOT EXISTS FOR (node:PersonRecord) ON (node.componentId)",
                "CREATE INDEX person_record_employer_id IF NOT EXISTS FOR (node:PersonRecord) ON (node.employerId)",
                "CREATE FULLTEXT INDEX person_record_fullName IF NOT EXISTS FOR (node:PersonRecord) ON EACH [node.fullName]",
                "CREATE FULLTEXT INDEX person_record_normalizedName IF NOT EXISTS FOR (node:PersonRecord) ON EACH [node.normalizedName]"
            ]
            for query in queries:
                with self._driver.session(database=self._database) as session:
                    session.run(query)
        
        # =====================================================================
        # INITIAL LOAD (Day 0) - UPDATED WITH batch_day SUPPORT
        # =====================================================================
        
        def import_initial_load(self, filepath: str, source: str = "OWNERS", batch_day=None, batch_day_max=None):
            """Import initial load with full clustering."""
            day_info = f" (Day {batch_day})" if batch_day is not None else (f" (Days 0-{batch_day_max})" if batch_day_max is not None else "")
            logging.info("=" * 70)
            logging.info(f"INITIAL LOAD - {source}{day_info}")
            logging.info("=" * 70)
            
            # Step 1: Set constraints
            self._track_step_start("person_set_constraints")
            try:
                self.set_constraints()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 2: Import records
            self._track_step_start("person_import_records")
            try:
                self._import_person_records(filepath, source, batch_day=batch_day, batch_day_max=batch_day_max)
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise

            # Step 2.5: Cascading resolution â€” resolve employer groups via OrganizationGroup
            # Without cascading: raw employerId (org record IDs) used directly in similarity.
            #   Records of same person at same true org may have DIFFERENT org record IDs
            #   â†’ treated as different employers â†’ blocking â†’ lower recall.
            # With cascading: employerId resolved to OrganizationGroup clusterId.
            #   Org resolution discovers same-org records â†’ same resolvedEmployerGroup
            #   â†’ same-employer bonus threshold â†’ higher recall.
            if self.enable_cascading_resolution:
                try:
                    self.resolve_employer_groups()
                except Exception as e:
                    logging.warning(f"Cascading employer group resolution skipped: {e}")
            else:
                logging.info("  Cascading resolution: DISABLED (using raw employerId)")

            # Step 2.6: Use department as proxy employer for null-employer records
            try:
                self.resolve_department_as_employer()
            except Exception as e:
                logging.warning(f"Department-as-employer resolution skipped: {e}")

            # Step 2.5: Normalize names (nickname expansion + initial removal)
            if self.nickname_expansion:
                self._normalize_names_cypher()

            # Step 3: Create similarity
            self._track_step_start("person_create_similarity")
            try:
                self._create_all_similarity()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 4: Run clustering
            self._track_step_start("person_run_clustering")
            try:
                self._run_full_clustering()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 5: Create Person clusters
            self._track_step_start("person_create_clusters")
            try:
                self._create_person_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Finalize
            self._finalize_profiling()
        
        def _import_person_records(self, filepath: str, source: str, batch_day=None, batch_day_max=None):
            """Import PersonRecord nodes from CSV with auto-detection of format."""
            import pandas as pd
            df_sample = pd.read_csv(filepath, nrows=1)
            columns = df_sample.columns.tolist()
            
            if 'Owner First Name' in columns:
                query = """
                UNWIND $batch as item
                MERGE (n:PersonRecord {id: item.RECORD_ID})
                SET n.firstName = coalesce(item.`Owner First Name`, NULL),
                    n.lastName = coalesce(item.`Owner Last Name`, NULL),
                    n.middleName = coalesce(item.`Owner Middle Initial`, NULL),
                    n.fullName = CASE
                        WHEN trim(apoc.text.replace(
                            coalesce(item.`Owner First Name`, '') + ' ' +
                            coalesce(item.`Owner Middle Initial`, '') + ' ' +
                            coalesce(item.`Owner Last Name`, ''),
                            "\\s+", " ")) = '' THEN NULL
                        ELSE apoc.text.capitalizeAll(toLower(trim(apoc.text.replace(
                            coalesce(item.`Owner First Name`, '') + ' ' +
                            coalesce(item.`Owner Middle Initial`, '') + ' ' +
                            coalesce(item.`Owner Last Name`, ''),
                            "\\s+", " "))))
                    END,
                    n.source = item.DATA_SOURCE,
                    n.employerId = item.`Account Number`,
                    n.title = item.Title
                """
            elif 'First Name' in columns:
                query = """
                UNWIND $batch as item
                MERGE (n:PersonRecord {id: item.RECORD_ID})
                SET n.firstName = coalesce(item.`First Name`, NULL),
                    n.lastName = coalesce(item.`Last Name`, NULL),
                    n.middleName = coalesce(item.`Middle Initial`, NULL),
                    n.fullName = CASE
                        WHEN trim(apoc.text.replace(
                            coalesce(item.`First Name`, '') + ' ' +
                            coalesce(item.`Middle Initial`, '') + ' ' +
                            coalesce(item.`Last Name`, ''),
                            "\\s+", " ")) = '' THEN NULL
                        ELSE apoc.text.capitalizeAll(toLower(trim(apoc.text.replace(
                            coalesce(item.`First Name`, '') + ' ' +
                            coalesce(item.`Middle Initial`, '') + ' ' +
                            coalesce(item.`Last Name`, ''),
                            "\\s+", " "))))
                    END,
                    n.source = item.DATA_SOURCE,
                    n.department = item.Department,
                    n.jobTitle = item.`Job Title`
                """
            else:
                # Synthetic data format
                query = """
                UNWIND $batch as item
                MERGE (n:PersonRecord {id: item.RECORD_ID})
                SET n.firstName = coalesce(item.FIRST_NAME, NULL),
                    n.lastName = coalesce(item.LAST_NAME, NULL),
                    n.middleName = coalesce(item.MIDDLE_NAME, NULL),
                    n.fullName = coalesce(item.FULL_NAME, NULL),
                    n.source = item.DATA_SOURCE,
                    n.employerId = item.EMPLOYER_ID,
                    n.title = item.TITLE,
                    n.trueEntityId = item.TRUE_ENTITY_ID
                """
            
            size = self.get_csv_size(filepath, batch_day=batch_day, batch_day_max=batch_day_max)
            self._track_csv_load(filepath, size, source.lower())
            self.batch_store(query, self.get_rows(filepath, source, batch_day=batch_day, batch_day_max=batch_day_max), size=size)
            self._track_person_records(source.lower(), size, 0)
            self.entity_metrics["new_records_imported"] = size
        
        # =====================================================================
        # INCREMENTAL UPDATE (Day N > 0) - UPDATED WITH batch_day SUPPORT
        # =====================================================================
        
        def import_incremental(self, filepath: str, source: str = "OWNERS", batch_day=None, batch_day_max=None):
            """Import incremental update with affected-record re-clustering."""
            day_info = f" (Day {batch_day})" if batch_day is not None else ""
            logging.info("=" * 70)
            logging.info(f"INCREMENTAL UPDATE - {source}{day_info}")
            logging.info("=" * 70)

            # Step 1: Import new records
            self._track_step_start("person_import_new_records")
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
            
            # Step 1.5: Cascading resolution for new records
            if self.enable_cascading_resolution:
                try:
                    self.resolve_employer_groups()
                except Exception as e:
                    logging.warning(f"Cascading employer group resolution skipped: {e}")

            # Step 1.6: Department as proxy employer for null-employer records
            try:
                self.resolve_department_as_employer()
            except Exception as e:
                logging.warning(f"Department-as-employer resolution skipped: {e}")

            # Step 2: Find affected records
            self._track_step_start("person_find_affected")
            try:
                affected = self._find_affected_records()
                self.entity_metrics["affected_records"] = affected
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 3: Disconnect affected
            self._track_step_start("person_disconnect_affected")
            try:
                self._disconnect_affected_records()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 3.5: Normalize names for new records
            if self.nickname_expansion:
                self._normalize_names_cypher()

            # Step 4: Create similarity for affected
            self._track_step_start("person_create_similarity")
            try:
                sim_count = self._create_affected_similarity()
                self.entity_metrics["new_similarity_edges"] = sim_count
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 5: Run clustering
            self._track_step_start("person_run_clustering")
            try:
                self._run_affected_clustering()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 6: Create/update clusters
            self._track_step_start("person_create_clusters")
            try:
                self._create_affected_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 7: Cleanup
            self._track_step_start("person_cleanup_labels")
            try:
                self._cleanup_labels()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._finalize_profiling()
        
        # =====================================================================
        # FULL REBUILD (Decision engine triggered)
        # =====================================================================
        
        def import_rebuild(self, filepath: str, source: str = "OWNERS", batch_day=None, batch_day_max=None):
            """
            Full rebuild: import new day's records, then re-cluster entire graph.
            
            Unlike incremental (which only re-clusters affected records),
            rebuild deletes ALL existing clusters and similarity edges,
            then recomputes from scratch over all accumulated records.
            
            This is triggered when the decision engine determines graph
            quality has degraded beyond recovery by incremental updates.
            """
            day_info = f" (Day {batch_day})" if batch_day is not None else ""
            logging.info("=" * 70)
            logging.info(f"FULL REBUILD - {source}{day_info}")
            logging.info("=" * 70)
            
            # Step 1: Import new records for this day
            self._track_step_start("person_import_records")
            try:
                new_count = self._import_new_records(filepath, source, batch_day=batch_day, batch_day_max=batch_day_max)
                self.entity_metrics["new_records_imported"] = new_count
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 2: Cascading resolution (needs current org groups)
            if self.enable_cascading_resolution:
                try:
                    self.resolve_employer_groups()
                except Exception as e:
                    logging.warning(f"Cascading employer group resolution skipped: {e}")

            # Step 2.5: Department as proxy employer for null-employer records
            try:
                self.resolve_department_as_employer()
            except Exception as e:
                logging.warning(f"Department-as-employer resolution skipped: {e}")

            # Step 3: Delete existing clusters, relationships, and similarity edges
            self._track_step_start("person_rebuild_cleanup")
            try:
                self._rebuild_cleanup()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 3.5: Normalize names for rebuild
            if self.nickname_expansion:
                self._normalize_names_cypher()

            # Step 4: Re-create ALL similarity edges from scratch
            self._track_step_start("person_create_similarity")
            try:
                self._create_all_similarity()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 5: Re-run FULL clustering on entire graph
            self._track_step_start("person_run_clustering")
            try:
                self._run_full_clustering()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            # Step 6: Re-create ALL Person cluster entities
            self._track_step_start("person_create_clusters")
            try:
                self._create_person_clusters()
                self._track_step_end(success=True)
            except Exception as e:
                self._track_step_end(success=False, error=str(e))
                raise
            
            self._finalize_profiling()
        
        def _rebuild_cleanup(self):
            """
            Delete existing clusters, cluster relationships, and similarity edges.
            
            After cleanup, only bare PersonRecord nodes remain with their
            properties intact. All graph structure is removed for rebuild.
            """
            with self._driver.session(database=self._database) as session:
                # Delete cluster assignments (PersonRecord -> Person)
                r1 = session.run("""
                    MATCH (pr:PersonRecord)-[r:RECORD_RESOLVED_TO]->(p:Person)
                    DELETE r
                    RETURN count(r) as deleted
                """).single()
                logging.info(f"  Deleted {r1['deleted']:,} RECORD_RESOLVED_TO relationships")
                
                # Delete ALL remaining relationships on Person nodes
                # (includes WORKS_FOR_ORG cross-entity links and any other edges)
                r_extra = session.run("""
                    MATCH (p:Person)-[r]-()
                    DELETE r
                    RETURN count(r) as deleted
                """).single()
                if r_extra['deleted'] > 0:
                    logging.info(f"  Deleted {r_extra['deleted']:,} additional Person relationships (cross-entity links, etc.)")
                
                # Delete Person entity nodes (now safe — all relationships removed)
                r2 = session.run("""
                    MATCH (p:Person) DELETE p
                    RETURN count(p) as deleted
                """).single()
                logging.info(f"  Deleted {r2['deleted']:,} Person nodes")
                
                # Delete similarity edges between PersonRecords
                r3 = session.run("""
                    MATCH (pr1:PersonRecord)-[r:IS_SIMILAR_TO]-(pr2:PersonRecord)
                    DELETE r
                    RETURN count(r) as deleted
                """).single()
                logging.info(f"  Deleted {r3['deleted']:,} IS_SIMILAR_TO edges")
                
                # Clear componentId from all records
                session.run("MATCH (pr:PersonRecord) REMOVE pr.componentId")
                
                # Remove temporary labels from previous operations
                session.run("MATCH (n:NewRecord) REMOVE n:NewRecord")
                session.run("MATCH (n:AffectedPersonRecord) REMOVE n:AffectedPersonRecord")
                
                logging.info("  Rebuild cleanup complete — graph structure cleared")
        
        def _import_new_records(self, filepath: str, source: str, batch_day=None, batch_day_max=None) -> int:
            """Import new records with NewRecord label."""
            import pandas as pd
            df_sample = pd.read_csv(filepath, nrows=1)
            columns = df_sample.columns.tolist()
            
            if 'Owner First Name' in columns:
                query = """
                UNWIND $batch as item
                MERGE (n:PersonRecord:NewRecord {id: item.RECORD_ID})
                SET n.firstName = coalesce(item.`Owner First Name`, NULL),
                    n.lastName = coalesce(item.`Owner Last Name`, NULL),
                    n.middleName = coalesce(item.`Owner Middle Initial`, NULL),
                    n.fullName = CASE
                        WHEN trim(coalesce(item.`Owner First Name`, '') + ' ' +
                                 coalesce(item.`Owner Middle Initial`, '') + ' ' +
                                 coalesce(item.`Owner Last Name`, '')) = '' THEN NULL
                        ELSE trim(coalesce(item.`Owner First Name`, '') + ' ' +
                                 coalesce(item.`Owner Middle Initial`, '') + ' ' +
                                 coalesce(item.`Owner Last Name`, ''))
                    END,
                    n.source = item.DATA_SOURCE,
                    n.employerId = item.`Account Number`,
                    n.title = item.Title,
                    n.importedAt = datetime()
                """
            else:
                # Synthetic data format
                query = """
                UNWIND $batch as item
                MERGE (n:PersonRecord:NewRecord {id: item.RECORD_ID})
                SET n.firstName = coalesce(item.FIRST_NAME, NULL),
                    n.lastName = coalesce(item.LAST_NAME, NULL),
                    n.middleName = coalesce(item.MIDDLE_NAME, NULL),
                    n.fullName = coalesce(item.FULL_NAME, NULL),
                    n.source = item.DATA_SOURCE,
                    n.employerId = item.EMPLOYER_ID,
                    n.title = item.TITLE,
                    n.trueEntityId = item.TRUE_ENTITY_ID,
                    n.importedAt = datetime()
                """
            
            size = self.get_csv_size(filepath, batch_day=batch_day, batch_day_max=batch_day_max)
            self._track_csv_load(filepath, size, f"{source.lower()}_incremental")
            self.batch_store(query, self.get_rows(filepath, source, batch_day=batch_day, batch_day_max=batch_day_max), size=size)
            logging.info(f"  Imported {size:,} new records")
            return size
        
        def _find_affected_records(self) -> int:
            """Find existing records affected by new records.
            
            Uses employer-aware matching:
            - Same employer: lower name similarity threshold (employer confirms)
            - Null employer: higher name similarity threshold (name-only)
            - Different employer: not affected (employer disambiguates)
            """
            self._validate_threshold()
            nf = self._name_field
            ni = self._name_index
            sim_expr = self._similarity_cypher_expr("name", f"node.{nf}")
            ft_words_new = self._fulltext_words_cypher("name", "new")
            direct_query = f"""
            MATCH (new:NewRecord)
            WHERE new.{nf} IS NOT NULL AND new.{nf} <> ''
            WITH new, new.{nf} as name
            {ft_words_new}
            WHERE size(words) > 0
            CALL db.index.fulltext.queryNodes('{ni}', apoc.text.join(words, ' AND '))
            YIELD node
            WHERE node <> new AND NOT node:NewRecord
            WITH new, node, {sim_expr} as simil,
                 COALESCE(new.resolvedEmployerGroup, new.employerId) as emp1, COALESCE(node.resolvedEmployerGroup, node.employerId) as emp2
            WITH new, node, simil,
                 CASE
                   WHEN emp1 IS NOT NULL AND emp2 IS NOT NULL AND emp1 = emp2
                     THEN $same_employer_threshold
                   WHEN emp1 IS NULL OR emp2 IS NULL
                     THEN $threshold
                   ELSE $diff_employer_threshold
                 END as effective_threshold
            WHERE simil > effective_threshold
            SET node:AffectedPersonRecord
            RETURN count(DISTINCT node) as direct
            """
            
            cluster_query = """
            MATCH (affected:AffectedPersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
            MATCH (other:PersonRecord)-[:RECORD_RESOLVED_TO]->(p)
            WHERE NOT other:AffectedPersonRecord AND NOT other:NewRecord
            SET other:AffectedPersonRecord
            RETURN count(other) as expanded
            """
            
            mark_new_query = """
            MATCH (new:NewRecord) SET new:AffectedPersonRecord RETURN count(new) as marked
            """
            
            with self._driver.session(database=self._database) as session:
                r1 = session.run(direct_query, {
                    'threshold': self.similarity_threshold,
                    'same_employer_threshold': self.same_employer_threshold,
                    'diff_employer_threshold': self.diff_employer_threshold
                }).single()
                direct = r1['direct'] if r1 else 0
                
                r2 = session.run(cluster_query).single()
                expanded = r2['expanded'] if r2 else 0
                
                r3 = session.run(mark_new_query).single()
                marked = r3['marked'] if r3 else 0
                
                total = direct + expanded + marked
                logging.info(f"  Affected records: Direct={direct:,}, Expanded={expanded:,}, New={marked:,}, Total={total:,}")
                
                # DEBUG: Verify entity_metrics is being set
                self.entity_metrics["affected_records"] = total
                logging.info(f"  DEBUG: entity_metrics['affected_records'] = {self.entity_metrics['affected_records']}")
                
                return total
        
        def _disconnect_affected_records(self):
            """Disconnect affected records from old clusters."""
            with self._driver.session(database=self._database) as session:
                r1 = session.run("""
                    MATCH (pr:AffectedPersonRecord)-[r:RECORD_RESOLVED_TO]->(p:Person)
                    DELETE r RETURN count(r) as disconnected
                """).single()
                self.entity_metrics["disconnected_relationships"] = r1['disconnected'] if r1 else 0
                
                # Use DETACH DELETE to also remove any other relationships (e.g., WORKS_FOR_ORG)
                r2 = session.run("""
                    MATCH (p:Person) WHERE NOT (p)<-[:RECORD_RESOLVED_TO]-()
                    DETACH DELETE p RETURN count(p) as deleted
                """).single()
                self.entity_metrics["orphaned_clusters_deleted"] = r2['deleted'] if r2 else 0
                
                logging.info(f"  Disconnected: {self.entity_metrics['disconnected_relationships']:,}")
        
        def _create_affected_similarity(self) -> int:
            """Create similarity edges for affected subgraph.

            Employer-aware dual-signal matching:
            - Same employer + name similarity > 0.60: create edge (employer confirms)
            - Null employer + name similarity > threshold: create edge (name-only)
            - Different employer: no edge (employer disambiguates)

            Note: resolve_department_as_employer() sets resolvedEmployerGroup for
            null-employer records that have a department, so department blocking
            is handled implicitly via the employer comparison logic.
            """
            self._validate_threshold()
            nf = self._name_field
            ni = self._name_index
            sim_expr = self._similarity_cypher_expr("name", f"node.{nf}")
            ft_words_p = self._fulltext_words_cypher("name", "p")
            with self._driver.session(database=self._database) as session:
                session.run("MATCH (pr:AffectedPersonRecord)-[r:IS_SIMILAR_TO]-() DELETE r")

                result = session.run(f"""
                    MATCH (p:AffectedPersonRecord)
                    WHERE p.{nf} IS NOT NULL AND p.{nf} <> ''
                    WITH p, p.{nf} as name
                    {ft_words_p}
                    WHERE size(words) > 0
                    CALL db.index.fulltext.queryNodes('{ni}', apoc.text.join(words, ' AND '))
                    YIELD node
                    WHERE node <> p AND id(node) > id(p)
                    WITH p, node, {sim_expr} as simil,
                         COALESCE(p.resolvedEmployerGroup, p.employerId) as emp1, COALESCE(node.resolvedEmployerGroup, node.employerId) as emp2
                    WITH p, node, simil,
                         CASE
                           WHEN emp1 IS NOT NULL AND emp2 IS NOT NULL AND emp1 = emp2
                             THEN $same_employer_threshold
                           WHEN emp1 IS NULL OR emp2 IS NULL
                             THEN $threshold
                           ELSE 999.0
                         END as effective_threshold
                    WHERE simil > effective_threshold
                    MERGE (p)-[r:IS_SIMILAR_TO]-(node) SET r.score = simil
                    RETURN count(r) as created
                """, {
                    'threshold': self.similarity_threshold,
                    'same_employer_threshold': self.same_employer_threshold,
                    'diff_employer_threshold': self.diff_employer_threshold
                }).single()

                count = result['created'] if result else 0
                logging.info(f"  Created {count:,} similarity edges")
                return count
        
        def _run_affected_clustering(self):
            """Run clustering on affected subgraph."""
            graph_name = 'affectedPeopleGraph'
            
            try:
                with self._driver.session(database=self._database) as session:
                    session.run(f"CALL gds.graph.drop('{graph_name}', false)")
            except:
                pass
            
            with self._driver.session(database=self._database) as session:
                result = session.run("""
                    MATCH (n:AffectedPersonRecord)-[:IS_SIMILAR_TO]-() RETURN count(n) as c LIMIT 1
                """).single()
                if not (result and result['c'] > 0):
                    logging.info("  No edges to cluster")
                    return
                
                session.run(f"""
                    CALL gds.graph.project('{graph_name}', 'AffectedPersonRecord',
                    {{ IS_SIMILAR_TO: {{ orientation: 'UNDIRECTED', properties: ['score'] }} }})
                """)
                
                if self.use_louvain:
                    session.run(f"""
                        CALL gds.louvain.stream('{graph_name}', {{ relationshipWeightProperty: 'score' }})
                        YIELD nodeId, communityId
                        WITH gds.util.asNode(nodeId) as n, communityId
                        SET n.newComponentId = 'affected_' + toString(communityId) + '_' + toString(timestamp())
                    """)
                else:
                    session.run(f"""
                        CALL gds.wcc.stream('{graph_name}')
                        YIELD nodeId, componentId
                        WITH gds.util.asNode(nodeId) as n, componentId
                        SET n.newComponentId = 'affected_' + toString(componentId) + '_' + toString(timestamp())
                    """)
                
                session.run(f"CALL gds.graph.drop('{graph_name}', false)")
                logging.info(f"  Ran {'Louvain' if self.use_louvain else 'WCC'} clustering")
        
        def _create_affected_clusters(self):
            """Create Person entities from affected PersonRecord nodes."""
            with self._driver.session(database=self._database) as session:
                r1 = session.run("""
                    MATCH (pr:AffectedPersonRecord) WHERE pr.newComponentId IS NOT NULL
                    WITH pr.newComponentId as cid, collect(pr) as records
                    MERGE (p:Person {clusterId: cid}) SET p.recordCount = size(records)
                    WITH p, records UNWIND records as pr
                    MERGE (pr)-[:RECORD_RESOLVED_TO]->(p)
                    REMOVE pr.newComponentId
                    RETURN count(DISTINCT p) as clusters
                """).single()
                clusters = r1['clusters'] if r1 else 0
                
                r2 = session.run("""
                    MATCH (pr:AffectedPersonRecord)
                    WHERE pr.newComponentId IS NULL AND NOT (pr)-[:RECORD_RESOLVED_TO]->()
                    CREATE (p:Person {clusterId: 'singleton_' + pr.id + '_' + toString(timestamp()), recordCount: 1})
                    CREATE (pr)-[:RECORD_RESOLVED_TO]->(p)
                    RETURN count(p) as singletons
                """).single()
                singletons = r2['singletons'] if r2 else 0
                
                self.entity_metrics["clusters_created"] = clusters + singletons
                self.entity_metrics["singleton_clusters"] = singletons
                logging.info(f"  Clusters: {clusters:,}, Singletons: {singletons:,}")
        
        def _cleanup_labels(self):
            """Remove temporary labels."""
            with self._driver.session(database=self._database) as session:
                session.run("MATCH (n:NewRecord) REMOVE n:NewRecord")
                session.run("MATCH (n:AffectedPersonRecord) REMOVE n:AffectedPersonRecord")
            logging.info("  Cleaned up labels")
        
        # =====================================================================
        # EMPLOYER RESOLUTION: BASE + CASCADING
        # =====================================================================
        
        def resolve_employer_groups(self):
            """Resolve employer identity via OrganizationGroup (cascading resolution).

            Maps PersonRecord.employerId (org record ID) → OrganizationGroup.clusterId
            by traversing: PersonRecord.employerId → Organization → OrganizationGroup.

            Without this step, PersonRecords use raw employerId (org record IDs) for
            employer comparison. Two records of the same person may reference different
            org records of the same true org → treated as different employers → blocking.

            With this step, org resolution discovers that different org records belong
            to the same OrganizationGroup → same resolvedEmployerGroup → same employer
            → lower threshold → higher recall.

            Example:
              PersonRecord A → employerId "ORG_REC_001" (ACME CONSTRUCTION)
              PersonRecord B → employerId "ORG_REC_002" (ACME CONST LLC)
              ORG_REC_001 and ORG_REC_002 → same OrganizationGroup "org_group_42"
              → A and B both get resolvedEmployerGroup = "org_group_42"
              → same-employer threshold (0.60) instead of blocking
            """
            with self._driver.session(database=self._database) as session:
                result = session.run("""
                    MATCH (pr:PersonRecord)
                    WHERE pr.employerId IS NOT NULL
                    MATCH (o:Organization)
                    WHERE o.id = pr.employerId OR o.trueEntityId = pr.employerId
                    OPTIONAL MATCH (o)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
                    SET pr.resolvedEmployerGroup = COALESCE(og.clusterId, o.id)
                    RETURN count(pr) as resolved
                """).single()
                count = result['resolved'] if result else 0
                logging.info(f"  Cascading resolution: resolved employer groups for {count:,} PersonRecords")
                return count

        def resolve_department_as_employer(self):
            """Use department as proxy employer for records with null employer.

            City employees have no employerId but do have a department assignment.
            At scale, same-name employees in different departments cause massive
            false positives because the null-employer path uses the standard
            threshold (0.90) instead of blocking.

            If person_dept_file is set (via set_person_dept_file()), creates
            WORKS_FOR_DEPARTMENT links first to ensure they exist before resolving.

            Sets resolvedEmployerGroup = 'DEPT_' + department.id for records
            where employerId is null and a department link exists, enabling the
            employer-blocking logic to disambiguate employees by department.
            """
            # Create dept links if file is available and links are missing
            if hasattr(self, '_person_dept_file') and self._person_dept_file:
                self._ensure_dept_links()

            with self._driver.session(database=self._database) as session:
                result = session.run("""
                    MATCH (pr:PersonRecord)-[:WORKS_FOR_DEPARTMENT]->(d:Department)
                    WHERE pr.employerId IS NULL AND pr.resolvedEmployerGroup IS NULL
                    SET pr.resolvedEmployerGroup = 'DEPT_' + d.id
                    RETURN count(pr) as resolved
                """).single()
                count = result['resolved'] if result else 0
                logging.info(f"  Department-as-employer: resolved {count:,} null-employer records via department")
                return count

        def set_person_dept_file(self, filepath: str):
            """Set the person-department assignments file for dept-as-employer resolution."""
            self._person_dept_file = filepath

        def _ensure_dept_links(self):
            """Create WORKS_FOR_DEPARTMENT links from the dept assignments file."""
            import os
            import pandas as pd
            filepath = self._person_dept_file
            if not filepath or not os.path.exists(filepath):
                return
            df = pd.read_csv(filepath)
            query = """
            UNWIND $batch as item
            MATCH (pr:PersonRecord {id: item.PERSON_RECORD_ID})
            MATCH (d:Department {id: item.DEPARTMENT_ID})
            MERGE (pr)-[:WORKS_FOR_DEPARTMENT]->(d)
            """
            with self._driver.session(database=self._database) as session:
                session.run(query, {'batch': df.to_dict('records')})
            logging.info(f"  Department links: ensured {len(df):,} PersonRecord->Department links")
        
        # =====================================================================
        # FULL CLUSTERING HELPERS
        # =====================================================================
        
        def _create_all_similarity(self):
            """Create similarity for all PersonRecords.

            Employer-aware dual-signal matching:
            - Same employer + name similarity > 0.60: create edge
            - Null employer + name similarity > threshold: create edge
            - Different employer: no edge

            Note: resolve_department_as_employer() sets resolvedEmployerGroup for
            null-employer records that have a department, so department blocking
            is handled implicitly via the employer comparison logic.
            """
            self._validate_threshold()
            nf = self._name_field
            ni = self._name_index
            sim_expr = self._similarity_cypher_expr("name", f"node.{nf}")
            ft_words_p = self._fulltext_words_cypher("name", "p")
            with self._driver.session(database=self._database) as session:
                result = session.run(f"""
                    MATCH (p:PersonRecord)
                    WHERE p.{nf} IS NOT NULL AND p.{nf} <> ''
                    WITH p, p.{nf} as name
                    {ft_words_p}
                    WHERE size(words) > 0
                    CALL db.index.fulltext.queryNodes('{ni}', apoc.text.join(words, ' AND '))
                    YIELD node WHERE node <> p AND id(node) > id(p)
                    WITH p, node, {sim_expr} as simil,
                         COALESCE(p.resolvedEmployerGroup, p.employerId) as emp1, COALESCE(node.resolvedEmployerGroup, node.employerId) as emp2
                    WITH p, node, simil,
                         CASE
                           WHEN emp1 IS NOT NULL AND emp2 IS NOT NULL AND emp1 = emp2
                             THEN $same_employer_threshold
                           WHEN emp1 IS NULL OR emp2 IS NULL
                             THEN $threshold
                           ELSE 999.0
                         END as effective_threshold
                    WHERE simil > effective_threshold
                    MERGE (p)-[r:IS_SIMILAR_TO]-(node) SET r.score = simil
                    RETURN count(r) as created
                """, {
                    'threshold': self.similarity_threshold,
                    'same_employer_threshold': self.same_employer_threshold,
                    'diff_employer_threshold': self.diff_employer_threshold
                }).single()
                count = result['created'] if result else 0
                self._track_similarity_relationships(count)
                logging.info(f"  Created {count:,} similarity edges (employer-aware)")
        
        def _run_full_clustering(self):
            """Run clustering on entire graph."""
            graph_name = 'peopleGraph'
            try:
                with self._driver.session(database=self._database) as session:
                    session.run(f"CALL gds.graph.drop('{graph_name}', false)")
            except:
                pass
            
            with self._driver.session(database=self._database) as session:
                result = session.run(f"""
                    CALL gds.graph.project('{graph_name}', 'PersonRecord',
                    {{ IS_SIMILAR_TO: {{ orientation: 'UNDIRECTED', properties: ['score'] }} }})
                    YIELD nodeCount, relationshipCount
                    RETURN nodeCount, relationshipCount
                """).single()
                if result:
                    self._track_wcc_projection(result['nodeCount'], result['relationshipCount'])
                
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
        
        def _create_person_clusters(self):
            """Create Person entities from clustered records."""
            with self._driver.session(database=self._database) as session:
                r1 = session.run("""
                    MATCH (pr:PersonRecord) WHERE pr.componentId IS NOT NULL
                    WITH pr.componentId as cid, collect(pr) as records
                    MERGE (p:Person {clusterId: cid}) SET p.recordCount = size(records)
                    WITH p, records UNWIND records as pr
                    MERGE (pr)-[:RECORD_RESOLVED_TO]->(p)
                    RETURN count(DISTINCT p) as clusters
                """).single()
                clusters = r1['clusters'] if r1 else 0
                
                r2 = session.run("""
                    MATCH (pr:PersonRecord)
                    WHERE pr.componentId IS NULL AND NOT (pr)-[:RECORD_RESOLVED_TO]->()
                    CREATE (p:Person {clusterId: 'singleton_' + pr.id, recordCount: 1})
                    CREATE (pr)-[:RECORD_RESOLVED_TO]->(p)
                    RETURN count(p) as singletons
                """).single()
                singletons = r2['singletons'] if r2 else 0
                
                self._track_wcc_results(clusters + singletons, clusters + singletons)
                self.entity_metrics["clusters_created"] = clusters + singletons
                self.entity_metrics["singleton_clusters"] = singletons
                logging.info(f"  Clusters: {clusters:,}, Singletons: {singletons:,}")
        
        # =====================================================================
        # PUBLIC API
        # =====================================================================
        
        def import_data(self, filepath: str, mode: str = "initial", source: str = "OWNERS", batch_day=None, batch_day_max=None):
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
                'person_records_imported': self.entity_metrics.get('new_records_imported', 0),
                'person_similarity_relationships': self.entity_metrics.get('similarity_relationships', 0),
                'person_clusters_created': self.entity_metrics.get('clusters_created', 0),
                'affected_records': self.entity_metrics.get('affected_records', 0),
                'wcc_component_count': self.entity_metrics.get('wcc_component_count', 0),
            }
    
    return ChicagoBatchPeopleImporter


if __name__ == '__main__':
    from util.cli_entry import run_backend_importer
    import argparse
    import sys
    
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--mode', choices=['initial', 'incremental'], default='initial')
    parser.add_argument('--source', choices=['OWNERS', 'EMPLOYEES', 'SYNTHETIC'], default='OWNERS')
    parser.add_argument('--batch-day', type=int, default=None, help="Filter by batch day (for synthetic data)")
    args, remaining = parser.parse_known_args()
    
    def wrapped_factory(base_cls, backend):
        Cls = chi_batch_people_importer_factory_profiled(base_cls, backend)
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
        description=f"Batch People Importer - Mode: {args.mode}, Source: {args.source}",
        file_help="Path to CSV file",
        default_base_path="./data/"
    )