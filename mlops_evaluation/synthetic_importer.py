"""
Integrated Synthetic Data Importer - Extended Version

Orchestrates batch_people.py and batch_orgs.py, plus imports:
- Departments (for blocking signal)
- Contracts/ContractRecords (for validation signal)
- Person-Department relationships

Production Data Model Alignment:
    ContractRecord -[:INCLUDED_IN_CONTRACT]→ Contract
    ContractRecord -[:HAS_VENDOR]→ Organization
    Department -[:ASSIGNS_CONTRACT]→ Contract
    PersonRecord -[:WORKS_FOR_DEPARTMENT]→ Department
    Person -[:WORKS_FOR_ORG]→ Organization

Usage:
    from mlops_evaluation.synthetic_importer import create_standalone_importer
    
    importer = create_standalone_importer(database="synthetic")
    importer.connect(uri, user, password)
    
    # Basic import (persons + orgs)
    importer.import_integrated_data(
        person_file="data/synthetic/synthetic_person_records.csv",
        org_file="data/synthetic/synthetic_org_records.csv",
        batch_day=0
    )
    
    # Extended import (with departments + contracts)
    importer.import_extended_data(
        person_file="data/synthetic/synthetic_person_records.csv",
        org_file="data/synthetic/synthetic_org_records.csv",
        department_file="data/synthetic/synthetic_departments.csv",
        contract_file="data/synthetic/synthetic_contracts.csv",
        contract_records_file="data/synthetic/synthetic_contract_records.csv",
        person_dept_file="data/synthetic/person_department_assignments.csv",
        batch_day=0
    )
"""

import logging
from typing import Dict, Any, Optional

logging.basicConfig(level=logging.INFO)

# Suppress Neo4j deprecation warnings
logging.getLogger('neo4j.notifications').setLevel(logging.ERROR)
logging.getLogger('neo4j').setLevel(logging.WARNING)


def synthetic_importer_factory(base_importer_cls, backend: str):
    """
    Factory to create SyntheticImporter using batch importers.
    
    Args:
        base_importer_cls: Your BaseImporter class (with batch_store, _driver, etc.)
        backend: Backend identifier (e.g., "neo4j")
        
    Returns:
        SyntheticImporter class
    """
    
    class SyntheticImporter(base_importer_cls):
        """
        Orchestrator for synthetic data import.
        
        Delegates to batch_people and batch_orgs for actual import work.
        Handles cross-entity relationships including departments and contracts.
        """
        
        def __init__(self, database: str = "synthetic", use_louvain: bool = True,
                     person_similarity_threshold: float = None,
                     enable_cascading_resolution: bool = True,
                     enable_contract_signal: bool = True,
                     similarity_method: str = "dice",
                     nickname_expansion: bool = False,
                     diff_employer_threshold: float = 999.0,
                     first_last_retrieval: bool = False):
            if person_similarity_threshold is None:
                raise ValueError(
                    "person_similarity_threshold is required. "
                    "Use 0.90 for evaluation (documented optimal) or 0.695 for production baseline."
                )
            super().__init__()
            self.backend = backend
            self._database = database
            self.use_louvain = use_louvain
            self.person_similarity_threshold = person_similarity_threshold
            self.enable_cascading_resolution = enable_cascading_resolution
            self.enable_contract_signal = enable_contract_signal
            self.similarity_method = similarity_method
            self.nickname_expansion = nickname_expansion
            self.diff_employer_threshold = diff_employer_threshold
            self.first_last_retrieval = first_last_retrieval
            
            # Will be initialized after connect()
            self._people_importer = None
            self._orgs_importer = None
            
            # Aggregated stats from both importers
            self.import_stats = {
                'person_records_imported': 0,
                'org_records_imported': 0,
                'person_similarity_relationships': 0,
                'org_similarity_relationships': 0,
                'person_clusters_created': 0,
                'org_clusters_created': 0,
                'cross_entity_links': 0,
                'person_affected_records': 0,
                'org_affected_records': 0,
                'departments_imported': 0,
                'contracts_imported': 0,
                'contract_records_imported': 0,
                'person_dept_links': 0,
                'contract_vendor_links': 0,
                'dept_contract_links': 0,
                'addresses_created': 0,  # For address-based org similarity
            }
        
        def connect(self, uri: str, user: str, password: str):
            """Connect to Neo4j and initialize batch importers."""
            super().connect(uri, user, password)
            self._init_batch_importers()
            logging.info(f"SyntheticImporter connected to {uri}, database={self._database}")
        
        def _init_batch_importers(self):
            """Initialize batch importers with shared driver."""
            if self._driver is None:
                raise RuntimeError("Driver not set. Call connect() or set _driver first.")
            
            # Import batch importer factories from factory_profiled folder (at project root)
            from factory_profiled.batch_people import chi_batch_people_importer_factory_profiled
            from factory_profiled.batch_orgs import chi_batch_orgs_importer_factory_profiled
            
            # Create batch importer classes using same base
            BatchPeopleImporter = chi_batch_people_importer_factory_profiled(
                self.__class__.__bases__[0], self.backend
            )
            BatchOrgsImporter = chi_batch_orgs_importer_factory_profiled(
                self.__class__.__bases__[0], self.backend
            )
            
            # Initialize batch importers with shared connection
            self._people_importer = BatchPeopleImporter()
            self._people_importer._driver = self._driver
            self._people_importer._database = self._database
            self._people_importer.use_louvain = self.use_louvain
            self._people_importer.similarity_threshold = self.person_similarity_threshold
            self._people_importer.similarity_method = self.similarity_method
            self._people_importer.nickname_expansion = self.nickname_expansion
            self._people_importer.diff_employer_threshold = self.diff_employer_threshold
            self._people_importer.first_last_retrieval = self.first_last_retrieval
            self._people_importer.enable_cascading_resolution = self.enable_cascading_resolution
            
            self._orgs_importer = BatchOrgsImporter()
            self._orgs_importer._driver = self._driver
            self._orgs_importer._database = self._database
            self._orgs_importer.use_louvain = self.use_louvain
            
            # Enable Neo4j heap profiling now that driver is set
            # The profiler was initialized in __init__ before driver was available
            if hasattr(self._people_importer, 'profiler') and self._people_importer.profiler:
                self._people_importer.profiler.set_neo4j_driver(self._driver, self._database)
                self._people_importer.profiler.start_neo4j_sampling()
            if hasattr(self._orgs_importer, 'profiler') and self._orgs_importer.profiler:
                self._orgs_importer.profiler.set_neo4j_driver(self._driver, self._database)
                self._orgs_importer.profiler.start_neo4j_sampling()
        
        # =====================================================================
        # EXTENDED CONSTRAINTS AND INDEXES
        # =====================================================================
        
        def _set_extended_constraints(self):
            """Set constraints for departments and contracts."""
            queries = [
                # Departments
                "CREATE CONSTRAINT department_id IF NOT EXISTS FOR (node:Department) REQUIRE node.id IS UNIQUE",
                "CREATE INDEX department_category IF NOT EXISTS FOR (node:Department) ON (node.category)",
                
                # Contracts
                "CREATE CONSTRAINT contract_id IF NOT EXISTS FOR (node:Contract) REQUIRE node.id IS UNIQUE",
                "CREATE CONSTRAINT contract_record_id IF NOT EXISTS FOR (node:ContractRecord) REQUIRE node.id IS UNIQUE",
                "CREATE INDEX contract_record_contract_id IF NOT EXISTS FOR (node:ContractRecord) ON (node.contractId)",
                "CREATE INDEX contract_record_vendor_id IF NOT EXISTS FOR (node:ContractRecord) ON (node.vendorId)",
                
                # Contract types and procurement types
                "CREATE CONSTRAINT contract_type_id IF NOT EXISTS FOR (node:ContractType) REQUIRE node.id IS UNIQUE",
                "CREATE CONSTRAINT procurement_type_id IF NOT EXISTS FOR (node:ProcurementType) REQUIRE node.id IS UNIQUE",
            ]
            
            with self._driver.session(database=self._database) as session:
                for query in queries:
                    try:
                        session.run(query)
                    except Exception as e:
                        logging.warning(f"Constraint warning: {e}")
            
            logging.info("Extended constraints set for departments and contracts")
        
        # =====================================================================
        # DEPARTMENT IMPORT
        # =====================================================================
        
        def _import_departments(self, filepath: str) -> int:
            """
            Import departments from CSV.
            
            Creates Department nodes with:
            - id: department name (matches production pattern)
            - abbreviation
            - category
            - source
            """
            import pandas as pd
            
            df = pd.read_csv(filepath)
            count = len(df)
            
            query = """
            UNWIND $batch as item
            MERGE (d:Department {id: item.DEPARTMENT_NAME})
            SET d.entityId = item.ENTITY_ID,
                d.abbreviation = item.ABBREVIATION,
                d.category = item.CATEGORY,
                d.source = item.SOURCE
            """
            
            batch = df.to_dict('records')
            
            with self._driver.session(database=self._database) as session:
                session.run(query, {'batch': batch})
            
            logging.info(f"  Imported {count:,} departments")
            return count
        
        # =====================================================================
        # CONTRACT IMPORT
        # =====================================================================
        
        def _import_contracts(self, filepath: str) -> int:
            """
            Import Contract entities from CSV.
            
            Creates Contract nodes with:
            - id: contract number
            - contractType
            - names (list)
            - startDate, endDate
            """
            import pandas as pd
            
            df = pd.read_csv(filepath)
            count = len(df)
            
            query = """
            UNWIND $batch as item
            MERGE (c:Contract {id: item.CONTRACT_ID})
            SET c.names = split(item.NAMES, '|'),
                c.contractType = item.CONTRACT_TYPE,
                c.startDate = item.START_DATE,
                c.endDate = item.END_DATE
            
            WITH c, item
            MERGE (ct:ContractType {id: item.CONTRACT_TYPE})
            MERGE (c)-[:HAS_CONTRACT_TYPE]->(ct)
            
            WITH c, item
            MATCH (d:Department {id: item.DEPARTMENT_ID})
            MERGE (d)-[:ASSIGNS_CONTRACT]->(c)
            """
            
            batch = df.to_dict('records')
            
            with self._driver.session(database=self._database) as session:
                session.run(query, {'batch': batch})
            
            logging.info(f"  Imported {count:,} contracts")
            return count
        
        def _import_contract_records(self, filepath: str) -> int:
            """
            Import ContractRecord entities from CSV.
            
            Creates:
            - ContractRecord nodes
            - ContractRecord -[:INCLUDED_IN_CONTRACT]-> Contract
            - ContractRecord -[:HAS_VENDOR]-> Organization
            - ContractRecord -[:HAS_PROCUREMENT_TYPE]-> ProcurementType
            """
            import pandas as pd
            
            df = pd.read_csv(filepath)
            count = len(df)
            
            query = """
            UNWIND $batch as item
            MERGE (cr:ContractRecord {id: item.RECORD_ID})
            SET cr.name = item.NAME,
                cr.amount = item.AMOUNT,
                cr.startDate = item.START_DATE,
                cr.endDate = item.END_DATE,
                cr.contractId = item.CONTRACT_ID,
                cr.vendorId = item.VENDOR_ORG_ID,
                cr.source = item.SOURCE,
                cr.batchDay = item.BATCH_DAY
            
            WITH cr, item
            MERGE (c:Contract {id: item.CONTRACT_ID})
            MERGE (cr)-[:INCLUDED_IN_CONTRACT]->(c)
            
            WITH cr, item
            MERGE (pt:ProcurementType {id: item.PROCUREMENT_TYPE})
            MERGE (cr)-[:HAS_PROCUREMENT_TYPE]->(pt)
            """
            
            batch = df.to_dict('records')
            
            with self._driver.session(database=self._database) as session:
                session.run(query, {'batch': batch})
            
            logging.info(f"  Imported {count:,} contract records")
            return count
        
        def _create_address_nodes(self) -> int:
            """
            Create Address nodes from Organization.address fields and link via HAS_ADDRESS.
            
            This is required for address-based org similarity matching.
            Organizations with the same address will share an Address node.
            """
            # Create unique Address nodes from org addresses
            create_addresses_query = """
            MATCH (o:Organization)
            WHERE o.address IS NOT NULL AND o.address <> ''
            WITH DISTINCT o.address as address
            MERGE (a:Address {fullAddress: address})
            SET a.normalizedAddress = toUpper(trim(address))
            RETURN count(a) as created
            """
            
            # Link organizations to their addresses
            link_query = """
            MATCH (o:Organization)
            WHERE o.address IS NOT NULL AND o.address <> ''
            MATCH (a:Address {fullAddress: o.address})
            MERGE (o)-[:HAS_ADDRESS]->(a)
            RETURN count(*) as linked
            """
            
            with self._driver.session(database=self._database) as session:
                # Create addresses
                r1 = session.run(create_addresses_query).single()
                created = r1['created'] if r1 else 0
                
                # Link orgs to addresses
                r2 = session.run(link_query).single()
                linked = r2['linked'] if r2 else 0
                
                logging.info(f"  Created {created} unique Address nodes")
                logging.info(f"  Linked {linked} Organization->Address relationships")
            
            return created
        
        def _create_contract_vendor_links(self) -> int:
            """
            Create ContractRecord -[:HAS_VENDOR]-> Organization relationships.
            
            Links contract records to organizations via trueEntityId matching.
            """
            query = """
            MATCH (cr:ContractRecord)
            WHERE cr.vendorId IS NOT NULL
            MATCH (o:Organization)
            WHERE o.trueEntityId = cr.vendorId
            MERGE (cr)-[r:HAS_VENDOR]->(o)
            RETURN count(r) as links
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(query).single()
                count = result['links'] if result else 0
            
            logging.info(f"  Created {count:,} ContractRecord->Organization links")
            return count
        
        # =====================================================================
        # PERSON-DEPARTMENT IMPORT
        # =====================================================================
        
        def _import_person_dept_assignments(self, filepath: str) -> int:
            """
            Import PersonRecord -[:WORKS_FOR_DEPARTMENT]-> Department relationships.
            
            This creates the blocking signal for person resolution.
            
            Relationship properties (matching production employees.py):
            - employmentType: F or P
            - salaryType: Salary or Hourly
            - typicalHours
            - annualSalary
            - hourlyRate
            """
            import pandas as pd
            
            df = pd.read_csv(filepath)
            count = len(df)
            
            query = """
            UNWIND $batch as item
            MATCH (pr:PersonRecord {id: item.PERSON_RECORD_ID})
            MATCH (d:Department {id: item.DEPARTMENT_ID})
            MERGE (pr)-[r:WORKS_FOR_DEPARTMENT]->(d)
            SET r.employmentType = item.EMPLOYMENT_TYPE,
                r.salaryType = item.SALARY_TYPE,
                r.typicalHours = item.TYPICAL_HOURS,
                r.annualSalary = item.ANNUAL_SALARY,
                r.hourlyRate = item.HOURLY_RATE
            """
            
            batch = df.to_dict('records')
            
            with self._driver.session(database=self._database) as session:
                session.run(query, {'batch': batch})
            
            logging.info(f"  Created {count:,} PersonRecord->Department links")
            return count
        
        # =====================================================================
        # CROSS-ENTITY RELATIONSHIPS
        # =====================================================================
        
        def _create_cross_entity_links(self) -> int:
            """
            Create relationships between Person and Organization entities.
            
            Links PersonRecords with employerId to their Organization.
            Matches on both org record ID and trueEntityId for compatibility
            with both old (true entity ID) and new (org record ID) employer references.
            """
            
            link_query = """
            MATCH (pr:PersonRecord)
            WHERE pr.employerId IS NOT NULL
            MATCH (o:Organization)
            WHERE o.id = pr.employerId OR o.trueEntityId = pr.employerId
            MATCH (pr)-[:RECORD_RESOLVED_TO]->(p:Person)
            
            MERGE (p)-[r:WORKS_FOR_ORG]->(o)
            
            RETURN count(r) as links
            """
            
            with self._driver.session(database=self._database) as session:
                result = session.run(link_query).single()
                count = result['links'] if result else 0
            
            logging.info(f"  Created {count:,} Person->Organization links")
            return count
        
        # =====================================================================
        # MAIN IMPORT METHODS
        # =====================================================================
        
        def import_integrated_data(
            self,
            person_file: str,
            org_file: Optional[str] = None,
            batch_day: Optional[int] = None,
            batch_day_max: Optional[int] = None,
            mode_override: Optional[str] = None
        ) -> Dict[str, int]:
            """
            Import integrated synthetic data using batch importers.

            Args:
                person_file: Path to person records CSV
                org_file: Path to org records CSV (optional)
                batch_day: Day to import (None for all, 0 for initial, N for incremental)
                batch_day_max: Max day to import (imports days 0..batch_day_max for snapshot)
                mode_override: If set, overrides automatic mode detection.
                    Valid values: "initial", "incremental", "rebuild"

            Returns:
                Aggregated import statistics
            """
            # Determine mode based on batch_day, with optional override
            if mode_override:
                mode = mode_override
            elif batch_day_max is not None:
                mode = "initial"
            else:
                mode = "initial" if batch_day == 0 or batch_day is None else "incremental"
            day_str = "ALL" if batch_day is None else (f"0-{batch_day_max}" if batch_day_max is not None else str(batch_day))
            
            logging.info(f"\n{'=' * 60}")
            logging.info(f"INTEGRATED IMPORT - Day {day_str} ({mode})")
            logging.info(f"{'=' * 60}")
            
            # Reset stats
            self.import_stats = {k: 0 for k in self.import_stats}
            
            # === IMPORT ORGANIZATIONS ===
            if org_file:
                logging.info(f"\n--- Importing Organizations (Day {day_str}) ---")
                self._safe_track_step_start("import_org_records")
                try:
                    self._orgs_importer.import_data(
                        filepath=org_file,
                        mode=mode,
                        source="SYNTHETIC",
                        batch_day=batch_day,
                        batch_day_max=batch_day_max
                    )
                    org_stats = self._orgs_importer.get_import_stats()
                    self.import_stats['org_records_imported'] = org_stats.get('org_records_imported', 0)
                    self.import_stats['org_similarity_relationships'] = org_stats.get('org_similarity_relationships', 0)
                    self.import_stats['org_clusters_created'] = org_stats.get('org_clusters_created', 0)
                    self.import_stats['org_affected_records'] = org_stats.get('affected_records', 0)
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.error(f"Organization import failed: {e}")
                    raise

            # === IMPORT PERSONS ===
            logging.info(f"\n--- Importing Persons (Day {day_str}) ---")
            # Note: Cascading resolution (resolve_employer_groups) runs automatically
            # inside batch_people.py between record import and similarity computation.
            self._safe_track_step_start("import_person_records")
            try:
                self._people_importer.import_data(
                    filepath=person_file,
                    mode=mode,
                    source="SYNTHETIC",
                    batch_day=batch_day,
                    batch_day_max=batch_day_max
                )
                person_stats = self._people_importer.get_import_stats()
                self.import_stats['person_records_imported'] = person_stats.get('person_records_imported', 0)
                self.import_stats['person_similarity_relationships'] = person_stats.get('person_similarity_relationships', 0)
                self.import_stats['person_clusters_created'] = person_stats.get('person_clusters_created', 0)
                self.import_stats['person_affected_records'] = person_stats.get('affected_records', 0)
                self._safe_track_step_end(success=True)
            except Exception as e:
                self._safe_track_step_end(success=False, error=str(e))
                logging.error(f"Person import failed: {e}")
                raise
            
            # === CROSS-ENTITY LINKS ===
            if org_file:
                logging.info(f"\n--- Creating Cross-Entity Links ---")
                self._safe_track_step_start("create_cross_entity_links")
                try:
                    links = self._create_cross_entity_links()
                    self.import_stats['cross_entity_links'] = links
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.warning(f"Cross-entity link creation failed: {e}")
            
            # === SUMMARY ===
            logging.info(f"\n{'=' * 60}")
            logging.info("IMPORT COMPLETE")
            logging.info(f"{'=' * 60}")
            for key, value in self.import_stats.items():
                if value > 0:
                    logging.info(f"  {key}: {value:,}")
            
            return self.import_stats
        
        def import_extended_data(
            self,
            person_file: str,
            org_file: Optional[str] = None,
            department_file: Optional[str] = None,
            contract_file: Optional[str] = None,
            contract_records_file: Optional[str] = None,
            person_dept_file: Optional[str] = None,
            batch_day: Optional[int] = None,
            batch_day_max: Optional[int] = None,
            mode_override: Optional[str] = None
        ) -> Dict[str, int]:
            """
            Import extended synthetic data including departments and contracts.

            Import order:
            1. Departments (needed by contracts and people)
            2. Organizations (needed by contracts)
            3. Contracts (entity layer)
            4. ContractRecords (record layer, links to orgs)
            5. Persons
            6. Person-Department relationships
            7. Cross-entity links (Person->Org)

            Args:
                person_file: Path to person records CSV
                org_file: Path to org records CSV
                department_file: Path to departments CSV
                contract_file: Path to contracts CSV
                contract_records_file: Path to contract records CSV
                person_dept_file: Path to person-department assignments CSV
                batch_day: Day to import
                batch_day_max: Max day to import (imports days 0..batch_day_max for snapshot)
                mode_override: If set, overrides automatic mode detection.
                    Valid values: "initial", "incremental", "rebuild"

            Returns:
                Aggregated import statistics
            """
            if mode_override:
                mode = mode_override
            elif batch_day_max is not None:
                mode = "initial"
            else:
                mode = "initial" if batch_day == 0 or batch_day is None else "incremental"
            day_str = "ALL" if batch_day is None else (f"0-{batch_day_max}" if batch_day_max is not None else str(batch_day))
            
            logging.info(f"\n{'=' * 70}")
            logging.info(f"EXTENDED IMPORT - Day {day_str} ({mode})")
            logging.info(f"{'=' * 70}")
            
            # Reset stats
            self.import_stats = {k: 0 for k in self.import_stats}
            
            # === SET EXTENDED CONSTRAINTS ===
            logging.info("\n--- Setting Extended Constraints ---")
            self._set_extended_constraints()
            
            # === 1. IMPORT DEPARTMENTS ===
            if department_file:
                logging.info("\n--- Importing Departments ---")
                self._safe_track_step_start("import_departments")
                try:
                    dept_count = self._import_departments(department_file)
                    self.import_stats['departments_imported'] = dept_count
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.error(f"Department import failed: {e}")
                    raise
            
            # === 2. IMPORT ORGANIZATIONS ===
            if org_file:
                # === 2a. PRE-CREATE ADDRESS NODES (before batch_orgs) ===
                # This is needed because batch_orgs uses address-based similarity
                logging.info("\n--- Pre-creating Address Nodes ---")
                self._safe_track_step_start("create_address_nodes")
                try:
                    address_count = self._create_address_nodes_from_csv(org_file, batch_day)
                    self.import_stats['addresses_created'] = address_count
                    logging.info(f"  Created {address_count} Address nodes")
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.warning(f"Address node creation failed: {e}")
                
                # === 2b. IMPORT ORGS (will link to existing Address nodes) ===
                logging.info(f"\n--- Importing Organizations (Day {day_str}) ---")
                self._safe_track_step_start("import_org_records")
                try:
                    self._orgs_importer.import_data(
                        filepath=org_file,
                        mode=mode,
                        source="SYNTHETIC",
                        batch_day=batch_day,
                        batch_day_max=batch_day_max
                    )
                    org_stats = self._orgs_importer.get_import_stats()
                    self.import_stats['org_records_imported'] = org_stats.get('org_records_imported', 0)
                    self.import_stats['org_similarity_relationships'] = org_stats.get('org_similarity_relationships', 0)
                    self.import_stats['org_clusters_created'] = org_stats.get('org_clusters_created', 0)
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.error(f"Organization import failed: {e}")
                    raise
                
                # === 2c. LINK ORGS TO ADDRESS NODES ===
                logging.info("\n--- Linking Organizations to Addresses ---")
                self._safe_track_step_start("link_org_addresses")
                try:
                    link_count = self._link_orgs_to_addresses()
                    logging.info(f"  Linked {link_count} Organization->Address relationships")
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.warning(f"Organization-Address linking failed: {e}")
            
            # === 3. IMPORT CONTRACTS ===
            if contract_file:
                logging.info("\n--- Importing Contracts ---")
                self._safe_track_step_start("import_contracts")
                try:
                    contract_count = self._import_contracts(contract_file)
                    self.import_stats['contracts_imported'] = contract_count
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.error(f"Contract import failed: {e}")
                    raise
            
            # === 4. IMPORT CONTRACT RECORDS ===
            if contract_records_file:
                logging.info("\n--- Importing Contract Records ---")
                self._safe_track_step_start("import_contract_records")
                try:
                    cr_count = self._import_contract_records(contract_records_file)
                    self.import_stats['contract_records_imported'] = cr_count
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.error(f"Contract records import failed: {e}")
                    raise
                
                # Create contract-vendor links
                logging.info("\n--- Creating Contract-Vendor Links ---")
                self._safe_track_step_start("create_contract_vendor_links")
                try:
                    vendor_links = self._create_contract_vendor_links()
                    self.import_stats['contract_vendor_links'] = vendor_links
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.warning(f"Contract-vendor link creation failed: {e}")
            
            # === 4b. CONTRACT CO-OCCURRENCE SIGNAL ===
            if contract_records_file and org_file and self.enable_contract_signal:
                logging.info("\n--- Contract Co-occurrence Similarity ---")
                self._safe_track_step_start("contract_cooccurrence_similarity")
                try:
                    co_edges = self._orgs_importer.create_contract_cooccurrence_similarity()
                    self.import_stats['org_similarity_relationships'] += co_edges
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.warning(f"Contract co-occurrence failed (non-fatal): {e}")
                
                # Re-cluster orgs with augmented edge set
                logging.info("\n--- Re-clustering Orgs with Contract Signal ---")
                self._safe_track_step_start("org_recluster")
                try:
                    self._orgs_importer.recluster()
                    org_stats = self._orgs_importer.get_import_stats()
                    self.import_stats['org_clusters_created'] = org_stats.get('org_clusters_created', 0)
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.warning(f"Org re-clustering failed (non-fatal): {e}")
            elif contract_records_file and org_file:
                logging.info("  Contract co-occurrence: DISABLED")
            
            # === 5. IMPORT PERSONS ===
            logging.info(f"\n--- Importing Persons (Day {day_str}) ---")
            # Set dept file so resolve_department_as_employer() can create
            # WORKS_FOR_DEPARTMENT links on-the-fly during similarity computation.
            if person_dept_file:
                self._people_importer.set_person_dept_file(person_dept_file)
            # Note: Cascading resolution (resolve_employer_groups) and
            # resolve_department_as_employer() run automatically inside batch_people.py
            # between record import and similarity computation.
            self._safe_track_step_start("import_person_records")
            try:
                self._people_importer.import_data(
                    filepath=person_file,
                    mode=mode,
                    source="SYNTHETIC",
                    batch_day=batch_day,
                    batch_day_max=batch_day_max
                )
                person_stats = self._people_importer.get_import_stats()
                self.import_stats['person_records_imported'] = person_stats.get('person_records_imported', 0)
                self.import_stats['person_similarity_relationships'] = person_stats.get('person_similarity_relationships', 0)
                self.import_stats['person_clusters_created'] = person_stats.get('person_clusters_created', 0)
                self._safe_track_step_end(success=True)
            except Exception as e:
                self._safe_track_step_end(success=False, error=str(e))
                logging.error(f"Person import failed: {e}")
                raise
            
            # === 7. CROSS-ENTITY LINKS ===
            if org_file:
                logging.info("\n--- Creating Cross-Entity Links ---")
                self._safe_track_step_start("create_cross_entity_links")
                try:
                    links = self._create_cross_entity_links()
                    self.import_stats['cross_entity_links'] = links
                    self._safe_track_step_end(success=True)
                except Exception as e:
                    self._safe_track_step_end(success=False, error=str(e))
                    logging.warning(f"Cross-entity link creation failed: {e}")
            
            # === SUMMARY ===
            logging.info(f"\n{'=' * 70}")
            logging.info("EXTENDED IMPORT COMPLETE")
            logging.info(f"{'=' * 70}")
            for key, value in self.import_stats.items():
                if value > 0:
                    logging.info(f"  {key}: {value:,}")
            
            return self.import_stats
        
        # =====================================================================
        # PROFILER SAFE WRAPPERS
        # =====================================================================
        
        def _safe_track_step_start(self, step_name: str):
            """Safely start tracking a step (if profiler available)."""
            try:
                if hasattr(self, '_track_step_start'):
                    self._track_step_start(step_name)
            except Exception:
                pass
        
        def _safe_track_step_end(self, success: bool = True, error: str = None):
            """Safely end tracking a step (if profiler available)."""
            try:
                if hasattr(self, '_track_step_end'):
                    self._track_step_end(success=success, error=error)
            except Exception:
                pass
        
        # =====================================================================
        # PROFILER ACCESS (for experiment runner)
        # =====================================================================
        
        @property
        def profiler(self):
            """
            Return an aggregated profiler view for experiment_runner compatibility.
            """
            return self._get_aggregated_profiler()
        
        def _get_aggregated_profiler(self):
            """Create aggregated profiler from both batch importers."""
            import copy
            from dataclasses import replace as dataclass_replace
            
            class AggregatedProfiler:
                """Wrapper that aggregates profiler data from multiple importers."""
                
                def __init__(self, people_importer, orgs_importer):
                    self._people = people_importer
                    self._orgs = orgs_importer
                
                def _get_profiler_steps(self, importer, prefix: str) -> list:
                    """Extract steps from an importer's profiler."""
                    steps = []
                    
                    def maybe_prefix(step_name: str, prefix: str) -> str:
                        """Only add prefix if step doesn't already have it."""
                        if step_name.startswith(f"{prefix}_"):
                            return step_name  # Already prefixed
                        return f"{prefix}_{step_name}"
                    
                    # Try to get steps from the importer's profiler
                    if hasattr(importer, 'profiler') and importer.profiler:
                        profiler = importer.profiler
                        if hasattr(profiler, '_steps'):
                            for step in profiler._steps:
                                prefixed_name = maybe_prefix(step.step_name, prefix)
                                try:
                                    new_step = dataclass_replace(step, step_name=prefixed_name)
                                except TypeError:
                                    # Fallback: shallow copy and modify
                                    new_step = copy.copy(step)
                                    new_step.step_name = prefixed_name
                                steps.append(new_step)
                    # Also check if importer itself has _steps (mixin style)
                    elif hasattr(importer, '_steps'):
                        for step in importer._steps:
                            prefixed_name = maybe_prefix(step.step_name, prefix)
                            try:
                                new_step = dataclass_replace(step, step_name=prefixed_name)
                            except TypeError:
                                new_step = copy.copy(step)
                                new_step.step_name = prefixed_name
                            steps.append(new_step)
                    
                    return steps
                
                @property
                def steps(self):
                    """Combine steps from both profilers."""
                    all_steps = []
                    
                    # Org steps first (they run first)
                    all_steps.extend(self._get_profiler_steps(self._orgs, 'org'))
                    
                    # Then people steps
                    all_steps.extend(self._get_profiler_steps(self._people, 'person'))
                    
                    return all_steps
                
                @property
                def entity_metrics(self):
                    """Combine entity metrics from both profilers."""
                    combined = {}
                    
                    # Get org entity metrics
                    if hasattr(self._orgs, 'profiler') and self._orgs.profiler:
                        if hasattr(self._orgs.profiler, 'entity_metrics'):
                            for key, value in self._orgs.profiler.entity_metrics.items():
                                combined[f'org_{key}'] = value
                    elif hasattr(self._orgs, 'entity_metrics'):
                        for key, value in self._orgs.entity_metrics.items():
                            combined[f'org_{key}'] = value
                    
                    # Get person entity metrics
                    if hasattr(self._people, 'profiler') and self._people.profiler:
                        if hasattr(self._people.profiler, 'entity_metrics'):
                            for key, value in self._people.profiler.entity_metrics.items():
                                combined[f'person_{key}'] = value
                    elif hasattr(self._people, 'entity_metrics'):
                        for key, value in self._people.entity_metrics.items():
                            combined[f'person_{key}'] = value
                    
                    return combined
                
                def get_report(self):
                    """
                    Generate an aggregated profiler report from both importers.
                    
                    Returns a duck-typed object compatible with ProfilerReport interface.
                    This method is required by experiment_runner_integrated.py.
                    """
                    all_steps = self.steps
                    
                    # Create a simple report object (duck-typed, no import needed)
                    class SimpleReport:
                        def __init__(self):
                            self.script_name = "SyntheticImporter"
                            self.entity_type = "integrated"
                            self.day = 0
                            self.timestamp = ""
                            self.steps = []
                            self.total_steps = 0
                            self.failed_steps = 0
                            self.total_duration_sec = 0.0
                            self.total_cpu_time_sec = 0.0
                            self.avg_cpu_percent = 0.0
                            self.peak_memory_mb = 0.0
                            self.memory_delta_mb = 0.0
                            self.total_io_read_mb = 0.0
                            self.total_io_write_mb = 0.0
                            self.heap_used_start_mb = 0.0
                            self.heap_used_end_mb = 0.0
                            self.heap_used_peak_mb = 0.0
                            self.heap_used_delta_mb = 0.0
                    
                    report = SimpleReport()
                    report.steps = all_steps
                    report.total_steps = len(all_steps)
                    report.failed_steps = sum(1 for s in all_steps if not s.success)
                    
                    # Calculate aggregates from steps
                    if all_steps:
                        report.total_duration_sec = sum(s.duration_sec for s in all_steps)
                        report.total_cpu_time_sec = sum(s.cpu.cpu_time_total_sec for s in all_steps)
                        
                        # Weighted average CPU percent
                        if report.total_duration_sec > 0:
                            total_weighted_cpu = sum(
                                s.cpu.cpu_percent_avg * s.duration_sec for s in all_steps
                            )
                            report.avg_cpu_percent = total_weighted_cpu / report.total_duration_sec
                        
                        report.peak_memory_mb = max(
                            (s.memory.memory_rss_peak_mb for s in all_steps), default=0
                        )
                        report.memory_delta_mb = sum(
                            s.memory.memory_rss_delta_mb for s in all_steps
                        )
                        report.total_io_read_mb = sum(s.io.io_read_mb for s in all_steps)
                        report.total_io_write_mb = sum(s.io.io_write_mb for s in all_steps)
                        
                        # Neo4j aggregates
                        neo4j_steps = [s for s in all_steps if s.neo4j.heap_used_start_mb > 0]
                        if neo4j_steps:
                            report.heap_used_start_mb = neo4j_steps[0].neo4j.heap_used_start_mb
                            report.heap_used_end_mb = neo4j_steps[-1].neo4j.heap_used_end_mb
                            report.heap_used_peak_mb = max(
                                s.neo4j.heap_used_peak_mb for s in neo4j_steps
                            )
                            report.heap_used_delta_mb = (
                                report.heap_used_end_mb - report.heap_used_start_mb
                            )
                    
                    return report
            
            return AggregatedProfiler(self._people_importer, self._orgs_importer)
        
        def get_import_stats(self) -> Dict[str, int]:
            """Return import statistics for external callers."""
            return self.import_stats.copy()
    
    return SyntheticImporter


# =============================================================================
# STANDALONE USAGE - MinimalBaseImporter at module level for import
# =============================================================================

class MinimalBaseImporter:
    """
    Minimal base importer for standalone usage.
    
    Defined at module level so experiment_runner_integrated.py can import it:
        from .synthetic_importer import synthetic_importer_factory, MinimalBaseImporter
    """
    
    def __init__(self):
        self._driver = None
        self._database = "neo4j"
        self.batch_size = 1000
    
    def connect(self, uri: str, user: str, password: str):
        from neo4j import GraphDatabase
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
    
    def close(self):
        if self._driver:
            self._driver.close()
    
    def batch_store(self, query: str, rows, size: int = None):
        """Execute batched writes."""
        batch = []
        total = 0
        
        with self._driver.session(database=self._database) as session:
            for row in rows:
                batch.append(row)
                if len(batch) >= self.batch_size:
                    session.run(query, batch=batch)
                    total += len(batch)
                    batch = []
            
            if batch:
                session.run(query, batch=batch)
                total += len(batch)
        
        return total


def create_standalone_importer(database: str = "synthetic", use_louvain: bool = True):
    """
    Create a standalone SyntheticImporter without requiring full profiler setup.
    
    Usage:
        importer = create_standalone_importer(database="synthetic")
        importer.connect(uri, user, password)
        importer.import_extended_data(...)
    """
    ImporterClass = synthetic_importer_factory(MinimalBaseImporter, "neo4j")
    return ImporterClass(database=database, use_louvain=use_louvain)


# =============================================================================
# CLI
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Import synthetic data to Neo4j")
    parser.add_argument('--person-file', required=True, help='Person records CSV')
    parser.add_argument('--org-file', help='Org records CSV')
    parser.add_argument('--department-file', help='Departments CSV')
    parser.add_argument('--contract-file', help='Contracts CSV')
    parser.add_argument('--contract-records-file', help='Contract records CSV')
    parser.add_argument('--person-dept-file', help='Person-department assignments CSV')
    parser.add_argument('--uri', default='bolt://localhost:7687', help='Neo4j URI')
    parser.add_argument('--user', default='neo4j', help='Neo4j user')
    parser.add_argument('--password', required=True, help='Neo4j password')
    parser.add_argument('--database', default='synthetic', help='Database name')
    parser.add_argument('--batch-day', type=int, default=0, help='Batch day')
    parser.add_argument('--extended', action='store_true', help='Use extended import')
    parser.add_argument('--clustering', choices=['wcc', 'louvain'], default='louvain',
                        help='Clustering algorithm: wcc (faster, aggressive) or louvain (slower, better precision)')
    
    args = parser.parse_args()
    
    use_louvain = (args.clustering == 'louvain')
    importer = create_standalone_importer(database=args.database, use_louvain=use_louvain)
    importer.connect(args.uri, args.user, args.password)
    
    print(f"\nUsing clustering algorithm: {args.clustering.upper()}")
    
    if args.extended:
        stats = importer.import_extended_data(
            person_file=args.person_file,
            org_file=args.org_file,
            department_file=args.department_file,
            contract_file=args.contract_file,
            contract_records_file=args.contract_records_file,
            person_dept_file=args.person_dept_file,
            batch_day=args.batch_day
        )
    else:
        stats = importer.import_integrated_data(
            person_file=args.person_file,
            org_file=args.org_file,
            batch_day=args.batch_day
        )
    
    print(f"\nImport complete: {stats}")