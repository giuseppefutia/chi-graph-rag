"""
Chicago Owners (Business Owners) Importer - Profiled Multi-DB Version

File: factory_multidb/owners.py

Tracks import timing across all supported backends:
- Neo4j
- Memgraph  
- TuringDB
- FalkorDB

Outputs a comparison-friendly summary with duration and throughput.

Usage:
    python -m factory_multidb.owners --backend memgraph --file owners.csv
"""

import logging
from typing import Iterator, Dict, Any

from util.backend_adapter import get_adapter, BackendAdapter
from profilers.timing_profiler import TimingProfilerMixin


def chi_people_importer_factory_profiled(base_importer_cls, backend: str):
    """
    Factory function that creates a profiled ChicagoPeopleImporter class
    configured for the specified backend.
    
    Args:
        base_importer_cls: The base importer class for the backend
        backend: Backend identifier ('neo4j', 'memgraph', 'turingdb', 'falkordb')
    
    Returns:
        ChicagoPeopleImporter class configured for the backend with timing profiling
    """
    
    adapter = get_adapter(backend)

    class ChicagoPeopleImporter(TimingProfilerMixin, base_importer_cls):
        """
        Profiled importer for Chicago business owner data.
        Supports multiple CSV files and all graph database backends.
        Includes timing profiling for cross-backend comparison.
        
        Note: batch_size is set via CLI (--batch-size) or defaults per backend.
        """
        
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.adapter: BackendAdapter = adapter
            # batch_size inherited from base class, overridden by CLI if provided
            
            # Initialize timing profiler
            self._init_timing_profiler("ChicagoPeopleImporter")

        # =====================================================================
        # CSV Reading Utilities
        # =====================================================================
        
        @staticmethod
        def get_csv_size(file_path: str, encoding: str = "utf-8") -> int:
            """Count rows in a CSV file."""
            return sum(1 for _ in ChicagoPeopleImporter._read_csv(file_path))

        @staticmethod
        def _read_csv(file_path: str) -> Iterator[Dict[str, Any]]:
            """Read a CSV file and yield rows as dictionaries."""
            import numpy as np
            import pandas as pd
            
            df = pd.read_csv(file_path, low_memory=False)
            df.replace({np.nan: None}, inplace=True)
            
            for _, row in df.iterrows():
                yield row.to_dict()

        @staticmethod
        def get_owner_rows(owners_file: str) -> Iterator[Dict[str, Any]]:
            """Read and process owner records from CSV."""
            import numpy as np
            import pandas as pd
            
            owners = pd.read_csv(owners_file, low_memory=False)
            owners['DATA_SOURCE'] = "OWNERS"
            owners['RECORD_TYPE'] = "PERSON"
            
            if 'RECORD_ID' not in owners:
                owners.insert(0, 'RECORD_ID', range(3_000_000, 3_000_000 + len(owners)))
            
            owners.replace({np.nan: None}, inplace=True)
            
            for _, row in owners.iterrows():
                yield row.to_dict()

        @staticmethod
        def get_property_rows(properties_file: str) -> Iterator[Dict[str, Any]]:
            """Read and process property records from CSV."""
            import numpy as np
            import pandas as pd
            
            props = pd.read_csv(properties_file, low_memory=False)
            props['DATA_SOURCE'] = "PROPERTIES"
            
            if 'PROPERTY_ID' not in props:
                props.insert(0, 'PROPERTY_ID', range(1_000_000, 1_000_000 + len(props)))
            
            props.replace({np.nan: None}, inplace=True)
            
            for _, row in props.iterrows():
                yield row.to_dict()

        # =====================================================================
        # FalkorDB Data Preparation
        # =====================================================================

        @staticmethod
        def _build_full_name(row: dict) -> str:
            """Build full name from name components. Returns lowercase or None."""
            parts = [
                row.get('Owner First Name', '') or '',
                row.get('Owner Middle Initial', '') or '',
                row.get('Owner Last Name', '') or '',
            ]
            name = ' '.join(p.strip() for p in parts if p.strip())
            return name.lower() if name else None

        @staticmethod
        def _prepare_owner_rows_falkordb(owners_file: str) -> Iterator[Dict[str, Any]]:
            """
            Prepare owner rows for FalkorDB parameterized queries.
            Yields {record_id, props} dicts with pre-computed fullName.
            """
            for row in ChicagoPeopleImporter.get_owner_rows(owners_file):
                yield {
                    'record_id': row['RECORD_ID'],
                    'props': {
                        'firstName': row.get('Owner First Name'),
                        'lastName': row.get('Owner Last Name'),
                        'middleName': row.get('Owner Middle Initial'),
                        'fullName': ChicagoPeopleImporter._build_full_name(row),
                        'source': row.get('DATA_SOURCE'),
                        'employerId': row.get('Account Number'),
                        'title': row.get('Title'),
                    },
                }

        @staticmethod
        def _prepare_property_rows_falkordb(properties_file: str) -> Iterator[Dict[str, Any]]:
            """Prepare property rows for FalkorDB parameterized queries."""
            for row in ChicagoPeopleImporter.get_property_rows(properties_file):
                yield {
                    'property_id': row['PROPERTY_ID'],
                    'props': {
                        'address': row.get('Address'),
                        'accountNumber': row.get('Account Number'),
                        'propertyClass': row.get('Property Class'),
                        'source': row.get('DATA_SOURCE'),
                    },
                }

        @staticmethod
        def _prepare_ownership_rows_falkordb(owners_file: str) -> Iterator[Dict[str, Any]]:
            """Prepare ownership relationship rows for FalkorDB parameterized queries."""
            for row in ChicagoPeopleImporter.get_owner_rows(owners_file):
                account = row.get('Account Number')
                if account is not None:
                    yield {
                        'account_number': account,
                    }

        # =====================================================================
        # Constraints and Indexes (Backend-Aware)
        # =====================================================================
        
        def set_constraints(self) -> None:
            """Create constraints and indexes using backend-appropriate syntax."""
            
            queries = [
                self.adapter.unique_constraint("Person", "clusterId", "person_id"),
                self.adapter.unique_constraint("PersonRecord", "id", "person_record_id"),
                self.adapter.index("PersonRecord", "componentId", "person_record_component_id"),
                self.adapter.index("PersonRecord", "employerId", "person_record_employer_id"),
            ]
            
            # Memgraph: constraints don't create indexes, so add them explicitly
            if self.backend == "memgraph":
                queries.extend([
                    self.adapter.index("Person", "clusterId"),
                    self.adapter.index("PersonRecord", "id"),
                ])
            
            # Add fulltext index if supported
            if self.adapter.supports_fulltext():
                queries.append(
                    self.adapter.fulltext_index("PersonRecord", ["fullName"], "person_record_fullName")
                )
            
            self._execute_schema_queries(queries)

        def set_property_constraints(self) -> None:
            """Create constraints and indexes for Property nodes."""
            
            queries = [
                self.adapter.unique_constraint("Property", "id", "property_id"),
                self.adapter.index("Property", "address", "property_address"),
                self.adapter.index("Property", "accountNumber", "property_account"),
            ]
            
            self._execute_schema_queries(queries)

        def _execute_schema_queries(self, queries: list) -> None:
            """Execute schema modification queries based on backend type."""
            
            # Filter out empty queries (e.g., TuringDB returns "" for unsupported ops)
            queries = [q for q in queries if q and q.strip()]
            
            if not queries:
                logging.info("No schema queries to execute for this backend.")
                return

            if self.backend == "turingdb":
                # TuringDB needs change/commit for schema changes
                try:
                    change = self.new_change()
                    self.checkout(change=change)
                    for query in queries:
                        try:
                            self._client.query(query)
                        except Exception as e:
                            logging.warning(f"Schema query failed (may already exist): {e}")
                    self._client.query("COMMIT")
                    self._client.query("CHANGE SUBMIT")
                    self.checkout()
                except Exception as e:
                    logging.error(f"Schema setup failed: {e}")
                    
            elif self.backend == "neo4j":
                # Neo4j with database parameter
                with self._driver.session(database=getattr(self, '_database', None)) as session:
                    for query in queries:
                        try:
                            session.run(query)
                        except Exception as e:
                            logging.warning(f"Schema query failed (may already exist): {e}")

            elif self.backend == "memgraph":
                # Memgraph - no database parameter
                with self._driver.session() as session:
                    for query in queries:
                        try:
                            session.run(query)
                        except Exception as e:
                            logging.warning(f"Schema query failed (may already exist): {e}")
                            
            elif self.backend == "falkordb":
                # FalkorDB
                for query in queries:
                    try:
                        self._graph.query(query)
                    except Exception as e:
                        logging.warning(f"Schema query failed (may already exist): {e}")

        # =====================================================================
        # Import Queries (Backend-Aware)
        # =====================================================================
        
        def _merge_or_create(self) -> str:
            """Return MERGE or CREATE based on backend support."""
            return "MERGE" if self.adapter.supports_merge() else "CREATE"

        def _get_person_record_query(self) -> str:
            """Generate the person record import query."""
            upsert = self._merge_or_create()
            
            if self.adapter.supports_apoc():
                # Neo4j with APOC
                return f"""
                UNWIND $batch as item
                {upsert} (n:PersonRecord {{id: item.RECORD_ID}})
                SET n.firstName = coalesce(item.`Owner First Name`, NULL)
                SET n.lastName = coalesce(item.`Owner Last Name`, NULL)
                SET n.middleName = coalesce(item.`Owner Middle Initial`, NULL)
                SET n.fullName = CASE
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
                END
                SET n.source = item.DATA_SOURCE
                SET n.employerId = item.`Account Number`
                SET n.title = item.Title
                """
            elif not self.adapter.supports_case():
                # TuringDB: no CASE, no MERGE, limited SET expressions
                return f"""
                UNWIND $batch as item
                {upsert} (n:PersonRecord {{id: item.RECORD_ID}})
                SET n.firstName = item.`Owner First Name`
                SET n.lastName = item.`Owner Last Name`
                SET n.middleName = item.`Owner Middle Initial`
                SET n.source = item.DATA_SOURCE
                SET n.employerId = item.`Account Number`
                SET n.title = item.Title
                """
            else:
                # Memgraph (no APOC but supports CASE)
                return f"""
                UNWIND $batch as item
                {upsert} (n:PersonRecord {{id: item.RECORD_ID}})
                SET n.firstName = coalesce(item.`Owner First Name`, NULL)
                SET n.lastName = coalesce(item.`Owner Last Name`, NULL)
                SET n.middleName = coalesce(item.`Owner Middle Initial`, NULL)
                SET n.fullName = CASE
                    WHEN trim(
                        coalesce(item.`Owner First Name`, '') + ' ' +
                        coalesce(item.`Owner Middle Initial`, '') + ' ' +
                        coalesce(item.`Owner Last Name`, '')) = '' THEN NULL
                    ELSE toLower(trim(
                        coalesce(item.`Owner First Name`, '') + ' ' +
                        coalesce(item.`Owner Middle Initial`, '') + ' ' +
                        coalesce(item.`Owner Last Name`, '')))
                END
                SET n.source = item.DATA_SOURCE
                SET n.employerId = item.`Account Number`
                SET n.title = item.Title
                """

        def _get_person_record_query_falkordb(self) -> str:
            """FalkorDB: parameterized query with SET += for person records."""
            return """
            UNWIND $batch AS item
            MERGE (n:PersonRecord {id: item.record_id})
            SET n += item.props
            """

        def _get_property_query(self) -> str:
            """Generate the property import query."""
            upsert = self._merge_or_create()
            return f"""
            UNWIND $batch as item
            {upsert} (p:Property {{id: item.PROPERTY_ID}})
            SET p.address = item.Address
            SET p.accountNumber = item.`Account Number`
            SET p.propertyClass = item.`Property Class`
            SET p.source = item.DATA_SOURCE
            """

        def _get_property_query_falkordb(self) -> str:
            """FalkorDB: parameterized query with SET += for properties."""
            return """
            UNWIND $batch AS item
            MERGE (p:Property {id: item.property_id})
            SET p += item.props
            """

        def _get_ownership_relationship_query(self) -> str:
            """Generate the ownership relationship query."""
            upsert = self._merge_or_create()
            return f"""
            UNWIND $batch as item
            MATCH (person:PersonRecord {{employerId: item.`Account Number`}})
            MATCH (prop:Property {{accountNumber: item.`Account Number`}})
            {upsert} (person)-[:OWNS]->(prop)
            """

        def _get_ownership_relationship_query_falkordb(self) -> str:
            """FalkorDB: parameterized query for ownership relationships."""
            return """
            UNWIND $batch AS item
            MATCH (person:PersonRecord {employerId: item.account_number})
            MATCH (prop:Property {accountNumber: item.account_number})
            MERGE (person)-[:OWNS]->(prop)
            """

        # =====================================================================
        # Import Methods
        # =====================================================================
        
        def import_people_records(self, owners_file: str) -> int:
            """Import person records from owners CSV. Returns record count."""
            logging.info("Importing person records...")
            
            size = self.get_csv_size(owners_file)
            
            if self.backend == "falkordb":
                query = self._get_person_record_query_falkordb()
                self.batch_store(query, self._prepare_owner_rows_falkordb(owners_file), size=size)
            else:
                query = self._get_person_record_query()
                self.batch_store(query, self.get_owner_rows(owners_file), size=size)
            
            return size

        def import_properties(self, properties_file: str) -> int:
            """Import property records from properties CSV. Returns record count."""
            logging.info("Importing property records...")
            
            size = self.get_csv_size(properties_file)
            
            if self.backend == "falkordb":
                query = self._get_property_query_falkordb()
                self.batch_store(query, self._prepare_property_rows_falkordb(properties_file), size=size)
            else:
                query = self._get_property_query()
                self.batch_store(query, self.get_property_rows(properties_file), size=size)
            
            return size

        def import_ownership_relationships(self, owners_file: str) -> int:
            """Create ownership relationships. Returns record count."""
            logging.info("Creating ownership relationships...")
            
            size = self.get_csv_size(owners_file)
            
            if self.backend == "falkordb":
                query = self._get_ownership_relationship_query_falkordb()
                self.batch_store(query, self._prepare_ownership_rows_falkordb(owners_file), size=size)
            else:
                query = self._get_ownership_relationship_query()
                self.batch_store(query, self.get_owner_rows(owners_file), size=size)
            
            return size

        # =====================================================================
        # Main Entry Points (with Profiling)
        # =====================================================================
        
        def import_data(self, owners_file: str) -> None:
            """
            Main import method with timing profiling.
            
            Args:
                owners_file: Path to owners CSV file
            """
            # Get record count upfront for profiling
            record_count = self.get_csv_size(owners_file)
            
            # STEP 1: Switch to analytical mode (Memgraph)
            if self.backend == "memgraph":
                with self._track_step("Switch to ANALYTICAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_ANALYTICAL;")

            # STEP 2: Setup schema
            with self._track_step("Set constraints and indexes"):
                logging.info(f"Setting up schema for {self.backend}...")
                self.set_constraints()
            
            # STEP 3: Import person records
            with self._track_step("Import PersonRecords", record_count=record_count):
                self.import_people_records(owners_file)
            
            # STEP 4: Switch back to transactional mode (Memgraph)
            if self.backend == "memgraph":
                with self._track_step("Switch to TRANSACTIONAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_TRANSACTIONAL;")

            # Print timing summary
            self._print_timing_summary()

        def apply_updates(self) -> None:
            """Apply incremental updates (for updater pattern)."""
            logging.info("Applying updates...")
            # Implement update logic here
            pass

    return ChicagoPeopleImporter


# =============================================================================
# CLI Entry Points
# =============================================================================

if __name__ == '__main__':
    from util.cli_entry import run_backend_importer

    run_backend_importer(
        chi_people_importer_factory_profiled,
        description="Run Chicago People Importer (PROFILED) with selected backend.",
        file_help="Path to the Business Owners CSV file",
        default_base_path="./data/"
    )