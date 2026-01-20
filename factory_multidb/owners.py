import logging
from typing import Iterator, Dict, Any

from util.backend_adapter import get_adapter, BackendAdapter


def chi_people_importer_factory(base_importer_cls, backend: str):
    """
    Factory function that creates a ChicagoPeopleImporter class
    configured for the specified backend.
    
    Args:
        base_importer_cls: The base importer class for the backend
        backend: Backend identifier ('neo4j', 'memgraph', 'turingdb', 'falkordb')
    
    Returns:
        ChicagoPeopleImporter class configured for the backend
    """
    
    adapter = get_adapter(backend)

    class ChicagoPeopleImporter(base_importer_cls):
        """
        Importer for Chicago business owner data.
        Supports multiple CSV files and all graph database backends.
        """
        
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.adapter: BackendAdapter = adapter

        # =====================================================================
        # CSV Reading Utilities
        # =====================================================================
        
        @staticmethod
        def get_csv_size(file_path: str, encoding: str = "utf-8") -> int:
            """Count rows in a CSV file."""
            return sum(1 for _ in ChicagoPeopleImporter._read_csv(file_path))

        @staticmethod
        def _read_csv(file_path: str) -> Iterator[Dict[str, Any]]:
            """
            Read a CSV file and yield rows as dictionaries.
            Handles NaN values and adds metadata.
            """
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
                    
            elif self.backend in ("neo4j", "memgraph"):
                # Bolt-based backends
                with self._driver.session(database=getattr(self, '_database', None)) as session:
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
        
        def _get_person_record_query(self) -> str:
            """
            Generate the person record import query.
            Uses backend adapter for text processing functions.
            """
            
            if self.adapter.supports_apoc():
                # Neo4j with APOC
                return """
                UNWIND $batch as item
                MERGE (n:PersonRecord {id: item.RECORD_ID})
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
            else:
                # Fallback for other backends (no APOC)
                return """
                UNWIND $batch as item
                MERGE (n:PersonRecord {id: item.RECORD_ID})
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

        def _get_property_query(self) -> str:
            """Generate the property import query."""
            return """
            UNWIND $batch as item
            MERGE (p:Property {id: item.PROPERTY_ID})
            SET p.address = item.Address
            SET p.accountNumber = item.`Account Number`
            SET p.propertyClass = item.`Property Class`
            SET p.source = item.DATA_SOURCE
            """

        def _get_ownership_relationship_query(self) -> str:
            """Generate the ownership relationship query."""
            return """
            UNWIND $batch as item
            MATCH (person:PersonRecord {employerId: item.`Account Number`})
            MATCH (prop:Property {accountNumber: item.`Account Number`})
            MERGE (person)-[:OWNS]->(prop)
            """

        # =====================================================================
        # Import Methods
        # =====================================================================
        
        def import_people_records(self, owners_file: str) -> None:
            """Import person records from owners CSV."""
            logging.info("Importing person records...")
            
            query = self._get_person_record_query()
            size = self.get_csv_size(owners_file)
            
            self.batch_store(query, self.get_owner_rows(owners_file), size=size)

        def import_properties(self, properties_file: str) -> None:
            """Import property records from properties CSV."""
            logging.info("Importing property records...")
            
            query = self._get_property_query()
            size = self.get_csv_size(properties_file)
            
            self.batch_store(query, self.get_property_rows(properties_file), size=size)

        def import_ownership_relationships(self, owners_file: str) -> None:
            """Create ownership relationships between people and properties."""
            logging.info("Creating ownership relationships...")
            
            query = self._get_ownership_relationship_query()
            size = self.get_csv_size(owners_file)
            
            self.batch_store(query, self.get_owner_rows(owners_file), size=size)

        # =====================================================================
        # Main Entry Points
        # =====================================================================
        
        def import_data(self, owners_file: str) -> None:
            """
            Main import method.
            
            Args:
                owners_file: Path to owners CSV file
            """
            # Setup schema
            logging.info(f"Setting up schema for {self.backend}...")
            self.set_constraints()
            
            # Import owners/people
            self.import_people_records(owners_file)
            
            logging.info("Import completed successfully!")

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
        chi_people_importer_factory,
        description="Run Chicago People Importer with selected backend.",
        file_help="Path to the Business Owners CSV file",
        default_base_path="./data/"
    )