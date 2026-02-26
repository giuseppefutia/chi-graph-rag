"""
Chicago Employees Importer - Multi-DB Profiled Version

File: factory_multidb/employees.py

Tracks import timing across all supported backends:
- Neo4j
- Memgraph  
- TuringDB
- FalkorDB

Usage:
    python -m factory_multidb.employees --backend memgraph --file employees.csv
"""

import logging
from typing import Iterator, Dict, Any

from util.backend_adapter import get_adapter, BackendAdapter
from profilers.timing_profiler import TimingProfilerMixin


def chi_employees_importer_factory(base_importer_cls, backend: str):
    """
    Factory function that creates a ChicagoEmployeesImporter class
    configured for the specified backend.
    
    Args:
        base_importer_cls: The base importer class for the backend
        backend: Backend identifier ('neo4j', 'memgraph', 'turingdb', 'falkordb')
    
    Returns:
        ChicagoEmployeesImporter class configured for the backend with timing profiling
    """
    
    adapter = get_adapter(backend)

    class ChicagoEmployeesImporter(TimingProfilerMixin, base_importer_cls):
        """
        Profiled importer for Chicago employee data.
        Creates PersonRecord nodes, Department nodes, and WORKS_FOR_DEPARTMENT relationships.
        """
        
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.adapter: BackendAdapter = adapter
            # batch_size inherited from base class, overridden by CLI if provided
            
            # Initialize timing profiler
            self._init_timing_profiler("ChicagoEmployeesImporter")

        # =====================================================================
        # CSV Reading Utilities
        # =====================================================================
        
        @staticmethod
        def get_csv_size(file_path: str, encoding: str = "utf-8") -> int:
            """Count rows in a CSV file."""
            return sum(1 for _ in ChicagoEmployeesImporter.get_rows(file_path))

        @staticmethod
        def get_rows(employees_file: str) -> Iterator[Dict[str, Any]]:
            """Read and process employee records from CSV."""
            import numpy as np
            import pandas as pd
            
            employees = pd.read_csv(employees_file, low_memory=False)
            employees['DATA_SOURCE'] = "EMPLOYEES"
            employees['RECORD_TYPE'] = "PERSON"
            
            if 'RECORD_ID' not in employees:
                employees.insert(0, 'RECORD_ID', range(4_000_000, 4_000_000 + len(employees)))

            def split_name(name):
                """Parse 'Last, First Middle' format into components."""
                parts = name.split(',')
                last = parts[0].strip()
                rest = parts[1].strip().split(' ') if len(parts) > 1 else []
                first = rest[0] if len(rest) > 0 else None
                middle = rest[1] if len(rest) > 1 else None
                return pd.Series([first, middle, last])

            employees[['Owner First Name', 'Owner Middle Initial', 'Owner Last Name']] = \
                employees['Name'].apply(split_name)
            employees.replace({np.nan: None}, inplace=True)
            
            for _, row in employees.iterrows():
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
        def _prepare_employee_rows_falkordb(employees_file: str) -> Iterator[Dict[str, Any]]:
            """
            Prepare employee rows for FalkorDB parameterized queries.
            Yields {record_id, record_props, dept_id, dept_props, rel_props} dicts.
            """
            for row in ChicagoEmployeesImporter.get_rows(employees_file):
                yield {
                    'record_id': row['RECORD_ID'],
                    'record_props': {
                        'firstName': row.get('Owner First Name'),
                        'lastName': row.get('Owner Last Name'),
                        'middleName': row.get('Owner Middle Initial'),
                        'fullName': ChicagoEmployeesImporter._build_full_name(row),
                        'source': row.get('DATA_SOURCE'),
                        'title': row.get('Job Titles'),
                    },
                    'dept_id': row.get('Department'),
                    'dept_props': {
                        'source': row.get('DATA_SOURCE'),
                    },
                    'rel_props': {
                        'employmentType': row.get('Full or Part-Time'),
                        'salaryType': row.get('Salary or Hourly'),
                        'typicalHours': row.get('Typical Hours'),
                        'annualSalary': row.get('Annual Salary'),
                        'hourlyRate': row.get('Hourly Rate'),
                    },
                }

        # =====================================================================
        # Constraints and Indexes (Backend-Aware)
        # =====================================================================
        
        def set_constraints(self) -> None:
            """Create constraints and indexes using backend-appropriate syntax."""
            
            queries = [
                self.adapter.unique_constraint("Person", "clusterId", "person_id"),
                self.adapter.unique_constraint("PersonRecord", "id", "person_record_id"),
                self.adapter.unique_constraint("Department", "id", "department_id"),
                self.adapter.index("PersonRecord", "componentId", "person_record_component_id"),
                self.adapter.index("PersonRecord", "employerId", "person_record_employer_id"),
            ]
            
            # Memgraph: constraints don't create indexes, so add them explicitly
            if self.backend == "memgraph":
                queries.extend([
                    self.adapter.index("Person", "clusterId"),
                    self.adapter.index("PersonRecord", "id"),
                    self.adapter.index("Department", "id"),
                ])
            
            # Add fulltext index if supported
            if self.adapter.supports_fulltext():
                queries.append(
                    self.adapter.fulltext_index("PersonRecord", ["fullName"], "person_record_fullName")
                )
            
            self._execute_schema_queries(queries)

        def _execute_schema_queries(self, queries: list) -> None:
            """Execute schema modification queries based on backend type."""
            
            # Filter out empty queries (e.g., TuringDB returns "" for unsupported ops)
            queries = [q for q in queries if q and q.strip()]
            
            if not queries:
                logging.info("No schema queries to execute for this backend.")
                return

            if self.backend == "turingdb":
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
                with self._driver.session(database=getattr(self, '_database', None)) as session:
                    for query in queries:
                        try:
                            session.run(query)
                        except Exception as e:
                            logging.warning(f"Schema query failed (may already exist): {e}")

            elif self.backend == "memgraph":
                with self._driver.session() as session:
                    for query in queries:
                        try:
                            session.run(query)
                        except Exception as e:
                            logging.warning(f"Schema query failed (may already exist): {e}")
                            
            elif self.backend == "falkordb":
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

        def _get_employee_record_query(self) -> str:
            """
            Generate the employee record import query.
            Creates PersonRecord, Department, and WORKS_FOR_DEPARTMENT relationship.
            """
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
                SET n.title = item.`Job Titles`

                {upsert} (d:Department {{id: item.Department}})
                SET d.source = item.DATA_SOURCE

                {upsert} (n)-[r:WORKS_FOR_DEPARTMENT]->(d)
                SET r.employmentType = item.`Full or Part-Time`
                SET r.salaryType = item.`Salary or Hourly`
                SET r.typicalHours = item.`Typical Hours`
                SET r.annualSalary = item.`Annual Salary`
                SET r.hourlyRate = item.`Hourly Rate`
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
                SET n.title = item.`Job Titles`

                {upsert} (d:Department {{id: item.Department}})
                SET d.source = item.DATA_SOURCE

                {upsert} (n)-[r:WORKS_FOR_DEPARTMENT]->(d)
                SET r.employmentType = item.`Full or Part-Time`
                SET r.salaryType = item.`Salary or Hourly`
                SET r.typicalHours = item.`Typical Hours`
                SET r.annualSalary = item.`Annual Salary`
                SET r.hourlyRate = item.`Hourly Rate`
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
                SET n.title = item.`Job Titles`

                {upsert} (d:Department {{id: item.Department}})
                SET d.source = item.DATA_SOURCE

                {upsert} (n)-[r:WORKS_FOR_DEPARTMENT]->(d)
                SET r.employmentType = item.`Full or Part-Time`
                SET r.salaryType = item.`Salary or Hourly`
                SET r.typicalHours = item.`Typical Hours`
                SET r.annualSalary = item.`Annual Salary`
                SET r.hourlyRate = item.`Hourly Rate`
                """

        def _get_employee_record_query_falkordb(self) -> str:
            """
            FalkorDB: parameterized query with SET += for employee records.
            Creates PersonRecord, Department, and WORKS_FOR_DEPARTMENT in one pass.
            """
            return """
            UNWIND $batch AS item
            MERGE (n:PersonRecord {id: item.record_id})
            SET n += item.record_props
            MERGE (d:Department {id: item.dept_id})
            SET d += item.dept_props
            MERGE (n)-[r:WORKS_FOR_DEPARTMENT]->(d)
            SET r += item.rel_props
            """

        # =====================================================================
        # Import Methods
        # =====================================================================
        
        def import_employee_records(self, employees_file: str) -> int:
            """Import employee records from CSV. Returns record count."""
            logging.info("Importing employee records...")
            
            size = self.get_csv_size(employees_file)
            
            if self.backend == "falkordb":
                query = self._get_employee_record_query_falkordb()
                self.batch_store(query, self._prepare_employee_rows_falkordb(employees_file), size=size)
            else:
                query = self._get_employee_record_query()
                self.batch_store(query, self.get_rows(employees_file), size=size)
            
            return size

        # =====================================================================
        # Main Entry Point (with Profiling)
        # =====================================================================
        
        def import_data(self, employees_file: str) -> None:
            """
            Main import method with timing profiling.
            
            Args:
                employees_file: Path to employees CSV file
            """
            # Get record count upfront for profiling
            record_count = self.get_csv_size(employees_file)
            
            # STEP 1: Switch to analytical mode (Memgraph)
            if self.backend == "memgraph":
                with self._track_step("Switch to ANALYTICAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_ANALYTICAL;")

            # STEP 2: Setup schema
            with self._track_step("Set constraints and indexes"):
                logging.info(f"Setting up schema for {self.backend}...")
                self.set_constraints()
            
            # STEP 3: Import employee records
            with self._track_step("Import PersonRecords + Departments", record_count=record_count):
                self.import_employee_records(employees_file)
            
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
            pass

    return ChicagoEmployeesImporter


# =============================================================================
# CLI Entry Points
# =============================================================================

if __name__ == '__main__':
    from util.cli_entry import run_backend_importer

    run_backend_importer(
        chi_employees_importer_factory,
        description="Run Chicago Employees Importer with selected backend.",
        file_help="Path to the Employees CSV file",
        default_base_path="./data/"
    )