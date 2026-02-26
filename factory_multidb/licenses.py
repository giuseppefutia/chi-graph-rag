"""
Chicago Licenses Importer - Multi-Backend Version

File: factory_multidb/licenses.py

Supports: Neo4j, Memgraph, TuringDB, FalkorDB

Creates: LicenseRecord, LicenseType, Organization, Address nodes
         and HAS_LICENSE_TYPE, HAS_ADDRESS, ORG_HAS_LICENSE, WORKS_FOR_ORG relationships.

Note: import_organization and connect_org_to_license use APOC functions on Neo4j
(apoc.coll.toSet, apoc.text.capitalize, reduce). On other backends, the list
accumulation and shortest-name logic are handled in Python during row preparation.

Usage:
    python -m factory_multidb.licenses --backend memgraph --file licenses.csv
    python -m factory_multidb.licenses --backend falkordb --file licenses.csv
"""

import logging
from typing import Iterator, Dict, Any

from util.backend_adapter import get_adapter, BackendAdapter
from profilers.timing_profiler import TimingProfilerMixin


def chi_licenses_importer_factory(base_importer_cls, backend: str):
    """
    Factory function that creates a ChicagoLicensesImporter class
    configured for the specified backend.

    Args:
        base_importer_cls: The base importer class for the backend
        backend: Backend identifier ('neo4j', 'memgraph', 'turingdb', 'falkordb')

    Returns:
        ChicagoLicensesImporter class configured for the backend with timing profiling
    """

    adapter = get_adapter(backend)

    class ChicagoLicensesImporter(TimingProfilerMixin, base_importer_cls):
        """
        Profiled importer for Chicago business license data.
        Supports multiple graph database backends.
        """

        def __init__(self):
            super().__init__()
            self.backend = backend
            self.adapter: BackendAdapter = adapter

            # Initialize timing profiler
            self._init_timing_profiler("ChicagoLicensesImporter")

        # =====================================================================
        # CSV Reading Utilities
        # =====================================================================

        @staticmethod
        def get_csv_size(licenses_file: str, encoding: str = "utf-8") -> int:
            """Count rows in licenses CSV."""
            return sum(1 for _ in ChicagoLicensesImporter.get_rows(licenses_file))

        @staticmethod
        def get_rows(licenses_file: str) -> Iterator[Dict[str, Any]]:
            """Read and process license records from CSV."""
            import pandas as pd
            import numpy as np

            licenses = pd.read_csv(licenses_file, low_memory=False)
            licenses['DATA_SOURCE'] = "LICENSES"
            licenses['RECORD_TYPE'] = "LICENSE"

            if 'RECORD_ID' not in licenses:
                licenses.insert(0, 'RECORD_ID', range(1_000_000, 1_000_000 + len(licenses)))

            licenses.replace({np.nan: None}, inplace=True)

            for _, row in licenses.iterrows():
                yield row.to_dict()

        # =====================================================================
        # FalkorDB Data Preparation
        # =====================================================================

        @staticmethod
        def _prepare_license_records_falkordb(licenses_file: str) -> Iterator[Dict[str, Any]]:
            """Prepare license record rows for FalkorDB parameterized queries."""
            for row in ChicagoLicensesImporter.get_rows(licenses_file):
                yield {
                    'record_id': row['RECORD_ID'],
                    'props': {
                        'license_id': row.get('LICENSE ID'),
                        'name': row.get('LEGAL NAME') or row.get('DOING BUSINESS AS NAME'),
                        'businessName': row.get('DOING BUSINESS AS NAME') or '-',
                        'businessId': row.get('ACCOUNT NUMBER'),
                        'address': row.get('ADDRESS'),
                        'addressPostalCode': row.get('ZIP CODE'),
                        'addressState': row.get('STATE'),
                        'addressCity': row.get('CITY'),
                        'source': row.get('DATA_SOURCE'),
                        'amount': row.get('Award Amount'),
                        'date': row.get('Approval Date'),
                        'startDate': row.get('LICENSE TERM START DATE'),
                        'endDate': row.get('LICENSE TERM EXPIRATION DATE'),
                        'status': row.get('LICENSE STATUS'),
                        'code': row.get('LICENSE CODE'),
                        'number': row.get('LICENSE NUMBER'),
                        'siteNumber': row.get('SITE NUMBER'),
                        'latitude': row.get('LATITUDE'),
                        'longitude': row.get('LONGITUDE'),
                    },
                }

        @staticmethod
        def _prepare_license_type_falkordb(licenses_file: str) -> Iterator[Dict[str, Any]]:
            """Prepare license type rows for FalkorDB parameterized queries."""
            for row in ChicagoLicensesImporter.get_rows(licenses_file):
                code = row.get('LICENSE CODE')
                if code is not None:
                    yield {
                        'type_id': code,
                        'props': {
                            'description': row.get('LICENSE DESCRIPTION'),
                        },
                    }

        @staticmethod
        def _prepare_license_to_type_falkordb(licenses_file: str) -> Iterator[Dict[str, Any]]:
            """Prepare license-to-type relationship rows for FalkorDB."""
            for row in ChicagoLicensesImporter.get_rows(licenses_file):
                yield {
                    'type_id': row.get('LICENSE CODE'),
                    'record_id': row['RECORD_ID'],
                }

        @staticmethod
        def _prepare_organization_falkordb(licenses_file: str) -> Iterator[Dict[str, Any]]:
            """
            Prepare organization rows for FalkorDB parameterized queries.

            Note: The Neo4j version accumulates names/addresses into lists using
            apoc.coll.toSet. FalkorDB doesn't support APOC, so we SET the simple
            scalar properties. The last-write-wins for name/address, which is
            acceptable since connect_org_to_license sets the canonical name later.
            """
            for row in ChicagoLicensesImporter.get_rows(licenses_file):
                address = row.get('ADDRESS') or 'Unknown'
                zip_code = row.get('ZIP CODE')

                yield {
                    'org_id': row.get('ACCOUNT NUMBER'),
                    'org_props': {
                        'name': row.get('LEGAL NAME') or row.get('DOING BUSINESS AS NAME'),
                        'source': row.get('DATA_SOURCE'),
                        'address': address,
                        'addressPostalCode': str(zip_code) if zip_code is not None else None,
                        'addressState': row.get('STATE'),
                        'addressCity': row.get('CITY'),
                    },
                    'address_id': address,
                    'address_props': {
                        'addressPostalCode': str(zip_code) if zip_code is not None else None,
                        'addressState': row.get('STATE'),
                        'addressCity': row.get('CITY'),
                        'latitude': row.get('LATITUDE'),
                        'longitude': row.get('LONGITUDE'),
                    },
                    'source': row.get('DATA_SOURCE'),
                }

        @staticmethod
        def _prepare_org_to_license_falkordb(licenses_file: str) -> Iterator[Dict[str, Any]]:
            """Prepare org-to-license relationship rows for FalkorDB."""
            for row in ChicagoLicensesImporter.get_rows(licenses_file):
                yield {
                    'org_id': row.get('ACCOUNT NUMBER'),
                    'record_id': row['RECORD_ID'],
                }

        @staticmethod
        def _prepare_people_to_org_falkordb(licenses_file: str) -> Iterator[Dict[str, Any]]:
            """Prepare people-to-org relationship rows for FalkorDB."""
            for row in ChicagoLicensesImporter.get_rows(licenses_file):
                yield {
                    'account_number': row.get('ACCOUNT NUMBER'),
                }

        # =====================================================================
        # Constraints and Indexes (Backend-Aware)
        # =====================================================================

        def set_constraints(self) -> None:
            """Create constraints and indexes using backend-appropriate syntax."""

            queries = [
                # LicenseRecord
                self.adapter.unique_constraint("LicenseRecord", "id", "license_record_id"),

                # LicenseType
                self.adapter.unique_constraint("LicenseType", "id", "license_type_id"),

                # Organization
                self.adapter.unique_constraint("Organization", "id", "organization_id"),
                self.adapter.index("Organization", "componentId", "organization_component_id"),

                # OrganizationGroup
                self.adapter.index("OrganizationGroup", "clusterId", "organization_group_cluster_id"),

                # Address
                self.adapter.unique_constraint("Address", "id", "address_id"),
            ]

            # Add fulltext index if supported
            if self.adapter.supports_fulltext():
                queries.append(
                    self.adapter.fulltext_index("Organization", ["name"], "organization_name")
                )

            # Memgraph: constraints don't create indexes, so add them explicitly
            if self.backend == "memgraph":
                queries.extend([
                    self.adapter.index("LicenseRecord", "id"),
                    self.adapter.index("LicenseType", "id"),
                    self.adapter.index("Organization", "id"),
                    self.adapter.index("Address", "id"),
                ])

            self._execute_schema_queries(queries)

        def _execute_schema_queries(self, queries: list) -> None:
            """Execute schema modification queries based on backend type."""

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

        # ----- License Records -----

        def _get_license_records_query(self) -> str:
            """Generate the license records import query (Neo4j / Memgraph / TuringDB)."""
            upsert = self._merge_or_create()
            return f"""
            UNWIND $batch as item
            {upsert} (n:LicenseRecord {{id: item.RECORD_ID}})
            SET n.license_id = item.`LICENSE ID`,
                n.name = coalesce(item.`LEGAL NAME`, item.`DOING BUSINESS AS NAME`),
                n.businessName = coalesce(item.`DOING BUSINESS AS NAME`, '-'),
                n.businessId = item.`ACCOUNT NUMBER`,
                n.address = item.ADDRESS,
                n.addressPostalCode = item.`ZIP CODE`,
                n.addressState = item.STATE,
                n.addressCity = item.CITY,
                n.source = item.DATA_SOURCE,
                n.amount = item.`Award Amount`,
                n.date = item.`Approval Date`,
                n.startDate = item.`LICENSE TERM START DATE`,
                n.endDate = item.`LICENSE TERM EXPIRATION DATE`,
                n.status = item.`LICENSE STATUS`,
                n.code = item.`LICENSE CODE`,
                n.number = item.`LICENSE NUMBER`,
                n.siteNumber = item.`SITE NUMBER`,
                n.latitude = item.LATITUDE,
                n.longitude = item.LONGITUDE
            """

        def _get_license_records_query_falkordb(self) -> str:
            """FalkorDB: parameterized query with SET += for license records."""
            return """
            UNWIND $batch AS item
            MERGE (n:LicenseRecord {id: item.record_id})
            SET n += item.props
            """

        # ----- License Types -----

        def _get_license_type_query(self) -> str:
            """Generate the license type import query."""
            upsert = self._merge_or_create()
            return f"""
            UNWIND $batch as item
            {upsert} (n:LicenseType {{id: item.`LICENSE CODE`}})
            SET n.description = item.`LICENSE DESCRIPTION`
            """

        def _get_license_type_query_falkordb(self) -> str:
            """FalkorDB: parameterized query with SET += for license types."""
            return """
            UNWIND $batch AS item
            MERGE (n:LicenseType {id: item.type_id})
            SET n += item.props
            """

        # ----- License → Type Relationship -----

        def _get_license_to_type_query(self) -> str:
            """Generate the license-to-type relationship query."""
            upsert = self._merge_or_create()
            return f"""
            UNWIND $batch as item
            {upsert} (n:LicenseType {{id: item.`LICENSE CODE`}})
            {upsert} (m:LicenseRecord {{id: item.RECORD_ID}})
            {upsert} (m)-[:HAS_LICENSE_TYPE]->(n)
            """

        def _get_license_to_type_query_falkordb(self) -> str:
            """FalkorDB: parameterized query for license-to-type relationships."""
            return """
            UNWIND $batch AS item
            MERGE (n:LicenseType {id: item.type_id})
            MERGE (m:LicenseRecord {id: item.record_id})
            MERGE (m)-[:HAS_LICENSE_TYPE]->(n)
            """

        # ----- Organizations + Addresses -----

        def _get_organization_query(self) -> str:
            """
            Generate the organization import query.

            Neo4j (APOC): Accumulates names/addresses into unique lists using
            apoc.coll.toSet. This preserves all known names and addresses.

            Memgraph / TuringDB: Uses simple SET (last-write-wins for scalar
            properties). The canonical name is set later by connect_org_to_license.
            """
            if self.adapter.supports_apoc():
                # Neo4j with APOC — list accumulation
                return """
                UNWIND $batch as item
                MERGE (o:Organization {id: item.`ACCOUNT NUMBER`})
                SET o.names = apoc.coll.toSet(coalesce(o.names, []) + coalesce(item.`LEGAL NAME`, item.`DOING BUSINESS AS NAME`, [])),
                    o.otherNames = apoc.coll.toSet(coalesce(o.otherNames, []) + coalesce(item.`DOING BUSINESS AS NAME`, [])),
                    o.source = item.DATA_SOURCE,
                    o.addresses = apoc.coll.toSet(coalesce(o.addresses, []) + coalesce(item.ADDRESS, [])),
                    o.addressPostalCodes = apoc.coll.toSet(coalesce(o.addressPostalCodes, []) + coalesce(toString(item.`ZIP CODE`), [])),
                    o.addressStates = apoc.coll.toSet(coalesce(o.addressStates, []) + coalesce(item.STATE, [])),
                    o.addressCities = apoc.coll.toSet(coalesce(o.addressCities, []) + coalesce(item.CITY, []))
                MERGE (a:Address {id: item.ADDRESS})
                SET a.addressPostalCode = toString(item.`ZIP CODE`),
                    a.addressState = item.STATE,
                    a.addressCity = item.CITY,
                    a.latitude = item.LATITUDE,
                    a.longitude = item.LONGITUDE
                MERGE (o)-[r:HAS_ADDRESS]->(a)
                SET r.source = item.DATA_SOURCE
                """
            else:
                # Memgraph / TuringDB — simple SET, no list accumulation
                upsert = self._merge_or_create()
                return f"""
                UNWIND $batch as item
                {upsert} (o:Organization {{id: item.`ACCOUNT NUMBER`}})
                SET o.name = coalesce(item.`LEGAL NAME`, item.`DOING BUSINESS AS NAME`),
                    o.source = item.DATA_SOURCE,
                    o.address = coalesce(item.ADDRESS, ''),
                    o.addressPostalCode = toString(item.`ZIP CODE`),
                    o.addressState = item.STATE,
                    o.addressCity = item.CITY

                {upsert} (a:Address {{id: coalesce(item.ADDRESS, 'Unknown')}})
                SET a.addressPostalCode = toString(item.`ZIP CODE`),
                    a.addressState = item.STATE,
                    a.addressCity = item.CITY,
                    a.latitude = item.LATITUDE,
                    a.longitude = item.LONGITUDE

                {upsert} (o)-[r:HAS_ADDRESS]->(a)
                SET r.source = item.DATA_SOURCE
                """

        def _get_organization_query_falkordb(self) -> str:
            """FalkorDB: parameterized query with SET += for organizations."""
            return """
            UNWIND $batch AS item
            MERGE (o:Organization {id: item.org_id})
            SET o += item.org_props
            MERGE (a:Address {id: item.address_id})
            SET a += item.address_props
            MERGE (o)-[r:HAS_ADDRESS]->(a)
            SET r.source = item.source
            """

        # ----- Organization → License Relationship -----

        def _get_org_to_license_query(self) -> str:
            """
            Generate the org-to-license relationship query.

            Neo4j (APOC): Sets o.name to the shortest name using reduce() and
            apoc.text.capitalize. Other backends skip this (name already set
            in import_organization).
            """
            if self.adapter.supports_apoc():
                return """
                UNWIND $batch as item
                MERGE (n:Organization {id: item.`ACCOUNT NUMBER`})
                SET n.name = trim(apoc.text.capitalize(reduce(shortest = head(n.names), name IN n.names | CASE WHEN size(name) < size(shortest) THEN name ELSE shortest END)))
                MERGE (m:LicenseRecord {id: item.RECORD_ID})
                MERGE (n)-[:ORG_HAS_LICENSE]->(m)
                """
            else:
                # Memgraph / TuringDB — name already set, just create relationship
                upsert = self._merge_or_create()
                return f"""
                UNWIND $batch as item
                {upsert} (n:Organization {{id: item.`ACCOUNT NUMBER`}})
                {upsert} (m:LicenseRecord {{id: item.RECORD_ID}})
                {upsert} (n)-[:ORG_HAS_LICENSE]->(m)
                """

        def _get_org_to_license_query_falkordb(self) -> str:
            """FalkorDB: parameterized query for org-to-license relationships."""
            return """
            UNWIND $batch AS item
            MERGE (n:Organization {id: item.org_id})
            MERGE (m:LicenseRecord {id: item.record_id})
            MERGE (n)-[:ORG_HAS_LICENSE]->(m)
            """

        # ----- People → Organization Relationship -----

        def _get_people_to_org_query(self) -> str:
            """Generate the people-to-org relationship query."""
            upsert = self._merge_or_create()
            return f"""
            UNWIND $batch as item
            {upsert} (n:Organization {{id: item.`ACCOUNT NUMBER`}})
            WITH n, item
            MATCH (m:PersonRecord {{employerId: item.`ACCOUNT NUMBER`}})-[:RECORD_RESOLVED_TO]->(p:Person)
            {upsert} (p)-[r:WORKS_FOR_ORG]->(n)
            SET r.roles = p.titles
            """

        def _get_people_to_org_query_falkordb(self) -> str:
            """FalkorDB: parameterized query for people-to-org relationships."""
            return """
            UNWIND $batch AS item
            MERGE (n:Organization {id: item.account_number})
            WITH n, item
            MATCH (m:PersonRecord {employerId: item.account_number})-[:RECORD_RESOLVED_TO]->(p:Person)
            MERGE (p)-[r:WORKS_FOR_ORG]->(n)
            SET r.roles = p.titles
            """

        # =====================================================================
        # Import Methods
        # =====================================================================

        def import_license_records(self, licenses_file: str) -> None:
            """Import license records from CSV."""
            logging.info("Importing license records...")

            size = self.get_csv_size(licenses_file)

            if self.backend == "falkordb":
                query = self._get_license_records_query_falkordb()
                self.batch_store(query, self._prepare_license_records_falkordb(licenses_file), size=size)
            else:
                query = self._get_license_records_query()
                self.batch_store(query, self.get_rows(licenses_file), size=size)

        def import_license_type(self, licenses_file: str) -> None:
            """Import license types from CSV."""
            logging.info("Merging license types...")

            size = self.get_csv_size(licenses_file)

            if self.backend == "falkordb":
                query = self._get_license_type_query_falkordb()
                self.batch_store(query, self._prepare_license_type_falkordb(licenses_file), size=size)
            else:
                query = self._get_license_type_query()
                self.batch_store(query, self.get_rows(licenses_file), size=size)

        def connect_license_to_type(self, licenses_file: str) -> None:
            """Create license-to-type relationships."""
            logging.info("Connecting licenses to types...")

            size = self.get_csv_size(licenses_file)

            if self.backend == "falkordb":
                query = self._get_license_to_type_query_falkordb()
                self.batch_store(query, self._prepare_license_to_type_falkordb(licenses_file), size=size)
            else:
                query = self._get_license_to_type_query()
                self.batch_store(query, self.get_rows(licenses_file), size=size)

        def import_organization(self, licenses_file: str) -> None:
            """Import organizations and addresses from CSV."""
            logging.info("Importing organizations...")

            size = self.get_csv_size(licenses_file)

            if self.backend == "falkordb":
                query = self._get_organization_query_falkordb()
                self.batch_store(query, self._prepare_organization_falkordb(licenses_file), size=size)
            else:
                query = self._get_organization_query()
                self.batch_store(query, self.get_rows(licenses_file), size=size)

        def connect_org_to_license(self, licenses_file: str) -> None:
            """Create org-to-license relationships."""
            logging.info("Connecting organizations to licenses...")

            size = self.get_csv_size(licenses_file)

            if self.backend == "falkordb":
                query = self._get_org_to_license_query_falkordb()
                self.batch_store(query, self._prepare_org_to_license_falkordb(licenses_file), size=size)
            else:
                query = self._get_org_to_license_query()
                self.batch_store(query, self.get_rows(licenses_file), size=size)

        def connect_people_to_org(self, licenses_file: str) -> None:
            """Create people-to-org relationships."""
            logging.info("Connecting people to organizations...")

            size = self.get_csv_size(licenses_file)

            if self.backend == "falkordb":
                query = self._get_people_to_org_query_falkordb()
                self.batch_store(query, self._prepare_people_to_org_falkordb(licenses_file), size=size)
            else:
                query = self._get_people_to_org_query()
                self.batch_store(query, self.get_rows(licenses_file), size=size)

        # =====================================================================
        # Main Entry Point (with Profiling)
        # =====================================================================

        def import_data(self, license_file: str) -> None:
            """
            Main import method with timing profiling.

            Args:
                license_file: Path to business licenses CSV file
            """
            csv_size = self.get_csv_size(license_file)

            # Memgraph: Switch to analytical mode
            if self.backend == "memgraph":
                with self._track_step("Switch to ANALYTICAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_ANALYTICAL;")

            # Step 1: Schema
            with self._track_step("Set constraints and indexes"):
                logging.info(f"Setting up schema for {self.backend}...")
                self.set_constraints()

            # Step 2: License records
            with self._track_step("Import LicenseRecords", record_count=csv_size):
                self.import_license_records(license_file)

            # Step 3: License types
            with self._track_step("Import LicenseTypes", record_count=csv_size):
                self.import_license_type(license_file)

            # Step 4: License → Type relationships
            with self._track_step("Connect Licenses to Types", record_count=csv_size):
                self.connect_license_to_type(license_file)

            # Step 5: Organizations + Addresses
            with self._track_step("Import Organizations + Addresses", record_count=csv_size):
                self.import_organization(license_file)

            # Step 6: Org → License relationships
            with self._track_step("Connect Orgs to Licenses", record_count=csv_size):
                self.connect_org_to_license(license_file)

            # Step 7: People → Org relationships
            with self._track_step("Connect People to Orgs", record_count=csv_size):
                self.connect_people_to_org(license_file)

            # Memgraph: Switch back
            if self.backend == "memgraph":
                with self._track_step("Switch to TRANSACTIONAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_TRANSACTIONAL;")

            # Print timing summary
            self._print_timing_summary()

            logging.info("License import completed successfully!")

        def apply_updates(self) -> None:
            """Apply incremental updates (for updater pattern)."""
            logging.info("Applying updates...")
            pass

    return ChicagoLicensesImporter


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == '__main__':
    from util.cli_entry import run_backend_importer

    run_backend_importer(
        chi_licenses_importer_factory,
        description="Run Chicago Licenses Importer with selected backend.",
        file_help="Path to the Business Licenses CSV file",
        default_base_path="./data/"
    )