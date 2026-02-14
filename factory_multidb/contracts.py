"""
Chicago Contracts Importer - Multi-Backend Version
Supports: Neo4j, Memgraph, FalkorDB, TuringDB
"""

import logging
from typing import Iterator, Dict, Any

from util.backend_adapter import get_adapter, BackendAdapter


def chi_contracts_importer_factory(base_importer_cls, backend: str):
    """
    Factory function that creates a ChicagoContractsImporter class
    configured for the specified backend.
    """
    
    adapter = get_adapter(backend)

    class ChicagoContractsImporter(base_importer_cls):
        """
        Importer for Chicago contracts data.
        Supports multiple graph database backends.
        """
        
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.adapter: BackendAdapter = adapter

        # =====================================================================
        # CSV Reading Utilities
        # =====================================================================
        
        @staticmethod
        def get_csv_size(contracts_file: str, encoding: str = "utf-8") -> int:
            """Count rows in contracts CSV."""
            return sum(1 for _ in ChicagoContractsImporter.get_rows(contracts_file))

        @staticmethod
        def get_rows(contracts_file: str) -> Iterator[Dict[str, Any]]:
            """Read and process contract records from CSV."""
            import pandas as pd
            import numpy as np
            
            contracts = pd.read_csv(contracts_file, low_memory=False)
            contracts['DATA_SOURCE'] = "CONTRACTS"
            contracts['RECORD_TYPE'] = "CONTRACT"
            
            if 'RECORD_ID' not in contracts:
                contracts.insert(0, 'RECORD_ID', range(0, len(contracts)))
            
            contracts.replace({np.nan: None}, inplace=True)
            
            for _, row in contracts.iterrows():
                yield row.to_dict()

        # =====================================================================
        # FalkorDB Data Preparation
        # =====================================================================

        @staticmethod
        def _prepare_contract_records_falkordb(contracts_file: str) -> Iterator[Dict[str, Any]]:
            """
            Prepare contract record rows for FalkorDB parameterized queries.
            Yields {record_id, props} dicts.
            """
            for row in ChicagoContractsImporter.get_rows(contracts_file):
                yield {
                    'record_id': row['RECORD_ID'],
                    'props': {
                        'name': row.get('Purchase Order Description'),
                        'amount': row.get('Award Amount'),
                        'startDate': row.get('Start Date'),
                        'endDate': row.get('End Date'),
                        'approvalDate': row.get('Approval Date'),
                        'pdfFile': row.get('Contract PDF'),
                        'vendorId': row.get('Vendor ID'),
                        'contractId': row.get('Purchase Order (Contract) Number'),
                        'specificationId': row.get('Specification Number'),
                        'source': row.get('DATA_SOURCE'),
                    },
                }

        @staticmethod
        def _prepare_vendors_orders_falkordb(contracts_file: str) -> Iterator[Dict[str, Any]]:
            """
            Prepare vendor/order rows for FalkorDB parameterized queries.
            Yields structured dicts for multi-entity MERGE with SET +=.
            """
            for row in ChicagoContractsImporter.get_rows(contracts_file):
                contract_number = row.get('Purchase Order (Contract) Number')
                vendor_id = row.get('Vendor ID')
                address = row.get('Address 1') or 'Unknown'
                
                yield {
                    'contract_id': contract_number,
                    'contract_props': {
                        'name': row.get('Purchase Order Description'),
                    },
                    'vendor_id': vendor_id,
                    'vendor_props': {
                        'name': row.get('Vendor Name'),
                        'source': row.get('DATA_SOURCE'),
                        'address': address,
                        'addressPostalCode': str(row.get('Zip', '')) if row.get('Zip') is not None else None,
                        'addressState': row.get('State'),
                        'addressCity': row.get('City'),
                    },
                    'address_id': address,
                    'address_props': {
                        'addressPostalCode': str(row.get('Zip', '')) if row.get('Zip') is not None else None,
                        'addressState': row.get('State'),
                        'addressCity': row.get('City'),
                    },
                    'procurement_type_id': row.get('Procurement Type') or 'Unknown',
                    'source': row.get('DATA_SOURCE'),
                }

        @staticmethod
        def _prepare_depts_types_falkordb(contracts_file: str) -> Iterator[Dict[str, Any]]:
            """
            Prepare department/contract type rows for FalkorDB parameterized queries.
            """
            for row in ChicagoContractsImporter.get_rows(contracts_file):
                yield {
                    'contract_id': row.get('Purchase Order (Contract) Number'),
                    'dept_id': row.get('Department') or 'Unknown',
                    'dept_props': {
                        'source': 'CONTRACTS',
                    },
                    'contract_type_id': row.get('Contract Type') or 'Unknown',
                }

        # =====================================================================
        # Schema Setup (Backend-Aware)
        # =====================================================================
        
        def set_constraints(self) -> None:
            """Create constraints and indexes using backend-appropriate syntax."""
            
            queries = [
                # ContractRecord
                self.adapter.unique_constraint("ContractRecord", "id", "contract_record_id"),
                self.adapter.index("ContractRecord", "contractId", "contract_record_contract_id"),
                
                # Contract
                self.adapter.unique_constraint("Contract", "id", "contract_id"),
                
                # ProcurementType
                self.adapter.unique_constraint("ProcurementType", "id", "procurement_type_id"),
                
                # Department
                self.adapter.unique_constraint("Department", "id", "department_id"),
                
                # ContractType
                self.adapter.unique_constraint("ContractType", "id", "contract_type_id"),
                
                # Organization (Vendor)
                self.adapter.unique_constraint("Organization", "id", "organization_id"),
                self.adapter.index("Organization", "name", "organization_name_idx"),
                
                # Address
                self.adapter.unique_constraint("Address", "id", "address_id"),
            ]
            
            # Add fulltext index if supported
            if self.adapter.supports_fulltext():
                queries.append(
                    self.adapter.fulltext_index("Organization", ["name"], "organization_name_fulltext")
                )
            
            # Memgraph needs explicit indexes for constraint properties
            if self.backend == "memgraph":
                queries.extend([
                    self.adapter.index("ContractRecord", "id", "contract_record_id_idx"),
                    self.adapter.index("Contract", "id", "contract_id_idx"),
                    self.adapter.index("ProcurementType", "id", "procurement_type_id_idx"),
                    self.adapter.index("Department", "id", "department_id_idx"),
                    self.adapter.index("ContractType", "id", "contract_type_id_idx"),
                    self.adapter.index("Organization", "id", "organization_id_idx"),
                    self.adapter.index("Address", "id", "address_id_idx"),
                ])
            
            self._execute_schema_queries(queries)

        def _execute_schema_queries(self, queries: list) -> None:
            """Execute schema modification queries based on backend type."""
            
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
                    
            elif self.backend in ("neo4j", "memgraph"):
                session_args = {}
                if self.backend == "neo4j":
                    session_args['database'] = getattr(self, '_database', None)
                with self._driver.session(**session_args) as session:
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
        
        def _get_contract_records_query(self) -> str:
            """Generate the contract records import query."""
            return """
            UNWIND $batch as item
            MERGE (n:ContractRecord {id: item.RECORD_ID})
            SET n.name = item.`Purchase Order Description`,
                n.amount = item.`Award Amount`,
                n.startDate = item.`Start Date`,
                n.endDate = item.`End Date`,
                n.approvalDate = item.`Approval Date`,
                n.pdfFile = item.`Contract PDF`,
                n.vendorId = item.`Vendor ID`,
                n.contractId = item.`Purchase Order (Contract) Number`,
                n.specificationId = item.`Specification Number`,
                n.source = item.DATA_SOURCE
            """

        def _get_contract_records_query_falkordb(self) -> str:
            """FalkorDB: parameterized query with SET += for contract records."""
            return """
            UNWIND $batch AS item
            MERGE (n:ContractRecord {id: item.record_id})
            SET n += item.props
            """

        def _get_vendors_and_orders_query(self) -> str:
            """Generate the vendors and orders merge query (simplified for non-APOC)."""
            return """
            UNWIND $batch AS item
            MERGE (n:ContractRecord {contractId: item.`Purchase Order (Contract) Number`})
            MERGE (m:Contract {id: item.`Purchase Order (Contract) Number`})
            SET m.name = coalesce(m.name, item.`Purchase Order Description`)
            
            MERGE (o:Organization {id: item.`Vendor ID`})
            SET o.name = coalesce(o.name, item.`Vendor Name`),
                o.source = item.DATA_SOURCE,
                o.address = coalesce(item.`Address 1`, ''),
                o.addressPostalCode = toString(item.Zip),
                o.addressState = item.State,
                o.addressCity = item.City
            
            MERGE (a:Address {id: coalesce(item.`Address 1`, 'Unknown')})
            SET a.addressPostalCode = toString(item.Zip),
                a.addressState = item.State,
                a.addressCity = item.City
            
            MERGE (t:ProcurementType {id: coalesce(item.`Procurement Type`, 'Unknown')})
            
            MERGE (n)-[:INCLUDED_IN_CONTRACT]->(m)
            MERGE (n)-[:HAS_VENDOR]->(o)
            MERGE (n)-[:HAS_PROCUREMENT_TYPE]->(t)
            MERGE (o)-[r:HAS_ADDRESS]->(a)
            SET r.source = item.DATA_SOURCE
            """

        def _get_vendors_and_orders_query_falkordb(self) -> str:
            """
            FalkorDB: parameterized query with SET += for vendors and orders.
            Uses pre-structured data with separate id/props for each entity.
            """
            return """
            UNWIND $batch AS item
            MERGE (n:ContractRecord {contractId: item.contract_id})
            MERGE (m:Contract {id: item.contract_id})
            SET m += item.contract_props
            
            MERGE (o:Organization {id: item.vendor_id})
            SET o += item.vendor_props
            
            MERGE (a:Address {id: item.address_id})
            SET a += item.address_props
            
            MERGE (t:ProcurementType {id: item.procurement_type_id})
            
            MERGE (n)-[:INCLUDED_IN_CONTRACT]->(m)
            MERGE (n)-[:HAS_VENDOR]->(o)
            MERGE (n)-[:HAS_PROCUREMENT_TYPE]->(t)
            MERGE (o)-[r:HAS_ADDRESS]->(a)
            SET r.source = item.source
            """

        def _get_departments_contract_types_query(self) -> str:
            """Generate the departments and contract types merge query."""
            return """
            UNWIND $batch as item
            MERGE (n:Contract {id: item.`Purchase Order (Contract) Number`})
            MERGE (m:Department {id: coalesce(item.Department, 'Unknown')})
            SET m.source = 'CONTRACTS'
            MERGE (o:ContractType {id: coalesce(item.`Contract Type`, 'Unknown')})
            MERGE (m)-[:ASSIGNS_CONTRACT]->(n)
            MERGE (n)-[:HAS_CONTRACT_TYPE]->(o)
            """

        def _get_departments_contract_types_query_falkordb(self) -> str:
            """FalkorDB: parameterized query for departments and contract types."""
            return """
            UNWIND $batch AS item
            MERGE (n:Contract {id: item.contract_id})
            MERGE (m:Department {id: item.dept_id})
            SET m += item.dept_props
            MERGE (o:ContractType {id: item.contract_type_id})
            MERGE (m)-[:ASSIGNS_CONTRACT]->(n)
            MERGE (n)-[:HAS_CONTRACT_TYPE]->(o)
            """

        # =====================================================================
        # Import Methods
        # =====================================================================
        
        def import_contract_records(self, contracts_file: str) -> None:
            """Import contract records from CSV."""
            logging.info("Importing contract records...")
            
            size = self.get_csv_size(contracts_file)
            
            if self.backend == "falkordb":
                query = self._get_contract_records_query_falkordb()
                self.batch_store(query, self._prepare_contract_records_falkordb(contracts_file), size=size)
            else:
                query = self._get_contract_records_query()
                self.batch_store(query, self.get_rows(contracts_file), size=size)

        def merge_vendors_and_orders(self, contracts_file: str) -> None:
            """Merge vendors and orders."""
            logging.info("Merging vendors and orders...")
            
            size = self.get_csv_size(contracts_file)
            
            if self.backend == "falkordb":
                query = self._get_vendors_and_orders_query_falkordb()
                self.batch_store(query, self._prepare_vendors_orders_falkordb(contracts_file), size=size)
            else:
                query = self._get_vendors_and_orders_query()
                self.batch_store(query, self.get_rows(contracts_file), size=size)

        def merge_departments_contract_types(self, contracts_file: str) -> None:
            """Merge departments and contract types."""
            logging.info("Merging departments and contract types...")
            
            size = self.get_csv_size(contracts_file)
            
            if self.backend == "falkordb":
                query = self._get_departments_contract_types_query_falkordb()
                self.batch_store(query, self._prepare_depts_types_falkordb(contracts_file), size=size)
            else:
                query = self._get_departments_contract_types_query()
                self.batch_store(query, self.get_rows(contracts_file), size=size)

        # =====================================================================
        # Main Entry Point
        # =====================================================================
        
        def import_data(self, contracts_file: str) -> None:
            """
            Main import method.
            
            Args:
                contracts_file: Path to contracts CSV file
            """
            import os
            from profilers.timing_profiler import TimingProfiler
            
            # Initialize profiler
            self._profiler = TimingProfiler(self.backend, "ChicagoContractsImporter")
            self._track_step = self._profiler.track_step
            self._print_timing_summary = self._profiler.print_summary
            
            # Get CSV size for metrics
            csv_size = self.get_csv_size(contracts_file)
            
            # Memgraph: Switch to analytical mode
            if self.backend == "memgraph":
                with self._track_step("Switch to ANALYTICAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_ANALYTICAL;")
            
            # Step 1: Set constraints and indexes
            with self._track_step("Set constraints and indexes"):
                logging.info("Setting up schema...")
                self.set_constraints()
            
            # Step 2: Import contract records
            with self._track_step("Import ContractRecords", record_count=csv_size):
                self.import_contract_records(contracts_file)
            
            # Step 3: Merge vendors and orders
            with self._track_step("Merge Vendors and Orders", record_count=csv_size):
                self.merge_vendors_and_orders(contracts_file)
            
            # Step 4: Merge departments and contract types
            with self._track_step("Merge Departments and ContractTypes", record_count=csv_size):
                self.merge_departments_contract_types(contracts_file)
            
            # Memgraph: Switch back
            if self.backend == "memgraph":
                with self._track_step("Switch to TRANSACTIONAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_TRANSACTIONAL;")
            
            # Print summary
            self._print_timing_summary()
            
            logging.info("Contract import completed successfully!")

    return ChicagoContractsImporter


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == '__main__':
    from util.cli_entry import run_backend_importer

    run_backend_importer(
        chi_contracts_importer_factory,
        description="Run Chicago Contracts Importer with selected backend.",
        file_help="Path to the Contracts CSV file",
        default_base_path="./data/"
    )