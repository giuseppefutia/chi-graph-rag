"""
Senzing Entity Resolution Pipeline

Wrapper around the Senzing gRPC API for entity resolution experiments.
Requires a running Senzing gRPC server (Docker container).

Usage:
    docker run -d --name senzing-grpc -p 8261:8261 senzing/serve-grpc

    pipeline = SenzingPipeline(grpc_target="localhost:8261")
    pipeline.setup_data_sources(["CHICAGO_PEOPLE", "CHICAGO_ORGS"])
    pipeline.add_person_record(record_id, first, last, middle, employer_name)
    entities = pipeline.get_all_resolved_entities()
    pipeline.close()
"""

import grpc
import json
import logging
import time
from typing import Dict, List, Optional, Any

import pandas as pd

from senzing import SzEngineFlags

logger = logging.getLogger(__name__)


class SenzingPipeline:
    """Senzing-based entity resolution via gRPC."""

    def __init__(self, grpc_target: str = "localhost:8261"):
        self.grpc_target = grpc_target
        self.channel = None
        self.factory = None
        self.engine = None
        self._connected = False
        self._data_sources_registered = set()

    def connect(self):
        """Establish gRPC connection and get engine handle."""
        from senzing_grpc import SzAbstractFactoryGrpc

        self.channel = grpc.insecure_channel(self.grpc_target)
        self.factory = SzAbstractFactoryGrpc(grpc_channel=self.channel)

        # Verify connection
        product = self.factory.create_product()
        version_info = json.loads(product.get_version())
        logger.info(f"Connected to Senzing {version_info['VERSION']}")

        self.engine = self.factory.create_engine()
        self._connected = True

    def setup_data_sources(self, source_names: List[str]):
        """Register data sources in Senzing config."""
        if not self._connected:
            self.connect()

        cm = self.factory.create_configmanager()
        sz_config = cm.create_config_from_template()

        for name in source_names:
            if name not in self._data_sources_registered:
                sz_config.register_data_source(name)
                self._data_sources_registered.add(name)
                logger.info(f"Registered data source: {name}")

        config_def = sz_config.export()
        config_id = cm.register_config(config_def, f"Added {', '.join(source_names)}")
        cm.set_default_config_id(config_id)

        diag = self.factory.create_diagnostic()
        diag.reinitialize(config_id)
        logger.info(f"Config {config_id} active with {len(source_names)} data sources")

    def add_person_record(
        self,
        record_id: str,
        first_name: Optional[str] = None,
        last_name: Optional[str] = None,
        middle_name: Optional[str] = None,
        full_name: Optional[str] = None,
        employer_name: Optional[str] = None,
        title: Optional[str] = None,
        department: Optional[str] = None,
        data_source: str = "CHICAGO_PEOPLE",
    ) -> Optional[str]:
        """Add a person record to Senzing for resolution.

        Uses first/last name when available, falls back to full_name.
        Returns the 'with_info' JSON string if available, else None.
        """
        record = {"RECORD_TYPE": "PERSON"}

        if first_name and last_name:
            record["PRIMARY_NAME_FIRST"] = first_name
            record["PRIMARY_NAME_LAST"] = last_name
        elif full_name:
            record["NAME_FULL"] = full_name
        elif first_name:
            record["PRIMARY_NAME_FIRST"] = first_name
        elif last_name:
            record["PRIMARY_NAME_LAST"] = last_name
        else:
            logger.warning(f"Record {record_id} has no name fields, skipping")
            return None

        if middle_name:
            record["PRIMARY_NAME_MIDDLE"] = middle_name
        if employer_name:
            record["EMPLOYER_NAME"] = employer_name
        if title:
            record["TITLE"] = title
        if department:
            record["DEPARTMENT"] = department

        record_json = json.dumps(record)
        try:
            info = self.engine.add_record(data_source, record_id, record_json)
            return info
        except Exception as e:
            logger.error(f"Failed to add record {record_id}: {e}")
            raise

    def add_org_record(
        self,
        record_id: str,
        org_name: str,
        dba_name: Optional[str] = None,
        address: Optional[str] = None,
        data_source: str = "CHICAGO_ORGS",
    ) -> Optional[str]:
        """Add an organization record to Senzing."""
        record = {
            "RECORD_TYPE": "ORGANIZATION",
            "NAME_ORG": org_name,
        }
        if dba_name:
            record["NAME_ORG_2"] = dba_name
        if address:
            record["ADDR_LINE1"] = address

        record_json = json.dumps(record)
        try:
            info = self.engine.add_record(data_source, record_id, record_json)
            return info
        except Exception as e:
            logger.error(f"Failed to add org record {record_id}: {e}")
            raise

    def process_person_day(
        self,
        records_df: pd.DataFrame,
        org_names_lookup: Dict[str, str],
        dept_lookup: Optional[Dict[str, str]] = None,
        data_source: str = "CHICAGO_PEOPLE",
    ) -> Dict[str, Any]:
        """Process a day's worth of person records.

        Args:
            records_df: DataFrame with RECORD_ID, FIRST_NAME, LAST_NAME,
                        MIDDLE_NAME, EMPLOYER_ID, TITLE columns.
            org_names_lookup: Dict mapping org RECORD_ID to org name.
            dept_lookup: Optional dict mapping RECORD_ID to department name.
            data_source: Senzing data source name.

        Returns:
            Dict with 'records_processed', 'duration_sec'.
        """
        start = time.time()
        count = 0

        for _, row in records_df.iterrows():
            employer_name = None
            if pd.notna(row.get("EMPLOYER_ID")):
                employer_name = org_names_lookup.get(row["EMPLOYER_ID"])

            first = row.get("FIRST_NAME")
            first = first if pd.notna(first) else None
            last = row.get("LAST_NAME")
            last = last if pd.notna(last) else None
            middle = row.get("MIDDLE_NAME")
            middle = middle if pd.notna(middle) else None
            full = row.get("FULL_NAME")
            full = full if pd.notna(full) else None
            title = row.get("TITLE")
            title = title if pd.notna(title) else None
            department = None
            if dept_lookup:
                department = dept_lookup.get(row["RECORD_ID"])

            result = self.add_person_record(
                record_id=row["RECORD_ID"],
                first_name=first,
                last_name=last,
                middle_name=middle,
                full_name=full,
                employer_name=employer_name,
                title=title,
                department=department,
                data_source=data_source,
            )
            if result is not None:
                count += 1

        duration = time.time() - start
        logger.info(f"Processed {count} person records in {duration:.2f}s")
        return {"records_processed": count, "duration_sec": duration}

    def process_org_day(
        self,
        records_df: pd.DataFrame,
        data_source: str = "CHICAGO_ORGS",
    ) -> Dict[str, Any]:
        """Process a day's worth of org records."""
        start = time.time()
        count = 0

        for _, row in records_df.iterrows():
            dba = row.get("DBA_NAME")
            dba = dba if pd.notna(dba) else None
            addr = row.get("ADDRESS")
            addr = addr if pd.notna(addr) else None

            self.add_org_record(
                record_id=row["RECORD_ID"],
                org_name=row["ORG_NAME"],
                dba_name=dba,
                address=addr,
                data_source=data_source,
            )
            count += 1

        duration = time.time() - start
        logger.info(f"Processed {count} org records in {duration:.2f}s")
        return {"records_processed": count, "duration_sec": duration}

    def get_all_resolved_entities(
        self,
        data_source: Optional[str] = None,
        entity_type: str = "person",
    ) -> Dict[str, List[str]]:
        """Export all resolved entities as cluster_id -> [record_ids].

        This format is compatible with EntityResolutionEvaluator.evaluate_clusters().
        """
        flags = SzEngineFlags.SZ_EXPORT_DEFAULT_FLAGS
        entities = {}

        for row_json in self.engine.export_json_entity_report_iterator(flags):
            entity = json.loads(row_json)
            entity_id = str(entity["RESOLVED_ENTITY"]["ENTITY_ID"])

            records = entity["RESOLVED_ENTITY"]["RECORDS"]
            if data_source:
                record_ids = [
                    r["RECORD_ID"]
                    for r in records
                    if r["DATA_SOURCE"] == data_source
                ]
            else:
                record_ids = [r["RECORD_ID"] for r in records]

            if record_ids:
                entities[f"SZ_{entity_id}"] = record_ids

        logger.info(
            f"Exported {len(entities)} resolved {entity_type} entities"
        )
        return entities

    def get_entity_for_record(
        self, data_source: str, record_id: str
    ) -> Dict[str, Any]:
        """Get the resolved entity that a specific record belongs to."""
        result = self.engine.get_entity_by_record_id(
            data_source, record_id, SzEngineFlags.SZ_ENTITY_DEFAULT_FLAGS
        )
        return json.loads(result)

    def get_entity_count(self) -> int:
        """Get total number of resolved entities."""
        try:
            stats = json.loads(self.engine.get_stats())
            return stats.get("workload", {}).get("resolvedEntities", 0)
        except Exception:
            return -1

    def purge_repository(self):
        """Delete all records from the Senzing repository (fresh start)."""
        diag = self.factory.create_diagnostic()
        diag.purge_repository()
        logger.info("Purged Senzing repository")

    def close(self):
        """Clean up resources."""
        if self.channel:
            self.channel.close()
        self._connected = False
        logger.info("Senzing pipeline closed")
