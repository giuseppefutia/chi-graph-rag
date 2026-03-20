"""
Senzing -> Neo4j Demo

Demonstrates the full pipeline described in the paper:
1. Feed daily person records to Senzing API (entity resolution)
2. Export resolved entities from Senzing
3. Load resolved entities into Neo4j as a knowledge graph
4. Evaluate quality against ground truth

This creates a visual graph in Neo4j where you can see:
- PersonRecord nodes (raw records)
- SenzingEntity nodes (resolved entities)
- RESOLVED_BY_SENZING edges (record -> entity)
- Match information (MATCH_KEY) on each relationship

Usage:
    docker run -d --name senzing-grpc -p 8261:8261 senzing/serve-grpc

    python3 -m mlops_evaluation.senzing_demo \
        --person-data data/synthetic/synthetic_person_records.csv \
        --org-data data/synthetic/synthetic_org_records.csv \
        --person-gt data/synthetic/person_ground_truth.json \
        --max-records 400 \
        --neo4j-database senzing
"""

import argparse
import json
import logging
import time
from typing import Any, Dict, List, Optional

import pandas as pd
from neo4j import GraphDatabase

from mlops_evaluation.senzing_pipeline import SenzingPipeline
from mlops_evaluation.evaluation_metrics import EntityResolutionEvaluator
from senzing import SzEngineFlags

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


class SenzingNeo4jDemo:
    """Demo: Senzing entity resolution -> Neo4j knowledge graph."""

    def __init__(
        self,
        grpc_target: str = "localhost:8261",
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "password",
        neo4j_database: str = "senzing",
    ):
        self.grpc_target = grpc_target
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.neo4j_database = neo4j_database

        self.pipeline: Optional[SenzingPipeline] = None
        self.neo4j_driver = None

    def connect(self):
        """Connect to Senzing and Neo4j."""
        # Senzing
        self.pipeline = SenzingPipeline(grpc_target=self.grpc_target)
        self.pipeline.connect()
        self.pipeline.setup_data_sources(["CHICAGO_PEOPLE"])

        # Neo4j
        self.neo4j_driver = GraphDatabase.driver(
            self.neo4j_uri, auth=(self.neo4j_user, self.neo4j_password)
        )
        with self.neo4j_driver.session(database=self.neo4j_database) as session:
            result = session.run("RETURN 1 AS n")
            result.single()
        logger.info(f"Connected to Neo4j at {self.neo4j_uri}/{self.neo4j_database}")

    def clear_senzing_data(self):
        """Clear previous Senzing entity data from Neo4j."""
        with self.neo4j_driver.session(database=self.neo4j_database) as session:
            session.run(
                "MATCH (n) WHERE n:SenzingEntity OR n:SenzingRecord "
                "DETACH DELETE n"
            )
        logger.info("Cleared previous Senzing data from Neo4j")

    def run_demo(
        self,
        person_data_path: str,
        org_data_path: str,
        person_gt_path: str,
        max_records: int = 400,
        num_days: int = 30,
    ):
        """Run the full demo pipeline."""
        logger.info("=" * 60)
        logger.info("SENZING -> NEO4J DEMO")
        logger.info("=" * 60)

        # Load data
        persons = pd.read_csv(person_data_path)
        orgs = pd.read_csv(org_data_path)
        org_names = orgs.set_index("RECORD_ID")["ORG_NAME"].to_dict()

        # Sample if needed
        if max_records and max_records < len(persons):
            total = len(persons)
            frac = max_records / total
            persons = persons.groupby("BATCH_DAY", group_keys=False).apply(
                lambda g: g.sample(frac=min(frac, 1.0), random_state=42),
            )
            if len(persons) > max_records:
                persons = persons.head(max_records)
            persons = persons.sort_values(["BATCH_DAY", "RECORD_ID"]).reset_index(
                drop=True
            )
            logger.info(f"Sampled {len(persons)} records across {persons.BATCH_DAY.nunique()} days")

        # Setup evaluator
        evaluator = EntityResolutionEvaluator(person_gt_path)
        gt_clusters = evaluator.ground_truth_clusters
        all_record_ids = set(persons.RECORD_ID)

        # Clear previous Neo4j data
        self.clear_senzing_data()

        # Process day by day
        days = sorted(persons.BATCH_DAY.unique())
        days = [d for d in days if d < num_days]

        for day in days:
            day_records = persons[persons.BATCH_DAY == day]

            # --- STEP 1: Feed records to Senzing ---
            t0 = time.time()
            add_result = self.pipeline.process_person_day(day_records, org_names)
            t_add = time.time() - t0

            # --- STEP 2: Export resolved entities from Senzing ---
            t0 = time.time()
            entities = self._export_entities_with_details()
            t_export = time.time() - t0

            # --- STEP 3: Load into Neo4j ---
            t0 = time.time()
            arrived_ids = set(persons[persons.BATCH_DAY <= day].RECORD_ID)
            self._load_to_neo4j(entities, persons, arrived_ids, day)
            t_load = time.time() - t0

            # --- STEP 4: Evaluate ---
            predicted = {}
            for eid, info in entities.items():
                rids = [r for r in info["record_ids"] if r in arrived_ids]
                if rids:
                    predicted[eid] = rids

            arrived_for_eval = set(persons[persons.BATCH_DAY <= day].RECORD_ID) & all_record_ids
            metrics = self._evaluate(predicted, gt_clusters, arrived_for_eval)

            logger.info(
                f"Day {day:2d}: +{add_result['records_processed']:3d} recs -> "
                f"Senzing ({t_add:.2f}s) -> {len(predicted)} entities -> "
                f"Neo4j ({t_load:.2f}s) | "
                f"F1={metrics['f1']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f}"
            )

        # Final summary
        self._print_neo4j_summary()
        logger.info("=" * 60)
        logger.info("Demo complete. Open Neo4j Browser to explore the graph.")
        logger.info(f"  Neo4j Browser: http://localhost:7474")
        logger.info(f"  Database: {self.neo4j_database}")
        logger.info("  Try these Cypher queries:")
        logger.info("    // All resolved entities with multiple records (merges)")
        logger.info("    MATCH (r:SenzingRecord)-[rel:RESOLVED_BY_SENZING]->(e:SenzingEntity)")
        logger.info("    WITH e, collect(r) AS records WHERE size(records) > 1")
        logger.info("    RETURN e, records LIMIT 20")
        logger.info("")
        logger.info("    // Show match keys (why Senzing merged)")
        logger.info("    MATCH (r:SenzingRecord)-[rel:RESOLVED_BY_SENZING]->(e:SenzingEntity)")
        logger.info("    WHERE rel.matchKey IS NOT NULL AND rel.matchKey <> ''")
        logger.info("    RETURN r.fullName, rel.matchKey, e.entityId LIMIT 20")
        logger.info("=" * 60)

    def _export_entities_with_details(self) -> Dict[str, Dict]:
        """Export entities with match details from Senzing."""
        flags = SzEngineFlags.SZ_EXPORT_DEFAULT_FLAGS
        entities = {}

        for row_json in self.pipeline.engine.export_json_entity_report_iterator(flags):
            entity = json.loads(row_json)
            eid = str(entity["RESOLVED_ENTITY"]["ENTITY_ID"])
            records = entity["RESOLVED_ENTITY"]["RECORDS"]

            record_details = []
            for r in records:
                if r["DATA_SOURCE"] == "CHICAGO_PEOPLE":
                    record_details.append({
                        "record_id": r["RECORD_ID"],
                        "match_key": r.get("MATCH_KEY", ""),
                        "errule_code": r.get("ERRULE_CODE", ""),
                    })

            if record_details:
                entities[f"SZ_{eid}"] = {
                    "entity_id": eid,
                    "record_ids": [r["record_id"] for r in record_details],
                    "record_details": record_details,
                }

        return entities

    def _load_to_neo4j(
        self,
        entities: Dict[str, Dict],
        persons: pd.DataFrame,
        arrived_ids: set,
        day: int,
    ):
        """Load Senzing-resolved entities into Neo4j."""
        persons_lookup = persons.set_index("RECORD_ID").to_dict("index")

        with self.neo4j_driver.session(database=self.neo4j_database) as session:
            # Clear previous Senzing entities (rebuild each day for clean state)
            session.run(
                "MATCH (n) WHERE n:SenzingEntity OR n:SenzingRecord "
                "DETACH DELETE n"
            )

            # Create indices (idempotent)
            session.run(
                "CREATE INDEX senzing_record_id IF NOT EXISTS "
                "FOR (n:SenzingRecord) ON (n.recordId)"
            )
            session.run(
                "CREATE INDEX senzing_entity_id IF NOT EXISTS "
                "FOR (n:SenzingEntity) ON (n.entityId)"
            )

            # Batch create records and entities
            for eid, info in entities.items():
                rids_in_scope = [r for r in info["record_ids"] if r in arrived_ids]
                if not rids_in_scope:
                    continue

                # Create entity node
                canonical_name = ""
                all_names = []
                for rid in rids_in_scope:
                    rec = persons_lookup.get(rid, {})
                    name = rec.get("FULL_NAME", "")
                    if pd.notna(name) and name:
                        all_names.append(str(name))
                if all_names:
                    canonical_name = min(all_names, key=len)

                session.run(
                    "MERGE (e:SenzingEntity {entityId: $eid}) "
                    "SET e.canonicalName = $name, "
                    "    e.recordCount = $count, "
                    "    e.lastUpdatedDay = $day",
                    eid=eid,
                    name=canonical_name,
                    count=len(rids_in_scope),
                    day=day,
                )

                # Create record nodes and link to entity
                for detail in info["record_details"]:
                    rid = detail["record_id"]
                    if rid not in arrived_ids:
                        continue
                    rec = persons_lookup.get(rid, {})
                    full_name = str(rec.get("FULL_NAME", "")) if pd.notna(rec.get("FULL_NAME")) else ""
                    first = str(rec.get("FIRST_NAME", "")) if pd.notna(rec.get("FIRST_NAME")) else ""
                    last = str(rec.get("LAST_NAME", "")) if pd.notna(rec.get("LAST_NAME")) else ""
                    employer_id = str(rec.get("EMPLOYER_ID", "")) if pd.notna(rec.get("EMPLOYER_ID")) else ""
                    source = str(rec.get("DATA_SOURCE", "")) if pd.notna(rec.get("DATA_SOURCE")) else ""
                    batch_day = int(rec.get("BATCH_DAY", 0))

                    session.run(
                        "MERGE (r:SenzingRecord {recordId: $rid}) "
                        "SET r.fullName = $fullName, "
                        "    r.firstName = $first, "
                        "    r.lastName = $last, "
                        "    r.employerId = $empId, "
                        "    r.dataSource = $source, "
                        "    r.batchDay = $batchDay "
                        "WITH r "
                        "MATCH (e:SenzingEntity {entityId: $eid}) "
                        "MERGE (r)-[rel:RESOLVED_BY_SENZING]->(e) "
                        "SET rel.matchKey = $matchKey, "
                        "    rel.erruleCode = $errule",
                        rid=rid,
                        fullName=full_name,
                        first=first,
                        last=last,
                        empId=employer_id,
                        source=source,
                        batchDay=batch_day,
                        eid=eid,
                        matchKey=detail["match_key"],
                        errule=detail["errule_code"],
                    )

    def _evaluate(self, predicted, gt_clusters, arrived_ids):
        """Compute P/R/F1."""
        expected_pairs = set()
        for entity_id, record_ids in gt_clusters.items():
            arrived = [r for r in record_ids if r in arrived_ids]
            for i, r1 in enumerate(arrived):
                for r2 in arrived[i + 1:]:
                    expected_pairs.add(tuple(sorted([r1, r2])))

        predicted_pairs = set()
        for rids in predicted.values():
            for i, r1 in enumerate(rids):
                for r2 in rids[i + 1:]:
                    predicted_pairs.add(tuple(sorted([r1, r2])))

        tp = len(expected_pairs & predicted_pairs)
        fp = len(predicted_pairs - expected_pairs)
        fn = len(expected_pairs - predicted_pairs)

        p = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    def _print_neo4j_summary(self):
        """Print a summary of what's in Neo4j."""
        with self.neo4j_driver.session(database=self.neo4j_database) as session:
            records = session.run(
                "MATCH (r:SenzingRecord) RETURN count(r) AS n"
            ).single()["n"]
            entities = session.run(
                "MATCH (e:SenzingEntity) RETURN count(e) AS n"
            ).single()["n"]
            merged = session.run(
                "MATCH (r:SenzingRecord)-[:RESOLVED_BY_SENZING]->(e:SenzingEntity) "
                "WITH e, count(r) AS cnt WHERE cnt > 1 "
                "RETURN count(e) AS n"
            ).single()["n"]
            edges = session.run(
                "MATCH ()-[r:RESOLVED_BY_SENZING]->() RETURN count(r) AS n"
            ).single()["n"]

        logger.info(f"\n  Neo4j Summary:")
        logger.info(f"    SenzingRecord nodes:  {records}")
        logger.info(f"    SenzingEntity nodes:  {entities}")
        logger.info(f"    RESOLVED_BY_SENZING:  {edges}")
        logger.info(f"    Merged entities (>1 record): {merged}")

    def close(self):
        if self.pipeline:
            self.pipeline.close()
        if self.neo4j_driver:
            self.neo4j_driver.close()


def main():
    parser = argparse.ArgumentParser(description="Senzing -> Neo4j Demo")
    parser.add_argument("--person-data", default="data/synthetic/synthetic_person_records.csv")
    parser.add_argument("--org-data", default="data/synthetic/synthetic_org_records.csv")
    parser.add_argument("--person-gt", default="data/synthetic/person_ground_truth.json")
    parser.add_argument("--max-records", type=int, default=400)
    parser.add_argument("--num-days", type=int, default=30)
    parser.add_argument("--grpc-target", default="localhost:8261")
    parser.add_argument("--neo4j-uri", default="bolt://localhost:7687")
    parser.add_argument("--neo4j-user", default="neo4j")
    parser.add_argument("--neo4j-password", default="password")
    parser.add_argument("--neo4j-database", default="senzing")

    args = parser.parse_args()

    demo = SenzingNeo4jDemo(
        grpc_target=args.grpc_target,
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
        neo4j_database=args.neo4j_database,
    )
    demo.connect()

    try:
        demo.run_demo(
            person_data_path=args.person_data,
            org_data_path=args.org_data,
            person_gt_path=args.person_gt,
            max_records=args.max_records,
            num_days=args.num_days,
        )
    finally:
        demo.close()


if __name__ == "__main__":
    main()
