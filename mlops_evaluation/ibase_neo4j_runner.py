"""
I-BASE Neo4j: Naive Incremental Baseline on Neo4j with Cypher.

Uses the SAME similarity infrastructure as our real system:
- Full-text index with fuzzy tokens (~0.65)
- apoc.text.sorensenDiceSimilarity
- Employer-aware thresholding (same employer: 0.60, null: threshold, different: block)

But WITHOUT:
- Community detection (Louvain/WCC via GDS)
- Rebuild or global re-clustering
- Re-evaluation of past decisions

Clustering is done via Cypher-based connected components (transitive closure
of IS_SIMILAR_TO edges), which is the simplest possible approach without GDS.

Usage:
    python3 -m mlops_evaluation.ibase_neo4j_runner \
        --person-data data/synthetic/synthetic_person_records.csv \
        --person-gt data/synthetic/person_ground_truth.json \
        --output-dir results/ibase \
        --experiment-name IBASE-NEO4J-1 \
        --threshold 0.90 \
        --num-days 30
"""

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from neo4j import GraphDatabase

from mlops_evaluation.evaluation_metrics import EntityResolutionEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
# Suppress Neo4j deprecation warnings
logging.getLogger('neo4j.notifications').setLevel(logging.ERROR)
logging.getLogger('neo4j').setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

SAME_EMPLOYER_THRESHOLD = 0.60


# ---------------------------------------------------------------------------
# Report dataclasses (same structure as original for compatibility)
# ---------------------------------------------------------------------------

@dataclass
class IBaseDayResult:
    day: int = 0
    timestamp: str = ""
    records_added: int = 0
    records_merged: int = 0
    records_singleton: int = 0
    total_records: int = 0
    clusters: int = 0
    singleton_clusters: int = 0
    multi_record_clusters: int = 0
    similarity_edges: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    expected_pairs: int = 0
    predicted_pairs: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    duration_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IBaseExperimentReport:
    experiment_name: str = ""
    strategy: str = "ibase_neo4j_incremental"
    threshold: float = 0.90
    same_employer_threshold: float = SAME_EMPLOYER_THRESHOLD
    start_time: str = ""
    end_time: str = ""
    total_duration_sec: float = 0.0
    num_days: int = 0
    total_person_records: int = 0

    person_final_precision: float = 0.0
    person_final_recall: float = 0.0
    person_final_f1: float = 0.0
    person_auc_f1: float = 0.0
    person_clusters: int = 0

    daily_results: List[IBaseDayResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "strategy": self.strategy,
            "threshold": self.threshold,
            "same_employer_threshold": self.same_employer_threshold,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "summary": {
                "total_duration_sec": round(self.total_duration_sec, 2),
                "total_person_records": self.total_person_records,
                "days_processed": self.num_days,
            },
            "person_quality": {
                "precision": self.person_final_precision,
                "recall": self.person_final_recall,
                "f1": self.person_final_f1,
                "auc_f1": self.person_auc_f1,
                "clusters": self.person_clusters,
            },
            "daily_results": [r.to_dict() for r in self.daily_results],
            "config": {
                "strategy": self.strategy,
                "threshold": self.threshold,
                "same_employer_threshold": self.same_employer_threshold,
                "clustering": "greedy_1_best_match (no GDS, no transitive closure)",
                "similarity": "full-text index + fuzzy tokens (~0.65) + apoc.text.sorensenDiceSimilarity",
                "employer_aware": True,
                "rebuild": False,
            },
        }


# ---------------------------------------------------------------------------
# Neo4j I-BASE Pipeline
# ---------------------------------------------------------------------------

class IBaseNeo4jPipeline:
    """Naive incremental ER on Neo4j: same similarity as our system, no GDS."""

    def __init__(self, driver, database: str, threshold: float = 0.90):
        self.driver = driver
        self.database = database
        self.threshold = threshold
        self.same_employer_threshold = SAME_EMPLOYER_THRESHOLD

    def setup_indices(self):
        """Create constraints and indices."""
        queries = [
            "CREATE CONSTRAINT person_record_id IF NOT EXISTS FOR (node:PersonRecord) REQUIRE node.id IS UNIQUE",
            "CREATE CONSTRAINT person_id IF NOT EXISTS FOR (node:Person) REQUIRE node.clusterId IS UNIQUE",
            "CREATE INDEX person_record_employer_id IF NOT EXISTS FOR (node:PersonRecord) ON (node.employerId)",
            "CREATE FULLTEXT INDEX person_record_fullName IF NOT EXISTS FOR (node:PersonRecord) ON EACH [node.fullName]",
        ]
        with self.driver.session(database=self.database) as session:
            for q in queries:
                try:
                    session.run(q)
                except Exception as e:
                    logger.warning(f"Index/constraint warning: {e}")
        logger.info("Indices and constraints created")

    def clear_database(self):
        """Remove all nodes and relationships."""
        with self.driver.session(database=self.database) as session:
            session.run("MATCH (n) DETACH DELETE n")
        logger.info("Database cleared")

    def import_day_records(self, day_records: pd.DataFrame) -> int:
        """Import PersonRecord nodes for one day's batch."""
        records = []
        for _, row in day_records.iterrows():
            rec = {
                "RECORD_ID": str(row["RECORD_ID"]),
                "FIRST_NAME": str(row.get("FIRST_NAME", "")) if pd.notna(row.get("FIRST_NAME")) else None,
                "LAST_NAME": str(row.get("LAST_NAME", "")) if pd.notna(row.get("LAST_NAME")) else None,
                "MIDDLE_NAME": str(row.get("MIDDLE_NAME", "")) if pd.notna(row.get("MIDDLE_NAME")) else None,
                "FULL_NAME": str(row.get("FULL_NAME", "")) if pd.notna(row.get("FULL_NAME")) else None,
                "DATA_SOURCE": str(row.get("DATA_SOURCE", "SYNTHETIC")) if pd.notna(row.get("DATA_SOURCE")) else "SYNTHETIC",
                "EMPLOYER_ID": str(row.get("EMPLOYER_ID", "")) if pd.notna(row.get("EMPLOYER_ID")) else None,
                "TITLE": str(row.get("TITLE", "")) if pd.notna(row.get("TITLE")) else None,
                "TRUE_ENTITY_ID": str(row.get("TRUE_ENTITY_ID", "")) if pd.notna(row.get("TRUE_ENTITY_ID")) else None,
            }
            # Clean up empty strings to None
            if rec["FULL_NAME"] in ("", "nan"):
                rec["FULL_NAME"] = None
            if rec["EMPLOYER_ID"] in ("", "nan"):
                rec["EMPLOYER_ID"] = None
            records.append(rec)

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
            n.trueEntityId = item.TRUE_ENTITY_ID,
            n:NewRecord
        """
        with self.driver.session(database=self.database) as session:
            session.run(query, {"batch": records})

        return len(records)

    def compute_similarity_for_new(self) -> int:
        """Compute similarity edges for new records against ALL existing records.

        Uses the exact same query as our system:
        - Full-text index with fuzzy tokens (~0.65)
        - apoc.text.sorensenDiceSimilarity
        - Employer-aware thresholding
        """
        query = """
        MATCH (p:NewRecord)
        WHERE p.fullName IS NOT NULL AND p.fullName <> ''
        WITH p, p.fullName as name
        WITH p, name, [x IN split(name, ' ') WHERE trim(x) <> '' | trim(x) + '~0.65'] as words
        WHERE size(words) > 0
        CALL db.index.fulltext.queryNodes('person_record_fullName', apoc.text.join(words, ' AND '))
        YIELD node
        WHERE node <> p
        WITH p, node, apoc.text.sorensenDiceSimilarity(name, node.fullName) as simil,
             COALESCE(p.resolvedEmployerGroup, p.employerId) as emp1,
             COALESCE(node.resolvedEmployerGroup, node.employerId) as emp2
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
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(query, {
                "threshold": self.threshold,
                "same_employer_threshold": self.same_employer_threshold,
            }).single()
            count = result["created"] if result else 0
        return count

    def resolve_employer_groups(self):
        """Cascading resolution: map employerId to OrganizationGroup clusterId.

        Only runs if Organization nodes exist (they do in the full pipeline).
        For I-BASE this handles the case where orgs have been imported.
        """
        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH (pr:PersonRecord)
                WHERE pr.employerId IS NOT NULL AND pr.resolvedEmployerGroup IS NULL
                MATCH (o:Organization)
                WHERE o.id = pr.employerId OR o.trueEntityId = pr.employerId
                OPTIONAL MATCH (o)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
                SET pr.resolvedEmployerGroup = COALESCE(og.clusterId, o.id)
                RETURN count(pr) as resolved
            """).single()
            count = result["resolved"] if result else 0
            if count > 0:
                logger.info(f"  Cascading resolution: {count} records")
            return count

    def create_clusters_greedy(self) -> Dict[str, Any]:
        """Greedy 1-best-match clustering for I-BASE.

        For each new record:
        1. Find its single best IS_SIMILAR_TO neighbor (highest score)
        2. If that neighbor already has a Person cluster → join it
        3. If that neighbor exists but has no cluster → create new 2-record cluster
        4. If no neighbor → create singleton

        NO transitive closure, NO merging of multiple clusters.
        Each new record makes exactly ONE greedy decision.
        """
        merged = 0
        singletons_created = 0

        with self.driver.session(database=self.database) as session:
            # For each new record, find its BEST (highest score) IS_SIMILAR_TO neighbor
            result = session.run("""
                MATCH (new:NewRecord)
                OPTIONAL MATCH (new)-[r:IS_SIMILAR_TO]-(neighbor:PersonRecord)
                WITH new, neighbor, r.score as score
                ORDER BY score DESC
                WITH new, collect(neighbor)[0] as best_neighbor
                OPTIONAL MATCH (best_neighbor)-[:RECORD_RESOLVED_TO]->(existing:Person)
                RETURN new.id as new_id,
                       best_neighbor.id as best_id,
                       existing.clusterId as existing_cluster
            """)
            new_records_data = list(result)

            for rec in new_records_data:
                new_id = rec["new_id"]
                best_id = rec["best_id"]
                existing_cluster = rec["existing_cluster"]

                # Check if already resolved (by a prior iteration on day 0)
                check = session.run("""
                    MATCH (pr:PersonRecord {id: $id})-[:RECORD_RESOLVED_TO]->()
                    RETURN count(*) as c
                """, {"id": new_id}).single()
                if check and check["c"] > 0:
                    continue

                if best_id is not None and existing_cluster is not None:
                    # Best neighbor has a cluster → join it
                    session.run("""
                        MATCH (pr:PersonRecord {id: $id})
                        MATCH (p:Person {clusterId: $cid})
                        MERGE (pr)-[:RECORD_RESOLVED_TO]->(p)
                        SET p.recordCount = p.recordCount + 1
                    """, {"id": new_id, "cid": existing_cluster})
                    merged += 1

                elif best_id is not None:
                    # Best neighbor exists but has no cluster → create new cluster for both
                    cluster_id = f"ibase_cluster_{new_id}"
                    session.run("""
                        MATCH (a:PersonRecord {id: $new_id})
                        MATCH (b:PersonRecord {id: $best_id})
                        WHERE NOT (b)-[:RECORD_RESOLVED_TO]->()
                        CREATE (p:Person {clusterId: $cid, recordCount: 2})
                        CREATE (a)-[:RECORD_RESOLVED_TO]->(p)
                        CREATE (b)-[:RECORD_RESOLVED_TO]->(p)
                    """, {"new_id": new_id, "best_id": best_id, "cid": cluster_id})
                    # If best_id was already resolved by another new record, just add this one
                    check_new = session.run("""
                        MATCH (pr:PersonRecord {id: $id})-[:RECORD_RESOLVED_TO]->()
                        RETURN count(*) as c
                    """, {"id": new_id}).single()
                    if check_new and check_new["c"] == 0:
                        # best_id was already resolved, join its cluster
                        session.run("""
                            MATCH (b:PersonRecord {id: $best_id})-[:RECORD_RESOLVED_TO]->(p:Person)
                            MATCH (a:PersonRecord {id: $new_id})
                            MERGE (a)-[:RECORD_RESOLVED_TO]->(p)
                            SET p.recordCount = p.recordCount + 1
                        """, {"new_id": new_id, "best_id": best_id})
                    merged += 1

                else:
                    # No neighbors → singleton
                    cluster_id = f"ibase_singleton_{new_id}"
                    session.run("""
                        MATCH (pr:PersonRecord {id: $id})
                        WHERE NOT (pr)-[:RECORD_RESOLVED_TO]->()
                        CREATE (p:Person {clusterId: $cid, recordCount: 1})
                        CREATE (pr)-[:RECORD_RESOLVED_TO]->(p)
                    """, {"id": new_id, "cid": cluster_id})
                    singletons_created += 1

        return {"clusters": merged, "singletons": singletons_created}

    def cleanup_labels(self):
        """Remove temporary NewRecord label."""
        with self.driver.session(database=self.database) as session:
            session.run("MATCH (n:NewRecord) REMOVE n:NewRecord")

    def get_evaluation_clusters(self) -> Dict[str, List[str]]:
        """Get current clusters from Neo4j for evaluation."""
        clusters = {}
        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
                RETURN p.clusterId as cluster_id, collect(pr.id) as record_ids
            """)
            for record in result:
                clusters[record["cluster_id"]] = record["record_ids"]
        return clusters


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class IBaseNeo4jRunner:
    """Run a 30-day I-BASE experiment on Neo4j."""

    def __init__(
        self,
        person_data_path: str,
        person_gt_path: str,
        output_dir: str = "./results/ibase",
        experiment_name: str = "IBASE-NEO4J-1",
        threshold: float = 0.90,
        num_days: int = 30,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "password",
        neo4j_database: str = "synthetic",
    ):
        self.person_data_path = person_data_path
        self.person_gt_path = person_gt_path
        self.output_dir = output_dir
        self.experiment_name = experiment_name
        self.threshold = threshold
        self.num_days = num_days
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.neo4j_database = neo4j_database

        self.report = IBaseExperimentReport(
            experiment_name=experiment_name,
            threshold=threshold,
            num_days=num_days,
        )

    def run(self) -> IBaseExperimentReport:
        self.report.start_time = datetime.now().isoformat()
        run_start = time.time()

        # Load data
        logger.info("Loading data...")
        persons = pd.read_csv(self.person_data_path)
        self.report.total_person_records = len(persons)

        # Setup evaluator
        evaluator = EntityResolutionEvaluator(self.person_gt_path)
        gt_clusters = evaluator.ground_truth_clusters

        # Connect to Neo4j
        driver = GraphDatabase.driver(
            self.neo4j_uri, auth=(self.neo4j_user, self.neo4j_password)
        )
        pipeline = IBaseNeo4jPipeline(driver, self.neo4j_database, self.threshold)

        # Clear and setup
        pipeline.clear_database()
        # Wait for full-text index to be ready after clear
        import time as _time
        _time.sleep(1)
        pipeline.setup_indices()
        _time.sleep(2)  # Wait for full-text index to populate

        # Day-by-day
        days = sorted(persons.BATCH_DAY.unique())
        days = [d for d in days if d < self.num_days]
        logger.info(
            f"I-BASE Neo4j experiment: {self.experiment_name}, "
            f"threshold={self.threshold}, same_employer={SAME_EMPLOYER_THRESHOLD}, "
            f"days={len(days)}, records={len(persons)}"
        )

        for day in days:
            day_start = time.time()
            result = IBaseDayResult(
                day=day, timestamp=datetime.now().isoformat()
            )

            # Step 1: Import new records
            day_records = persons[persons.BATCH_DAY == day]
            new_count = pipeline.import_day_records(day_records)
            result.records_added = new_count

            # Step 1.5: Cascading employer resolution (if orgs exist)
            try:
                pipeline.resolve_employer_groups()
            except Exception:
                pass

            # Step 2: Compute similarity for new records
            sim_count = pipeline.compute_similarity_for_new()
            result.similarity_edges = sim_count

            # Step 3: Create clusters from connected components
            cluster_stats = pipeline.create_clusters_greedy()
            result.records_merged = cluster_stats["clusters"]
            result.records_singleton = cluster_stats["singletons"]

            # Step 4: Cleanup labels
            pipeline.cleanup_labels()

            # Step 5: Evaluate
            predicted = pipeline.get_evaluation_clusters()
            arrived_ids = set(persons[persons.BATCH_DAY <= day].RECORD_ID.astype(str))

            result.total_records = len(arrived_ids)
            result.clusters = len(predicted)
            result.singleton_clusters = sum(
                1 for rids in predicted.values() if len(rids) == 1
            )
            result.multi_record_clusters = sum(
                1 for rids in predicted.values() if len(rids) > 1
            )

            # P/R/F1
            metrics = self._evaluate(predicted, gt_clusters, arrived_ids)
            result.precision = metrics["precision"]
            result.recall = metrics["recall"]
            result.f1 = metrics["f1"]
            result.expected_pairs = metrics["expected_pairs"]
            result.predicted_pairs = metrics["predicted_pairs"]
            result.tp = metrics["tp"]
            result.fp = metrics["fp"]
            result.fn = metrics["fn"]
            result.duration_sec = time.time() - day_start

            self.report.daily_results.append(result)
            logger.info(
                f"Day {day:2d}: +{result.records_added:4d} recs "
                f"(clusters={result.records_merged}, singletons={result.records_singleton}, "
                f"sim_edges={result.similarity_edges}) | "
                f"total_clusters={result.clusters:4d} | "
                f"P={result.precision:.4f} R={result.recall:.4f} "
                f"F1={result.f1:.4f} | {result.duration_sec:.2f}s"
            )

        # Finalize
        self.report.end_time = datetime.now().isoformat()
        self.report.total_duration_sec = time.time() - run_start

        if self.report.daily_results:
            last = self.report.daily_results[-1]
            self.report.person_final_precision = last.precision
            self.report.person_final_recall = last.recall
            self.report.person_final_f1 = last.f1
            self.report.person_clusters = last.clusters
            f1_values = [r.f1 for r in self.report.daily_results]
            self.report.person_auc_f1 = sum(f1_values) / len(f1_values)

        self._save_report()
        driver.close()

        logger.info(
            f"I-BASE Neo4j {self.experiment_name} complete: "
            f"Final F1={self.report.person_final_f1:.4f}, "
            f"AUC-F1={self.report.person_auc_f1:.4f}"
        )
        return self.report

    def _evaluate(
        self,
        predicted: Dict[str, List[str]],
        gt_clusters: Dict[str, list],
        arrived_ids: Set[str],
    ) -> Dict[str, Any]:
        expected_pairs: Set[Tuple[str, str]] = set()
        for entity_id, record_ids in gt_clusters.items():
            arrived = [r for r in record_ids if r in arrived_ids]
            for i, r1 in enumerate(arrived):
                for r2 in arrived[i + 1:]:
                    expected_pairs.add(tuple(sorted([r1, r2])))

        predicted_pairs: Set[Tuple[str, str]] = set()
        for rids in predicted.values():
            for i, r1 in enumerate(rids):
                for r2 in rids[i + 1:]:
                    predicted_pairs.add(tuple(sorted([r1, r2])))

        tp = len(expected_pairs & predicted_pairs)
        fp = len(predicted_pairs - expected_pairs)
        fn = len(expected_pairs - predicted_pairs)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0
        )

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "expected_pairs": len(expected_pairs),
            "predicted_pairs": len(predicted_pairs),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    def _save_report(self):
        os.makedirs(self.output_dir, exist_ok=True)
        report_path = os.path.join(
            self.output_dir, f"{self.experiment_name}.json"
        )

        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.integer,)):
                    return int(obj)
                if isinstance(obj, (np.floating,)):
                    return float(obj)
                return super().default(obj)

        with open(report_path, "w") as f:
            json.dump(self.report.to_dict(), f, indent=2, cls=NumpyEncoder)
        logger.info(f"Report saved to {report_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run I-BASE naive incremental ER experiment on Neo4j"
    )
    parser.add_argument(
        "--person-data",
        default="data/synthetic/synthetic_person_records.csv",
    )
    parser.add_argument(
        "--person-gt",
        default="data/synthetic/person_ground_truth.json",
    )
    parser.add_argument(
        "--output-dir",
        default="results/ibase",
    )
    parser.add_argument(
        "--experiment-name",
        default="IBASE-NEO4J-1",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.90,
    )
    parser.add_argument(
        "--num-days",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--neo4j-uri",
        default="bolt://localhost:7687",
    )
    parser.add_argument(
        "--neo4j-user",
        default="neo4j",
    )
    parser.add_argument(
        "--neo4j-password",
        default="password",
    )
    parser.add_argument(
        "--neo4j-database",
        default="synthetic",
    )
    args = parser.parse_args()

    runner = IBaseNeo4jRunner(
        person_data_path=args.person_data,
        person_gt_path=args.person_gt,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        threshold=args.threshold,
        num_days=args.num_days,
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
        neo4j_database=args.neo4j_database,
    )
    runner.run()


if __name__ == "__main__":
    main()
