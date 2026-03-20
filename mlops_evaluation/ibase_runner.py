"""
I-BASE: Naive Incremental Baseline for Entity Resolution

Implements the simplest possible incremental ER strategy:
- For each new record, compute Sorensen-Dice similarity against all existing records
- If best match > fixed threshold → assign to that cluster
- If no match → create singleton cluster
- Never re-evaluate past decisions, no community detection, no cascading resolution

This serves as a lower-bound baseline to quantify the value of our MLOps framework
(rebuild scheduling, adaptive engine, cascading resolution, community detection).

Reference: Gazzarri & Herschel, "Progressive ER over Incremental Data", EDBT 2023

Usage:
    python3 -m mlops_evaluation.ibase_runner \
        --person-data data/synthetic/synthetic_person_records.csv \
        --person-gt data/synthetic/person_ground_truth.json \
        --output-dir results/ibase \
        --experiment-name IBASE-1 \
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

from mlops_evaluation.evaluation_metrics import EntityResolutionEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------

def sorensen_dice(s1: str, s2: str) -> float:
    """Sorensen-Dice coefficient on character bigrams.

    Same metric used by apoc.text.sorensenDiceSimilarity in Neo4j.
    """
    if not s1 or not s2:
        return 0.0
    s1, s2 = s1.lower(), s2.lower()
    if len(s1) < 2 or len(s2) < 2:
        return 1.0 if s1 == s2 else 0.0
    bigrams1 = {s1[i : i + 2] for i in range(len(s1) - 1)}
    bigrams2 = {s2[i : i + 2] for i in range(len(s2) - 1)}
    if not bigrams1 or not bigrams2:
        return 0.0
    intersection = bigrams1 & bigrams2
    return 2 * len(intersection) / (len(bigrams1) + len(bigrams2))


# ---------------------------------------------------------------------------
# I-BASE Pipeline (in-memory, no Neo4j)
# ---------------------------------------------------------------------------

class IBasePipeline:
    """Naive incremental entity resolution: greedy nearest-neighbor assignment."""

    def __init__(self, threshold: float = 0.90):
        self.threshold = threshold
        # cluster_id -> set of record_ids
        self.clusters: Dict[str, Set[str]] = {}
        # record_id -> cluster_id
        self.record_to_cluster: Dict[str, str] = {}
        # record_id -> fullName (for similarity computation)
        self.record_names: Dict[str, str] = {}
        self._next_id = 0

    def _new_cluster_id(self) -> str:
        cid = f"IBASE_{self._next_id}"
        self._next_id += 1
        return cid

    def process_day(self, day_records: pd.DataFrame) -> Dict[str, Any]:
        """Process one day of records. Returns stats."""
        added = 0
        merged = 0
        singletons = 0

        for _, row in day_records.iterrows():
            record_id = str(row["RECORD_ID"])
            full_name = str(row.get("FULL_NAME", ""))
            if not full_name or full_name == "nan":
                # Build from first/last
                first = str(row.get("FIRST_NAME", "")) if pd.notna(row.get("FIRST_NAME")) else ""
                last = str(row.get("LAST_NAME", "")) if pd.notna(row.get("LAST_NAME")) else ""
                full_name = f"{first} {last}".strip()

            if not full_name:
                # No name at all — singleton
                cid = self._new_cluster_id()
                self.clusters[cid] = {record_id}
                self.record_to_cluster[record_id] = cid
                self.record_names[record_id] = ""
                singletons += 1
                added += 1
                continue

            # Find best match among existing records
            best_score = 0.0
            best_record = None
            for existing_id, existing_name in self.record_names.items():
                if not existing_name:
                    continue
                score = sorensen_dice(full_name, existing_name)
                if score > best_score:
                    best_score = score
                    best_record = existing_id

            if best_score > self.threshold and best_record is not None:
                # Assign to existing cluster
                cid = self.record_to_cluster[best_record]
                self.clusters[cid].add(record_id)
                self.record_to_cluster[record_id] = cid
                merged += 1
            else:
                # Create singleton
                cid = self._new_cluster_id()
                self.clusters[cid] = {record_id}
                self.record_to_cluster[record_id] = cid
                singletons += 1

            self.record_names[record_id] = full_name
            added += 1

        return {
            "records_added": added,
            "merged": merged,
            "singletons": singletons,
        }

    def get_clusters(self, arrived_ids: Set[str]) -> Dict[str, List[str]]:
        """Return current clusters filtered to arrived record IDs."""
        result = {}
        for cid, rids in self.clusters.items():
            filtered = [r for r in rids if r in arrived_ids]
            if filtered:
                result[cid] = filtered
        return result


# ---------------------------------------------------------------------------
# Report dataclasses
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
    strategy: str = "ibase_naive_incremental"
    threshold: float = 0.90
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
            },
        }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class IBaseExperimentRunner:
    """Run a 30-day I-BASE experiment."""

    def __init__(
        self,
        person_data_path: str,
        person_gt_path: str,
        output_dir: str = "./results/ibase",
        experiment_name: str = "IBASE-1",
        threshold: float = 0.90,
        num_days: int = 30,
    ):
        self.person_data_path = person_data_path
        self.person_gt_path = person_gt_path
        self.output_dir = output_dir
        self.experiment_name = experiment_name
        self.threshold = threshold
        self.num_days = num_days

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
        all_record_ids = set(persons.RECORD_ID.astype(str))

        # Pipeline
        pipeline = IBasePipeline(threshold=self.threshold)

        # Day-by-day
        days = sorted(persons.BATCH_DAY.unique())
        days = [d for d in days if d < self.num_days]
        logger.info(
            f"I-BASE experiment: {self.experiment_name}, "
            f"threshold={self.threshold}, days={len(days)}, "
            f"records={len(persons)}"
        )

        for day in days:
            day_start = time.time()
            result = IBaseDayResult(
                day=day, timestamp=datetime.now().isoformat()
            )

            # Process day
            day_records = persons[persons.BATCH_DAY == day]
            stats = pipeline.process_day(day_records)
            result.records_added = stats["records_added"]
            result.records_merged = stats["merged"]
            result.records_singleton = stats["singletons"]

            # Get clusters and evaluate
            arrived_ids = set(persons[persons.BATCH_DAY <= day].RECORD_ID.astype(str))
            arrived_ids &= all_record_ids
            predicted = pipeline.get_clusters(arrived_ids)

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
                f"(merged={result.records_merged}, new={result.records_singleton}) | "
                f"clusters={result.clusters:4d} | "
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

        logger.info(
            f"I-BASE {self.experiment_name} complete: "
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
                for r2 in arrived[i + 1 :]:
                    expected_pairs.add(tuple(sorted([r1, r2])))

        predicted_pairs: Set[Tuple[str, str]] = set()
        for rids in predicted.values():
            for i, r1 in enumerate(rids):
                for r2 in rids[i + 1 :]:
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
        description="Run I-BASE naive incremental ER experiment"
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
        default="IBASE-1",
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
    args = parser.parse_args()

    runner = IBaseExperimentRunner(
        person_data_path=args.person_data,
        person_gt_path=args.person_gt,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        threshold=args.threshold,
        num_days=args.num_days,
    )
    runner.run()


if __name__ == "__main__":
    main()
