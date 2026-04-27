"""
Senzing Entity Resolution Experiment Runner

Runs a 30-day simulation using Senzing for entity resolution,
producing a JSON report compatible with the existing evaluation
notebooks (08_evaluation_results.ipynb, 09_key_results.ipynb).

Usage:
    python -m mlops_evaluation.senzing_runner \
        --person-data data/synthetic/synthetic_person_records.csv \
        --org-data data/synthetic/synthetic_org_records.csv \
        --person-gt data/synthetic/person_ground_truth.json \
        --output-dir results/senzing \
        --experiment-name SZ-1 \
        --num-days 30

Requires a running Senzing gRPC server:
    docker run -d --name senzing-grpc -p 8261:8261 senzing/serve-grpc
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

from mlops_evaluation.senzing_pipeline import SenzingPipeline
from mlops_evaluation.evaluation_metrics import EntityResolutionEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Report data classes (compatible with existing report structure)
# ---------------------------------------------------------------------------

@dataclass
class SenzingDayResult:
    """Per-day metrics from a Senzing experiment."""
    day: int = 0
    timestamp: str = ""
    records_added: int = 0
    records_skipped: int = 0
    total_records: int = 0
    resolved_entities: int = 0
    singleton_entities: int = 0
    multi_record_entities: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    expected_pairs: int = 0
    predicted_pairs: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    add_duration_sec: float = 0.0
    export_duration_sec: float = 0.0
    eval_duration_sec: float = 0.0
    total_duration_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SenzingExperimentReport:
    """Complete report from a Senzing experiment run."""
    experiment_name: str = ""
    strategy: str = "senzing_incremental"
    senzing_version: str = ""
    start_time: str = ""
    end_time: str = ""
    total_duration_sec: float = 0.0
    num_days: int = 0
    total_person_records: int = 0
    grpc_target: str = ""

    # Final quality
    person_final_precision: float = 0.0
    person_final_recall: float = 0.0
    person_final_f1: float = 0.0
    person_auc_f1: float = 0.0
    person_clusters: int = 0

    daily_results: List[SenzingDayResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "strategy": self.strategy,
            "senzing_version": self.senzing_version,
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
                "grpc_target": self.grpc_target,
                "strategy": self.strategy,
            },
        }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class SenzingExperimentRunner:
    """Run a 30-day entity resolution experiment using Senzing."""

    def __init__(
        self,
        person_data_path: str,
        org_data_path: str,
        person_gt_path: str,
        output_dir: str = "./results/senzing",
        experiment_name: str = "SZ-1",
        num_days: int = 30,
        grpc_target: str = "localhost:8261",
        max_records: Optional[int] = None,
        person_dept_path: Optional[str] = None,
        dept_data_path: Optional[str] = None,
    ):
        self.person_data_path = person_data_path
        self.org_data_path = org_data_path
        self.person_gt_path = person_gt_path
        self.output_dir = output_dir
        self.experiment_name = experiment_name
        self.num_days = num_days
        self.grpc_target = grpc_target
        self.max_records = max_records
        self.person_dept_path = person_dept_path
        self.dept_data_path = dept_data_path

        self.pipeline: Optional[SenzingPipeline] = None
        self.report = SenzingExperimentReport(
            experiment_name=experiment_name,
            grpc_target=grpc_target,
            num_days=num_days,
        )

    def run(self) -> SenzingExperimentReport:
        """Execute the full experiment."""
        self.report.start_time = datetime.now().isoformat()
        run_start = time.time()

        # Load data
        logger.info("Loading data...")
        persons = pd.read_csv(self.person_data_path)
        orgs = pd.read_csv(self.org_data_path)
        org_names = orgs.set_index("RECORD_ID")["ORG_NAME"].to_dict()

        # Load department lookup (RECORD_ID -> department name)
        dept_lookup: Optional[Dict[str, str]] = None
        if self.person_dept_path:
            pd_df = pd.read_csv(self.person_dept_path)
            dept_lookup = {}
            # Column names vary: RECORD_ID or PERSON_RECORD_ID, DEPT_ID or DEPARTMENT_ID
            rid_col = "PERSON_RECORD_ID" if "PERSON_RECORD_ID" in pd_df.columns else "RECORD_ID"
            did_col = "DEPARTMENT_ID" if "DEPARTMENT_ID" in pd_df.columns else "DEPT_ID"
            for _, row in pd_df.iterrows():
                rid = row.get(rid_col)
                did = row.get(did_col)
                if pd.notna(rid) and pd.notna(did):
                    dept_lookup[str(rid)] = str(did)
            logger.info(f"Loaded department lookup: {len(dept_lookup)} record->dept mappings")

        if self.max_records:
            # Sample proportionally across days to preserve multi-day structure
            total = len(persons)
            frac = self.max_records / total
            sampled = persons.groupby("BATCH_DAY", group_keys=False).apply(
                lambda g: g.sample(frac=min(frac, 1.0), random_state=42)
            )
            # Ensure we don't exceed max_records
            if len(sampled) > self.max_records:
                sampled = sampled.head(self.max_records)
            persons = sampled.sort_values(["BATCH_DAY", "RECORD_ID"]).reset_index(drop=True)
            logger.info(
                f"Sampled {len(persons)} records across "
                f"{persons.BATCH_DAY.nunique()} days (max_records={self.max_records})"
            )

        self.report.total_person_records = len(persons)

        # Setup evaluator
        evaluator = EntityResolutionEvaluator(self.person_gt_path)
        gt_clusters = evaluator.ground_truth_clusters
        all_record_ids = set(persons.RECORD_ID)

        # Connect to Senzing
        logger.info(f"Connecting to Senzing at {self.grpc_target}...")
        self.pipeline = SenzingPipeline(grpc_target=self.grpc_target)
        self.pipeline.connect()
        self.pipeline.setup_data_sources(["CHICAGO_PEOPLE"])

        # Get version
        product = self.pipeline.factory.create_product()
        version_info = json.loads(product.get_version())
        self.report.senzing_version = version_info["VERSION"]

        # Day-by-day simulation
        days = sorted(persons.BATCH_DAY.unique())
        days = [d for d in days if d < self.num_days]
        logger.info(f"Processing {len(days)} days: {days}")

        for day in days:
            day_result = self._process_day(
                day, persons, org_names, gt_clusters, all_record_ids,
                dept_lookup=dept_lookup,
            )
            self.report.daily_results.append(day_result)
            logger.info(
                f"Day {day:2d}: +{day_result.records_added:3d} recs | "
                f"entities={day_result.resolved_entities:4d} | "
                f"P={day_result.precision:.4f} R={day_result.recall:.4f} "
                f"F1={day_result.f1:.4f} | {day_result.total_duration_sec:.2f}s"
            )

        # Finalize report
        self.report.end_time = datetime.now().isoformat()
        self.report.total_duration_sec = time.time() - run_start

        if self.report.daily_results:
            last = self.report.daily_results[-1]
            self.report.person_final_precision = last.precision
            self.report.person_final_recall = last.recall
            self.report.person_final_f1 = last.f1
            self.report.person_clusters = last.resolved_entities

            f1_values = [r.f1 for r in self.report.daily_results]
            self.report.person_auc_f1 = sum(f1_values) / len(f1_values)

        # Save report
        self._save_report()

        # Cleanup
        self.pipeline.close()

        logger.info(
            f"Experiment {self.experiment_name} complete: "
            f"Final F1={self.report.person_final_f1:.4f}, "
            f"AUC-F1={self.report.person_auc_f1:.4f}"
        )
        return self.report

    def _process_day(
        self,
        day: int,
        persons: pd.DataFrame,
        org_names: Dict[str, str],
        gt_clusters: Dict[str, list],
        all_record_ids: Set[str],
        dept_lookup: Optional[Dict[str, str]] = None,
    ) -> SenzingDayResult:
        """Process one day: add records, export entities, evaluate."""
        result = SenzingDayResult(
            day=day, timestamp=datetime.now().isoformat()
        )
        day_start = time.time()

        # 1. Add day's records
        day_records = persons[persons.BATCH_DAY == day]
        add_start = time.time()
        add_result = self.pipeline.process_person_day(
            day_records, org_names, dept_lookup=dept_lookup
        )
        result.records_added = add_result["records_processed"]
        result.records_skipped = len(day_records) - add_result["records_processed"]
        result.add_duration_sec = time.time() - add_start

        # 2. Export resolved entities
        export_start = time.time()
        entities = self.pipeline.get_all_resolved_entities(
            data_source="CHICAGO_PEOPLE"
        )
        result.export_duration_sec = time.time() - export_start

        # 3. Filter to records that have arrived so far
        arrived_ids = set(persons[persons.BATCH_DAY <= day].RECORD_ID)
        arrived_ids &= all_record_ids

        predicted = {}
        for eid, rids in entities.items():
            filtered = [r for r in rids if r in arrived_ids]
            if filtered:
                predicted[eid] = filtered

        result.resolved_entities = len(predicted)
        result.total_records = len(arrived_ids)
        result.singleton_entities = sum(
            1 for rids in predicted.values() if len(rids) == 1
        )
        result.multi_record_entities = sum(
            1 for rids in predicted.values() if len(rids) > 1
        )

        # 4. Evaluate
        eval_start = time.time()
        metrics = self._evaluate(predicted, gt_clusters, arrived_ids)
        result.precision = metrics["precision"]
        result.recall = metrics["recall"]
        result.f1 = metrics["f1"]
        result.expected_pairs = metrics["expected_pairs"]
        result.predicted_pairs = metrics["predicted_pairs"]
        result.tp = metrics["tp"]
        result.fp = metrics["fp"]
        result.fn = metrics["fn"]
        result.eval_duration_sec = time.time() - eval_start

        result.total_duration_sec = time.time() - day_start
        return result

    def _evaluate(
        self,
        predicted: Dict[str, List[str]],
        gt_clusters: Dict[str, list],
        arrived_ids: Set[str],
    ) -> Dict[str, Any]:
        """Compute precision, recall, F1 against ground truth."""
        # Build expected pairs (only arrived records)
        expected_pairs: Set[Tuple[str, str]] = set()
        for entity_id, record_ids in gt_clusters.items():
            arrived = [r for r in record_ids if r in arrived_ids]
            for i, r1 in enumerate(arrived):
                for r2 in arrived[i + 1:]:
                    expected_pairs.add(tuple(sorted([r1, r2])))

        # Build predicted pairs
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
        """Save the experiment report as JSON."""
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
        description="Run Senzing entity resolution experiment"
    )
    parser.add_argument(
        "--person-data",
        default="data/synthetic/synthetic_person_records.csv",
        help="Path to synthetic person records CSV",
    )
    parser.add_argument(
        "--org-data",
        default="data/synthetic/synthetic_org_records.csv",
        help="Path to synthetic org records CSV",
    )
    parser.add_argument(
        "--person-gt",
        default="data/synthetic/person_ground_truth.json",
        help="Path to person ground truth JSON",
    )
    parser.add_argument(
        "--output-dir",
        default="results/senzing",
        help="Output directory for reports",
    )
    parser.add_argument(
        "--experiment-name",
        default="SZ-1",
        help="Experiment name",
    )
    parser.add_argument(
        "--num-days",
        type=int,
        default=30,
        help="Number of simulation days",
    )
    parser.add_argument(
        "--grpc-target",
        default="localhost:8261",
        help="Senzing gRPC server address",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Limit total records (for testing under license limit)",
    )
    parser.add_argument(
        "--person-dept-data",
        default=None,
        help="Path to person-department assignments CSV (RECORD_ID, DEPT_ID)",
    )
    parser.add_argument(
        "--department-data",
        default=None,
        help="Path to departments CSV (DEPT_ID, DEPT_NAME)",
    )

    args = parser.parse_args()

    runner = SenzingExperimentRunner(
        person_data_path=args.person_data,
        org_data_path=args.org_data,
        person_gt_path=args.person_gt,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        num_days=args.num_days,
        grpc_target=args.grpc_target,
        max_records=args.max_records,
        person_dept_path=args.person_dept_data,
        dept_data_path=args.department_data,
    )
    runner.run()


if __name__ == "__main__":
    main()
