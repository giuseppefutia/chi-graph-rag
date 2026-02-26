"""
Diagnostic script: identifies suspicious zeros, flat values, and data distribution issues.
Checks both experiment results AND synthetic data to pinpoint the root cause.

Usage:
    python diagnose_results.py \
        --results-dir mlops_evaluation/results/full_evaluation \
        --data-dir mlops_evaluation/data/synthetic
"""

import argparse
import json
import glob
import os
import csv
from collections import Counter


def check_synthetic_data(data_dir):
    """Check synthetic data for day distribution issues."""
    print("=" * 80)
    print("SYNTHETIC DATA DIAGNOSTICS")
    print("=" * 80)

    # Check person records day distribution
    person_file = os.path.join(data_dir, "synthetic_person_records.csv")
    if not os.path.exists(person_file):
        print(f"  ERROR: {person_file} not found")
        return

    day_counts = Counter()
    total_records = 0
    with open(person_file, newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        print(f"\n  Person records columns: {headers}")

        # Look for a day/batch column (case-insensitive)
        day_col = None
        headers_lower = {h.lower(): h for h in headers}
        for candidate in ["batch_day", "day", "import_day", "batch", "arrival_day"]:
            if candidate in headers_lower:
                day_col = headers_lower[candidate]
                break

        if day_col is None:
            print(f"  WARNING: No day column found in person records!")
            print(f"  Available columns: {headers}")
            print(f"  Records may all load on day 0 (no daily distribution)")
            # Count rows anyway
            f.seek(0)
            next(reader)  # skip header
            total_records = sum(1 for _ in reader)
            print(f"  Total person records: {total_records}")
        else:
            f.seek(0)
            next(reader)  # skip header
            for row in reader:
                total_records += 1
                try:
                    day = int(row[day_col])
                    day_counts[day] += 1
                except (ValueError, KeyError):
                    day_counts[-1] += 1

            print(f"\n  Day column: '{day_col}'")
            print(f"  Total person records: {total_records}")
            print(f"  Distinct days with data: {len(day_counts)}")
            max_day = max(day_counts.keys()) if day_counts else 0
            print(f"  Day range: 0 to {max_day}")
            print(f"\n  Records per day:")
            for day in sorted(day_counts.keys()):
                pct = day_counts[day] / total_records * 100
                bar = "#" * int(pct / 2)
                print(f"    Day {day:3d}: {day_counts[day]:6d} ({pct:5.1f}%) {bar}")

            day0_pct = day_counts.get(0, 0) / total_records * 100
            if day0_pct > 95:
                print(f"\n  PROBLEM: {day0_pct:.0f}% of records are on day 0!")
                print(f"  The experiment runner only processes records for each day.")
                print(f"  If almost everything is day 0, days 1-29 have no new data.")
            elif day0_pct > 80:
                print(f"\n  WARNING: {day0_pct:.0f}% of records are on day 0")
            else:
                print(f"\n  OK: Day distribution looks reasonable ({day0_pct:.0f}% on day 0)")

    # Check org records
    org_file = os.path.join(data_dir, "synthetic_org_records.csv")
    if os.path.exists(org_file):
        org_day_counts = Counter()
        org_total = 0
        with open(org_file, newline="") as f:
            reader = csv.DictReader(f)
            org_headers = reader.fieldnames
            org_day_col = None
            org_headers_lower = {h.lower(): h for h in org_headers}
            for candidate in ["batch_day", "day", "import_day", "batch", "arrival_day"]:
                if candidate in org_headers_lower:
                    org_day_col = org_headers_lower[candidate]
                    break

            if org_day_col:
                for row in reader:
                    org_total += 1
                    try:
                        day = int(row[org_day_col])
                        org_day_counts[day] += 1
                    except (ValueError, KeyError):
                        pass
                print(f"\n  Org records: {org_total} total, {len(org_day_counts)} distinct days")
                if org_day_counts:
                    org_day0_pct = org_day_counts.get(0, 0) / org_total * 100
                    print(f"  Org day 0: {org_day_counts.get(0, 0)} ({org_day0_pct:.0f}%)")
            else:
                print(f"\n  Org records columns: {org_headers}")
                print(f"  No day column found in org records")


def check_experiment(filepath):
    """Check a single experiment report for suspicious patterns."""
    with open(filepath) as f:
        data = json.load(f)

    config = data.get("config", {})
    daily = data.get("daily_results", [])
    name = config.get("experiment_name", os.path.basename(filepath))
    engine = config.get("decision_engine_mode", "?")
    num_days = config.get("num_days", len(daily))

    print(f"\n  --- {name} | engine={engine} | expected={num_days}d | actual={len(daily)}d ---")

    if not daily:
        print("  NO daily_results!")
        return

    # Extract per-day metrics
    f1_values = []
    prec_values = []
    rec_values = []
    dur_values = []
    records_info = []
    decisions = []

    for d in daily:
        pr = d.get("person_result", {}) or {}
        f1_values.append(pr.get("resolution_f1", 0))
        prec_values.append(pr.get("resolution_precision", 0))
        rec_values.append(pr.get("resolution_recall", 0))
        dur_values.append(d.get("total_duration_sec", 0))
        decisions.append(d.get("update_decision", ""))

        # Try every possible field for records processed
        rp = (
            pr.get("records_processed", 0)
            or pr.get("new_records", 0)
            or d.get("records_imported", 0)
            or d.get("new_person_records", 0)
            or d.get("person_records_imported", 0)
            or d.get("records_in_batch", 0)
            or 0
        )
        records_info.append(rp)

    # Diagnosis
    zero_f1 = sum(1 for v in f1_values if v == 0)
    distinct_f1 = len(set(round(v, 6) for v in f1_values if v > 0))

    if zero_f1 == len(f1_values):
        print("  ALL F1 = 0 -- evaluation never produced results")
    elif distinct_f1 == 1 and len(f1_values) > 5:
        print(f"  F1 CONSTANT at {f1_values[-1]:.4f} across all {len(f1_values)} days")
        print(f"  -> All records likely loaded on day 0; nothing new on days 1-29")
    elif distinct_f1 <= 3 and len(f1_values) > 10:
        print(f"  F1 nearly constant: only {distinct_f1} distinct values across {len(f1_values)} days")

    # Print first 5, last 3 days
    print(f"\n  Day    F1       Prec     Rec      Duration   Decision")
    show = list(range(min(5, len(daily)))) + list(range(max(5, len(daily) - 3), len(daily)))
    show = sorted(set(show))
    prev_i = -1
    for i in show:
        if prev_i >= 0 and i - prev_i > 1:
            print(f"  {'...':>3}")
        same = " <-same" if i > 0 and abs(f1_values[i] - f1_values[i - 1]) < 0.0001 else ""
        print(
            f"  {i:3d}  {f1_values[i]:8.4f} {prec_values[i]:8.4f} {rec_values[i]:8.4f} "
            f"{dur_values[i]:8.2f}s  {decisions[i]:>15}{same}"
        )
        prev_i = i

    f1_span = max(f1_values) - min(v for v in f1_values if v > 0) if any(v > 0 for v in f1_values) else 0
    print(f"\n  F1: {min(f1_values):.4f} -> {max(f1_values):.4f} (span={f1_span:.4f})")
    print(f"  Duration: {min(dur_values):.1f}s -> {max(dur_values):.1f}s  total={sum(dur_values):.0f}s")
    print(f"  Decisions: {dict(Counter(decisions))}")


def main():
    parser = argparse.ArgumentParser(description="Diagnose experiment results and synthetic data")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--data-dir", default="mlops_evaluation/data/synthetic")
    args = parser.parse_args()

    check_synthetic_data(args.data_dir)

    print("\n\n" + "=" * 80)
    print("EXPERIMENT RESULTS DIAGNOSTICS")
    print("=" * 80)

    seen = set()
    files = []
    for fp in glob.glob(os.path.join(args.results_dir, "**", "*.json"), recursive=True):
        real = os.path.realpath(fp)
        if real in seen or "_analysis.json" in fp:
            continue
        seen.add(real)
        try:
            with open(fp) as f:
                data = json.load(f)
            if "daily_results" in data and "config" in data:
                files.append(fp)
        except (json.JSONDecodeError, IOError):
            continue

    print(f"\nFound {len(files)} experiment reports")
    for fp in sorted(files):
        check_experiment(fp)


if __name__ == "__main__":
    main()