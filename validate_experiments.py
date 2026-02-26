"""
Post-experiment validation script.
Loads experiment JSON reports and checks for known issues.

Usage:
    python validate_experiments.py results/                    # validate all reports in directory
    python validate_experiments.py report1.json report2.json   # validate specific files
    python validate_experiments.py results/ --strict            # fail on warnings too
"""

import json
import sys
import os
import glob
import argparse
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


# ── Check definitions ──────────────────────────────────────────────────

@dataclass
class Check:
    name: str
    status: str = "pass"   # pass, warn, fail
    message: str = ""
    detail: str = ""

    @property
    def icon(self):
        return {"pass": "✅", "warn": "⚠️", "fail": "❌"}[self.status]


@dataclass
class ExperimentValidation:
    filename: str
    name: str = ""
    engine: str = ""
    threshold: float = 0.0
    checks: List[Check] = field(default_factory=list)

    @property
    def passed(self):
        return all(c.status == "pass" for c in self.checks)

    @property
    def has_failures(self):
        return any(c.status == "fail" for c in self.checks)

    @property
    def summary(self):
        p = sum(1 for c in self.checks if c.status == "pass")
        w = sum(1 for c in self.checks if c.status == "warn")
        f = sum(1 for c in self.checks if c.status == "fail")
        return f"{p} pass, {w} warn, {f} fail"


# ── Individual checks ──────────────────────────────────────────────────

def check_report_structure(report: dict) -> Check:
    """Verify the report has all required top-level fields."""
    required = ["config", "person_quality", "org_quality", "summary", "daily_results"]
    missing = [f for f in required if f not in report]
    if missing:
        return Check("Report structure", "fail", f"Missing fields: {', '.join(missing)}")
    if not report["daily_results"]:
        return Check("Report structure", "fail", "daily_results is empty")
    return Check("Report structure", "pass", f"{len(report['daily_results'])} days, all fields present")


def check_rebuilds_executing(report: dict) -> Check:
    """For rule-based engines, verify rebuilds actually execute (duration grows).
    
    Respects suppress_engine_rebuilds: when True, the engine labels days as
    full_rebuild but they run as incremental. Flat duration is expected.
    """
    engine = report.get("config", {}).get("decision_engine_mode", "")
    daily = report.get("daily_results", [])
    suppressed = report.get("config", {}).get("suppress_engine_rebuilds", False)
    rebuild_every = report.get("config", {}).get("rebuild_every_n_days", None)

    if engine != "rule" or not daily:
        return Check("Rebuild execution", "pass", f"Engine is '{engine}', not applicable")

    rebuild_days = [d for d in daily if d.get("update_decision") == "full_rebuild"]

    # If rebuilds are suppressed, engine labels are informational only
    if suppressed and not rebuild_every:
        return Check("Rebuild execution", "pass",
            f"{len(rebuild_days)} rebuild(s) labeled by engine (suppressed by --no-rebuilds, running as incremental)")

    if not rebuild_days:
        return Check("Rebuild execution", "warn", "Rule-based engine but zero rebuilds recorded")

    # Check that rebuilds take meaningfully longer than incremental days
    rebuild_durs = [d.get("total_duration_sec", 0) for d in rebuild_days]
    incr_days = [d for d in daily if d.get("update_decision") != "full_rebuild"]
    incr_durs = [d.get("total_duration_sec", 0) for d in incr_days if d.get("total_duration_sec", 0) > 0]

    avg_rebuild = sum(rebuild_durs) / len(rebuild_durs) if rebuild_durs else 0
    avg_incr = sum(incr_durs) / len(incr_durs) if incr_durs else 0

    if avg_incr > 0 and avg_rebuild < avg_incr * 1.2:
        return Check("Rebuild execution", "fail",
            f"Rebuild avg={avg_rebuild:.1f}s not significantly longer than incremental avg={avg_incr:.1f}s",
            "Rebuilds may not be executing. Check that experiment_runner passes import_mode_override='rebuild' to the importer.")

    # Optional: check duration growth (informational for small datasets)
    if len(rebuild_durs) >= 5:
        early = sum(rebuild_durs[:3]) / 3
        late = sum(rebuild_durs[-3:]) / 3
        ratio = late / early if early > 0 else 0
        growth_note = f", duration grows {ratio:.1f}× (early={early:.1f}s → late={late:.1f}s)" if ratio > 1.1 else f", duration stable (~{avg_rebuild:.1f}s, graph may be small)"
    else:
        growth_note = ""

    return Check("Rebuild execution", "pass",
        f"{len(rebuild_days)} rebuilds, avg={avg_rebuild:.1f}s vs incremental avg={avg_incr:.1f}s{growth_note}")


def check_rebuild_duration_consistency(report: dict) -> Check:
    """Check if rebuild duration grows with graph size (informational for small datasets)."""
    daily = report.get("daily_results", [])
    rebuild_days = [(d["day"], d["total_duration_sec"]) for d in daily
                    if d.get("update_decision") == "full_rebuild" and d.get("total_duration_sec", 0) > 0]
    if len(rebuild_days) < 5:
        return Check("Rebuild linearity", "pass", "Too few rebuilds to check")

    # Simple linear regression
    days = [d[0] for d in rebuild_days]
    durs = [d[1] for d in rebuild_days]
    n = len(days)
    mean_d = sum(days) / n
    mean_dur = sum(durs) / n
    num = sum((d - mean_d) * (dur - mean_dur) for d, dur in zip(days, durs))
    den = sum((d - mean_d) ** 2 for d in days)
    slope = num / den if den > 0 else 0

    if slope < 0.1:
        return Check("Rebuild linearity", "warn",
            f"Rebuild duration slope={slope:.2f}s/day (flat — expected for small graphs)",
            "Duration growth is minimal. This is normal for datasets under ~50K records.")
    return Check("Rebuild linearity", "pass", f"slope={slope:.2f}s/day, duration grows with graph size")


def check_org_invariance(report: dict) -> Check:
    """Verify org F1 is monotonically non-decreasing across days.
    
    With data distributed across 30 days, org F1 naturally grows as new org
    records arrive. The check verifies that it never drops significantly
    (which would indicate person decisions corrupting org results).
    """
    daily = report.get("daily_results", [])
    org_f1s = [d["org_result"]["resolution_f1"] for d in daily
               if d.get("org_result") and d["org_result"].get("resolution_f1", 0) > 0]
    if not org_f1s:
        return Check("Org F1 progression", "warn", "No org quality data found")

    # Check for significant drops (> 3pp) which would indicate corruption
    drops = []
    for i in range(1, len(org_f1s)):
        drop = org_f1s[i - 1] - org_f1s[i]
        if drop > 0.03:
            drops.append((i, drop))

    if drops:
        worst = max(drops, key=lambda x: x[1])
        return Check("Org F1 progression", "fail",
            f"Org F1 drops on {len(drops)} day(s), worst: day {worst[0]} drops {worst[1]:.4f}",
            "Org F1 should be monotonically non-decreasing. A drop suggests person decisions are corrupting org results.")

    final = org_f1s[-1]
    growth = org_f1s[-1] - org_f1s[0] if len(org_f1s) > 1 else 0
    return Check("Org F1 progression", "pass",
        f"Org F1 grows monotonically: {org_f1s[0]:.4f} → {final:.4f} (+{growth:.4f} over {len(org_f1s)} days)")


def check_f1_monotonic(report: dict) -> Check:
    """Warn if F1 drops significantly between days (unexpected for growing graphs)."""
    daily = report.get("daily_results", [])
    f1s = [(d["day"], d["person_result"]["resolution_f1"]) for d in daily
           if d.get("person_result") and d["person_result"].get("resolution_f1", 0) > 0]
    if len(f1s) < 3:
        return Check("F1 progression", "pass", "Too few days to check")

    drops = []
    for i in range(1, len(f1s)):
        delta = f1s[i][1] - f1s[i-1][1]
        if delta < -0.03:  # >3pp drop
            drops.append((f1s[i][0], delta))

    if drops:
        worst = min(drops, key=lambda x: x[1])
        return Check("F1 progression", "warn",
            f"{len(drops)} significant F1 drops; worst: day {worst[0]} ({worst[1]*100:+.1f}pp)",
            "Large drops may indicate WCC exploration phases (days 15-18 for adaptive) or data issues.")
    return Check("F1 progression", "pass", "F1 increases monotonically (no drops > 3pp)")


def check_quality_nonzero(report: dict) -> Check:
    """Verify final quality metrics are non-zero."""
    pq = report.get("person_quality", {})
    oq = report.get("org_quality", {})
    issues = []
    for name, q in [("Person", pq), ("Org", oq)]:
        for metric in ["precision", "recall", "f1"]:
            v = q.get(metric, 0)
            if v == 0:
                issues.append(f"{name} {metric}=0")
            elif v < 0.1:
                issues.append(f"{name} {metric}={v:.4f} (suspiciously low)")

    if issues:
        return Check("Quality non-zero", "fail", "; ".join(issues),
            "Zero or near-zero metrics suggest evaluation failed, ground truth mismatch, or no entities were resolved.")
    return Check("Quality non-zero", "pass",
        f"Person F1={pq.get('f1',0):.4f}, Org F1={oq.get('f1',0):.4f}")


def check_daily_count(report: dict) -> Check:
    """Verify the expected number of days were processed."""
    expected = report.get("config", {}).get("num_days", 30)
    actual = len(report.get("daily_results", []))
    skipped = report.get("summary", {}).get("days_skipped", 0)

    if actual == 0:
        return Check("Day count", "fail", "No daily results")
    if actual < expected:
        return Check("Day count", "warn",
            f"Expected {expected} days, got {actual} ({skipped} skipped)",
            "Some days may have been skipped due to low record delta.")
    return Check("Day count", "pass", f"{actual} days processed (expected {expected})")


def check_dimensions_nonzero(report: dict) -> Check:
    """Check that graph dimensions are being captured (non-zero singleton_ratio)."""
    daily = report.get("daily_results", [])
    engine = report.get("config", {}).get("decision_engine_mode", "")

    if engine != "adaptive":
        return Check("Graph dimensions", "pass", "Not applicable (non-adaptive engine)")

    # Dimensions are stored at gim_metrics.graph_dimensions.{field}
    has_dims = False
    sample_dims = {}
    for d in daily:
        gim = d.get("gim_metrics", {})
        dims = gim.get("graph_dimensions", {})
        if dims.get("singleton_ratio", 0) > 0 or dims.get("modularity", 0) > 0:
            has_dims = True
            sample_dims = dims
            break
        # Also check flat path for older report formats
        if gim.get("singleton_ratio", 0) > 0 or gim.get("modularity", 0) > 0:
            has_dims = True
            break

    if not has_dims:
        return Check("Graph dimensions", "warn",
            "No graph dimension data found in daily results",
            "The adaptive engine needs dimensions for Level 3 (Context-Aware). Check DimensionTracker queries.")

    detail = ""
    if sample_dims:
        detail = f" (modularity={sample_dims.get('modularity', 0):.3f}, singleton_ratio={sample_dims.get('singleton_ratio', 0):.1%})"
    return Check("Graph dimensions", "pass", f"Dimension data present in daily results{detail}")


def check_algorithm_diversity(report: dict) -> Check:
    """For adaptive engine, verify that multiple algorithms were tested."""
    engine = report.get("config", {}).get("decision_engine_mode", "")
    daily = report.get("daily_results", [])

    if engine != "adaptive":
        return Check("Algorithm diversity", "pass", "Not applicable")

    algos = set(d.get("clustering_algorithm", "") for d in daily if d.get("clustering_algorithm"))
    if len(algos) < 2:
        return Check("Algorithm diversity", "warn",
            f"Only {algos} tested — adaptive should explore both Louvain and WCC",
            "The adaptive engine should test WCC during exploration (days 0-4) and re-exploration (days 15+).")

    algo_counts = {}
    for d in daily:
        a = d.get("clustering_algorithm", "")
        if a:
            algo_counts[a] = algo_counts.get(a, 0) + 1

    counts_str = ", ".join(f"{a}: {c}" for a, c in sorted(algo_counts.items()))
    return Check("Algorithm diversity", "pass", f"Algorithms tested: {counts_str}")


def check_decision_levels(report: dict) -> Check:
    """For adaptive engine, verify progression through all 3 levels."""
    engine = report.get("config", {}).get("decision_engine_mode", "")
    daily = report.get("daily_results", [])
    num_days = len(daily)

    if engine != "adaptive":
        return Check("Decision levels", "pass", "Not applicable")

    levels = set(d.get("decision_level", 0) for d in daily)
    levels.discard(0)

    if num_days >= 15 and 3 not in levels:
        return Check("Decision levels", "warn",
            f"30-day run but Level 3 (Context-Aware) never reached. Levels seen: {sorted(levels)}",
            "Level 3 requires ≥15 days. If missing, the engine may be stuck in Level 2.")
    if num_days >= 5 and len(levels) < 2:
        return Check("Decision levels", "warn",
            f"Only {len(levels)} level(s) reached: {sorted(levels)}")

    level_names = {1: "Exploration", 2: "Outcome", 3: "Context"}
    seen = ", ".join(f"L{l} ({level_names.get(l, '?')})" for l in sorted(levels))
    return Check("Decision levels", "pass", f"Levels reached: {seen}")


def check_cross_entity_accuracy(report: dict) -> Check:
    """Verify cross-entity accuracy (WORKS_FOR_ORG links)."""
    ce = report.get("cross_entity", {})
    acc = ce.get("accuracy", -1)
    links = ce.get("total_links", 0)

    if acc < 0:
        return Check("Cross-entity accuracy", "warn", "No cross-entity data in report")
    if acc < 1.0:
        return Check("Cross-entity accuracy", "warn",
            f"Accuracy={acc:.4f} ({links} links) — expected 1.0",
            "Cross-entity links should be deterministic. Accuracy < 1.0 suggests a cascading resolution bug.")
    return Check("Cross-entity accuracy", "pass", f"Accuracy={acc:.4f} ({links} links)")


def check_duration_reasonable(report: dict) -> Check:
    """Flag unusually fast or slow experiments."""
    dur = report.get("summary", {}).get("total_duration_sec", 0)
    days = len(report.get("daily_results", []))
    engine = report.get("config", {}).get("decision_engine_mode", "")

    if dur == 0:
        return Check("Duration", "fail", "Total duration is 0")

    per_day = dur / days if days > 0 else 0

    # Expected ranges based on engine type
    if engine == "rule":
        if per_day < 1.0:
            return Check("Duration", "warn",
                f"Rule-based at {per_day:.1f}s/day (expected 2-4s early, growing to 100s+ late)",
                "Very fast for rule-based with rebuilds — rebuilds may not be executing.")
        return Check("Duration", "pass", f"{dur:.0f}s total, {per_day:.1f}s/day avg")
    else:
        if per_day > 10:
            return Check("Duration", "warn",
                f"{engine} at {per_day:.1f}s/day (expected 2-7s for incremental)",
                "Unusually slow for incremental-only. Check for missing indexes or large graph.")
        return Check("Duration", "pass", f"{dur:.0f}s total, {per_day:.1f}s/day avg")


# ── Run all checks ────────────────────────────────────────────────────

ALL_CHECKS = [
    check_report_structure,
    check_quality_nonzero,
    check_daily_count,
    check_rebuilds_executing,
    check_rebuild_duration_consistency,
    check_org_invariance,
    check_f1_monotonic,
    check_dimensions_nonzero,
    check_algorithm_diversity,
    check_decision_levels,
    check_cross_entity_accuracy,
    check_duration_reasonable,
]


def validate_experiment(filepath: str) -> ExperimentValidation:
    """Run all checks on a single experiment report."""
    try:
        with open(filepath) as f:
            report = json.load(f)
    except Exception as e:
        v = ExperimentValidation(filename=filepath)
        v.checks.append(Check("File load", "fail", str(e)))
        return v

    config = report.get("config", {})
    v = ExperimentValidation(
        filename=os.path.basename(filepath),
        name=config.get("experiment_name", ""),
        engine=config.get("decision_engine_mode", ""),
        threshold=config.get("person_similarity_threshold", 0.0),
    )

    for check_fn in ALL_CHECKS:
        try:
            v.checks.append(check_fn(report))
        except Exception as e:
            v.checks.append(Check(check_fn.__name__, "fail", f"Check crashed: {e}"))

    return v


# ── Cross-experiment checks ───────────────────────────────────────────

def cross_validate(validations: List[ExperimentValidation], reports: List[dict]) -> List[Check]:
    """Checks that require comparing multiple experiments."""
    checks = []

    # Org F1 should be identical across experiments with the same num_days
    # (ablation runs 5 days, others run 30 — different final org F1 is expected)
    from collections import defaultdict
    by_days = defaultdict(dict)
    for v, r in zip(validations, reports):
        f1 = r.get("org_quality", {}).get("f1", 0)
        num_days = r.get("config", {}).get("num_days", len(r.get("daily_results", [])))
        if f1 > 0:
            by_days[num_days][v.filename] = f1

    for num_days, org_f1s in sorted(by_days.items()):
        if len(org_f1s) < 2:
            continue
        vals = list(org_f1s.values())
        spread = max(vals) - min(vals)
        if spread > 0.001:
            checks.append(Check(f"Cross-experiment org F1 ({num_days}d)",
                "fail" if spread > 0.01 else "warn",
                f"Org F1 varies across {num_days}-day experiments (spread={spread:.4f}): {', '.join(f'{k}={v:.4f}' for k,v in org_f1s.items())}",
                f"Org F1 should be identical across all {num_days}-day experiments using the same dataset."))
        else:
            checks.append(Check(f"Cross-experiment org F1 ({num_days}d)", "pass",
                f"Org F1 consistent at {vals[0]:.4f} across {len(org_f1s)} experiments ({num_days} days)"))

    # Rule-based should outperform adaptive when comparing like-for-like
    # Only compare experiments from the same group (matching name prefix) and rebuild config
    def get_group_prefix(name):
        """Extract experiment group from name."""
        for prefix in ['comparison_', 'threshold_', 'algo_', 'rebuild_', 'sched_', 'ablation_']:
            if name.startswith(prefix):
                return prefix.rstrip('_')
        return None

    seen_pairs = set()
    for v1, r1 in zip(validations, reports):
        if r1.get("config", {}).get("decision_engine_mode") != "rule":
            continue
        t1 = r1.get("config", {}).get("person_similarity_threshold", 0)
        r1_suppressed = r1.get("config", {}).get("suppress_engine_rebuilds", False)
        r1_scheduled = r1.get("config", {}).get("rebuild_every_n_days", None)
        r1_group = get_group_prefix(v1.name)

        for v2, r2 in zip(validations, reports):
            if r2.get("config", {}).get("decision_engine_mode") != "adaptive":
                continue
            t2 = r2.get("config", {}).get("person_similarity_threshold", 0)
            r2_suppressed = r2.get("config", {}).get("suppress_engine_rebuilds", False)
            r2_scheduled = r2.get("config", {}).get("rebuild_every_n_days", None)
            r2_group = get_group_prefix(v2.name)

            # Only compare experiments at same threshold, same rebuild config, same group
            if abs(t1 - t2) > 0.005:
                continue
            if r1_suppressed != r2_suppressed or r1_scheduled != r2_scheduled:
                continue
            if r1_group != r2_group:
                continue

            # Avoid duplicate pair checks
            pair_key = (v1.filename, v2.filename)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            rf1 = r1.get("person_quality", {}).get("f1", 0)
            af1 = r2.get("person_quality", {}).get("f1", 0)
            gap = rf1 - af1

            # Expected gap depends on whether rebuilds are active
            has_rebuilds = not r1_suppressed or r1_scheduled
            label = f"Rule vs Adaptive @ {t1:.2f}"
            if r1_group:
                label += f" ({r1_group})"
            if r1_suppressed:
                label += " [incremental-only]"

            if has_rebuilds:
                # With rebuilds, rule should outperform by 3-6pp
                if gap < 0:
                    checks.append(Check(label, "warn",
                        f"Adaptive (F1={af1:.4f}) outperforms Rule (F1={rf1:.4f}) — unexpected if rule has rebuilds",
                        "Rule-based with rebuilds should have higher F1 due to recall gains."))
                elif gap < 0.02:
                    checks.append(Check(label, "warn",
                        f"Gap is only +{gap*100:.1f}pp (expected 3-6pp with rebuilds). Rebuilds may not be fully effective."))
                else:
                    checks.append(Check(label, "pass",
                        f"Rule outperforms by +{gap*100:.1f}pp (Rule={rf1:.4f}, Adaptive={af1:.4f})"))
            else:
                # Without rebuilds (incremental-only), gap should be small (algorithm effect only)
                if abs(gap) > 0.03:
                    checks.append(Check(label, "warn",
                        f"Gap is {gap*100:+.1f}pp (Rule={rf1:.4f}, Adaptive={af1:.4f}) — expected <3pp in incremental-only mode"))
                else:
                    checks.append(Check(label, "pass",
                        f"Gap is {gap*100:+.1f}pp (Rule={rf1:.4f}, Adaptive={af1:.4f}) — consistent with incremental-only mode"))

    return checks


# ── Output formatting ─────────────────────────────────────────────────

def print_validation(v: ExperimentValidation):
    status = "✅ ALL PASS" if v.passed else ("❌ FAILURES" if v.has_failures else "⚠️  WARNINGS")
    print(f"\n{'='*72}")
    print(f"  {v.filename}")
    print(f"  {v.name} | engine={v.engine} | threshold={v.threshold:.2f}")
    print(f"  {v.summary} — {status}")
    print(f"{'='*72}")

    for c in v.checks:
        print(f"  {c.icon}  {c.name}: {c.message}")
        if c.detail and c.status != "pass":
            for line in c.detail.split("\n"):
                print(f"      → {line}")


def print_cross(checks: List[Check]):
    if not checks:
        return
    print(f"\n{'='*72}")
    print(f"  CROSS-EXPERIMENT CHECKS")
    print(f"{'='*72}")
    for c in checks:
        print(f"  {c.icon}  {c.name}: {c.message}")
        if c.detail and c.status != "pass":
            for line in c.detail.split("\n"):
                print(f"      → {line}")


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Validate experiment reports")
    parser.add_argument("paths", nargs="+", help="JSON files or directories containing them")
    parser.add_argument("--strict", action="store_true", help="Exit with error on warnings too")
    parser.add_argument("--json", action="store_true", help="Output results as JSON")
    args = parser.parse_args()

    # Collect all JSON files
    files = []
    for path in args.paths:
        if os.path.isdir(path):
            # Search at all depths for any JSON that looks like a report
            for pattern in [
                os.path.join(path, "*.json"),                              # directly in dir
                os.path.join(path, "**", "*.json"),                        # in subdirs
            ]:
                files.extend(sorted(glob.glob(pattern, recursive=True)))
        elif os.path.isfile(path) and path.endswith(".json"):
            files.append(path)

    # Deduplicate, preserving order
    files = list(dict.fromkeys(files))

    # Filter: only files that look like experiment reports (have 'config' and 'daily_results')
    valid_files = []
    for f in files:
        try:
            with open(f) as fh:
                data = json.load(fh)
            if "daily_results" in data and "config" in data:
                valid_files.append(f)
        except (json.JSONDecodeError, KeyError, IOError):
            continue
    files = valid_files

    if not files:
        # Help the user debug
        all_json = []
        for path in args.paths:
            if os.path.isdir(path):
                all_json.extend(glob.glob(os.path.join(path, "**", "*.json"), recursive=True))
                all_json.extend(glob.glob(os.path.join(path, "*.json")))
        if all_json:
            print(f"Found {len(all_json)} JSON file(s) but none are experiment reports")
            print(f"(experiment reports must contain 'config' and 'daily_results' keys)")
            print(f"\nFiles found:")
            for f in all_json[:10]:
                print(f"  {f}")
            if len(all_json) > 10:
                print(f"  ... and {len(all_json)-10} more")
        else:
            print(f"No JSON files found in: {', '.join(args.paths)}")
            print(f"\nCheck that the path is correct:")
            for path in args.paths:
                exists = "✅ exists" if os.path.exists(path) else "❌ not found"
                is_dir = "(directory)" if os.path.isdir(path) else "(file)" if os.path.isfile(path) else ""
                print(f"  {path} — {exists} {is_dir}")
        sys.exit(1)

    print(f"Validating {len(files)} experiment report(s)...\n")

    validations = []
    reports = []
    for f in files:
        v = validate_experiment(f)
        validations.append(v)
        try:
            with open(f) as fh:
                reports.append(json.load(fh))
        except:
            reports.append({})

    for v in validations:
        print_validation(v)

    # Cross-experiment checks
    if len(validations) >= 2:
        cross_checks = cross_validate(validations, reports)
        print_cross(cross_checks)

    # Summary
    total_checks = sum(len(v.checks) for v in validations)
    total_pass = sum(sum(1 for c in v.checks if c.status == "pass") for v in validations)
    total_warn = sum(sum(1 for c in v.checks if c.status == "warn") for v in validations)
    total_fail = sum(sum(1 for c in v.checks if c.status == "fail") for v in validations)

    print(f"\n{'─'*72}")
    print(f"  SUMMARY: {total_checks} checks across {len(validations)} experiments")
    print(f"  ✅ {total_pass} pass   ⚠️  {total_warn} warn   ❌ {total_fail} fail")
    print(f"{'─'*72}")

    if args.json:
        output = {
            "experiments": [{
                "filename": v.filename, "name": v.name, "engine": v.engine,
                "threshold": v.threshold, "passed": v.passed,
                "checks": [{"name": c.name, "status": c.status, "message": c.message, "detail": c.detail} for c in v.checks]
            } for v in validations],
            "summary": {"total": total_checks, "pass": total_pass, "warn": total_warn, "fail": total_fail},
        }
        print(json.dumps(output, indent=2))

    # Exit code
    if total_fail > 0:
        sys.exit(1)
    if args.strict and total_warn > 0:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()