"""
Threshold Sensitivity Analysis Script

Parses JSON experiment reports from the threshold sensitivity runs and produces:
1. Summary comparison table (threshold × engine × metrics)
2. Singleton ratio analysis across thresholds
3. Precision-recall tradeoff characterization
4. Adaptive engine behavior differences across thresholds

Usage:
    python analyze_threshold_sensitivity.py --results-dir mlops_evaluation/results/threshold_sensitivity
    python analyze_threshold_sensitivity.py --results-dir mlops_evaluation/results/threshold_sensitivity --output-csv results_summary.csv

Author: MLOps KG Pipeline
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple


def find_report_files(results_dir: str) -> List[str]:
    """
    Find all experiment report JSON files in results directory.
    
    Returns:
        List of filepaths (deduplicated)
    """
    seen = set()
    reports = []
    
    # Single recursive glob covers all depths
    for filepath in glob.glob(os.path.join(results_dir, "**", "integrated_report_*.json"), recursive=True):
        # Skip analysis files and duplicates
        if '_analysis.json' in filepath:
            continue
        real = os.path.realpath(filepath)
        if real not in seen:
            seen.add(real)
            reports.append(filepath)
    
    # Also check flat directory (no subdirs)
    if not reports:
        for filepath in glob.glob(os.path.join(results_dir, "integrated_report_*.json")):
            if '_analysis.json' not in filepath:
                real = os.path.realpath(filepath)
                if real not in seen:
                    seen.add(real)
                    reports.append(filepath)
    
    return sorted(reports)


def parse_report(filepath: str) -> Dict[str, Any]:
    """Parse a single experiment report JSON."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    config = data.get('config', {})
    summary = data.get('summary', {})
    person_quality = data.get('person_quality', {})
    org_quality = data.get('org_quality', {})
    daily_results = data.get('daily_results', [])
    
    # Extract threshold and engine from config
    threshold = config.get('person_similarity_threshold', 0.90)
    engine = config.get('decision_engine_mode', 'unknown')
    experiment_name = config.get('experiment_name', os.path.basename(filepath))
    
    # Count rebuilds from daily results
    rebuild_count = 0
    algorithm_switches = 0
    prev_algo = None
    singleton_ratios = []
    decision_levels = defaultdict(int)
    
    for day_result in daily_results:
        # Count rebuilds
        if day_result.get('update_decision', '') in ('full_rebuild', 'partial_rebuild'):
            rebuild_count += 1
        
        # Count algorithm switches
        algo = day_result.get('clustering_algorithm', '')
        if prev_algo and algo != prev_algo:
            algorithm_switches += 1
        prev_algo = algo
        
        # Track decision levels (adaptive engine)
        level = day_result.get('decision_level', 0)
        if level > 0:
            level_names = {1: 'Exploration', 2: 'Outcome-Based', 3: 'Context-Aware'}
            decision_levels[level_names.get(level, f'Level {level}')] += 1
        
        # Extract singleton ratios from person results
        person_result = day_result.get('person_result', {})
        if person_result and person_result.get('singleton_ratio') is not None:
            singleton_ratios.append(person_result['singleton_ratio'])
        
        # Try GIM metrics for graph dimensions
        gim_metrics = day_result.get('gim_metrics', {})
        graph_dims = gim_metrics.get('graph_dimensions', {})
        if graph_dims and graph_dims.get('singleton_ratio', 0) > 0:
            singleton_ratios.append(graph_dims['singleton_ratio'])
    
    # Compute F1 trajectory (last 5 days average)
    person_f1_trajectory = []
    for dr in daily_results:
        pr = dr.get('person_result', {})
        if pr and pr.get('resolution_f1', 0) > 0:
            person_f1_trajectory.append(pr['resolution_f1'])
    
    last5_avg_f1 = (
        sum(person_f1_trajectory[-5:]) / len(person_f1_trajectory[-5:])
        if len(person_f1_trajectory) >= 5 else
        sum(person_f1_trajectory) / max(len(person_f1_trajectory), 1)
    )
    
    # Find analysis file for adaptive engine correlations
    analysis_path = filepath.replace('.json', '_analysis.json')
    correlations = {}
    if os.path.exists(analysis_path):
        try:
            with open(analysis_path, 'r') as f:
                analysis = json.load(f)
            correlations = analysis.get('correlations', {})
        except Exception:
            pass
    
    return {
        'filepath': filepath,
        'experiment_name': experiment_name,
        'threshold': threshold,
        'engine': engine,
        'person_precision': person_quality.get('precision', 0),
        'person_recall': person_quality.get('recall', 0),
        'person_f1': person_quality.get('f1', 0),
        'person_clusters': person_quality.get('clusters', 0),
        'org_precision': org_quality.get('precision', 0),
        'org_recall': org_quality.get('recall', 0),
        'org_f1': org_quality.get('f1', 0),
        'org_clusters': org_quality.get('clusters', 0),
        'days_processed': summary.get('days_processed', 0),
        'days_skipped': summary.get('days_skipped', 0),
        'total_person_records': summary.get('total_person_records', 0),
        'rebuild_count': rebuild_count,
        'algorithm_switches': algorithm_switches,
        'decision_levels': dict(decision_levels),
        'singleton_ratios': singleton_ratios,
        'avg_singleton_ratio': (
            sum(singleton_ratios) / len(singleton_ratios) if singleton_ratios else 0
        ),
        'final_singleton_ratio': singleton_ratios[-1] if singleton_ratios else 0,
        'person_f1_trajectory': person_f1_trajectory,
        'last5_avg_f1': last5_avg_f1,
        'correlations': correlations,
    }


def print_main_comparison_table(results: List[Dict[str, Any]]):
    """Print the main comparison table: threshold × engine × metrics."""
    print("\n" + "=" * 100)
    print("TABLE 1: THRESHOLD SENSITIVITY — FINAL METRICS")
    print("=" * 100)
    
    # Header
    header = f"{'Threshold':>10} {'Engine':>10} │ {'P-Prec':>7} {'P-Rec':>7} {'P-F1':>7} │ {'O-Prec':>7} {'O-Rec':>7} {'O-F1':>7} │ {'Rebuilds':>8} {'Singletons':>10}"
    print(header)
    print("─" * len(header))
    
    # Sort by threshold, then engine
    sorted_results = sorted(results, key=lambda r: (r['threshold'], r['engine']))
    
    for r in sorted_results:
        singleton_str = f"{r['final_singleton_ratio']:.1%}" if r['final_singleton_ratio'] > 0 else "N/A"
        print(
            f"{r['threshold']:>10.2f} {r['engine']:>10} │ "
            f"{r['person_precision']:>7.4f} {r['person_recall']:>7.4f} {r['person_f1']:>7.4f} │ "
            f"{r['org_precision']:>7.4f} {r['org_recall']:>7.4f} {r['org_f1']:>7.4f} │ "
            f"{r['rebuild_count']:>8} {singleton_str:>10}"
        )
    
    print("─" * len(header))


def print_threshold_effect_table(results: List[Dict[str, Any]]):
    """Print threshold effect analysis — grouped by engine."""
    print("\n" + "=" * 100)
    print("TABLE 2: THRESHOLD EFFECT (DELTA FROM 0.90 BASELINE)")
    print("=" * 100)
    
    # Find 0.90 baselines
    baselines = {r['engine']: r for r in results if abs(r['threshold'] - 0.90) < 0.001}
    
    if not baselines:
        print("  No 0.90 baseline found. Skipping delta table.")
        return
    
    header = f"{'Threshold':>10} {'Engine':>10} │ {'ΔP-F1':>8} {'ΔP-Prec':>8} {'ΔP-Rec':>8} │ {'ΔO-F1':>8} {'ΔSingletons':>12}"
    print(header)
    print("─" * len(header))
    
    sorted_results = sorted(results, key=lambda r: (r['engine'], r['threshold']))
    
    for r in sorted_results:
        baseline = baselines.get(r['engine'])
        if not baseline:
            continue
        
        dp_f1 = r['person_f1'] - baseline['person_f1']
        dp_prec = r['person_precision'] - baseline['person_precision']
        dp_rec = r['person_recall'] - baseline['person_recall']
        do_f1 = r['org_f1'] - baseline['org_f1']
        d_sing = r['final_singleton_ratio'] - baseline['final_singleton_ratio']
        
        marker = " ←base" if abs(r['threshold'] - 0.90) < 0.001 else ""
        
        sing_str = f"{d_sing:>+.1%}" if r['final_singleton_ratio'] > 0 and baseline['final_singleton_ratio'] > 0 else "N/A"
        
        print(
            f"{r['threshold']:>10.2f} {r['engine']:>10} │ "
            f"{dp_f1:>+8.4f} {dp_prec:>+8.4f} {dp_rec:>+8.4f} │ "
            f"{do_f1:>+8.4f} {sing_str:>12}{marker}"
        )
    
    print("─" * len(header))
    print()
    print("Interpretation guide:")
    print("  • Lower threshold → more merges → higher recall, lower precision, fewer singletons")
    print("  • Higher threshold → fewer merges → lower recall, higher precision, more singletons")
    print("  • Org F1 should be relatively stable (org threshold is independent)")


def print_singleton_analysis(results: List[Dict[str, Any]]):
    """Print singleton ratio analysis across thresholds."""
    print("\n" + "=" * 80)
    print("TABLE 3: SINGLETON RATIO BEHAVIOR")
    print("=" * 80)
    
    header = f"{'Threshold':>10} {'Engine':>10} │ {'Avg Singleton%':>15} {'Final Singleton%':>16} {'Clusters':>10}"
    print(header)
    print("─" * len(header))
    
    sorted_results = sorted(results, key=lambda r: (r['threshold'], r['engine']))
    
    for r in sorted_results:
        avg_s = f"{r['avg_singleton_ratio']:.1%}" if r['avg_singleton_ratio'] > 0 else "N/A"
        fin_s = f"{r['final_singleton_ratio']:.1%}" if r['final_singleton_ratio'] > 0 else "N/A"
        
        print(
            f"{r['threshold']:>10.2f} {r['engine']:>10} │ "
            f"{avg_s:>15} {fin_s:>16} {r['person_clusters']:>10}"
        )
    
    print("─" * len(header))
    print()
    print("Key question: At which threshold does singleton ratio cross 50%?")
    print("  • Above 50% singletons → under-merging → singleton_ratio predicts WCC failure")
    print("  • Below 50% singletons → WCC may become viable")


def print_adaptive_behavior(results: List[Dict[str, Any]]):
    """Print adaptive engine behavior comparison across thresholds."""
    adaptive_results = [r for r in results if r['engine'] == 'adaptive']
    
    if not adaptive_results:
        return
    
    print("\n" + "=" * 80)
    print("TABLE 4: ADAPTIVE ENGINE BEHAVIOR ACROSS THRESHOLDS")
    print("=" * 80)
    
    header = f"{'Threshold':>10} │ {'Final F1':>9} {'Rebuilds':>9} {'Switches':>9} │ {'Exploration':>12} {'Outcome':>9} {'Context':>9}"
    print(header)
    print("─" * len(header))
    
    for r in sorted(adaptive_results, key=lambda x: x['threshold']):
        levels = r['decision_levels']
        exploration = levels.get('Exploration', 0)
        outcome = levels.get('Outcome-Based', 0)
        context = levels.get('Context-Aware', 0)
        
        print(
            f"{r['threshold']:>10.2f} │ "
            f"{r['person_f1']:>9.4f} {r['rebuild_count']:>9} {r['algorithm_switches']:>9} │ "
            f"{exploration:>12} {outcome:>9} {context:>9}"
        )
    
    print("─" * len(header))
    
    # Print correlations if available
    print("\n  Learned Correlations (Context-Aware level):")
    for r in sorted(adaptive_results, key=lambda x: x['threshold']):
        if r['correlations']:
            print(f"\n  Threshold {r['threshold']:.2f}:")
            for algo, corrs in r['correlations'].items():
                if corrs:
                    sorted_corrs = sorted(corrs.items(), key=lambda x: abs(x[1]), reverse=True)
                    top = sorted_corrs[:3]
                    top_str = ", ".join(f"{k}={v:+.3f}" for k, v in top)
                    print(f"    {algo}: {top_str}")


def print_precision_recall_tradeoff(results: List[Dict[str, Any]]):
    """Print precision-recall tradeoff summary."""
    print("\n" + "=" * 80)
    print("TABLE 5: PRECISION-RECALL TRADEOFF (Person Entity)")
    print("=" * 80)
    print()
    print("  Expected pattern:")
    print("  • 0.80 threshold: HIGH recall, LOWER precision (aggressive merging)")
    print("  • 0.95 threshold: LOW recall, HIGHER precision (conservative merging)")
    print()
    
    # Group by engine
    engines = set(r['engine'] for r in results)
    
    for engine in sorted(engines):
        engine_results = sorted(
            [r for r in results if r['engine'] == engine],
            key=lambda x: x['threshold']
        )
        
        print(f"  Engine: {engine}")
        print(f"  {'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Direction':>12}")
        print(f"  {'─' * 56}")
        
        prev_f1 = None
        for r in engine_results:
            if prev_f1 is not None:
                direction = "↑" if r['person_f1'] > prev_f1 else "↓" if r['person_f1'] < prev_f1 else "→"
            else:
                direction = "—"
            prev_f1 = r['person_f1']
            
            print(
                f"  {r['threshold']:>10.2f} {r['person_precision']:>10.4f} "
                f"{r['person_recall']:>10.4f} {r['person_f1']:>10.4f} {direction:>12}"
            )
        
        # Find optimal threshold for this engine
        best = max(engine_results, key=lambda x: x['person_f1'])
        print(f"  → Optimal threshold: {best['threshold']:.2f} (F1={best['person_f1']:.4f})")
        print()


def export_csv(results: List[Dict[str, Any]], output_path: str):
    """Export results to CSV."""
    import csv
    
    fieldnames = [
        'threshold', 'engine', 
        'person_precision', 'person_recall', 'person_f1', 'person_clusters',
        'org_precision', 'org_recall', 'org_f1', 'org_clusters',
        'rebuild_count', 'algorithm_switches',
        'avg_singleton_ratio', 'final_singleton_ratio',
        'last5_avg_f1', 'days_processed',
        'experiment_name',
    ]
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        for r in sorted(results, key=lambda x: (x['threshold'], x['engine'])):
            writer.writerow(r)
    
    print(f"\nCSV exported to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze threshold sensitivity experiment results")
    parser.add_argument('--results-dir', required=True, help='Directory containing experiment results')
    parser.add_argument('--output-csv', default=None, help='Optional CSV output path')
    parser.add_argument('--verbose', action='store_true', help='Show detailed per-day analysis')
    parser.add_argument('--include-ablation', action='store_true', 
                        help='Include ablation experiments (excluded by default)')
    args = parser.parse_args()
    
    # Find reports
    report_files = find_report_files(args.results_dir)
    
    if not report_files:
        print(f"ERROR: No report files found in {args.results_dir}")
        print("Expected files matching: integrated_report_*.json")
        sys.exit(1)
    
    print(f"Found {len(report_files)} report files:")
    for f in report_files:
        print(f"  {f}")
    
    # Parse all reports
    all_results = []
    for filepath in report_files:
        try:
            result = parse_report(filepath)
            all_results.append(result)
            print(f"  ✓ Parsed: threshold={result['threshold']}, engine={result['engine']}, "
                  f"person_f1={result['person_f1']:.4f}, name={result['experiment_name']}")
        except Exception as e:
            print(f"  ✗ Failed to parse {filepath}: {e}")
    
    if not all_results:
        print("ERROR: No valid results parsed.")
        sys.exit(1)
    
    # Separate ablation experiments (they test signal combinations, not thresholds)
    ablation = [r for r in all_results if 'ablation' in r['experiment_name'].lower()]
    results = [r for r in all_results if 'ablation' not in r['experiment_name'].lower()]
    
    if ablation and not args.include_ablation:
        print(f"\n  Excluded {len(ablation)} ablation experiments (use --include-ablation to include):")
        for r in ablation:
            print(f"    {r['experiment_name']:40s} F1={r['person_f1']:.4f}")
    elif ablation:
        results = all_results
    
    # Deduplicate: if comparison_* and threshold_* exist at same engine+threshold,
    # prefer the threshold_ experiment (dedicated threshold sensitivity run)
    by_key = {}
    for r in results:
        key = (r['engine'], round(r['threshold'], 3))
        if key not in by_key:
            by_key[key] = r
        elif 'threshold' in r['experiment_name'].lower() and 'threshold' not in by_key[key]['experiment_name'].lower():
            by_key[key] = r  # prefer threshold_ experiment
    
    results = sorted(by_key.values(), key=lambda r: (r['threshold'], r['engine']))
    
    print(f"\n  Using {len(results)} experiments for analysis:")
    for r in results:
        print(f"    {r['experiment_name']:40s} engine={r['engine']:10s} "
              f"threshold={r['threshold']:.2f} F1={r['person_f1']:.4f}")
    
    # Generate tables
    print_main_comparison_table(results)
    print_threshold_effect_table(results)
    print_singleton_analysis(results)
    print_adaptive_behavior(results)
    print_precision_recall_tradeoff(results)
    
    # Export CSV if requested
    if args.output_csv:
        export_csv(results, args.output_csv)
    
    # Final summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    best_overall = max(results, key=lambda r: r['person_f1'])
    print(f"Best Person F1: {best_overall['person_f1']:.4f} "
          f"(threshold={best_overall['threshold']}, engine={best_overall['engine']})")
    
    # Find threshold where singleton ratio crosses key boundaries
    for engine in sorted(set(r['engine'] for r in results)):
        engine_results = sorted(
            [r for r in results if r['engine'] == engine and r['final_singleton_ratio'] > 0],
            key=lambda x: x['threshold']
        )
        if engine_results:
            below_50 = [r for r in engine_results if r['final_singleton_ratio'] < 0.50]
            above_80 = [r for r in engine_results if r['final_singleton_ratio'] >= 0.80]
            
            if below_50:
                print(f"  {engine}: Singletons < 50% at threshold ≤ {below_50[-1]['threshold']:.2f}")
            if above_80:
                print(f"  {engine}: Singletons ≥ 80% at threshold ≥ {above_80[0]['threshold']:.2f}")
    
    print()


if __name__ == "__main__":
    main()