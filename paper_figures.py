"""
Paper-ready figures for the KG Entity Resolution MLOps evaluation.
Reads experiment JSON reports and generates publication-quality plots.

Usage:
    python paper_figures.py --results-dir mlops_evaluation/results/full_evaluation
    python paper_figures.py --results-dir results/ --format svg --dpi 600
    python paper_figures.py --results-dir results/ --output-dir figures/
"""

import argparse
import json
import glob
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Global style ─────────────────────────────────────────────────────

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.5,
})

COLORS = {
    'rule': '#dc2626',
    'adaptive': '#2563eb',
    'gim': '#16a34a',
    'rebuild': '#f59e0b',
    'wcc': '#8b5cf6',
    'gap': '#9ca3af',
}

LEVEL_NAMES = {1: 'Exploration', 2: 'Outcome', 3: 'Context'}
LEVEL_COLORS = {'Exploration': '#f59e0b', 'Outcome': '#16a34a', 'Context': '#2563eb'}


# ── Data loading ─────────────────────────────────────────────────────

def find_reports(results_dir):
    """Find all experiment report JSONs in directory tree (deduplicated)."""
    seen = set()
    reports = []

    for filepath in glob.glob(os.path.join(results_dir, '**', '*.json'), recursive=True):
        real = os.path.realpath(filepath)
        if real in seen or '_analysis.json' in filepath:
            continue
        seen.add(real)
        try:
            with open(filepath) as fh:
                data = json.load(fh)
            if 'daily_results' in data and 'config' in data:
                reports.append((filepath, data))
        except (json.JSONDecodeError, IOError):
            continue

    # Also check flat directory
    for filepath in glob.glob(os.path.join(results_dir, '*.json')):
        real = os.path.realpath(filepath)
        if real in seen or '_analysis.json' in filepath:
            continue
        seen.add(real)
        try:
            with open(filepath) as fh:
                data = json.load(fh)
            if 'daily_results' in data and 'config' in data:
                reports.append((filepath, data))
        except (json.JSONDecodeError, IOError):
            continue

    return sorted(reports, key=lambda x: x[0])


def parse_experiment(filepath, data):
    """Parse a single experiment report into a normalized dict."""
    config = data.get('config', {})
    pq = data.get('person_quality', {})
    oq = data.get('org_quality', {})
    summary = data.get('summary', {})
    daily = data.get('daily_results', [])

    engine = config.get('decision_engine_mode', 'unknown')
    threshold = config.get('person_similarity_threshold', 0.90)
    name = config.get('experiment_name', os.path.basename(filepath))

    parsed_daily = []
    for d in daily:
        pr = d.get('person_result', {}) or {}
        parsed_daily.append({
            'day': d.get('day', 0),
            'f1': pr.get('resolution_f1', 0),
            'prec': pr.get('resolution_precision', 0),
            'rec': pr.get('resolution_recall', 0),
            'dur': d.get('total_duration_sec', 0),
            'decision': d.get('update_decision', 'incremental'),
            'algo': d.get('clustering_algorithm', '') or pr.get('clustering_algorithm', ''),
            'level': LEVEL_NAMES.get(d.get('decision_level', 0), ''),
        })

    rebuilds = sum(1 for d in parsed_daily if d['decision'] == 'full_rebuild')

    return {
        'name': name, 'engine': engine, 'threshold': threshold,
        'filepath': filepath, 'daily': parsed_daily, 'rebuilds': rebuilds,
        'personF1': pq.get('f1', 0), 'personPrec': pq.get('precision', 0),
        'personRec': pq.get('recall', 0), 'orgF1': oq.get('f1', 0),
        'duration': summary.get('total_duration_sec', 0),
        'numDays': config.get('num_days', len(parsed_daily)),
    }


def load_all(results_dir):
    """Load and parse all experiments from a results directory."""
    reports = find_reports(results_dir)
    if not reports:
        print(f'ERROR: No experiment reports found in {results_dir}')
        print(f'Expected JSON files with "config" and "daily_results" keys.')
        sys.exit(1)

    all_experiments = [parse_experiment(f, d) for f, d in reports]

    # Separate ablation experiments (they test signal combinations, not thresholds)
    ablation = [e for e in all_experiments if 'ablation' in e['name'].lower()]
    experiments = [e for e in all_experiments if 'ablation' not in e['name'].lower()]

    # Deduplicate: if comparison_* and threshold_* exist at same engine+threshold,
    # prefer threshold_ (dedicated sensitivity run) over comparison_ (general run)
    by_key = {}
    for e in experiments:
        key = (e['engine'], round(e['threshold'], 3))
        if key not in by_key:
            by_key[key] = e
        elif 'threshold' in e['name'].lower() and 'threshold' not in by_key[key]['name'].lower():
            by_key[key] = e

    experiments = sorted(by_key.values(), key=lambda e: (e['threshold'], e['engine']))

    print(f'Loaded {len(experiments)} experiments (+ {len(ablation)} ablation, excluded from figures):')
    for e in experiments:
        print(f'  {e["name"]:40s} engine={e["engine"]:10s} threshold={e["threshold"]:.2f} '
              f'F1={e["personF1"]:.4f} dur={e["duration"]:.0f}s rebuilds={e["rebuilds"]}')
    if ablation:
        print(f'\n  Ablation experiments (excluded from threshold/engine figures):')
        for e in ablation:
            print(f'    {e["name"]:40s} F1={e["personF1"]:.4f}')
    print()
    return experiments


# ── Helpers ──────────────────────────────────────────────────────────

def get_by_engine(experiments, engine, threshold=0.90):
    candidates = [e for e in experiments if e['engine'] == engine]
    if not candidates:
        return None
    return min(candidates, key=lambda e: abs(e['threshold'] - threshold))


def get_with_daily(experiments, engine=None, threshold=0.90):
    candidates = [e for e in experiments if len(e['daily']) > 5]
    if engine:
        candidates = [e for e in candidates if e['engine'] == engine]
    if not candidates:
        return None
    return min(candidates, key=lambda e: abs(e['threshold'] - threshold))


def get_thresholds(experiments):
    return sorted(set(e['threshold'] for e in experiments))


def save(fig, out_dir, name, fmt, dpi):
    path = os.path.join(out_dir, f'{name}.{fmt}')
    fig.savefig(path, dpi=dpi, format=fmt)
    plt.close(fig)
    print(f'  Saved: {path}')


# ── Figure 1: F1 Trajectory ─────────────────────────────────────────

def fig1_f1_trajectory(experiments, out_dir, fmt, dpi):
    engines_with_daily = [e for e in experiments if len(e['daily']) > 5]
    seen = set()
    selected = []
    for e in sorted(engines_with_daily, key=lambda x: abs(x['threshold'] - 0.90)):
        if e['engine'] not in seen:
            seen.add(e['engine'])
            selected.append(e)

    if len(selected) < 2:
        print('  SKIP fig1: need >= 2 engines with daily data')
        return

    fig, ax = plt.subplots(figsize=(7, 4))

    for exp in selected:
        days = [d['day'] for d in exp['daily']]
        f1s = [d['f1'] for d in exp['daily']]
        c = COLORS.get(exp['engine'], '#666')
        label = f'{exp["engine"].capitalize()} ({exp["rebuilds"]} rebuilds)'
        ax.plot(days, f1s, color=c, linewidth=2.5, label=label, zorder=3)

    if len(selected) >= 2:
        e0, e1 = selected[0], selected[1]
        n = min(len(e0['daily']), len(e1['daily']))
        days = [e0['daily'][i]['day'] for i in range(n)]
        f1_0 = [e0['daily'][i]['f1'] for i in range(n)]
        f1_1 = [e1['daily'][i]['f1'] for i in range(n)]
        ax.fill_between(days, f1_0, f1_1, alpha=0.08, color=COLORS['gap'])
        gap = abs(f1_0[-1] - f1_1[-1])
        ax.annotate('', xy=(days[-1], max(f1_0[-1], f1_1[-1])),
                    xytext=(days[-1], min(f1_0[-1], f1_1[-1])),
                    arrowprops=dict(arrowstyle='<->', color='#666', lw=1.5))
        ax.text(days[-1] + 0.5, (f1_0[-1] + f1_1[-1]) / 2,
                f'+{gap*100:.1f}pp', fontsize=9, fontweight='bold', color='#444', va='center')

    adapt = get_with_daily(experiments, 'adaptive')
    if adapt:
        wcc = [d for d in adapt['daily'] if d['algo'] == 'wcc']
        if wcc:
            ax.scatter([d['day'] for d in wcc], [d['f1'] for d in wcc],
                       color=COLORS['wcc'], s=30, zorder=4, marker='D', label='WCC exploration')

    rule = get_with_daily(experiments, 'rule')
    if rule:
        first_rb = next((d for d in rule['daily'] if d['decision'] == 'full_rebuild'), None)
        if first_rb:
            ax.axvline(x=first_rb['day'], color=COLORS['rebuild'], linestyle='--', alpha=0.5, linewidth=1)
            ax.text(first_rb['day'] + 0.3, ax.get_ylim()[0] + 0.01, 'First\nrebuild',
                    fontsize=8, color=COLORS['rebuild'], va='bottom')

    ax.set_xlabel('Simulation Day')
    ax.set_ylabel('Person F1')
    ax.set_title('Quality Trajectory: Rebuild vs Incremental Strategy')
    ax.legend(loc='lower right', framealpha=0.9)
    save(fig, out_dir, 'fig1_f1_trajectory', fmt, dpi)


# ── Figure 2: Computation Cost ───────────────────────────────────────

def fig2_computation_cost(experiments, out_dir, fmt, dpi):
    fig, ax = plt.subplots(figsize=(7, 4))

    for engine in ['rule', 'adaptive', 'gim']:
        exp = get_with_daily(experiments, engine)
        if not exp:
            continue
        days = [d['day'] for d in exp['daily']]
        durs = [d['dur'] for d in exp['daily']]
        c = COLORS.get(engine, '#666')
        ax.plot(days, durs, color=c, linewidth=2, label=f'{engine.capitalize()} ({exp["rebuilds"]} rebuilds)')
        ax.annotate(f'{durs[-1]:.1f}s', xy=(days[-1], durs[-1]),
                    xytext=(days[-1] - 3, durs[-1] + max(durs) * 0.08),
                    fontsize=9, color=c, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=c, lw=1))

    ax.set_xlabel('Simulation Day')
    ax.set_ylabel('Duration per Day (seconds)')
    ax.set_title('Computation Cost: Rebuild Duration Grows Linearly')
    ax.legend(loc='upper left', framealpha=0.9)
    save(fig, out_dir, 'fig2_computation_cost', fmt, dpi)


# ── Figure 3: Engine Comparison ──────────────────────────────────────

def fig3_engine_comparison(experiments, out_dir, fmt, dpi):
    engines_090 = []
    for engine in ['rule', 'gim', 'adaptive']:
        exp = get_by_engine(experiments, engine, 0.90)
        if exp:
            engines_090.append(exp)

    if len(engines_090) < 2:
        print('  SKIP fig3: need >= 2 engines')
        return

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    names = [e['name'] for e in engines_090]
    colors = [COLORS.get(e['engine'], '#666') for e in engines_090]

    ax = axes[0]
    f1s = [e['personF1'] for e in engines_090]
    bars = ax.bar(range(len(names)), f1s, color=colors, width=0.6, edgecolor='white')
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8, rotation=15, ha='right')
    ax.set_ylabel('Person F1')
    ax.set_ylim(min(f1s) - 0.03, max(f1s) + 0.03)
    ax.set_title('(a) Quality')

    ax = axes[1]
    durs = [e['duration'] for e in engines_090]
    bars = ax.bar(range(len(names)), durs, color=colors, width=0.6, edgecolor='white')
    for bar, val in zip(bars, durs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                f'{val:.0f}s', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8, rotation=15, ha='right')
    ax.set_ylabel('Total Duration (s)')
    ax.set_title('(b) Cost')

    ax = axes[2]
    x = np.arange(len(names))
    w = 0.3
    precs = [e['personPrec'] for e in engines_090]
    recs = [e['personRec'] for e in engines_090]
    ax.bar(x - w/2, precs, w, color=[c + '88' for c in colors], edgecolor=colors, linewidth=1.5, label='Precision')
    ax.bar(x + w/2, recs, w, color=colors, edgecolor='white', linewidth=1, label='Recall')
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8, rotation=15, ha='right')
    ax.set_ylabel('Score')
    ax.set_title('(c) Precision vs Recall')
    ax.legend(loc='upper right', fontsize=8)

    fig.suptitle(f'Engine Comparison at Threshold {engines_090[0]["threshold"]:.2f}',
                 fontsize=12, fontweight='bold', y=1.02)
    fig.tight_layout()
    save(fig, out_dir, 'fig3_engine_comparison', fmt, dpi)


# ── Figure 4: Threshold Sensitivity ──────────────────────────────────

def fig4_threshold_sensitivity(experiments, out_dir, fmt, dpi):
    thresholds = get_thresholds(experiments)
    if len(thresholds) < 2:
        print('  SKIP fig4: need >= 2 thresholds')
        return

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))

    for engine, marker in [('rule', 'o'), ('adaptive', 's')]:
        c = COLORS.get(engine, '#666')
        f1s, precs, recs, valid_t = [], [], [], []
        for t in thresholds:
            exp = get_by_engine(experiments, engine, t)
            if exp and abs(exp['threshold'] - t) < 0.005:
                f1s.append(exp['personF1'])
                precs.append(exp['personPrec'])
                recs.append(exp['personRec'])
                valid_t.append(t)

        if len(valid_t) < 2:
            continue

        label = f'{engine.capitalize()}'
        axes[0].plot(valid_t, f1s, f'{marker}-', color=c, linewidth=2.5, markersize=6, label=label)
        axes[1].plot(valid_t, precs, f'{marker}-', color=c, linewidth=2, markersize=5, label=f'{label} Precision')
        axes[2].plot(valid_t, recs, f'{marker}-', color=c, linewidth=2, markersize=5, label=f'{label} Recall')

    rule_f1s = [get_by_engine(experiments, 'rule', t) for t in thresholds]
    adap_f1s = [get_by_engine(experiments, 'adaptive', t) for t in thresholds]
    if all(rule_f1s) and all(adap_f1s):
        rf = [e.get('personF1', 0) if e else 0 for e in rule_f1s]
        af = [e.get('personF1', 0) if e else 0 for e in adap_f1s]
        axes[0].fill_between(thresholds, af, rf, alpha=0.08, color=COLORS['gap'])
        for i, t in enumerate(thresholds):
            gap = rf[i] - af[i]
            if gap > 0:
                mid = (rf[i] + af[i]) / 2
                axes[0].text(t + 0.008, mid, f'+{gap*100:.1f}pp', fontsize=7, color='#666', va='center')

    axes[0].set_title('(a) F1')
    axes[0].set_ylabel('Person F1')
    axes[0].legend(loc='lower right', fontsize=8)
    axes[1].set_title('(b) Precision')
    axes[1].set_ylabel('Precision')
    axes[2].set_title('(c) Recall — the differentiator')
    axes[2].set_ylabel('Recall')

    for ax in axes:
        ax.set_xlabel('Person Similarity Threshold')
        ax.set_xticks(thresholds)

    fig.suptitle('Threshold Sensitivity: Rebuild Advantage Grows with Strictness',
                 fontsize=12, fontweight='bold', y=1.02)
    fig.tight_layout()
    save(fig, out_dir, 'fig4_threshold_sensitivity', fmt, dpi)


# ── Figure 5: Quality-Cost Tradeoff ──────────────────────────────────

def fig5_quality_cost_tradeoff(experiments, out_dir, fmt, dpi):
    fig, ax = plt.subplots(figsize=(6, 5))
    thresholds = get_thresholds(experiments)

    for engine in ['rule', 'adaptive', 'gim']:
        c = COLORS.get(engine, '#666')
        marker = 's' if engine == 'adaptive' else 'o'
        pts = [e for e in experiments if e['engine'] == engine]
        if not pts:
            continue

        xs = [e['duration'] for e in pts]
        ys = [e['personF1'] for e in pts]
        ax.scatter(xs, ys, color=c, s=80, zorder=4, marker=marker, edgecolors='white', linewidths=1)
        for e in pts:
            ax.annotate(f'{e["threshold"]:.2f}', (e['duration'], e['personF1']),
                        textcoords='offset points', xytext=(8, -3), fontsize=7, color=c)
        ax.scatter([], [], color=c, marker=marker, s=80, label=f'{engine.capitalize()}')

    for t in thresholds:
        r = get_by_engine(experiments, 'rule', t)
        a = get_by_engine(experiments, 'adaptive', t)
        if r and a and abs(r['threshold'] - t) < 0.005 and abs(a['threshold'] - t) < 0.005:
            ax.plot([a['duration'], r['duration']], [a['personF1'], r['personF1']],
                    color='#ccc', linewidth=1, linestyle='--', zorder=2)

    ax.set_xlabel('Total Duration (seconds)')
    ax.set_ylabel('Person F1')
    ax.set_title('Quality-Cost Tradeoff Across Thresholds')
    ax.legend(loc='lower right', framealpha=0.9)
    save(fig, out_dir, 'fig5_quality_cost_tradeoff', fmt, dpi)


# ── Figure 6: F1 Gap Growth ─────────────────────────────────────────

def fig6_f1_gap_growth(experiments, out_dir, fmt, dpi):
    thresholds = get_thresholds(experiments)
    gaps, valid_t = [], []
    for t in thresholds:
        r = get_by_engine(experiments, 'rule', t)
        a = get_by_engine(experiments, 'adaptive', t)
        if r and a and abs(r['threshold'] - t) < 0.005 and abs(a['threshold'] - t) < 0.005:
            gaps.append((r['personF1'] - a['personF1']) * 100)
            valid_t.append(t)

    if len(valid_t) < 2:
        print('  SKIP fig6: need >= 2 threshold pairs')
        return

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(range(len(valid_t)), gaps, color=COLORS['rebuild'], width=0.5, edgecolor='white')
    for bar, val in zip(bars, gaps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                f'+{val:.1f}pp', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xticks(range(len(valid_t)))
    ax.set_xticklabels([f'{t:.2f}' for t in valid_t])
    ax.set_xlabel('Person Similarity Threshold')
    ax.set_ylabel('F1 Gap: Rule-based minus Adaptive (pp)')
    ax.set_title('Rebuild Advantage Grows with Threshold Strictness')
    ax.set_ylim(0, max(gaps) * 1.3)
    save(fig, out_dir, 'fig6_f1_gap_growth', fmt, dpi)


# ── Figure 7: Adaptive Learning Phases ───────────────────────────────

def fig7_adaptive_learning(experiments, out_dir, fmt, dpi):
    adapt = get_with_daily(experiments, 'adaptive')
    if not adapt:
        print('  SKIP fig7: no adaptive experiment with daily data')
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    daily = adapt['daily']
    days = [d['day'] for d in daily]

    segments = []
    current_level = daily[0]['level']
    seg_start = 0
    for i, d in enumerate(daily):
        if d['level'] != current_level or i == len(daily) - 1:
            end = i if d['level'] != current_level else i + 1
            segments.append((current_level, seg_start, end))
            current_level = d['level']
            seg_start = i

    for level, start, end in segments:
        seg_days = [daily[j]['day'] for j in range(start, min(end + 1, len(daily)))]
        seg_f1 = [daily[j]['f1'] for j in range(start, min(end + 1, len(daily)))]
        c = LEVEL_COLORS.get(level, '#2563eb')
        ax.plot(seg_days, seg_f1, color=c, linewidth=2.5, label=level if level else 'Unknown', zorder=3)

    wcc = [d for d in daily if d['algo'] == 'wcc']
    if wcc:
        ax.scatter([d['day'] for d in wcc], [d['f1'] for d in wcc],
                   color=COLORS['wcc'], s=40, zorder=5, marker='D',
                   edgecolors='white', linewidths=1, label='WCC selected')

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='lower right', framealpha=0.9, ncol=2)

    ax.set_xlabel('Simulation Day')
    ax.set_ylabel('Person F1')
    ax.set_title('Adaptive Engine: Three-Level Learning Progression')
    save(fig, out_dir, 'fig7_adaptive_learning', fmt, dpi)


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Generate paper-ready figures from experiment reports')
    parser.add_argument('--results-dir', required=True,
                        help='Directory containing experiment JSON reports')
    parser.add_argument('--output-dir', default='figures',
                        help='Output directory for figures (default: figures/)')
    parser.add_argument('--format', default='pdf', choices=['pdf', 'png', 'svg'],
                        help='Output format (default: pdf)')
    parser.add_argument('--dpi', type=int, default=300,
                        help='Resolution (default: 300)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    experiments = load_all(args.results_dir)

    print(f'Generating figures in {args.output_dir}/ ({args.format}, {args.dpi} dpi)\n')

    fig1_f1_trajectory(experiments, args.output_dir, args.format, args.dpi)
    fig2_computation_cost(experiments, args.output_dir, args.format, args.dpi)
    fig3_engine_comparison(experiments, args.output_dir, args.format, args.dpi)
    fig4_threshold_sensitivity(experiments, args.output_dir, args.format, args.dpi)
    fig5_quality_cost_tradeoff(experiments, args.output_dir, args.format, args.dpi)
    fig6_f1_gap_growth(experiments, args.output_dir, args.format, args.dpi)
    fig7_adaptive_learning(experiments, args.output_dir, args.format, args.dpi)

    print(f'\nDone. {len(os.listdir(args.output_dir))} figures saved to {args.output_dir}/')


if __name__ == '__main__':
    main()