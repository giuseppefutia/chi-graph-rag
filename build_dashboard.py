"""
Builds a self-contained evaluation dashboard with embedded experiment data.

Reads all experiment JSON reports from a results directory and bakes them
directly into the HTML file. The resulting file opens with all data loaded —
no drag-and-drop needed.

Usage:
    python build_dashboard.py \
        --results-dir mlops_evaluation/results/full_evaluation \
        --template evaluation_dashboard_live.html \
        --output evaluation_dashboard.html
"""

import argparse
import glob
import json
import os
import sys


def find_reports(results_dir):
    """Find all experiment report JSONs, deduplicated."""
    seen = set()
    reports = []

    for filepath in glob.glob(os.path.join(results_dir, '**', '*.json'), recursive=True):
        real = os.path.realpath(filepath)
        if real in seen or '_analysis.json' in filepath:
            continue
        seen.add(real)
        try:
            with open(filepath) as f:
                data = json.load(f)
            if 'daily_results' in data and 'config' in data:
                reports.append((os.path.basename(filepath), data))
        except (json.JSONDecodeError, IOError):
            continue

    # Also check flat directory
    for filepath in glob.glob(os.path.join(results_dir, '*.json')):
        real = os.path.realpath(filepath)
        if real in seen or '_analysis.json' in filepath:
            continue
        seen.add(real)
        try:
            with open(filepath) as f:
                data = json.load(f)
            if 'daily_results' in data and 'config' in data:
                reports.append((os.path.basename(filepath), data))
        except (json.JSONDecodeError, IOError):
            continue

    return sorted(reports, key=lambda x: x[0])


def build(template_path, results_dir, output_path):
    """Read template HTML, embed experiment data, write output."""

    # Find and load reports
    reports = find_reports(results_dir)
    if not reports:
        print(f'ERROR: No experiment reports found in {results_dir}')
        sys.exit(1)

    print(f'Found {len(reports)} experiment reports:')
    for name, data in reports:
        engine = data.get('config', {}).get('decision_engine_mode', '?')
        threshold = data.get('config', {}).get('person_similarity_threshold', 0)
        f1 = data.get('person_quality', {}).get('f1', 0)
        print(f'  {name:60s} engine={engine:10s} threshold={threshold:.2f} F1={f1:.4f}')

    # Build the embedded data as a compact JSON array of {name, json} objects
    embedded = []
    for name, data in reports:
        embedded.append({'name': name, 'json': data})

    embedded_json = json.dumps(embedded, separators=(',', ':'))

    # Read template
    with open(template_path) as f:
        html = f.read()

    # Strategy: replace the INIT block at the bottom.
    # Original:
    #   loadDemoData();
    #   render();
    #
    # New: parse embedded data, set store.experiments, render.
    old_init = 'loadDemoData();\nrender();'
    new_init = f"""// ── EMBEDDED EXPERIMENT DATA ──
const EMBEDDED_REPORTS = {embedded_json};

// Parse embedded reports using the same parseExperiment function
const embeddedParsed = EMBEDDED_REPORTS.map(r => parseExperiment(r.json, r.name));
store.experiments = embeddedParsed;
store.isDemo = false;

// Show loaded files in the UI
document.getElementById('loadedFiles').innerHTML = embeddedParsed.map(e => {{
  const c = ENGINE_COLORS[e.engine] || '#666';
  return `<span class="file-tag" style="background:${{c}}">${{e.name}} <span class="x" onclick="removeExp('${{e.filename}}')">×</span></span>`;
}}).join('');

render();"""

    if old_init not in html:
        print('WARNING: Could not find init block in template. Trying alternate pattern...')
        old_init = 'loadDemoData();\r\nrender();'
        if old_init not in html:
            print('ERROR: Cannot find "loadDemoData();\\nrender();" in template HTML.')
            print('Make sure you are using the correct evaluation_dashboard_live.html template.')
            sys.exit(1)

    html = html.replace(old_init, new_init)

    # Update the page title/subtitle to indicate this has real data
    html = html.replace(
        'KG Entity Resolution — Evaluation Dashboard',
        'KG Entity Resolution — Evaluation Dashboard (Live Data)'
    )

    # Write output
    with open(output_path, 'w') as f:
        f.write(html)

    size_kb = os.path.getsize(output_path) / 1024
    print(f'\nBuilt: {output_path} ({size_kb:.0f} KB)')
    print(f'Contains {len(reports)} experiments — just open in a browser, no file loading needed.')


def main():
    parser = argparse.ArgumentParser(
        description='Build self-contained evaluation dashboard with embedded experiment data')
    parser.add_argument('--results-dir', required=True,
                        help='Directory containing experiment JSON reports')
    parser.add_argument('--template', default='evaluation_dashboard_live.html',
                        help='Path to dashboard HTML template (default: evaluation_dashboard_live.html)')
    parser.add_argument('--output', default='evaluation_dashboard.html',
                        help='Output HTML file (default: evaluation_dashboard.html)')
    args = parser.parse_args()

    if not os.path.exists(args.template):
        print(f'ERROR: Template not found: {args.template}')
        print('Download evaluation_dashboard_live.html first.')
        sys.exit(1)

    if not os.path.isdir(args.results_dir):
        print(f'ERROR: Results directory not found: {args.results_dir}')
        sys.exit(1)

    build(args.template, args.results_dir, args.output)


if __name__ == '__main__':
    main()
