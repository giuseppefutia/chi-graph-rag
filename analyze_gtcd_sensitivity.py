"""
GTCD Hyperparameter Sensitivity Analysis
=========================================
Based on available data audit:
  - CCER @ 5K: 2 shock trajectories (seed=42 x2) + 3 no-shock (seeds 42/43/44)
  - EWS  @ 5K: same files — EWS monotonically declines, no shock signal (expected)
  - EWS  @ 50K: 1 shock trajectory (seed=42 only); no-shock 50K has empty gim_metrics
                → sweep reports trigger-day stability, not TP/TN

Two analysis modes produced:
  A) CCER@5K full TP/TN sweep  (W x M grid)
  B) EWS@50K trigger-day sweep (W x Kpersist grid, single shock trajectory)

For the paper:
  - Table A shows CCER robustness at 5K (proof-of-concept scale)
  - Table B shows EWS trigger-day stability at 50K (operational scale)
  - NOTE: 50K TN validation requires new no-shock runs with GIM populated
    (see instructions printed at end of run)

Usage:
    python analyze_gtcd_sensitivity.py

Outputs -> results/gtcd_sensitivity/
"""

import json
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SHOCK_DAY = 15  # persistent shock injected at day 15

# ---------------------------------------------------------------------------
# 1.  File manifest  (edit if paths differ)
# ---------------------------------------------------------------------------

SHOCK_5K = [
    "results/experiments_shock/integrated_report_K1_smart_shock_20260306_121819.json",
    "results/experiments_shock/integrated_report_K1_smart_shock_20260306_124404.json",
]
NO_SHOCK_5K = [
    "results/experiments/integrated_report_E4_incremental_louvain_baseline_20260227_113921.json",
    "results/experiments_seed43/integrated_report_E4_incremental_louvain_baseline_20260227_122048.json",
    "results/experiments_seed44/integrated_report_E4_incremental_louvain_baseline_20260227_122931.json",
]

SHOCK_50K = [
    "results/experiments_50k_shock/integrated_report_K1_50k_smart_shock_20260413_070804.json",
]
# Populate after running 50K no-shock with GIM enabled (see instructions at end):
NO_SHOCK_50K = [
    "results/experiments_50k_noshock/integrated_report_E4_50k_noshock_seed42_20260426_200858.json",
    "results/experiments_50k_noshock/integrated_report_E4_50k_noshock_seed43_20260426_202856.json",
    "results/experiments_50k_noshock/integrated_report_E4_50k_noshock_seed44_20260426_204858.json",
]

# ---------------------------------------------------------------------------
# 2.  Metric extraction
# ---------------------------------------------------------------------------

def extract_series(path: str, metric: str) -> list | None:
    p = Path(path)
    if not p.exists():
        print(f"  [WARN] missing: {path}")
        return None
    with open(p) as f:
        d = json.load(f)
    out = []
    for rec in sorted(d["daily_results"], key=lambda x: x["day"]):
        gd = rec.get("gim_metrics", {}).get("graph_dimensions", {})
        out.append(float(gd.get(metric, 0.0)))
    return out

# ---------------------------------------------------------------------------
# 3.  Detectors
# ---------------------------------------------------------------------------

def detect_ccer(series, W: int, M: float):
    """Slope-reversal detector. Returns trigger day (0-indexed) or None."""
    nz = [i for i, v in enumerate(series) if v > 0]
    if len(nz) < W:
        return None
    base_x = nz[:W]
    base_y = [series[i] for i in base_x]
    if len(set(base_x)) < 2:
        return None
    baseline_slope = float(np.polyfit(base_x, base_y, 1)[0])
    if baseline_slope == 0:
        return None
    for end in range(nz[0] + W, len(series)):
        win_x = list(range(end - W + 1, end + 1))
        win_y = [series[i] for i in win_x]
        recent_slope = float(np.polyfit(win_x, win_y, 1)[0])
        if (baseline_slope * recent_slope) < 0 and abs(recent_slope) > M * abs(baseline_slope):
            return end
    return None


def detect_ews(series, W: int, Kpersist: int):
    """Positive-slope persistence detector. Returns trigger day or None."""
    consecutive = 0
    for i in range(W, len(series)):
        window = series[i - W: i + 1]
        slope = float(np.polyfit(range(len(window)), window, 1)[0])
        if slope > 0:
            consecutive += 1
            if consecutive >= Kpersist:
                return i
        else:
            consecutive = 0
    return None

# ---------------------------------------------------------------------------
# 4.  Sweep A: CCER @ 5K
# ---------------------------------------------------------------------------

W_CCER = [2, 3, 4, 5]
M_CCER = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]

def sweep_ccer_5k() -> pd.DataFrame:
    shock_s   = [s for p in SHOCK_5K   if (s := extract_series(p, "cross_cluster_edge_ratio")) is not None]
    noshock_s = [s for p in NO_SHOCK_5K if (s := extract_series(p, "cross_cluster_edge_ratio")) is not None]
    print(f"  CCER@5K: {len(shock_s)} shock, {len(noshock_s)} no-shock trajectories")

    rows = []
    for W, M in itertools.product(W_CCER, M_CCER):
        tp = fp = tn = fn = 0
        tp_days = []
        for s in shock_s:
            t = detect_ccer(s, W, M)
            if t is not None and t >= SHOCK_DAY:
                tp += 1; tp_days.append(t)
            else:
                fn += 1
        for s in noshock_s:
            t = detect_ccer(s, W, M)
            if t is None or t >= SHOCK_DAY:
                tn += 1
            else:
                fp += 1
        rows.append({
            "W": W, "M": M,
            "TP": tp, "FN": fn, "TN": tn, "FP": fp,
            "TPR": round(tp / max(len(shock_s), 1), 3),
            "FPR": round(fp / max(len(noshock_s), 1), 3),
            "avg_trigger_day": round(np.mean(tp_days), 1) if tp_days else float("nan"),
            "paper": (W == 3 and M == 2.0),
        })
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# 5.  Sweep B: EWS @ 50K
# ---------------------------------------------------------------------------

W_EWS = [3, 4, 5, 6, 7]
K_EWS = [2, 3, 4, 5]

def sweep_ews_50k() -> pd.DataFrame:
    shock_s   = [s for p in SHOCK_50K   if (s := extract_series(p, "edge_weight_std")) is not None]
    noshock_s = [s for p in NO_SHOCK_50K if (s := extract_series(p, "edge_weight_std")) is not None]
    print(f"  EWS@50K: {len(shock_s)} shock, {len(noshock_s)} no-shock trajectories")

    rows = []
    for W, K in itertools.product(W_EWS, K_EWS):
        tp = fp = tn = fn = 0
        tdays = []
        for s in shock_s:
            t = detect_ews(s, W, K)
            if t is not None and t >= SHOCK_DAY:
                tp += 1; tdays.append(t)
            else:
                fn += 1
        for s in noshock_s:
            t = detect_ews(s, W, K)
            if t is None or t >= SHOCK_DAY:
                tn += 1
            else:
                fp += 1
        rows.append({
            "W": W, "Kpersist": K,
            "TP": tp, "FN": fn,
            "TN": tn if noshock_s else "N/A",
            "FP": fp if noshock_s else "N/A",
            "fires": "YES" if tp > 0 else "NO",
            "trigger_day": tdays[0] if tdays else float("nan"),
            "paper": (W == 5 and K == 3),
        })
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# 6.  Plots
# ---------------------------------------------------------------------------

def plot_ccer_heatmaps(df: pd.DataFrame, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, metric, label, cmap in zip(
        axes, ["TPR", "FPR"],
        ["True Positive Rate", "False Positive Rate"],
        ["RdYlGn", "RdYlGn_r"],
    ):
        pivot = df.pivot(index="W", columns="M", values=metric)
        im = ax.imshow(pivot.values, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        # increase font size of x and y tick labels
        ax.tick_params(axis='x', labelsize=16)
        ax.tick_params(axis='y', labelsize=16)
        ax.set_xticklabels([str(c) for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(r) for r in pivot.index])
        ax.set_xlabel("M  (magnitude threshold)", fontsize=18)
        if ax == axes[0]:
            ax.set_ylabel("W  (window size)", fontsize=18)
        ax.set_title(f"CCER @ 5K — {label}", fontsize=20)
        # increase colorbar font size of the tick labels
        # print colorbar only for the second plot to save space
        # if metric == "FPR":
        #     cbar = plt.colorbar(im, ax=ax)
        #     cbar.ax.tick_params(labelsize=12)
        # plt.colorbar(im, ax=ax)

        rows_idx = list(pivot.index)
        cols_idx = list(pivot.columns)
        paper_i = rows_idx.index(3) if 3 in rows_idx else None
        paper_j = cols_idx.index(2.0) if 2.0 in cols_idx else None

        for i in range(len(rows_idx)):
            for j in range(len(cols_idx)):
                val = pivot.iloc[i, j]
                txt = f"{val:.2f}" if not np.isnan(val) else "–"
                bold = "bold" if (i == paper_i and j == paper_j) else "normal"
                color = "white" if val < 0.35 or val > 0.75 else "black"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=15, fontweight=bold, color=color)
                if i == paper_i and j == paper_j:
                    ax.add_patch(plt.Rectangle(
                        (j - 0.5, i - 0.5), 1, 1,
                        lw=2, edgecolor="blue", facecolor="none"))

    fig.suptitle("CCER Slope-Reversal Detector - Parameter Sensitivity\n"
                 "(5K scale, 2 shock + 3 no-shock, blue box = paper config W=3 M=2)",
                 fontsize=22)
    plt.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(out_dir / f"ccer_5k_sensitivity.{ext}", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved ccer_5k_sensitivity.png/.pdf")


def plot_ews_trigger_days(df: pd.DataFrame, out_dir: Path):
    pivot = df.pivot(index="W", columns="Kpersist", values="trigger_day")
    data = pivot.values.astype(float)
    masked = np.ma.masked_invalid(data)

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(masked, vmin=SHOCK_DAY, vmax=29, cmap="RdYlGn_r", aspect="auto")
    ax.tick_params(axis='x', labelsize=16)
    ax.tick_params(axis='y', labelsize=16)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(r) for r in pivot.index])
    ax.set_xlabel("Kpersist", fontsize=18)
    ax.set_ylabel("W  (window size)", fontsize=18)
    ax.set_title("EWS @ 50K -- Trigger Day (1 shock seed=42, 3 no-shock seeds 42/43/44)\n"
                "TP=1, FP=0. blue box = paper config W=5 K=3", fontsize=20)
    rows_idx = list(pivot.index)
    cols_idx = list(pivot.columns)
    paper_i = rows_idx.index(5) if 5 in rows_idx else None
    paper_j = cols_idx.index(3) if 3 in cols_idx else None

    for i in range(len(rows_idx)):
        for j in range(len(cols_idx)):
            val = data[i, j]
            txt = str(int(val)) if not np.isnan(val) else "–"
            ax.text(j, i, txt, ha="center", va="center", fontsize=14)
            if i == paper_i and j == paper_j:
                ax.add_patch(plt.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    lw=2, edgecolor="blue", facecolor="none"))


    asd = plt.colorbar(im, ax=ax)
    asd.set_label("Trigger Day (post-shock)", fontsize=16)
    asd.ax.tick_params(labelsize=14)
    # increase trigger day text size and bold paper config
    plt.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(out_dir / f"ews_50k_trigger_days.{ext}", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved ews_50k_trigger_days.png/.pdf")

# ---------------------------------------------------------------------------
# 7.  LaTeX tables
# ---------------------------------------------------------------------------

def latex_ccer(df: pd.DataFrame) -> str:
    n_shock   = int(df["TP"].max() + df["FN"].max())
    n_noshock = int(df["TN"].max() + df["FP"].max())
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{CCER slope-reversal detector parameter sensitivity at 5K scale "
        rf"({n_shock} shock + {n_noshock} no-shock trajectories). "
        r"$^\star$ = paper configuration ($W$=3, $M$=2).}",
        r"\label{tab:ccer_sensitivity}",
        r"\small",
        r"\begin{tabular}{cc|cccc|cc}",
        r"\hline",
        r"$W$ & $M$ & TP & FN & TN & FP & TPR & FPR \\",
        r"\hline",
    ]
    for _, row in df.sort_values(["W", "M"]).iterrows():
        star = r"$^\star$" if row["paper"] else ""
        lines.append(
            f"{int(row['W'])}{star} & {row['M']:.1f} & "
            f"{int(row['TP'])} & {int(row['FN'])} & "
            f"{int(row['TN'])} & {int(row['FP'])} & "
            f"{row['TPR']:.2f} & {row['FPR']:.2f} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def latex_ews(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{EWS positive-slope-persistence detector: trigger day across "
        r"parameter grid at 50K scale (single shock trajectory, seed=42). "
        r"`--' = no post-shock trigger. $^\star$ = paper configuration "
        r"($W$=5, $K_\mathrm{persist}$=3). "
        r"TN validation requires additional no-shock runs (Section~5.6).}",
        r"\label{tab:ews_sensitivity}",
        r"\small",
        r"\begin{tabular}{cc|c}",
        r"\hline",
        r"$W$ & $K_\mathrm{persist}$ & Trigger day \\",
        r"\hline",
    ]
    for _, row in df.sort_values(["W", "Kpersist"]).iterrows():
        star = r"$^\star$" if row["paper"] else ""
        td_val = row["trigger_day"]
        td = str(int(td_val)) if isinstance(td_val, float) and not np.isnan(td_val) else "--"
        lines.append(f"{int(row['W'])}{star} & {int(row['Kpersist'])} & {td} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# 8.  Summary + instructions
# ---------------------------------------------------------------------------

NO_SHOCK_INSTRUCTIONS = """
╔══════════════════════════════════════════════════════════════════╗
║  TO COMPLETE EWS @ 50K TN VALIDATION (3 runs needed)            ║
╠══════════════════════════════════════════════════════════════════╣
║  The existing 50K no-shock files have empty gim_metrics because  ║
║  they were run with an older pipeline version. Re-run with the   ║
║  same config as K1 but using non-shock 50K data:                 ║
║                                                                  ║
║  1. Generate no-shock 50K data (if not already present):         ║
║     python -m mlops_evaluation.integrated_synthetic_generator \\  ║
║       --num-records 50000 --num-days 30 --seed 42 \\             ║
║       --output-dir data/synthetic_50k_noshock                    ║
║     (repeat for seeds 43 and 44)                                 ║
║                                                                  ║
║  2. Run the experiment (mirror K1 config, no shock):             ║
║     python -m mlops_evaluation.experiment_runner_integrated \\   ║
║       --person-data data/synthetic_50k_noshock/... \\            ║
║       --seed 42 --num-days 30 --decision-engine smart \\         ║
║       --similarity-threshold 0.70 --suppress-engine-rebuilds \\  ║
║       --enable-cascading --enable-contract-signal \\             ║
║       --output-dir results/experiments_50k_noshock \\            ║
║       --experiment-name "E4_50k_noshock_seed42"                  ║
║                                                                  ║
║  3. Add the 3 output paths to NO_SHOCK_50K list at top of        ║
║     this script and re-run.                                       ║
╚══════════════════════════════════════════════════════════════════╝
"""

def print_summary(df_ccer: pd.DataFrame, df_ews: pd.DataFrame):
    print("\n" + "=" * 60)
    print("CCER @ 5K — paper params (W=3, M=2.0)")
    r = df_ccer[df_ccer["paper"]].iloc[0]
    print(f"  TP={int(r.TP)}  FN={int(r.FN)}  TN={int(r.TN)}  FP={int(r.FP)}  "
          f"TPR={r.TPR:.2f}  FPR={r.FPR:.2f}")
    perfect = df_ccer[(df_ccer["FP"] == 0) & (df_ccer["TPR"] >= 1.0)]
    print(f"  Cells with TPR=1.0 and FPR=0: {len(perfect)}/{len(df_ccer)}")
    if not perfect.empty:
        print("  Robust region (W, M):")
        print(perfect[["W", "M"]].to_string(index=False))

    print("\nEWS @ 50K — paper params (W=5, Kpersist=3)")
    r2 = df_ews[df_ews["paper"]].iloc[0]
    td = int(r2.trigger_day) if not np.isnan(r2.trigger_day) else "NO TRIGGER"
    print(f"  fires={r2.fires}  trigger_day={td}")
    always = df_ews[df_ews["fires"] == "YES"]
    print(f"  Cells that fire post-shock: {len(always)}/{len(df_ews)}")
    if not NO_SHOCK_50K:
        print("  ⚠  No 50K no-shock trajectories — TN validation pending.")
    print("=" * 60)
    print("\nEWS @ 50K — paper params (W=5, Kpersist=3)")
    r2 = df_ews[df_ews["paper"]].iloc[0]
    td = int(r2.trigger_day) if not np.isnan(float(r2.trigger_day)) else "NO TRIGGER"
    print(f"  TP={int(r2.TP)}  FN={int(r2.FN)}  TN={r2.TN}  FP={r2.FP}  trigger_day={td}")
    perfect_ews = df_ews[(df_ews["FP"] == 0) & (df_ews["TP"] > 0)]
    print(f"  Cells with TP>0 and FP=0: {len(perfect_ews)}/{len(df_ews)}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# 9.  Main
# ---------------------------------------------------------------------------

def main():
    out_dir = Path("results/gtcd_sensitivity")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Sweep A: CCER @ 5K ===")
    df_ccer = sweep_ccer_5k()

    print("\n=== Sweep B: EWS @ 50K ===")
    df_ews = sweep_ews_50k()

    df_ccer.to_csv(out_dir / "ccer_5k_sweep.csv", index=False)
    df_ews.to_csv(out_dir  / "ews_50k_sweep.csv", index=False)
    print(f"\nCSVs saved to {out_dir}/")

    plot_ccer_heatmaps(df_ccer, out_dir)
    plot_ews_trigger_days(df_ews, out_dir)

    (out_dir / "ccer_sensitivity_table.tex").write_text(latex_ccer(df_ccer))
    (out_dir / "ews_sensitivity_table.tex").write_text(latex_ews(df_ews))
    print("  LaTeX tables written.")

    print_summary(df_ccer, df_ews)

    if not NO_SHOCK_50K:
        print(NO_SHOCK_INSTRUCTIONS)


if __name__ == "__main__":
    main()