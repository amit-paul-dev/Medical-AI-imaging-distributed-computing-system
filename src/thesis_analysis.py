"""
thesis_analysis.py
------------------
Post-evaluation analysis script. Run AFTER evaluate_checkpoints.py has
generated eval_results_master.csv.

Produces:
  1.  Accuracy vs Single-Image Latency scatter    (headline visual)
  2.  CNN vs ViT accuracy per dataset              (bar chart)
  3.  Efficiency frontier: parameters vs accuracy  (scatter)
  4.  Peak VRAM by architecture                    (bar chart)
  5.  Mann-Whitney U significance tests            (console + CSV)
  6.  Summary statistics table                     (CSV)

All plots saved as high-resolution PNGs (300 dpi) for thesis inclusion.

Usage:
    python thesis_analysis.py
    python thesis_analysis.py --csv /path/to/eval_results_master.csv
    python thesis_analysis.py --output_dir /mnt/d/medvit-thesis/outputs/plots
"""

import os
import sys
import argparse

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend — safe in WSL2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats


# ===========================================================================
# 0. CONFIGURATION
# ===========================================================================

DEFAULT_CSV = "/mnt/d/medvit-thesis/outputs/eval_results_master.csv"
DEFAULT_OUT = "/mnt/d/medvit-thesis/outputs/plots"

# Thesis-quality plot style
plt.rcParams.update({
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "font.size":        11,
    "font.family":      "DejaVu Serif",
    "axes.titlesize":   13,
    "axes.titleweight": "bold",
    "axes.labelsize":   11,
    "legend.fontsize":  10,
    "figure.facecolor": "white",
    "axes.facecolor":   "#f9f9f9",
    "axes.grid":        True,
    "grid.alpha":       0.35,
    "grid.linestyle":   "--",
})

# Consistent colours for CNN vs ViT across all plots
FAMILY_COLORS  = {"CNN": "#2166ac", "ViT": "#d6604d"}
FAMILY_MARKERS = {"CNN": "o",       "ViT": "^"}

DATASET_ORDER = ["cpchild", "ham10000", "isic2020", "brats2021", "chestxray14"]

METRIC_COLS = [
    "accuracy", "auc_roc", "f1_macro", "mean_dice",
    "mean_iou", "cohen_kappa", "eval_val_loss",
    "inference_ms_per_img", "inference_ms_single_img",
    "static_parameters_million", "static_gflops",
    "eval_peak_vram_gb",
]


# ===========================================================================
# 1. DATA LOADING & VALIDATION
# ===========================================================================

def load_and_validate(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        print(f"❌  CSV not found: {csv_path}")
        print("    Run evaluate_checkpoints.py first to generate it.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"✅  Loaded {len(df)} rows × {len(df.columns)} columns from {csv_path}")

    missing_required = [c for c in ["model", "model_family", "dataset", "accuracy"]
                        if c not in df.columns]
    if missing_required:
        print(f"❌  Missing required columns: {missing_required}")
        sys.exit(1)

    # Report coverage
    print(f"\n{'─'*50}")
    print(f"  Jobs in CSV     : {len(df)}/65")
    print(f"  Models covered  : {df['model'].nunique()}/13")
    print(f"  Datasets covered: {df['dataset'].nunique()}/5")
    print(f"  CNN rows        : {(df['model_family']=='CNN').sum()}")
    print(f"  ViT rows        : {(df['model_family']=='ViT').sum()}")

    missing_cols = [c for c in METRIC_COLS if c not in df.columns]
    if missing_cols:
        print(f"\n  ⚠  Missing metric columns (will be skipped in plots): {missing_cols}")
    print(f"{'─'*50}\n")

    return df


# ===========================================================================
# 2. STATISTICAL TESTS — Mann-Whitney U (CNN vs ViT per dataset)
# ===========================================================================

def run_significance_tests(df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """
    Mann-Whitney U test (non-parametric, no normality assumption) comparing
    CNN vs ViT accuracy per dataset and overall.
    More appropriate than Wilcoxon here because group sizes differ (6 CNN vs 7 ViT).
    """
    print("=" * 55)
    print("  STATISTICAL SIGNIFICANCE: CNN vs ViT (Accuracy)")
    print("  Test: Mann-Whitney U  |  α = 0.05  |  two-sided")
    print("=" * 55)

    records = []
    datasets_to_test = DATASET_ORDER + ["ALL"]

    for dataset in datasets_to_test:
        if dataset == "ALL":
            sub = df
            label = "ALL DATASETS"
        else:
            sub = df[df["dataset"] == dataset]
            label = dataset

        cnn_vals = sub[sub["model_family"] == "CNN"]["accuracy"].dropna().values
        vit_vals = sub[sub["model_family"] == "ViT"]["accuracy"].dropna().values

        if len(cnn_vals) < 2 or len(vit_vals) < 2:
            print(f"  {label:15s}  ⚠  insufficient data (CNN={len(cnn_vals)}, ViT={len(vit_vals)})")
            continue

        stat, p = stats.mannwhitneyu(cnn_vals, vit_vals, alternative="two-sided")
        significant = p < 0.05
        winner = "CNN" if cnn_vals.mean() > vit_vals.mean() else "ViT"

        icon = "✅" if significant else "–"
        sig_str = "(significant)" if significant else "(not significant)"
        print(f"  {label:15s}  p={p:.4f}  {sig_str}  |  "
              f"CNN μ={cnn_vals.mean():.4f}  ViT μ={vit_vals.mean():.4f}  →  {winner} leads  {icon}")

        records.append({
            "dataset":            dataset,
            "cnn_mean_accuracy":  round(cnn_vals.mean(), 4),
            "cnn_n":              len(cnn_vals),
            "vit_mean_accuracy":  round(vit_vals.mean(), 4),
            "vit_n":              len(vit_vals),
            "mannwhitney_stat":   round(stat, 4),
            "p_value":            round(p, 4),
            "significant_005":    significant,
            "higher_family":      winner,
        })

    print()
    results_df = pd.DataFrame(records)
    out_path = os.path.join(output_dir, "statistical_tests.csv")
    results_df.to_csv(out_path, index=False)
    print(f"  Statistical test results saved → {out_path}\n")
    return results_df


# ===========================================================================
# 3. PLOT 1 — Accuracy vs Single-Image Latency (headline visual)
# ===========================================================================

def plot_accuracy_vs_latency(df: pd.DataFrame, output_dir: str):
    """
    Headline scatter: accuracy vs single-image inference latency.
    Each point is one model-dataset combination.
    Ideal models sit top-left (high accuracy, low latency).
    """
    col = "inference_ms_single_img"
    if col not in df.columns:
        col = "inference_ms_per_img"
        if col not in df.columns:
            print("  ⚠  No latency column found — skipping Plot 1")
            return

    fig, ax = plt.subplots(figsize=(10, 6))

    for family in ["CNN", "ViT"]:
        sub = df[df["model_family"] == family].dropna(subset=[col, "accuracy"])
        ax.scatter(
            sub[col], sub["accuracy"],
            c=FAMILY_COLORS[family],
            marker=FAMILY_MARKERS[family],
            s=70, alpha=0.75, edgecolors="white", linewidths=0.5,
            label=family,
        )

    ax.set_xlabel("Single-Image Inference Latency (ms)  ←  faster")
    ax.set_ylabel("Accuracy  ↑  better")
    ax.set_title("Accuracy vs Deployment Latency — CNN vs ViT\n"
                 "(top-left = high accuracy, low latency = ideal deployment candidate)")
    ax.legend(title="Architecture Family", framealpha=0.9)

    # Annotate ideal quadrant
    ax.axvline(df[col].median(), color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.axhline(df["accuracy"].median(), color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.text(0.02, 0.97, "← Faster & More Accurate",
            transform=ax.transAxes, fontsize=9, color="gray",
            va="top", ha="left")

    plt.tight_layout()
    path = os.path.join(output_dir, "plot1_accuracy_vs_latency.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  ✅  Plot 1 saved → {path}")


# ===========================================================================
# 4. PLOT 2 — CNN vs ViT accuracy per dataset (bar chart)
# ===========================================================================

def plot_accuracy_per_dataset(df: pd.DataFrame, output_dir: str):
    """
    Grouped bar chart: mean accuracy for CNN vs ViT on each of the 5 datasets.
    Error bars show standard deviation across models within each family.
    """
    datasets = [d for d in DATASET_ORDER if d in df["dataset"].values]
    x = np.arange(len(datasets))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, family in enumerate(["CNN", "ViT"]):
        means, stds = [], []
        for d in datasets:
            vals = df[(df["dataset"] == d) & (df["model_family"] == family)]["accuracy"].dropna()
            means.append(vals.mean() if len(vals) > 0 else 0)
            stds.append(vals.std()  if len(vals) > 1 else 0)

        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, means, width,
                      label=family, color=FAMILY_COLORS[family],
                      alpha=0.85, edgecolor="white", linewidth=0.8)
        ax.errorbar(x + offset, means, yerr=stds,
                    fmt="none", color="black", capsize=4, linewidth=1.2)

    ax.set_xlabel("Dataset")
    ax.set_ylabel("Mean Accuracy")
    ax.set_title("CNN vs ViT Mean Accuracy per Dataset\n(error bars = std across models in family)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Architecture Family")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))

    plt.tight_layout()
    path = os.path.join(output_dir, "plot2_accuracy_per_dataset.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  ✅  Plot 2 saved → {path}")


# ===========================================================================
# 5. PLOT 3 — Efficiency frontier: parameters vs accuracy
# ===========================================================================

def plot_efficiency_frontier(df: pd.DataFrame, output_dir: str):
    """
    Scatter: static parameter count vs mean accuracy across all datasets.
    One point per model (aggregated across datasets).
    Annotates model names for readability.
    """
    col = "static_parameters_million"
    if col not in df.columns:
        print("  ⚠  static_parameters_million not in CSV — skipping Plot 3")
        return

    # Aggregate per model across all datasets
    agg = df.groupby(["model", "model_family"]).agg(
        mean_accuracy=(   "accuracy", "mean"),
        mean_params=(     col,        "mean"),
        mean_vram=(       "eval_peak_vram_gb", "mean") if "eval_peak_vram_gb" in df.columns else ("accuracy", "count"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(11, 6))

    for family in ["CNN", "ViT"]:
        sub = agg[agg["model_family"] == family].dropna(subset=["mean_params", "mean_accuracy"])
        ax.scatter(
            sub["mean_params"], sub["mean_accuracy"],
            c=FAMILY_COLORS[family],
            marker=FAMILY_MARKERS[family],
            s=90, alpha=0.85, edgecolors="white", linewidths=0.6,
            label=family, zorder=3,
        )
        for _, row in sub.iterrows():
            # Shorten long model names for readability
            short = (row["model"]
                     .replace("_patch16_224", "")
                     .replace("_patch4_window7_224", "")
                     .replace("_large_100", ""))
            ax.annotate(short, (row["mean_params"], row["mean_accuracy"]),
                        textcoords="offset points", xytext=(5, 3),
                        fontsize=7.5, alpha=0.85)

    ax.set_xlabel("Parameter Count (Millions)  →  larger model")
    ax.set_ylabel("Mean Accuracy (across all 5 datasets)  ↑  better")
    ax.set_title("Efficiency Frontier: Model Size vs Classification Performance\n"
                 "(top-left = most parameter-efficient)")
    ax.legend(title="Architecture Family")

    plt.tight_layout()
    path = os.path.join(output_dir, "plot3_efficiency_frontier.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  ✅  Plot 3 saved → {path}")


# ===========================================================================
# 6. PLOT 4 — Peak VRAM by architecture
# ===========================================================================

def plot_vram_by_architecture(df: pd.DataFrame, output_dir: str):
    """
    Horizontal bar chart: mean peak VRAM per model, sorted ascending,
    coloured by family. Directly answers the clinical deployability question.
    """
    col = "eval_peak_vram_gb"
    if col not in df.columns:
        print("  ⚠  eval_peak_vram_gb not in CSV — skipping Plot 4")
        return

    agg = df.groupby(["model", "model_family"])[col].mean().reset_index()
    agg = agg.sort_values(col, ascending=True)

    # Shorten names
    agg["short_model"] = (agg["model"]
                          .str.replace("_patch16_224", "")
                          .str.replace("_patch4_window7_224", "")
                          .str.replace("_large_100", ""))

    colors = [FAMILY_COLORS[f] for f in agg["model_family"]]

    fig, ax = plt.subplots(figsize=(9, 7))
    bars = ax.barh(agg["short_model"], agg[col],
                   color=colors, alpha=0.85, edgecolor="white", linewidth=0.7)

    # Value labels
    for bar, val in zip(bars, agg[col]):
        ax.text(val + 0.03, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f} GB", va="center", fontsize=9)

    legend_patches = [
        mpatches.Patch(color=FAMILY_COLORS["CNN"], label="CNN"),
        mpatches.Patch(color=FAMILY_COLORS["ViT"], label="ViT"),
    ]
    ax.legend(handles=legend_patches, title="Architecture Family", loc="lower right")

    ax.set_xlabel("Mean Peak VRAM (GB)")
    ax.set_title("Peak Inference VRAM by Architecture\n"
                 "(lower = more clinically deployable)")
    ax.set_xlim(0, agg[col].max() * 1.18)

    plt.tight_layout()
    path = os.path.join(output_dir, "plot4_vram_by_architecture.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  ✅  Plot 4 saved → {path}")


# ===========================================================================
# 7. SUMMARY STATISTICS TABLE
# ===========================================================================

def export_summary_table(df: pd.DataFrame, output_dir: str):
    """
    Exports two summary CSVs:
      - summary_by_family.csv   : mean metrics grouped by CNN/ViT
      - summary_by_model.csv    : mean metrics per model across all datasets
    """
    available_metrics = [c for c in METRIC_COLS if c in df.columns]

    # By family
    by_family = df.groupby("model_family")[available_metrics].mean().round(4)
    path1 = os.path.join(output_dir, "summary_by_family.csv")
    by_family.to_csv(path1)
    print(f"  ✅  Summary by family saved → {path1}")

    # By model (aggregated across datasets)
    by_model = df.groupby(["model", "model_family"])[available_metrics].mean().round(4)
    by_model = by_model.sort_values("accuracy", ascending=False)
    path2 = os.path.join(output_dir, "summary_by_model.csv")
    by_model.to_csv(path2)
    print(f"  ✅  Summary by model  saved → {path2}")

    # Print top-5 models by accuracy to console
    print("\n  Top 5 models by mean accuracy across all datasets:")
    print(f"  {'Model':<40} {'Family':<6} {'Accuracy':>9} {'F1 Macro':>9} "
          f"{'Mean IoU':>9} {'VRAM (GB)':>10} {'ms/img':>8}")
    print(f"  {'─'*95}")
    top5 = by_model.head(5).reset_index()
    for _, row in top5.iterrows():
        vram  = f"{row.get('eval_peak_vram_gb', float('nan')):.2f}"
        ms    = f"{row.get('inference_ms_single_img', row.get('inference_ms_per_img', float('nan'))):.1f}"
        print(f"  {row['model']:<40} {row['model_family']:<6} "
              f"{row.get('accuracy', 0):>9.4f} {row.get('f1_macro', 0):>9.4f} "
              f"{row.get('mean_iou', 0):>9.4f} {vram:>10} {ms:>8}")
    print()


# ===========================================================================
# 8. MAIN
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="Thesis statistical analysis + plot generation")
    parser.add_argument("--csv",        type=str, default=DEFAULT_CSV,
                        help="Path to eval_results_master.csv")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUT,
                        help="Directory to save plots and summary CSVs")
    parser.add_argument("--skip_plots", action="store_true",
                        help="Run only statistical tests, skip plot generation")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  THESIS ANALYSIS")
    print(f"  CSV     : {args.csv}")
    print(f"  Output  : {args.output_dir}")
    print(f"{'='*55}\n")

    # 1. Load
    df = load_and_validate(args.csv)

    # 2. Statistical tests (always run)
    run_significance_tests(df, args.output_dir)

    if not args.skip_plots:
        print("Generating plots...")
        # 3. Plot 1 — headline scatter
        plot_accuracy_vs_latency(df, args.output_dir)
        # 4. Plot 2 — per-dataset bar chart
        plot_accuracy_per_dataset(df, args.output_dir)
        # 5. Plot 3 — efficiency frontier
        plot_efficiency_frontier(df, args.output_dir)
        # 6. Plot 4 — VRAM
        plot_vram_by_architecture(df, args.output_dir)

    # 7. Summary tables
    print("\nGenerating summary tables...")
    export_summary_table(df, args.output_dir)

    print(f"\n{'='*55}")
    print(f"  Analysis complete.")
    print(f"  All outputs in: {args.output_dir}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()