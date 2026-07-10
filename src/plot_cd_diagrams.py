"""
plot_cd_diagram.py
------------------
Generates a publication-quality Critical Difference (CD) diagram for the
CNN vs ViT medical imaging benchmark thesis.

Reads eval_results_master.csv (and optionally a latency update CSV) and
produces a CD diagram using the Nemenyi post-hoc test following a
Friedman omnibus test.

Default paths (matching your thesis directory layout):
  CSV in  : /mnt/d/medvit-thesis/outputs/eval_results_master.csv
  Plots   : /mnt/d/medvit-thesis/outputs/plots/

Usage:
    # Basic — F1 macro, default paths
    python plot_cd_diagram.py

    # Different metric
    python plot_cd_diagram.py --metric accuracy
    python plot_cd_diagram.py --metric auc_roc
    python plot_cd_diagram.py --metric cohen_kappa

    # Relax alpha to see if any pairs resolve
    python plot_cd_diagram.py --metric f1_macro --alpha 0.10

    # Override the master CSV path
    python plot_cd_diagram.py --csv /mnt/d/medvit-thesis/outputs/eval_results_master.csv

    # Merge updated 10 000-pass latency values before plotting
    # (the latency CSV only needs columns: model, dataset, inference_ms_single_img)
    python plot_cd_diagram.py --latency_csv /mnt/d/medvit-thesis/outputs/latency_10k.csv

    # Custom output dir
    python plot_cd_diagram.py --output_dir /mnt/d/medvit-thesis/outputs/plots

Requirements:
    pip install pandas numpy scipy matplotlib
"""

import argparse
import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from scipy import stats

# ---------------------------------------------------------------------------
# Default paths — edit here if your layout ever changes
# ---------------------------------------------------------------------------

DEFAULT_CSV        = "/mnt/d/medvit-thesis/outputs/eval_results_master.csv"
DEFAULT_OUTPUT_DIR = "/mnt/d/medvit-thesis/outputs/plots"

# ---------------------------------------------------------------------------
# Nemenyi critical difference table
# q_alpha values for the two-tailed Nemenyi test at alpha = 0.05 and 0.10.
# Source: Demsar (2006), Table 5 / Zar (1999).
# ---------------------------------------------------------------------------

Q_ALPHA = {
    0.05: {
        2: 1.960, 3: 2.344, 4: 2.569,  5: 2.728,  6: 2.850,
        7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
        12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 20: 3.519,
    },
    0.10: {
        2: 1.645, 3: 2.052, 4: 2.291,  5: 2.460,  6: 2.589,
        7: 2.693, 8: 2.780, 9: 2.855, 10: 2.920, 11: 2.978,
        12: 3.030, 13: 3.077, 14: 3.120, 15: 3.159, 20: 3.297,
    },
}

# ---------------------------------------------------------------------------
# Pretty display names — maps timm model name → short thesis label
# ---------------------------------------------------------------------------

DISPLAY_NAMES = {
    "resnet50":                       "ResNet-50",
    "resnet101":                      "ResNet-101",
    "densenet121":                    "DenseNet-121",
    "efficientnet_b4":                "EfficientNet-B4",
    "convnext_base":                  "ConvNeXt-Base",
    "mobilenetv3_large_100":          "MobileNetV3-L",
    "vit_base_patch16_224":           "ViT-B/16",
    "vit_large_patch16_224":          "ViT-L/16",
    "deit_small_patch16_224":         "DeiT-S/16",
    "deit_base_patch16_224":          "DeiT-B/16",
    "swin_base_patch4_window7_224":   "Swin-Base",
    "maxvit_tiny_tf_224":             "MaxViT-Tiny",
    "efficientvit_b2":                "EfficientViT-B2",
}

FAMILY_COLOR  = {"CNN": "#2a78d6", "ViT": "#D85A30"}
FAMILY_MARKER = {"CNN": "o",       "ViT": "^"}


# ---------------------------------------------------------------------------
# Step 1: Load, optionally merge updated latency, and validate
# ---------------------------------------------------------------------------

def load_data(csv_path: str, metric: str, latency_csv: str | None = None) -> tuple:
    """
    Loads the master CSV and optionally overlays updated latency values.

    latency_csv must have at minimum these columns:
        model, dataset, inference_ms_single_img
    Any (model, dataset) pair present in latency_csv overwrites the
    corresponding value in the master CSV before any other processing.

    Returns (df_full, pivot) where pivot is (n_datasets × n_models) for `metric`.
    """
    df = pd.read_csv(csv_path)

    # -- Merge updated latency values ----------------------------------------
    if latency_csv is not None:
        print(f"  Merging latency updates from: {latency_csv}")
        lat = pd.read_csv(latency_csv)

        required_lat = {"model", "dataset", "inference_ms_single_img"}
        missing_lat  = required_lat - set(lat.columns)
        if missing_lat:
            raise ValueError(
                f"Latency CSV is missing columns: {missing_lat}\n"
                f"It must contain: model, dataset, inference_ms_single_img"
            )

        lat = lat[["model", "dataset", "inference_ms_single_img"]].copy()
        lat = lat.rename(columns={"inference_ms_single_img": "latency_new"})

        df = df.merge(lat, on=["model", "dataset"], how="left")

        updated = df["latency_new"].notna().sum()
        df.loc[df["latency_new"].notna(), "inference_ms_single_img"] = \
            df.loc[df["latency_new"].notna(), "latency_new"]
        df = df.drop(columns=["latency_new"])

        print(f"  Updated {updated} latency values from the 10 000-pass file.")

        # Warn about any (model, dataset) pairs in latency CSV not found in master
        merged_check = lat.merge(
            df[["model", "dataset"]], on=["model", "dataset"], how="left", indicator=True
        )
        orphans = merged_check[merged_check["_merge"] == "left_only"]
        if not orphans.empty:
            print(f"  Warning: {len(orphans)} rows in latency CSV had no match in master:")
            for _, row in orphans.iterrows():
                print(f"    {row['model']} / {row['dataset']}")

    # -- Validate metric column ----------------------------------------------
    required = {"model", "dataset", metric}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Master CSV is missing columns: {missing}\n"
            f"Available: {list(df.columns)}"
        )

    # Keep only the columns we need for ranking
    keep = list({"model", "dataset", "model_family", metric} & set(df.columns))
    df_plot = df[keep].dropna(subset=[metric])

    # -- Build pivot (datasets × models) ------------------------------------
    pivot = df_plot.pivot_table(
        index="dataset", columns="model", values=metric, aggfunc="first"
    )

    missing_cells = pivot.isnull().sum().sum()
    if missing_cells > 0:
        print(f"\n  Warning: {missing_cells} missing (model, dataset) cells for '{metric}'.")
        print("  Models without complete data across all datasets are excluded.")
        complete_models = pivot.columns[pivot.notnull().all()].tolist()
        df_plot = df_plot[df_plot["model"].isin(complete_models)]
        pivot   = pivot[complete_models]

    return df_plot, pivot, df  # df_plot for CD, df (full, with latency) for reporting


# ---------------------------------------------------------------------------
# Step 2: Compute average ranks and Friedman / Nemenyi statistics
# ---------------------------------------------------------------------------

def compute_cd_stats(pivot: pd.DataFrame, alpha: float) -> dict:
    n_datasets, n_models = pivot.shape

    # Rank within each dataset: rank 1 = best (highest metric value)
    ranked    = pivot.rank(axis=1, ascending=False, method="average")
    avg_ranks = ranked.mean(axis=0).sort_values()

    # Friedman omnibus test
    groups = [pivot.iloc[:, j].values for j in range(n_models)]
    friedman_stat, friedman_p = stats.friedmanchisquare(*groups)

    # Nemenyi CD
    q_table = Q_ALPHA.get(alpha)
    if q_table is None:
        raise ValueError(f"alpha must be one of {list(Q_ALPHA.keys())}, got {alpha}")

    q_alpha = q_table.get(n_models)
    if q_alpha is None:
        keys    = sorted(q_table.keys())
        q_alpha = np.interp(n_models, keys, [q_table[k] for k in keys])

    cd = q_alpha * np.sqrt(n_models * (n_models + 1) / (6 * n_datasets))

    # Pairwise significance matrix
    models = avg_ranks.index.tolist()
    ranks  = avg_ranks.values
    n = len(models)
    sig_matrix = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            sig_matrix[i, j] = abs(ranks[i] - ranks[j]) > cd

    cliques = _find_cliques(avg_ranks.to_dict(), cd)

    return {
        "avg_ranks":     avg_ranks,
        "ranked":        ranked,
        "n_datasets":    n_datasets,
        "n_models":      n_models,
        "friedman_stat": friedman_stat,
        "friedman_p":    friedman_p,
        "q_alpha":       q_alpha,
        "cd":            cd,
        "sig_matrix":    sig_matrix,
        "cliques":       cliques,
    }


def _find_cliques(avg_ranks: dict, cd: float) -> list:
    """
    Maximal non-significant cliques: groups where the rank span ≤ CD.
    Found greedily left-to-right. Only cliques of size ≥ 2 are returned.
    Cliques that are strict subsets of a larger one are dropped.
    """
    models_sorted = sorted(avg_ranks, key=lambda m: avg_ranks[m])
    ranks_sorted  = [avg_ranks[m] for m in models_sorted]
    n = len(models_sorted)

    cliques = []
    for i in range(n):
        clique = [models_sorted[i]]
        for j in range(i + 1, n):
            if ranks_sorted[j] - ranks_sorted[i] <= cd:
                clique.append(models_sorted[j])
            else:
                break

        if len(clique) >= 2:
            already_covered = any(
                set(clique).issubset(set(existing)) for existing in cliques
            )
            if not already_covered:
                cliques.append(clique)

    return cliques


# ---------------------------------------------------------------------------
# Step 3: Stagger stem lengths to eliminate label collisions
# ---------------------------------------------------------------------------

def _assign_stem_lengths(
    ranks: list,
    above: list,       # bool per model: True = label goes above axis
    axis_x0: float,
    axis_x1: float,
    r_min: float,
    r_max: float,
    stem_base: float,
    stem_step: float,
    proximity_thresh_rank: float = 0.9,
) -> list:
    """
    For each model, assign a stem length that staggers labels in dense clusters.

    Strategy:
      - Convert ranks to x positions (axis fraction).
      - For each side (above / below) independently, sort models by rank.
      - Within each side, scan left-to-right. If two adjacent models are closer
        than `proximity_thresh_rank` rank units, alternate their stem lengths
        among [stem_base, stem_base+stem_step, stem_base+2*stem_step, ...] so
        their label tips are vertically separated.

    Returns a list of stem lengths (floats) parallel to the input `ranks` list.
    """
    n = len(ranks)

    def rank_to_x(r):
        return axis_x0 + (r - r_min) / (r_max - r_min) * (axis_x1 - axis_x0)

    stem_lengths = [stem_base] * n

    # Work each side independently
    for side in [True, False]:
        # Indices on this side, sorted by ascending rank
        indices = sorted(
            [i for i in range(n) if above[i] == side],
            key=lambda i: ranks[i]
        )
        if not indices:
            continue

        # Greedy stagger: assign levels so no two adjacent labels share a level
        # if they are closer than the proximity threshold.
        # "Level" means how many stem_step increments above stem_base.
        MAX_LEVELS = 4
        level = [0] * len(indices)  # level per sorted index

        for k in range(1, len(indices)):
            i_cur  = indices[k]
            i_prev = indices[k - 1]
            gap_rank = ranks[i_cur] - ranks[i_prev]

            if gap_rank < proximity_thresh_rank:
                # Must differ from the previous label's level
                prev_level = level[k - 1]
                # Cycle through levels 0,1,2,3,... avoiding the previous one
                candidate = (prev_level + 1) % MAX_LEVELS
                # Also try to avoid the one before that if there's a tight triple
                if k >= 2 and (ranks[i_cur] - ranks[indices[k-2]]) < proximity_thresh_rank * 2:
                    prev_prev_level = level[k - 2]
                    while candidate in (prev_level, prev_prev_level):
                        candidate = (candidate + 1) % MAX_LEVELS
                level[k] = candidate
            else:
                # Wide gap: reset to level 0 (shortest stem)
                level[k] = 0

        for k, idx in enumerate(indices):
            stem_lengths[idx] = stem_base + level[k] * stem_step

    return stem_lengths


# ---------------------------------------------------------------------------
# Step 4: Draw the diagram
# ---------------------------------------------------------------------------

def draw_cd_diagram(
    stats_dict: dict,
    pivot: pd.DataFrame,
    df_full: pd.DataFrame,
    metric: str,
    alpha: float,
    output_path: str,
):
    avg_ranks  = stats_dict["avg_ranks"]
    cd         = stats_dict["cd"]
    cliques    = stats_dict["cliques"]
    n_datasets = stats_dict["n_datasets"]
    n_models   = stats_dict["n_models"]

    family_map = (
        df_full[["model", "model_family"]].drop_duplicates()
        .set_index("model")["model_family"].to_dict()
    )

    models_ordered = avg_ranks.index.tolist()
    labels = [DISPLAY_NAMES.get(m, m) for m in models_ordered]
    ranks  = avg_ranks.values.tolist()
    n      = len(models_ordered)
    r_min, r_max = 1.0, float(n)

    # ── Layout constants ────────────────────────────────────────────────────
    FIG_W, FIG_H = 15.0, 9.0   # wider + taller for breathing room
    AXIS_Y  = 0.47              # rank axis sits slightly below centre
    AXIS_X0 = 0.10
    AXIS_X1 = 0.95
    TICK_H  = 0.013

    # Stems above axis (top half of models)
    STEM_BASE_ABOVE = 0.18      # shortest stem above
    STEM_STEP_ABOVE = 0.07      # increment per stagger level

    # Stems below axis (bottom half of models)
    STEM_BASE_BELOW = 0.13
    STEM_STEP_BELOW = 0.06

    CLIQUE_Y_BASE  = 0.055
    CLIQUE_SPACING = 0.055

    def rank_to_x(r):
        return AXIS_X0 + (r - r_min) / (r_max - r_min) * (AXIS_X1 - AXIS_X0)

    # ── Determine above/below split ──────────────────────────────────────────
    mid_rank = (r_min + r_max) / 2
    above_flags = [rank <= mid_rank for rank in ranks]

    # ── Assign staggered stem lengths ────────────────────────────────────────
    # Above-axis stems
    stem_lengths_above = _assign_stem_lengths(
        ranks, above_flags,
        AXIS_X0, AXIS_X1, r_min, r_max,
        stem_base=STEM_BASE_ABOVE,
        stem_step=STEM_STEP_ABOVE,
        proximity_thresh_rank=0.8,
    )
    # Below-axis stems (pass inverted above_flags so only below-axis models are processed)
    below_flags = [not f for f in above_flags]
    stem_lengths_below = _assign_stem_lengths(
        ranks, below_flags,
        AXIS_X0, AXIS_X1, r_min, r_max,
        stem_base=STEM_BASE_BELOW,
        stem_step=STEM_STEP_BELOW,
        proximity_thresh_rank=0.8,
    )
    # Merge: pick the relevant length for each model
    stem_lengths = [
        stem_lengths_above[i] if above_flags[i] else stem_lengths_below[i]
        for i in range(n)
    ]

    # CD bracket sits above the tallest above-axis stem
    max_above_stem = max(
        (stem_lengths[i] for i in range(n) if above_flags[i]),
        default=STEM_BASE_ABOVE
    )
    CD_Y = AXIS_Y + max_above_stem + 0.09

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ── Axis line ────────────────────────────────────────────────────────────
    ax.annotate(
        "", xy=(AXIS_X1 + 0.005, AXIS_Y), xytext=(AXIS_X0 - 0.005, AXIS_Y),
        arrowprops=dict(arrowstyle="-", color="black", lw=1.5),
        annotation_clip=False,
    )

    # ── Tick marks and rank labels ───────────────────────────────────────────
    for r in range(1, n + 1):
        x = rank_to_x(r)
        ax.plot([x, x], [AXIS_Y - TICK_H, AXIS_Y + TICK_H],
                color="black", lw=1.2, transform=ax.transAxes)
        ax.text(x, AXIS_Y - TICK_H * 2.8, str(r),
                ha="center", va="top", fontsize=8, color="#444444",
                transform=ax.transAxes)

    ax.text((AXIS_X0 + AXIS_X1) / 2, AXIS_Y - 0.09,
            "average rank  (lower = better  ←)",
            ha="center", va="top", fontsize=8.5, color="#666666",
            transform=ax.transAxes, style="italic")

    # ── Model dots, stems, and labels ────────────────────────────────────────
    # ── Model dots, stems, and labels ────────────────────────────────────────
    FONT_SIZE  = 8.5
    LABEL_GAP  = 0.006   # Tighter gap for horizontal layout

    for i, (model, label, rank) in enumerate(zip(models_ordered, labels, ranks)):
        family = family_map.get(model, "CNN")
        color  = FAMILY_COLOR[family]
        marker = FAMILY_MARKER[family]
        x = rank_to_x(rank)
        sl = stem_lengths[i]

        # Dot on the axis
        ax.plot(x, AXIS_Y, marker=marker, markersize=8, color=color,
                markeredgecolor="white", markeredgewidth=0.8, zorder=5,
                transform=ax.transAxes)

        # Set up clean horizontal text alignments
        if above_flags[i]:
            stem_end = AXIS_Y + sl
            label_y  = stem_end + LABEL_GAP
            rotation = 0
            ha, va   = "center", "bottom"
            label_x  = x
        else:
            stem_end = AXIS_Y - sl
            label_y  = stem_end - LABEL_GAP
            rotation = 0
            ha, va   = "center", "top"
            label_x  = x

        # Stem line
        ax.plot([x, x], [AXIS_Y, stem_end],
                color=color, lw=0.9, alpha=0.55, zorder=3,
                transform=ax.transAxes)

        # Small horizontal tick at stem tip for readability
        tick_w = 0.006
        ax.plot([x - tick_w, x + tick_w], [stem_end, stem_end],
                color=color, lw=0.8, alpha=0.6, zorder=3,
                transform=ax.transAxes)

        rank_str   = f"{rank:.1f}" if rank != int(rank) else str(int(rank))
        full_label = f"{label} ({rank_str})"
        
        # Added a white background bounding box (bbox) so stems don't cross the text
        ax.text(label_x, label_y, full_label,
                ha=ha, va=va,
                fontsize=FONT_SIZE, color=color, fontweight="semibold",
                transform=ax.transAxes,
                rotation=rotation, rotation_mode="anchor",
                bbox=dict(facecolor='white', alpha=0.85, edgecolor='none', pad=1, zorder=4))
    # ── CD bracket ───────────────────────────────────────────────────────────
    cd_x0 = rank_to_x(1.0)
    cd_x1 = rank_to_x(1.0 + cd)

    ax.annotate(
        "", xy=(cd_x1, CD_Y), xytext=(cd_x0, CD_Y),
        arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.8),
        annotation_clip=False,
    )
    for xp in [cd_x0, cd_x1]:
        ax.plot([xp, xp], [CD_Y - 0.011, CD_Y + 0.011],
                color="#333333", lw=1.5, transform=ax.transAxes)

    ax.text((cd_x0 + cd_x1) / 2, CD_Y + 0.022,
            f"CD = {cd:.2f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
            color="#333333", transform=ax.transAxes)

    # ── Non-significant clique bars ───────────────────────────────────────────
    for ci, clique in enumerate(cliques):
        clique_ranks = [avg_ranks[m] for m in clique]
        x_left  = rank_to_x(min(clique_ranks))
        x_right = rank_to_x(max(clique_ranks))
        bar_y   = CLIQUE_Y_BASE + ci * CLIQUE_SPACING

        ax.plot([x_left, x_right], [bar_y, bar_y],
                color="#555555", lw=5, solid_capstyle="round",
                alpha=0.50, transform=ax.transAxes, zorder=2)

        for xp in [x_left, x_right]:
            ax.plot([xp, xp], [bar_y, AXIS_Y],
                    color="#cccccc", lw=0.6, linestyle=":",
                    transform=ax.transAxes, zorder=1)

    if cliques:
        mid_bar_y = CLIQUE_Y_BASE + (len(cliques) - 1) * CLIQUE_SPACING / 2
        ax.text(AXIS_X0 - 0.01, mid_bar_y,
                "not sig.\n(p > α)",
                ha="right", va="center", fontsize=7.5, color="#666666",
                transform=ax.transAxes)

    # ── Legend ───────────────────────────────────────────────────────────────
    cnn_h = mlines.Line2D([], [], color=FAMILY_COLOR["CNN"], marker="o",
                          markersize=8, markeredgecolor="white",
                          markeredgewidth=0.8, linestyle="None",
                          label="CNN  (6 models)")
    vit_h = mlines.Line2D([], [], color=FAMILY_COLOR["ViT"], marker="^",
                          markersize=8, markeredgecolor="white",
                          markeredgewidth=0.8, linestyle="None",
                          label="ViT  (7 models)")
    ax.legend(handles=[cnn_h, vit_h],
              loc="upper right", fontsize=9.5, framealpha=0.88,
              edgecolor="#cccccc", frameon=True,
              bbox_to_anchor=(0.99, 0.99))

    # ── Statistics footer ─────────────────────────────────────────────────────
    metric_nice = metric.replace("_", " ").title()
    stat_text   = (
        f"Metric: {metric_nice}   |   "
        f"$k$ = {n_models} classifiers,  $N$ = {n_datasets} datasets\n"
        f"Friedman: $\\chi^2$({n_models - 1}) = {stats_dict['friedman_stat']:.2f},  "
        f"$p$ = {stats_dict['friedman_p']:.4f}   |   "
        f"Nemenyi post-hoc,  $\\alpha$ = {alpha}"
    )
    ax.text(0.5, 0.005, stat_text,
            ha="center", va="bottom", fontsize=8.5, color="#444444",
            transform=ax.transAxes,
            bbox=dict(facecolor="white", edgecolor="#dddddd",
                      boxstyle="round,pad=0.45", alpha=0.92))

    # ── Title ─────────────────────────────────────────────────────────────────
    ax.set_title(
        "Critical Difference Diagram — CNN vs ViT Benchmark\n"
        "Medical Imaging (HAM10000, BraTS 2021, ISIC 2020, ChestX-ray14, CP-CHILD)",
        fontsize=12, fontweight="bold", pad=14, color="#1a1a1a"
    )

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    print(f"  Saved → {output_path}")


# ---------------------------------------------------------------------------
# Step 4: Console summary
# ---------------------------------------------------------------------------

def print_summary(stats_dict: dict, df_full: pd.DataFrame, metric: str, alpha: float):
    avg_ranks  = stats_dict["avg_ranks"]
    cd         = stats_dict["cd"]
    cliques    = stats_dict["cliques"]
    n_datasets = stats_dict["n_datasets"]
    n_models   = stats_dict["n_models"]

    family_map = (
        df_full[["model", "model_family"]].drop_duplicates()
        .set_index("model")["model_family"].to_dict()
    )

    print()
    print("=" * 65)
    print(f"  CRITICAL DIFFERENCE DIAGRAM — {metric.upper()}")
    print("=" * 65)
    print(f"  k = {n_models} classifiers    N = {n_datasets} datasets")
    print(f"  Friedman χ²({n_models - 1}) = {stats_dict['friedman_stat']:.3f},  "
          f"p = {stats_dict['friedman_p']:.6f}")
    print(f"  q_α(k={n_models}, α={alpha}) = {stats_dict['q_alpha']:.3f}")
    print(f"  CD = {cd:.4f}  (rank difference threshold for significance)")
    print()
    print(f"  {'Rank':>6}  {'Model':<42}  Family")
    print(f"  {'-'*6}  {'-'*42}  {'-'*6}")
    for model, rank in avg_ranks.items():
        family = family_map.get(model, "?")
        label  = DISPLAY_NAMES.get(model, model)
        print(f"  {rank:>6.2f}  {label:<42}  {family}")

    print()
    print(f"  Non-significant cliques (span ≤ CD = {cd:.2f}):")
    if cliques:
        for ci, clique in enumerate(cliques, 1):
            names  = [DISPLAY_NAMES.get(m, m) for m in clique]
            r_vals = [avg_ranks[m] for m in clique]
            span   = max(r_vals) - min(r_vals)
            print(f"  [{ci}] span = {span:.2f}  →  {', '.join(names)}")
    else:
        print("  (none — all pairwise differences exceed CD)")

    print()
    models_list = avg_ranks.index.tolist()
    ranks_list  = avg_ranks.values.tolist()
    sig_pairs = [
        (models_list[i], models_list[j], abs(ranks_list[i] - ranks_list[j]))
        for i in range(len(models_list))
        for j in range(i + 1, len(models_list))
        if abs(ranks_list[i] - ranks_list[j]) > cd
    ]
    if sig_pairs:
        print(f"  Significantly different pairs (Δrank > CD = {cd:.2f}):")
        for a, b, d in sig_pairs:
            print(f"    {DISPLAY_NAMES.get(a,a)}  vs  {DISPLAY_NAMES.get(b,b)}  "
                  f"→  Δrank = {d:.2f}")
    else:
        rank_spread = ranks_list[-1] - ranks_list[0]
        print(f"  No significantly different pairs.")
        print(f"  CD = {cd:.2f} vs rank spread = {rank_spread:.2f}  "
              f"(N = {n_datasets} datasets → low power).")

    print()
    print("  ⚠  Interpretation note:")
    print(f"     N = {n_datasets} datasets gives low pairwise power.")
    print("     Friedman CAN detect a global difference; Nemenyi cannot always")
    print("     resolve individual pairs. State this explicitly in your thesis.")
    print()
    print("=" * 65)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CD diagram — CNN vs ViT medical imaging benchmark"
    )
    parser.add_argument(
        "--csv", type=str, default=DEFAULT_CSV,
        help=f"Path to master CSV (default: {DEFAULT_CSV})"
    )
    parser.add_argument(
        "--latency_csv", type=str, default=None,
        help=(
            "Optional: path to a CSV with updated 10 000-pass latency values.\n"
            "Required columns: model, dataset, inference_ms_single_img.\n"
            "These overwrite the corresponding values in the master CSV before plotting.\n"
            "Only affects latency — CD diagram metric is set via --metric."
        )
    )
    parser.add_argument(
        "--metric", type=str, default="f1_macro",
        choices=["accuracy", "f1_macro", "auc_roc", "cohen_kappa"],
        help="Metric to rank models on (default: f1_macro)"
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05, choices=[0.05, 0.10],
        help="Nemenyi significance level (default: 0.05)"
    )
    parser.add_argument(
        "--output_dir", type=str, default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save plots (default: {DEFAULT_OUTPUT_DIR})"
    )
    args = parser.parse_args()

    output_path = os.path.join(
        args.output_dir,
        f"cd_diagram_{args.metric}_alpha{str(args.alpha).replace('.','')}.png"
    )

    # -- Load ----------------------------------------------------------------
    print(f"\n  Master CSV   : {args.csv}")
    if args.latency_csv:
        print(f"  Latency CSV  : {args.latency_csv}")
    print(f"  Metric       : {args.metric}")
    print(f"  Alpha        : {args.alpha}")
    print(f"  Output       : {output_path}\n")

    try:
        df_plot, pivot, df_master = load_data(args.csv, args.metric, args.latency_csv)
    except FileNotFoundError as e:
        print(f"\n  Error: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"\n  Error: {e}")
        sys.exit(1)

    n_datasets, n_models = pivot.shape
    print(f"  Loaded {n_models} models × {n_datasets} datasets\n")

    # -- Compute statistics --------------------------------------------------
    stats_dict = compute_cd_stats(pivot, args.alpha)

    # -- Print summary -------------------------------------------------------
    print_summary(stats_dict, df_plot, args.metric, args.alpha)

    # -- Draw ----------------------------------------------------------------
    draw_cd_diagram(
        stats_dict  = stats_dict,
        pivot       = pivot,
        df_full     = df_plot,
        metric      = args.metric,
        alpha       = args.alpha,
        output_path = output_path,
    )

    print()
    print("  Other useful runs:")
    s = os.path.basename(__file__)
    print(f"    python {s} --metric accuracy")
    print(f"    python {s} --metric auc_roc")
    print(f"    python {s} --metric f1_macro --alpha 0.10")
    print(f"    python {s} --latency_csv /mnt/d/medvit-thesis/outputs/latency_10k.csv")
    print()


if __name__ == "__main__":
    main()