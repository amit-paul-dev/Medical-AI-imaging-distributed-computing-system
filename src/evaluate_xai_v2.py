"""
evaluate_xai_v2.py
------------------
All fixes from v1 (evaluate_xai_fixed.py) plus one additional fix:

  Bug 5 (ACR for sparse GradCAM maps):
    The v1 script used np.percentile(heatmap, 80) as the activation threshold.
    Grad-CAM maps from CNN architectures are typically very sparse — the sample
    inspection showed 93.9% of pixels are exactly 0.0. On such maps, the 80th
    percentile = 0.0, so >= 0 catches ALL 50,176 pixels and returns ACR = 1.0.
    The output table showed CNN ACR = 0.333 across every dataset, which means
    the threshold was landing at a consistent non-zero value tied to a large
    cluster of equal-valued pixels — a known problem with percentile thresholding
    on quantised or upsampled heatmaps.

    Fix: Replace the percentile threshold with two independent, interpretable
    sub-metrics that are each robust to sparse or tied-value distributions:

      spatial_coverage = fraction of pixels with any non-zero activation.
                         Measures HOW MUCH of the image the model activates on.
                         Directly interpretable: 0.06 = model activates on 6% of image.

      peak_concentration = mean activation in the top-1% of pixels / mean of the rest.
                           Measures how PEAKED the distribution is.
                           High ratio = few very bright spots (localised).
                           Low ratio  = activation spread more uniformly (global).

    Both metrics are well-defined even when >80% of the map is zero.
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy

# ---------------------------------------------------------------------------
# Family whitelist (Bug 1 fix — unchanged from v1)
# ---------------------------------------------------------------------------
VIT_FAMILY_KEYWORDS = [
    "vit", "deit", "swin", "maxvit", "efficientvit", "beit", "coat",
]

# ---------------------------------------------------------------------------
# Per-dataset negative-class definition (Bug 3 fix — unchanged from v1)
# ---------------------------------------------------------------------------
NEGATIVE_CLASS_MAP = {
    "brats2021":    0,    # class 0 = no tumour
    "isic2020":     0,    # class 0 = benign
    "chestxray14":  0,    # class 0 = No Finding
    "cpchild":      0,    # class 0 = normal mucosa
    "ham10000":     None, # no healthy-control class — excluded from FPA
}


def assign_family(job_name: str) -> str:
    job_lower = job_name.lower()
    return "ViT" if any(kw in job_lower for kw in VIT_FAMILY_KEYWORDS) else "CNN"


def parse_dataset(job_name: str) -> str:
    for ds in NEGATIVE_CLASS_MAP:
        if ds in job_name.lower():
            return ds
    return "unknown"


def normalised_entropy(heatmap: np.ndarray) -> float:
    """
    Normalised Shannon entropy in [0, 1].
    0 = all activation in one pixel (perfect localisation).
    1 = uniform activation across all pixels (maximally diffuse).
    (Bug 4 fix — unchanged from v1)
    """
    flat = heatmap.flatten().astype(np.float64)
    total = flat.sum()
    if total == 0:
        return 0.0
    norm = flat / total
    raw_h = float(scipy_entropy(norm, base=2))
    max_h = np.log2(float(flat.size))
    return raw_h / max_h if max_h > 0 else 0.0


def spatial_coverage(heatmap: np.ndarray) -> float:
    """
    Bug 5 fix — replaces percentile-based ACR.
    Fraction of pixels with any non-zero activation.
    Robust to the zero-dominated, sparse structure of Grad-CAM outputs.
    """
    return float(np.mean(heatmap > 0.0))


def peak_concentration(heatmap: np.ndarray, top_pct: float = 0.01) -> float:
    """
    Bug 5 fix — replaces percentile-based ACR (secondary metric).
    Ratio of mean activation in the top-1% of pixels to mean of the rest.
    High ratio = few very bright spots (localised CNN behaviour).
    Low ratio  = activation spread more evenly (global ViT behaviour).
    Returns 0.0 for blank heatmaps.
    """
    flat = heatmap.flatten()
    n_top = max(1, int(top_pct * flat.size))
    sorted_vals = np.sort(flat)
    top_mean = sorted_vals[-n_top:].mean()
    rest_mean = sorted_vals[:-n_top].mean()
    if rest_mean == 0:
        return 0.0
    return float(top_mean / rest_mean)


def main():
    parser = argparse.ArgumentParser(description="Calculate XAI Metrics v2")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="/mnt/d/medvit-thesis/outputs/xai_audits_2/",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="/mnt/d/medvit-thesis/outputs/xai_audits_2/xai_quantitative_results_v2.csv",
    )
    args = parser.parse_args()

    npz_files = glob.glob(
        os.path.join(args.input_dir, "**", "*.npz"), recursive=True
    )
    if not npz_files:
        print(f"No .npz files found in {args.input_dir}.")
        return

    print(f"Found {len(npz_files)} XAI arrays. Calculating metrics...")

    results = []
    for file_path in npz_files:
        path_parts = file_path.split(os.sep)
        job_name = path_parts[-2] if len(path_parts) >= 2 else "unknown_job"
        dataset  = parse_dataset(job_name)
        family   = assign_family(job_name)

        data       = np.load(file_path)
        heatmap    = data["heatmap"]
        true_label = int(data["true_label"])
        pred_label = int(data["pred_label"])

        h_norm   = normalised_entropy(heatmap)
        sc       = spatial_coverage(heatmap)
        pc       = peak_concentration(heatmap)

        negative_class = NEGATIVE_CLASS_MAP.get(dataset)
        is_negative = (negative_class is not None and true_label == negative_class)
        fpa_sc = sc if is_negative else None
        fpa_pc = pc if is_negative else None

        results.append({
            "Job":            job_name,
            "Dataset":        dataset,
            "Family":         family,
            "File":           os.path.basename(file_path),
            "True_Label":     true_label,
            "Pred_Label":     pred_label,
            "Correct":        true_label == pred_label,
            "Norm_Entropy":   h_norm,
            "Spatial_Cov":    sc,    # fraction of map that is non-zero
            "Peak_Conc":      pc,    # top-1% mean / rest mean
            "FPA_SpatialCov": fpa_sc,
            "FPA_PeakConc":   fpa_pc,
        })

    df = pd.DataFrame(results)
    df.to_csv(args.output_csv, index=False)
    print(f"Saved to {args.output_csv}")

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("  THESIS XAI SUMMARY v2 — CNN vs ViT")
    print("=" * 65)

    print("\n[Family assignment sanity check]")
    print(df.groupby(["Family", "Dataset"]).size().unstack(fill_value=0).to_string())

    print("\n1. Normalised Entropy (0=localised, 1=uniform)")
    ent = df.groupby(["Family", "Dataset"])["Norm_Entropy"].mean().unstack()
    print(ent.round(3).to_string())
    print("\n   Family means:")
    print(df.groupby("Family")["Norm_Entropy"].mean().round(4))

    print("\n2. Spatial Coverage — fraction of map with non-zero activation")
    sc_tbl = df.groupby(["Family", "Dataset"])["Spatial_Cov"].mean().unstack()
    print(sc_tbl.round(4).to_string())
    print("\n   Family means:")
    print(df.groupby("Family")["Spatial_Cov"].mean().round(4))

    print("\n3. Peak Concentration — top-1%% mean / rest mean (higher = more localised)")
    pc_tbl = df.groupby(["Family", "Dataset"])["Peak_Conc"].mean().unstack()
    print(pc_tbl.round(2).to_string())
    print("\n   Family means:")
    print(df.groupby("Family")["Peak_Conc"].mean().round(2))

    neg = df.dropna(subset=["FPA_SpatialCov"])
    print("\n4. FPA — Spatial Coverage on True-Negative Scans (HAM10000 excluded)")
    fpa_tbl = neg.groupby(["Family", "Dataset"])["FPA_SpatialCov"].mean().unstack()
    print(fpa_tbl.round(4).to_string())
    print("\n   Family means:")
    print(neg.groupby("Family")["FPA_SpatialCov"].mean().round(4))

    print("=" * 65)


if __name__ == "__main__":
    main()