"""
evaluate_xai_fixed.py
---------------------
Quantitative analysis of saved Grad-CAM / Grad-CAM++ arrays.
Calculates Normalised Entropy, ACR (percentile-based), and False Positive
Activation (FPA) on true-negative scans to compare CNNs vs ViTs.

BUGS FIXED vs original evaluate_xai.py:
  Bug 1 (Critical)   - Family assignment used "vit" substring only.
                        DeiT and Swin models do not contain "vit" in their
                        job names and were silently classified as CNN.
                        Fix: explicit whitelist of known ViT-family model strings.
  Bug 2 (Important)  - ACR used a fixed pixel threshold of 0.5 on normalised
                        [0,1] heatmaps. Median heatmap activation is ~0.07,
                        so 0.5 discards most signal, producing 13% zero-ACR rows.
                        Fix: percentile-based threshold (top 20% pixels = active).
  Bug 3 (Conceptual) - FPA was applied to all datasets where True_Label == 0,
                        assuming class 0 means "no pathology" universally.
                        In HAM10000, class 0 is Melanocytic nevi (a skin lesion),
                        not a healthy control.
                        Fix: per-dataset negative-class mapping; HAM10000 excluded
                        from FPA since it has no true healthy-control class.
  Bug 4 (Metric)     - Raw Shannon entropy was reported in bits (range 0-15.6 for
                        a 224x224 map). Both families scored above 75% of the
                        theoretical maximum, making the metric non-discriminating
                        in raw form. The docstring comment also had the direction
                        inverted (said "High entropy = ViT" but buggy data showed
                        CNNs scoring higher, caused by Bug 1 inflating CNN entropy
                        with misclassified DeiT/Swin models).
                        Fix: normalised entropy = H / log2(N), range [0, 1].
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy


# ---------------------------------------------------------------------------
# Bug 1 fix: explicit whitelist — add any new model names here
# ---------------------------------------------------------------------------
VIT_FAMILY_KEYWORDS = [
    "vit",          # vit_base_patch16_224, vit_large_patch16_224
    "deit",         # deit_base_patch16_224, deit_small_patch16_224
    "swin",         # swin_base_patch4_window7_224
    "maxvit",       # maxvit_tiny_tf_224
    "efficientvit", # efficientvit_b2
    "beit",         # future-proofing
    "coat",
]

# ---------------------------------------------------------------------------
# Bug 3 fix: per-dataset negative-class definition
# None = dataset has no meaningful healthy-control class; exclude from FPA.
# ---------------------------------------------------------------------------
NEGATIVE_CLASS_MAP = {
    "brats2021":    0,   # class 0 = no tumour
    "isic2020":     0,   # class 0 = benign
    "chestxray14":  0,   # class 0 = No Finding
    "cpchild":      0,   # class 0 = normal mucosa
    "ham10000":     None,# class 0 = Melanocytic nevi — a lesion, NOT healthy control
}


def assign_family(job_name: str) -> str:
    """Bug 1 fix: whitelist-based family assignment."""
    job_lower = job_name.lower()
    if any(kw in job_lower for kw in VIT_FAMILY_KEYWORDS):
        return "ViT"
    return "CNN"


def parse_dataset(job_name: str) -> str:
    """Extract dataset name from job folder string."""
    for ds in NEGATIVE_CLASS_MAP:
        if ds in job_name.lower():
            return ds
    return "unknown"


def normalised_entropy(heatmap: np.ndarray) -> float:
    """
    Bug 4 fix: normalised Shannon entropy in [0, 1].
    0 = all activation concentrated in one pixel (perfect localisation).
    1 = activation spread perfectly uniformly (maximally diffuse).

    Low normalised entropy -> more localised attention (typical of CNNs).
    High normalised entropy -> more diffuse/global attention (typical of ViTs).
    """
    flat = heatmap.flatten().astype(np.float64)
    total = flat.sum()
    if total == 0:
        return 0.0
    norm = flat / total
    raw_h = float(scipy_entropy(norm, base=2))
    max_h = np.log2(float(flat.size))  # log2(224*224) ≈ 15.61 bits
    return raw_h / max_h if max_h > 0 else 0.0


def percentile_acr(heatmap: np.ndarray, top_pct: float = 0.20) -> float:
    """
    Bug 2 fix: Activation Coverage Rate using a per-map percentile threshold
    instead of a fixed 0.5 cutoff.

    top_pct = 0.20 means the threshold is set so that at most 20% of pixels
    are considered 'active'. This is stable regardless of absolute activation
    magnitude and matches standard GradCAM visualisation practice.

    Returns the actual fraction of pixels that exceed the threshold (will be
    close to but not exactly top_pct due to ties in the heatmap).
    """
    threshold = np.percentile(heatmap, (1.0 - top_pct) * 100)
    active = np.sum(heatmap >= threshold)
    return float(active) / float(heatmap.size)


def main():
    parser = argparse.ArgumentParser(description="Calculate XAI Metrics (fixed)")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="/mnt/d/medvit-thesis/outputs/xai_audits_2/",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="/mnt/d/medvit-thesis/outputs/xai_audits_2/xai_quantitative_results_fixed.csv",
    )
    parser.add_argument(
        "--acr_top_pct",
        type=float,
        default=0.20,
        help="Top-N%% of pixels counted as active for ACR (default: 0.20)",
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
        family   = assign_family(job_name)   # Bug 1 fix

        data = np.load(file_path)
        heatmap    = data["heatmap"]
        true_label = int(data["true_label"])
        pred_label = int(data["pred_label"])

        # Bug 4 fix: normalised entropy
        h_norm_entropy = normalised_entropy(heatmap)

        # Bug 2 fix: percentile-based ACR
        acr = percentile_acr(heatmap, top_pct=args.acr_top_pct)

        # Bug 3 fix: dataset-aware FPA
        negative_class = NEGATIVE_CLASS_MAP.get(dataset)
        if negative_class is not None and true_label == negative_class:
            fpa = acr   # Active pixels on a true-negative scan = false activation
        else:
            fpa = None  # Positive samples or datasets with no healthy class

        results.append({
            "Job":              job_name,
            "Dataset":          dataset,
            "Family":           family,
            "File":             os.path.basename(file_path),
            "True_Label":       true_label,
            "Pred_Label":       pred_label,
            "Correct":          true_label == pred_label,
            "Norm_Entropy":     h_norm_entropy,   # replaces raw Entropy
            "ACR_top20":        acr,              # replaces ACR_50
            "FPA":              fpa,              # replaces False_Positive_Activation
        })

    df = pd.DataFrame(results)
    df.to_csv(args.output_csv, index=False)
    print(f"Saved to {args.output_csv}")

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("  THESIS XAI SUMMARY — CNN vs ViT (fixed metrics)")
    print("=" * 65)

    # Family composition sanity check — print this every run
    print("\n[Family assignment]")
    fc = df.groupby(["Family", "Dataset"]).size().unstack(fill_value=0)
    print(fc.to_string())

    # 1. Normalised entropy
    print("\n1. Mean Normalised Heatmap Entropy (0=localised, 1=uniform)")
    print("   Lower  = more focused, spatially concentrated activation")
    ent_summary = df.groupby(["Family", "Dataset"])["Norm_Entropy"].mean().unstack()
    print(ent_summary.round(3).to_string())
    print("\n   Family means:")
    print(df.groupby("Family")["Norm_Entropy"].mean().round(4))

    # 2. ACR
    print(f"\n2. Mean ACR (top {int(args.acr_top_pct*100)}% pixel threshold)")
    print("   Higher = broader spatial coverage per prediction")
    acr_summary = df.groupby(["Family", "Dataset"])["ACR_top20"].mean().unstack()
    print(acr_summary.round(3).to_string())

    # 3. FPA on true-negative scans (HAM10000 excluded)
    negatives = df.dropna(subset=["FPA"])
    print("\n3. Mean False-Positive Activation on True-Negative Scans")
    print("   (HAM10000 excluded — no true healthy-control class)")
    print("   Higher = more spurious activation on healthy/benign images")
    fpa_summary = negatives.groupby(["Family", "Dataset"])["FPA"].mean().unstack()
    print(fpa_summary.round(4).to_string())
    print("\n   Family means (pooled across valid datasets):")
    print(negatives.groupby("Family")["FPA"].mean().round(4))

    print("=" * 65)


if __name__ == "__main__":
    main()