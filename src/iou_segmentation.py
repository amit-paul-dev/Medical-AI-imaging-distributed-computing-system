"""xai_evaluate.py  ·  XAI Faithfulness Metrics (IoU + Pointing Game)
══════════════════════════════════════════════════════════════════════
Reads the existing .npz heatmap files produced by your XAI audit
pipeline (same directory as evaluate_xai_v2.py reads from) and
adds two faithfulness metrics that require ground-truth masks:
  IoU           — overlap between binarised heatmap and GT mask
  Pointing Game — is the peak activation inside the GT mask?
Does NOT re-run inference. Does NOT recompute entropy / coverage / FPA.
Those are already handled by evaluate_xai_v2.py.
Run:
  python xai_evaluate.py
  python xai_evaluate.py --dataset ham10000
  python xai_evaluate.py --input_dir /mnt/d/medvit-thesis/outputs/xai_audits_2/
Output:
  xai_faithfulness_results.csv   — per-image IoU and Pointing Game
  (merge with evaluate_xai_v2.py output on Job + File columns for full table)
Files you need to add (everything else already exists):
  ham10000    → datasets/ham10000/masks/ISIC_XXXXXXX_segmentation.png
                Download: https://challenge.isic-archive.com/data/#2018
                Grab Task 1 Training + Validation + Test GroundTruth zips
  brats2021   → Set BRATS_NIFTI_ROOT to your original .nii.gz folder
                .npz filenames must be {patient}_z{z:03d}.npz (from preprocess_brats)
  chestxray14 → BBox_List_2017.csv already in your dataset folder
  cpchild     → masks/ folder parallel to your image subfolders
  isic2020    → EXCLUDED (no GT masks exist for ISIC 2020)
══════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations
import os
import glob
import argparse
import warnings
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from PIL import Image
import torch.nn.functional as F
import torch
warnings.filterwarnings("ignore")
# ══════════════════════════════════════════════════════════════════════════════
# 1.  PATHS — adjust to match your setup
# ══════════════════════════════════════════════════════════════════════════════
INPUT_DIR   = "/mnt/d/medvit-thesis/outputs/xai_audits_2"
OUTPUT_CSV  = "/mnt/d/medvit-thesis/outputs/xai_audits_2/xai_faithfulness_results.csv"
DATASET_PATHS = {
    "ham10000":    "/mnt/d/medvit-thesis/datasets/ham10000",
    "brats2021":   "/mnt/d/medvit-thesis/datasets/brats2021",
    "chestxray14": "/mnt/d/medvit-thesis/datasets/chestxray14",
    "cpchild":     "/mnt/d/medvit-thesis/datasets/cp-child",
}
# BraTS only: path to the ORIGINAL .nii.gz volumes (before preprocess_brats ran)
BRATS_NIFTI_ROOT = "/mnt/d/medvit-thesis/datasets/brats2021_raw"
HAM_MASK_DIR    = os.path.join(DATASET_PATHS["ham10000"],    "masks")
CHEST_BBOX_CSV  = os.path.join(DATASET_PATHS["chestxray14"], "BBox_List_2017.csv")
CPCHILD_MASK_DIR = os.path.join(DATASET_PATHS["cpchild"],    "masks")
IMG_SIZE = 224
# Datasets with no GT masks — skip silently
EXCLUDED_DATASETS = {"isic2020", "unknown"}
# ══════════════════════════════════════════════════════════════════════════════
# 2.  JOB METADATA PARSING  (mirrors evaluate_xai_v2.py helpers exactly)
# ══════════════════════════════════════════════════════════════════════════════
VIT_FAMILY_KEYWORDS = [
    "vit", "deit", "swin", "maxvit", "efficientvit", "beit", "coat",
]
def assign_family(job_name: str) -> str:
    return "ViT" if any(kw in job_name.lower() for kw in VIT_FAMILY_KEYWORDS) else "CNN"
def parse_dataset(job_name: str) -> str:
    for ds in ["brats2021", "isic2020", "chestxray14", "cpchild", "ham10000"]:
        if ds in job_name.lower():
            return ds
    return "unknown"
def image_filename_from_npz(npz_path: str) -> str:
    """
    Recover the original image filename from the .npz path.
    Expected .npz layout (from your audit pipeline):
        xai_audits_2/{job_name}/{image_stem}.npz
    where {image_stem} is the image filename without extension
    (e.g. ISIC_0024306, BraTS2021_00001_z077, 00000032_000.png).
    We return just the stem so GT loaders can match against it.
    """
    return Path(npz_path).stem
# ══════════════════════════════════════════════════════════════════════════════
# 3.  MAP RESIZE HELPER
# ══════════════════════════════════════════════════════════════════════════════
def resize_map(arr: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    t = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return F.interpolate(t, (size, size), mode="bilinear",
                         align_corners=False).squeeze().numpy()
# ══════════════════════════════════════════════════════════════════════════════
# 4.  GROUND TRUTH MASK LOADERS
# ══════════════════════════════════════════════════════════════════════════════
def load_gt_ham10000(image_stem: str) -> Optional[np.ndarray]:
    """
    HAM10000 binary lesion mask from ISIC 2018 Task 1.
    Image stem:  ISIC_0024306
    Mask file:   {HAM_MASK_DIR}/ISIC_0024306_segmentation.png
    Download all three zips from:
      https://challenge.isic-archive.com/data/#2018
    and unzip into datasets/ham10000/masks/
    """
    mask_path = os.path.join(HAM_MASK_DIR, f"{image_stem}_segmentation.png")
    if not os.path.exists(mask_path):
        return None
    return (np.array(Image.open(mask_path).convert("L")) > 127).astype(np.uint8)
def load_gt_brats2021(image_stem: str) -> Optional[np.ndarray]:
    """
    BraTS 2021 tumour mask from the original _seg.nii.gz files.
    preprocess_brats() in dataset_loader.py saved slices as:
        {patient_id}_z{z:03d}.png → stem = BraTS2021_00001_z077
    We parse that stem, load the corresponding axial slice from the
    original seg volume, and return a binary mask (any non-zero label).
    BraTS 2021 seg label values:
        1 = necrotic core, 2 = edema, 4 = enhancing tumour (3 unused)
        0 = background
    Requires: pip install nibabel
    """
    try:
        import nibabel as nib
    except ImportError:
        print("  [ERROR] pip install nibabel")
        return None
    # Parse stem: everything before _z is patient ID
    parts = image_stem.rsplit("_z", 1)
    if len(parts) != 2:
        return None
    patient_id = parts[0]
    try:
        z_idx = int(parts[1])
    except ValueError:
        return None
    seg_path = os.path.join(BRATS_NIFTI_ROOT, patient_id, f"{patient_id}_seg.nii.gz")
    if not os.path.exists(seg_path):
        return None
    try:
        vol   = nib.load(seg_path).get_fdata()     # (240, 240, 155)
        seg2d = vol[:, :, z_idx]                   # (240, 240)
        mask  = (seg2d > 0).astype(np.uint8)
        return mask if mask.sum() > 0 else None
    except Exception as e:
        print(f"    [WARN] BraTS seg load failed {patient_id}: {e}")
        return None
_chest_bbox_df: Optional[pd.DataFrame] = None
def load_gt_chestxray14(image_stem: str) -> Optional[np.ndarray]:
    """
    ChestXray14 GT from BBox_List_2017.csv (984 annotated images).
    image_stem might be '00000032_000' (filename without .png).
    The CSV 'Image Index' column uses the full filename '00000032_000.png'.
    We try both the stem and stem+'.png'.
    Returns a binary mask at 1024×1024 (original image resolution).
    resize_map() inside compute_iou() brings it to IMG_SIZE.
    NOTE: bounding boxes overestimate the true lesion region.
    Use Pointing Game as your primary metric for ChestXray14;
    treat IoU as a loose upper-bound indicator only.
    """
    global _chest_bbox_df
    if _chest_bbox_df is None:
        if not os.path.exists(CHEST_BBOX_CSV):
            print(f"  [WARN] BBox CSV not found: {CHEST_BBOX_CSV}")
            return None
        _chest_bbox_df = pd.read_csv(CHEST_BBOX_CSV, header=0)
    # Try stem with and without .png extension (varies by dataset version)
    for query in [image_stem, image_stem + ".png"]:
        matches = _chest_bbox_df[_chest_bbox_df.iloc[:, 0] == query]
        if not matches.empty:
            break
    else:
        return None
    mask = np.zeros((1024, 1024), dtype=np.uint8)
    for _, r in matches.iterrows():
        v = r.values
        x, y, w, h = int(float(v[2])), int(float(v[3])), int(float(v[4])), int(float(v[5]))
        mask[y:min(y+h, 1024), x:min(x+w, 1024)] = 1
    return mask if mask.sum() > 0 else None
def load_gt_cpchild(image_stem: str) -> Optional[np.ndarray]:
    """
    CP-Child polyp mask.
    dataset_loader.py CPChildDataset stores filenames as:
        Train/Normal/image.jpg  or  Test/Polyp/frame_001.jpg
    The .npz stem will therefore be just the image stem (e.g. frame_001).
    We search in CPCHILD_MASK_DIR using common layout patterns.
    """
    for ext in [".png", ".jpg", ".bmp"]:
        # Flat masks/ at dataset root
        p = os.path.join(CPCHILD_MASK_DIR, f"{image_stem}{ext}")
        if os.path.exists(p):
            return (np.array(Image.open(p).convert("L")) > 127).astype(np.uint8)
    return None
GT_LOADERS = {
    "ham10000":    load_gt_ham10000,
    "brats2021":   load_gt_brats2021,
    "chestxray14": load_gt_chestxray14,
    "cpchild":     load_gt_cpchild,
}
# ══════════════════════════════════════════════════════════════════════════════
# 5.  METRICS
# ══════════════════════════════════════════════════════════════════════════════
def compute_iou(heatmap: np.ndarray, gt_mask: np.ndarray,
                threshold_pct: float = 50.0) -> float:
    """
    IoU between thresholded heatmap and GT mask.
    threshold_pct: percentile of the heatmap used as the binarisation
    threshold. Only non-zero pixels are included in the percentile
    calculation, avoiding the sparse-map problem fixed in evaluate_xai_v2.py.
    GT mask is resized to IMG_SIZE × IMG_SIZE if needed.
    """
    nonzero = heatmap[heatmap > 0]
    if nonzero.size == 0:
        return 0.0
    thresh = np.percentile(nonzero, threshold_pct)
    pred   = (heatmap >= thresh).astype(bool)
    if gt_mask.shape != (IMG_SIZE, IMG_SIZE):
        gt_r = np.array(
            Image.fromarray((gt_mask > 0).astype(np.uint8) * 255)
            .resize((IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST)
        ) > 127
    else:
        gt_r = (gt_mask > 0).astype(bool)
    inter = (pred & gt_r).sum()
    union = (pred | gt_r).sum()
    return float(inter) / float(union) if union > 0 else 0.0
def compute_pointing_game(heatmap: np.ndarray, gt_mask: np.ndarray) -> int:
    """
    1 if the argmax of heatmap falls inside the GT mask, else 0.
    Threshold-free — single pixel check, most robust metric available.
    """
    peak = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    if gt_mask.shape != (IMG_SIZE, IMG_SIZE):        gt_r = np.array(
            Image.fromarray((gt_mask > 0).astype(np.uint8) * 255)
            .resize((IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST)
        ) > 127
    else:
        gt_r = (gt_mask > 0).astype(bool)
    return int(gt_r[peak])
# ══════════════════════════════════════════════════════════════════════════════
# 6.  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir",  default=INPUT_DIR)
    parser.add_argument("--output_csv", default=OUTPUT_CSV)
    parser.add_argument("--dataset",    default=None,
                        help="Restrict to one dataset (e.g. ham10000)")
    parser.add_argument("--iou_thresh", type=float, default=50.0,
                        help="Percentile of non-zero activations used for IoU binarisation")
    args = parser.parse_args()
    npz_files = glob.glob(os.path.join(args.input_dir, "**", "*.npz"), recursive=True)
    if not npz_files:
        print(f"No .npz files found in {args.input_dir}")
        return
    print(f"Found {len(npz_files)} .npz files.")
    records     = []
    n_no_mask   = 0
    n_excluded  = 0
    for npz_path in sorted(npz_files):
        path_parts = npz_path.split(os.sep)
        job_name   = path_parts[-2] if len(path_parts) >= 2 else "unknown"
        dataset    = parse_dataset(job_name)
        family     = assign_family(job_name)
        # Dataset filter (optional CLI arg)
        if args.dataset and dataset != args.dataset:
            continue
        # Skip datasets with no GT masks
        if dataset in EXCLUDED_DATASETS:
            n_excluded += 1
            continue
        gt_loader    = GT_LOADERS.get(dataset)
        image_stem   = image_filename_from_npz(npz_path)
        gt_mask = gt_loader(image_stem) if gt_loader else None
        if gt_mask is None:
            n_no_mask += 1
            continue
        data      = np.load(npz_path)
        heatmap   = data["heatmap"].astype(np.float32)
        true_label = int(data["true_label"])
        pred_label = int(data["pred_label"])
        # Normalise heatmap to [0, 1] in case it isn't already
        h_min, h_max = heatmap.min(), heatmap.max()
        if h_max > h_min:
            heatmap = (heatmap - h_min) / (h_max - h_min)
        records.append({
            "Job":           job_name,
            "Dataset":       dataset,
            "Family":        family,
            "File":          os.path.basename(npz_path),
            "True_Label":    true_label,
            "Pred_Label":    pred_label,
            "Correct":       true_label == pred_label,
            "IoU":           compute_iou(heatmap, gt_mask, args.iou_thresh),
            "PointingGame":  compute_pointing_game(heatmap, gt_mask),
        })
    print(f"  GT mask found:     {len(records)}")
    print(f"  GT mask missing:   {n_no_mask}  (add masks to fix)")
    print(f"  Excluded (no GT):  {n_excluded}  (isic2020 — expected)")
    if not records:
        print("No results. Check mask directories and BRATS_NIFTI_ROOT.")
        return
    df = pd.DataFrame(records)
    df.to_csv(args.output_csv, index=False)
    print(f"\nSaved: {args.output_csv}")
    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  XAI FAITHFULNESS — IoU and Pointing Game")
    print("  (merge with evaluate_xai_v2.py output on Job + File columns)")
    print("=" * 65)
    print("\n1. IoU — heatmap overlap with GT mask (higher = better localisation)")
    iou_tbl = df.groupby(["Family", "Dataset"])["IoU"].mean().unstack()
    print(iou_tbl.round(3).to_string())
    print("\n   Family means:")
    print(df.groupby("Family")["IoU"].mean().round(4))
    print("\n2. Pointing Game — peak activation inside GT mask (higher = better)")
    pg_tbl = df.groupby(["Family", "Dataset"])["PointingGame"].mean().unstack()
    print(pg_tbl.round(3).to_string())
    print("\n   Family means:")
    print(df.groupby("Family")["PointingGame"].mean().round(4))
    print("\n3. Accuracy-conditioned: correctly predicted images only")
    correct = df[df["Correct"]]
    if not correct.empty:
        print("   IoU (correct only):")
        print(correct.groupby("Family")["IoU"].mean().round(4))
        print("   Pointing Game (correct only):")
        print(correct.groupby("Family")["PointingGame"].mean().round(4))
    print("=" * 65)
    print("\nKey result for thesis Finding #5:")
    fam = df.groupby("Family")[["IoU", "PointingGame"]].mean().round(3)
    fam["n"] = df.groupby("Family").size()
    print(fam.to_string())
    print("=" * 65)
if __name__ == "__main__":
    main()