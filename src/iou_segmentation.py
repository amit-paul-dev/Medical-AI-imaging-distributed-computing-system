"""
xai_evaluate.py  ·  XAI Faithfulness Evaluation
══════════════════════════════════════════════════════════════════
Computes IoU and Pointing Game accuracy for:
  ① Grad-CAM on CNNs            → expected HIGH (XAI works)
  ② Naive Grad-CAM on ViTs      → expected LOW  (XAI fails)
  ③ Attention Rollout on ViTs   → expected HIGH (XAI works)

This quantifies Thesis Finding #5.

Usage:
  python xai_evaluate.py --dataset ham10000 --model resnet50
  python xai_evaluate.py --dataset ham10000 --all_models
  python xai_evaluate.py --all

Files needed per dataset (everything else already exists):
  ham10000    → Unzip ISIC 2018 Task 1 masks into:
                  datasets/ham10000/masks/ISIC_XXXXXXX_segmentation.png
                  https://challenge.isic-archive.com/data/#2018
  brats2021   → Set BRATS_NIFTI_ROOT to wherever the original .nii.gz
                  volumes are (before your preprocess_brats() ran)
  chestxray14 → BBox_List_2017.csv already ships with NIH download
  cpchild     → masks/ parallel folder (check your dataset structure)
  isic2020    → EXCLUDED (no masks exist for ISIC 2020 challenge)
══════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import os, sys, argparse, warnings
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# 1.  PATHS — adjust these to match your setup
# ══════════════════════════════════════════════════════════════════════════════

CHECKPOINT_BASE = "/mnt/d/medvit-thesis/checkpoints"

DATASET_PATHS = {
    "ham10000":    "/mnt/d/medvit-thesis/datasets/ham10000",
    "brats2021":   "/mnt/d/medvit-thesis/datasets/brats2021",
    "chestxray14": "/mnt/d/medvit-thesis/datasets/chestxray14",
    "cpchild":     "/mnt/d/medvit-thesis/datasets/cp-child",
}

# BraTS only: path to the ORIGINAL .nii.gz volumes (before preprocess_brats ran).
# The preprocessed dataset (images/ + labels.csv) is in DATASET_PATHS["brats2021"].
# The seg files needed for GT masks are in the original NIfTI folders.
BRATS_NIFTI_ROOT = "/mnt/d/medvit-thesis/datasets/brats2021_raw"

# HAM10000: unzip ISIC 2018 Task 1 GT zips here
HAM_MASK_DIR = os.path.join(DATASET_PATHS["ham10000"], "masks")

# ChestXray14: this CSV ships with the NIH dataset — already on disk
CHEST_BBOX_CSV = os.path.join(DATASET_PATHS["chestxray14"], "BBox_List_2017.csv")

# CP-Child: masks should be a parallel folder next to your image subfolders
CPCHILD_MASK_DIR = os.path.join(DATASET_PATHS["cpchild"], "masks")

RESULTS_DIR = "/mnt/d/medvit-thesis/xai_results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 2.  MODEL CATALOGUE — mirrors dataset_loader.py + evaluate_checkpoints.py
# ══════════════════════════════════════════════════════════════════════════════

CNN_MODELS = [
    "resnet50", "resnet101", "densenet121",
    "efficientnet_b4", "convnext_base", "mobilenetv3_large_100",
]
VIT_MODELS = [
    "vit_base_patch16_224", "vit_large_patch16_224",
    "deit_small_patch16_224", "deit_base_patch16_224",
    "swin_base_patch4_window7_224", "maxvit_tiny_tf_224", "efficientvit_b2",
]
ALL_MODELS = CNN_MODELS + VIT_MODELS

_MODELS_ORDER   = [{"model": m} for m in ALL_MODELS]
_DATASETS_ORDER = ["cpchild", "ham10000", "brats2021", "isic2020", "chestxray14"]

# Matches dataset_loader.py NUM_CLASSES fields exactly
DATASET_NUM_CLASSES = {
    "cpchild":     3,   # CPChildDataset.NUM_CLASSES
    "ham10000":    7,   # HAM10000Dataset.NUM_CLASSES
    "brats2021":   4,   # BraTS2021Dataset.NUM_CLASSES
    "isic2020":    2,   # ISIC2020Dataset.NUM_CLASSES
    "chestxray14": 14,  # ChestXray14Dataset.NUM_CLASSES
}

IMG_SIZE = 224
IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  CHECKPOINT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def get_job_id(model_name: str, dataset_key: str) -> str:
    idx = 0
    for m in _MODELS_ORDER:
        for d in _DATASETS_ORDER:
            if m["model"] == model_name and d == dataset_key:
                return f"job_{idx:03d}_{model_name}_{dataset_key}"
            idx += 1
    return ""


def find_checkpoint(job_id: str, dataset_key: str) -> str:
    fname = f"{job_id}_best.pth"
    p = os.path.join(CHECKPOINT_BASE, fname)
    if os.path.exists(p): return p
    q = os.path.join(DATASET_PATHS.get(dataset_key, ""), fname)
    if os.path.exists(q): return q
    if os.path.isdir(CHECKPOINT_BASE):
        for f in os.listdir(CHECKPOINT_BASE):
            if job_id in f and f.endswith(".pth"):
                return os.path.join(CHECKPOINT_BASE, f)
    return ""


def load_model(model_name: str, dataset_key: str,
               device: torch.device) -> Optional[nn.Module]:
    job_id = get_job_id(model_name, dataset_key)
    pth    = find_checkpoint(job_id, dataset_key)
    if not pth:
        print(f"  [SKIP] checkpoint not found: {job_id}")
        return None
    n_cls = DATASET_NUM_CLASSES[dataset_key]
    model = timm.create_model(model_name, pretrained=False, num_classes=n_cls)
    state = torch.load(pth, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


# ══════════════════════════════════════════════════════════════════════════════
# 4.  IMAGE PREPROCESSING  (matches dataset_loader.py validation transform exactly)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess(pil_img: Image.Image) -> torch.Tensor:
    """
    Matches dataset_loader.get_transforms(is_train=False):
      Resize → ToTensor → Normalize (ImageNet stats)
    """
    arr = np.asarray(
        pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    return torch.from_numpy((arr - IMG_MEAN) / IMG_STD).permute(2, 0, 1).unsqueeze(0)


def resize_map(arr: np.ndarray) -> np.ndarray:
    """Bilinear-resize any 2-D float map to IMG_SIZE × IMG_SIZE, no cv2 needed."""
    t = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return F.interpolate(t, (IMG_SIZE, IMG_SIZE), mode="bilinear",
                         align_corners=False).squeeze().numpy()


# ══════════════════════════════════════════════════════════════════════════════
# 5.  IMAGE COLLECTION — reads labels.csv exactly as dataset_loader.py does
# ══════════════════════════════════════════════════════════════════════════════

def collect_images(dataset_key: str, max_images: int = 200) -> list:
    """
    Returns a list of dicts: {'filename', 'image_path', 'label'}
    Mirrors the exact path logic in dataset_loader.py per dataset class:

    MedicalImageDataset (ham10000, chestxray14, brats2021, isic2020):
        images are at root/images/{filename}

    CPChildDataset:
        filename column already includes subdirectory (e.g. Train/Normal/img.jpg)
        images are at root/{filename}  (no images/ prefix)
        Only Test split is used for evaluation
    """
    root     = DATASET_PATHS[dataset_key]
    csv_path = os.path.join(root, "labels.csv")

    if not os.path.exists(csv_path):
        print(f"  [WARN] labels.csv not found: {csv_path}")
        return []

    df = pd.read_csv(csv_path)

    if dataset_key == "cpchild":
        # CPChildDataset: has split column, filename includes subdir path
        if "split" in df.columns:
            df = df[df["split"] == "Test"].reset_index(drop=True)
        df["image_path"] = df["filename"].apply(lambda f: os.path.join(root, f))
    else:
        # MedicalImageDataset: images in root/images/
        df["image_path"] = df["filename"].apply(
            lambda f: os.path.join(root, "images", f)
        )

    # Drop images that don't exist on disk
    exists = df["image_path"].apply(os.path.exists)
    if not exists.all():
        missing = (~exists).sum()
        print(f"  [WARN] {missing} image paths not found on disk, skipping them.")
    df = df[exists].reset_index(drop=True)

    if df.empty:
        print(f"  [WARN] No images found for {dataset_key}")
        return []

    if len(df) > max_images:
        df = df.sample(n=max_images, random_state=42).reset_index(drop=True)

    return df.to_dict("records")


# ══════════════════════════════════════════════════════════════════════════════
# 6.  GROUND TRUTH MASK LOADERS — one per dataset
# ══════════════════════════════════════════════════════════════════════════════

def load_gt_ham10000(row: dict) -> Optional[np.ndarray]:
    """
    HAM10000 masks from ISIC 2018 Task 1.

    Image filename:  ISIC_0024306.jpg         (in labels.csv 'filename' column)
    Mask filename:   ISIC_0024306_segmentation.png  (in HAM_MASK_DIR)

    Download from:  https://challenge.isic-archive.com/data/#2018
    Grab all three zips:
      ISIC2018_Task1_Training_GroundTruth.zip
      ISIC2018_Task1_Validation_GroundTruth.zip
      ISIC2018_Task1_Test_GroundTruth.zip
    Unzip all into: datasets/ham10000/masks/
    """
    stem      = Path(row["filename"]).stem          # ISIC_0024306
    mask_path = os.path.join(HAM_MASK_DIR, f"{stem}_segmentation.png")
    if not os.path.exists(mask_path):
        return None
    return (np.array(Image.open(mask_path).convert("L")) > 127).astype(np.uint8)


def load_gt_brats2021(row: dict) -> Optional[np.ndarray]:
    """
    BraTS 2021 GT mask from the original *_seg.nii.gz files.

    preprocess_brats() in dataset_loader.py saved slices as:
        {patient_id}_z{z:03d}.png   →  e.g. BraTS2021_00001_z077.png

    We parse this filename to recover the patient ID and slice index,
    then load the corresponding slice from the original seg volume.

    BraTS 2021 label values in the seg file:
        1 = necrotic tumour core (NCR)
        2 = peritumoral edema (ED)
        4 = enhancing tumour (ET)   ← note: value 3 is unused
        0 = background

    GT mask = union of all non-zero labels (any tumour tissue).
    Only slices where label != 0 are expected to have a meaningful mask.

    Requires: pip install nibabel
    Set BRATS_NIFTI_ROOT to the folder with original BraTS patient subfolders.
    """
    try:
        import nibabel as nib
    except ImportError:
        print("  [ERROR] pip install nibabel")
        return None

    fname = Path(row["filename"]).stem          # BraTS2021_00001_z077
    parts = fname.rsplit("_z", 1)
    if len(parts) != 2:
        return None

    patient_id = parts[0]                       # BraTS2021_00001
    try:
        z_idx = int(parts[1])                   # 77
    except ValueError:
        return None

    seg_path = os.path.join(
        BRATS_NIFTI_ROOT, patient_id, f"{patient_id}_seg.nii.gz"
    )
    if not os.path.exists(seg_path):
        return None

    try:
        seg_vol = nib.load(seg_path).get_fdata()    # (240, 240, 155)
        seg_2d  = seg_vol[:, :, z_idx]              # (240, 240)
        mask    = (seg_2d > 0).astype(np.uint8)     # any tumour = 1
        return mask if mask.sum() > 0 else None
    except Exception as e:
        print(f"    [WARN] BraTS seg load failed for {patient_id}: {e}")
        return None


# Cache bbox DataFrame — load once, reuse for every image
_chest_bbox_df: Optional[pd.DataFrame] = None

def load_gt_chestxray14(row: dict) -> Optional[np.ndarray]:
    """
    ChestXray14 GT from BBox_List_2017.csv (984 images, 8 disease types).

    Original image resolution: 1024×1024.
    The bounding box is converted to a binary mask at that resolution
    and returned at 1024×1024; resize_map() in compute_iou() brings
    it to IMG_SIZE×IMG_SIZE during metric computation.

    The BBox CSV ships with the NIH download. Column layout:
        Image Index | Finding Label | Bbox [x | Bbox y | Bbox w | Bbox h]
    (Column names vary by Kaggle mirror — we use positional access.)

    Use this for Pointing Game (single point vs box).
    IoU against a bounding box overestimates performance — use with caution.
    """
    global _chest_bbox_df
    if _chest_bbox_df is None:
        if not os.path.exists(CHEST_BBOX_CSV):
            print(f"  [WARN] BBox CSV not found: {CHEST_BBOX_CSV}")
            return None
        _chest_bbox_df = pd.read_csv(CHEST_BBOX_CSV, header=0)

    image_filename = row["filename"]
    # Column 0 = Image Index regardless of header name
    matches = _chest_bbox_df[_chest_bbox_df.iloc[:, 0] == image_filename]
    if matches.empty:
        return None

    mask = np.zeros((1024, 1024), dtype=np.uint8)
    for _, r in matches.iterrows():
        vals = r.values
        x  = int(float(vals[2]))
        y  = int(float(vals[3]))
        w  = int(float(vals[4]))
        h  = int(float(vals[5]))
        x2 = min(x + w, 1024)
        y2 = min(y + h, 1024)
        mask[y:y2, x:x2] = 1

    return mask if mask.sum() > 0 else None


def load_gt_cpchild(row: dict) -> Optional[np.ndarray]:
    """
    CP-Child polyp masks.

    dataset_loader.py CPChildDataset stores filenames as:
        Train/Normal/image.jpg    or    Test/Polyp/frame_001.jpg
    (i.e. filename includes the class subfolder)

    We expect binary mask PNGs in CPCHILD_MASK_DIR with the same stem.
    Try both a flat layout and the mirrored subfolder layout.
    """
    stem = Path(row["filename"]).stem           # e.g. frame_001
    rel  = Path(row["filename"])                # e.g. Test/Polyp/frame_001.jpg

    candidates = [
        # Flat: masks/frame_001.png
        os.path.join(CPCHILD_MASK_DIR, f"{stem}.png"),
        # Mirrored: masks/Test/Polyp/frame_001.png
        os.path.join(CPCHILD_MASK_DIR, str(rel.parent), f"{stem}.png"),
        # Same folder as image, masks subdir
        os.path.join(DATASET_PATHS["cpchild"], str(rel.parent), "masks", f"{stem}.png"),
    ]
    for p in candidates:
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
# 7.  HEATMAP GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def _cnn_target_layer(model: nn.Module, name: str) -> Optional[nn.Module]:
    try:
        if   name.startswith("resnet"):     return model.layer4[-1]
        elif "densenet121" in name:         return model.features.denseblock4
        elif "efficientnet_b4" == name:     return model.blocks[-1]
        elif "convnext_base" == name:       return model.stages[-1].blocks[-1]
        elif "mobilenetv3" in name:         return model.blocks[-2]
    except (AttributeError, IndexError):
        pass
    # Fallback: last Conv2d with spatial kernel
    last = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.kernel_size[0] > 1:
            last = m
    return last


def gradcam_cnn(model: nn.Module, tensor: torch.Tensor,
                device: torch.device, model_name: str) -> Optional[np.ndarray]:
    """Standard Grad-CAM on a CNN. Returns (224, 224) heatmap [0, 1]."""
    layer = _cnn_target_layer(model, model_name)
    if layer is None:
        return None

    acts_h, grds_h = [None], [None]

    def _fwd(m, inp, out):
        acts_h[0] = (out[0] if isinstance(out, tuple) else out).detach()
    def _bwd(m, gi, go):
        grds_h[0] = go[0].detach()

    h1 = layer.register_forward_hook(_fwd)
    h2 = layer.register_full_backward_hook(_bwd)

    logits = model(tensor.to(device))
    model.zero_grad()
    logits[0, int(logits.argmax(1))].backward()
    h1.remove(); h2.remove()

    A, G = acts_h[0], grds_h[0]
    if A is None or G is None or A.ndim < 4 or G.ndim < 4:
        return None

    w   = G.mean(dim=[2, 3], keepdim=True)
    cam = torch.relu((A * w).sum(1)).squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return resize_map(cam)


def gradcam_vit_naive(model: nn.Module, tensor: torch.Tensor,
                      device: torch.device) -> Optional[np.ndarray]:
    """
    Naive Grad-CAM on ViT patch tokens.
    Hooks the last transformer block, treats N patch tokens as √N×√N grid.
    Expected to score POORLY — this is the "silent failure" result.
    """
    if not hasattr(model, "blocks"):
        return None

    acts_h, grds_h = [None], [None]

    def _fwd(m, inp, out):
        acts_h[0] = (out[0] if isinstance(out, tuple) else out).detach()
    def _bwd(m, gi, go):
        grds_h[0] = go[0].detach()

    h1 = model.blocks[-1].register_forward_hook(_fwd)
    h2 = model.blocks[-1].register_full_backward_hook(_bwd)

    logits = model(tensor.to(device))
    model.zero_grad()
    logits[0, int(logits.argmax(1))].backward()
    h1.remove(); h2.remove()

    A, G = acts_h[0], grds_h[0]
    if A is None or G is None or A.ndim != 3:
        return None

    A = A[0, 1:, :].cpu()
    G = G[0, 1:, :].cpu()
    cam = torch.relu((A * G.mean(-1).unsqueeze(-1)).sum(-1)).numpy()

    n = cam.shape[0]; side = int(n ** 0.5)
    if side * side != n:
        return None

    cam = cam.reshape(side, side)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return resize_map(cam)


def attention_rollout(model: nn.Module, tensor: torch.Tensor,
                      device: torch.device) -> Optional[np.ndarray]:
    """
    Attention Rollout for global-attention ViT / DeiT.
    Expected to score HIGH — the correct XAI method for these architectures.
    Not applicable to Swin / MaxViT / EfficientViT (window attention).
    """
    if not hasattr(model, "blocks"):
        return None

    orig_fused = {}
    for nm, m in model.named_modules():
        if hasattr(m, "fused_attn"):
            orig_fused[nm] = m.fused_attn
            m.fused_attn = False

    maps, hooks = [], []
    for block in model.blocks:
        if hasattr(block, "attn") and hasattr(block.attn, "attn_drop"):
            def _make():
                def _h(m, inp, out):
                    maps.append(inp[0].detach().cpu())
                return _h
            hooks.append(block.attn.attn_drop.register_forward_hook(_make()))

    with torch.no_grad():
        model(tensor.to(device))

    for h in hooks: h.remove()
    for nm, m in model.named_modules():
        if nm in orig_fused: m.fused_attn = orig_fused[nm]

    if not maps:
        return None

    result = None
    for A in maps:
        A = A[0].mean(0)
        A = A + torch.eye(A.shape[0])
        A = A / A.sum(dim=-1, keepdim=True)
        result = A if result is None else A @ result

    cls = result[0, 1:].numpy()
    n = cls.shape[0]; side = int(n ** 0.5)
    if side * side != n:
        return None

    cls = cls.reshape(side, side)
    cls = (cls - cls.min()) / (cls.max() - cls.min() + 1e-8)
    return resize_map(cls)


# ══════════════════════════════════════════════════════════════════════════════
# 8.  METRICS
# ══════════════════════════════════════════════════════════════════════════════

def compute_iou(heatmap: np.ndarray, gt_mask: np.ndarray,
                threshold_pct: float = 50.0) -> float:
    """
    IoU between binarised heatmap and GT mask.

    threshold_pct: pixels at or above this percentile of the heatmap are set
    to 1 (predicted foreground). 50 = top half of activations. The metric is
    somewhat sensitive to this; run with 30, 50, 70 to show robustness.

    GT mask is resized to IMG_SIZE×IMG_SIZE before comparison.
    """
    thresh = np.percentile(heatmap, threshold_pct)
    pred   = (heatmap >= thresh).astype(bool)

    if gt_mask.shape != (IMG_SIZE, IMG_SIZE):
        gt_pil = Image.fromarray((gt_mask > 0).astype(np.uint8) * 255)
        gt_arr = np.array(gt_pil.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST))
        gt     = gt_arr > 127
    else:
        gt = (gt_mask > 0).astype(bool)

    inter = (pred & gt).sum()
    union = (pred | gt).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def compute_pointing_game(heatmap: np.ndarray, gt_mask: np.ndarray) -> bool:
    """
    True if argmax of heatmap falls inside the GT mask.
    Threshold-free — single pixel check at peak activation.
    Most interpretable metric for clinical localization.
    """
    peak = np.unravel_index(np.argmax(heatmap), heatmap.shape)

    if gt_mask.shape != (IMG_SIZE, IMG_SIZE):
        gt_pil = Image.fromarray((gt_mask > 0).astype(np.uint8) * 255)
        gt_arr = np.array(gt_pil.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST))
        gt     = gt_arr > 127
    else:
        gt = (gt_mask > 0).astype(bool)

    return bool(gt[peak])


# ══════════════════════════════════════════════════════════════════════════════
# 9.  EVALUATION LOOP
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(model_name: str, dataset_key: str, device: torch.device,
             max_images: int = 200, iou_thresh: float = 50.0) -> pd.DataFrame:

    print(f"\n  {model_name}  ×  {dataset_key}")

    model = load_model(model_name, dataset_key, device)
    if model is None:
        return pd.DataFrame()

    gt_loader = GT_LOADERS.get(dataset_key)
    if gt_loader is None:
        print(f"  [SKIP] No GT loader for {dataset_key}")
        return pd.DataFrame()

    rows_meta  = collect_images(dataset_key, max_images)
    is_cnn     = model_name in CNN_MODELS
    is_global  = model_name.startswith(("vit_", "deit_"))

    records = []
    n_no_mask = 0

    for row in rows_meta:
        gt_mask = gt_loader(row)
        if gt_mask is None:
            n_no_mask += 1
            continue

        try:
            tensor = preprocess(Image.open(row["image_path"]))
        except Exception as e:
            print(f"    [WARN] image load failed: {row['image_path']} — {e}")
            continue

        base = {
            "image":   row["filename"],
            "model":   model_name,
            "dataset": dataset_key,
            "label":   row.get("label", -1),
        }

        if is_cnn:
            hmap = gradcam_cnn(model, tensor, device, model_name)
            if hmap is not None:
                records.append({**base,
                    "xai_method":    "GradCAM",
                    "iou":           compute_iou(hmap, gt_mask, iou_thresh),
                    "pointing_game": int(compute_pointing_game(hmap, gt_mask)),
                })

        else:
            # a) Naive Grad-CAM (the "failure" condition)
            hmap_naive = gradcam_vit_naive(model, tensor, device)
            if hmap_naive is not None:
                records.append({**base,
                    "xai_method":    "GradCAM_naive",
                    "iou":           compute_iou(hmap_naive, gt_mask, iou_thresh),
                    "pointing_game": int(compute_pointing_game(hmap_naive, gt_mask)),
                })

            # b) Attention Rollout (global ViT/DeiT only)
            if is_global:
                hmap_ar = attention_rollout(model, tensor, device)
                if hmap_ar is not None:
                    records.append({**base,
                        "xai_method":    "AttentionRollout",
                        "iou":           compute_iou(hmap_ar, gt_mask, iou_thresh),
                        "pointing_game": int(compute_pointing_game(hmap_ar, gt_mask)),
                    })

    df = pd.DataFrame(records)
    if n_no_mask > 0:
        print(f"    {n_no_mask}/{len(rows_meta)} images had no GT mask (skipped)")
    if not df.empty:
        summary = df.groupby("xai_method")[["iou", "pointing_game"]].mean().round(3)
        print(summary.to_string())
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 10.  SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(df_all: pd.DataFrame) -> None:
    if df_all.empty:
        print("No results.")
        return

    print("\n" + "="*70)
    print("XAI FAITHFULNESS — IoU and Pointing Game Accuracy")
    print("GradCAM = CNN Grad-CAM | GradCAM_naive = ViT naive | AttentionRollout = ViT proper")
    print("="*70)

    per_dataset = (
        df_all
        .groupby(["dataset", "xai_method"])[["iou", "pointing_game"]]
        .agg(mean=("mean"), std=("std"), n=("count"))
        .round(3)
    )
    print(per_dataset.to_string())

    print("\n--- Grand mean across all datasets ---")
    grand = df_all.groupby("xai_method")[["iou", "pointing_game"]].mean().round(3)
    grand["n"] = df_all.groupby("xai_method").size()
    print(grand.to_string())
    print("="*70)


# ══════════════════════════════════════════════════════════════════════════════
# 11.  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

DATASETS_WITH_MASKS = ["ham10000", "brats2021", "chestxray14", "cpchild"]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",    default="ham10000",
                   choices=list(DATASET_PATHS.keys()))
    p.add_argument("--model",      default="resnet50",
                   help="Single model (ignored if --all_models or --all)")
    p.add_argument("--all_models", action="store_true",
                   help="All 13 models on --dataset")
    p.add_argument("--all",        action="store_true",
                   help="All 13 models × all 4 datasets with masks")
    p.add_argument("--max_images", type=int, default=200,
                   help="Images per dataset (200 is enough for stable means)")
    p.add_argument("--iou_thresh", type=float, default=50.0,
                   help="Heatmap percentile threshold for IoU binarisation")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.all:
        jobs = [(m, d) for d in DATASETS_WITH_MASKS for m in ALL_MODELS]
    elif args.all_models:
        jobs = [(m, args.dataset) for m in ALL_MODELS]
    else:
        jobs = [(args.model, args.dataset)]

    all_dfs = []
    for model_name, dataset_key in jobs:
        df = evaluate(model_name, dataset_key, device,
                      args.max_images, args.iou_thresh)
        if not df.empty:
            all_dfs.append(df)

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        out    = os.path.join(RESULTS_DIR, "xai_evaluation_results.csv")
        df_all.to_csv(out, index=False)
        print(f"\nSaved: {out}")
        print_summary(df_all)
    else:
        print("\nNo results. Check checkpoint paths and mask directories.")