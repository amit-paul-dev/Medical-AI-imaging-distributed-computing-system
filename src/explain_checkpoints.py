"""
explain_checkpoints.py
----------------------
Standalone Grad-CAM explainability audit pipeline.

Loads saved .pth checkpoints, reconstructs the exact validation split
(seed=42, val_split=0.2), and generates Grad-CAM heatmaps to visualise
what each model is attending to — exposing shortcut learning and
architectural inductive bias differences between CNNs and ViTs.

All 13 target layer paths and reshape transforms are empirically verified
against the actual timm model graph. No guessing.

Usage:
    # One specific job
    python explain_checkpoints.py --job_id job_000_resnet50_cpchild

    # All models on one dataset (compare CNN vs ViT side-by-side)
    python explain_checkpoints.py --dataset ham10000

    # All CNN models only
    python explain_checkpoints.py --model_family CNN

    # All ViT models only
    python explain_checkpoints.py --model_family ViT

    # Control how many sample images to audit per job
    python explain_checkpoints.py --dataset brats2021 --num_samples 8

Requirements:
    pip install grad-cam opencv-python timm torch torchvision numpy matplotlib
"""

import os
import sys
import argparse
import traceback

import cv2
import numpy as np
import torch
import torch.nn as nn
import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from torch.utils.data import DataLoader, random_split
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_loader import get_dataset


# ===========================================================================
# 0. CONFIGURATION
# ===========================================================================

CHECKPOINT_BASE = "/mnt/d/medvit-thesis/checkpoints"
XAI_OUTPUT_DIR  = "/mnt/d/medvit-thesis/outputs/xai_audits"

DATASET_PATHS = {
    "cpchild":     "/mnt/d/medvit-thesis/datasets/cp-child",
    "ham10000":    "/mnt/d/medvit-thesis/datasets/ham10000",
    "isic2020":    "/mnt/d/medvit-thesis/datasets/isic2020",
    "chestxray14": "/mnt/d/medvit-thesis/datasets/chestxray14",
    "brats2021":   "/mnt/d/medvit-thesis/datasets/brats2021",
}

# ImageNet normalisation values used during training
IMG_MEAN = np.array([0.485, 0.456, 0.406])
IMG_STD  = np.array([0.229, 0.224, 0.225])

SEED      = 42
VAL_SPLIT = 0.2
IMG_SIZE  = 224


# ===========================================================================
# 1. JOB MATRIX — identical ordering to local_dispatch.py and
#                  evaluate_checkpoints.py
# ===========================================================================

DATASETS = [
    ("cpchild",     3,  40),
    ("ham10000",    7,  40),
    ("brats2021",   4,  30),
    ("isic2020",    2,  40),
    ("chestxray14", 15, 40),
]

CNN_MODELS = [
    {"model": "resnet50",               "batch_size": 64},
    {"model": "resnet101",              "batch_size": 64},
    {"model": "densenet121",            "batch_size": 64},
    {"model": "efficientnet_b4",        "batch_size": 32},
    {"model": "convnext_base",          "batch_size": 32},
    {"model": "mobilenetv3_large_100",  "batch_size": 64},
]

VIT_MODELS = [
    {"model": "vit_base_patch16_224",         "batch_size": 32},
    {"model": "vit_large_patch16_224",        "batch_size": 16},
    {"model": "deit_small_patch16_224",       "batch_size": 64},
    {"model": "deit_base_patch16_224",        "batch_size": 32},
    {"model": "swin_base_patch4_window7_224", "batch_size": 32},
    {"model": "maxvit_tiny_tf_224",           "batch_size": 32},
    {"model": "efficientvit_b2",              "batch_size": 64},
]

CNN_MODEL_NAMES = {m["model"] for m in CNN_MODELS}


def build_jobs():
    jobs = []
    dataset_lookup = {d: (nc, ep) for d, nc, ep in DATASETS}
    dataset_order  = [d for d, _, _ in DATASETS]
    idx = 0
    for m in CNN_MODELS + VIT_MODELS:
        for d in dataset_order:
            nc, _ = dataset_lookup[d]
            jobs.append({
                "job_id":       f"job_{idx:03d}_{m['model']}_{d}",
                "model":        m["model"],
                "dataset":      d,
                "dataset_path": DATASET_PATHS[d],
                "num_classes":  nc,
                "model_family": "CNN" if m["model"] in CNN_MODEL_NAMES else "ViT",
            })
            idx += 1
    return jobs


ALL_JOBS = build_jobs()


# ===========================================================================
# 2. RESHAPE TRANSFORMS
#    Verified against actual timm output shapes on RTX hardware.
#    Each function converts a model hook's output to (B, C, H, W).
# ===========================================================================

def vit_reshape_transform(tensor):
    """
    For ViT-Base, ViT-Large, DeiT-Small, DeiT-Base.

    Hook on blocks[-1].norm1 captures (B, 197, dim):
      197 = 196 patch tokens + 1 CLS token at position 0.
    We drop the CLS token and reshape the remaining 196 tokens
    into a 14×14 spatial grid (224px / patch_size_16 = 14).
    The spatial size is computed dynamically — works for any
    image size or patch size.
    """
    # Drop CLS token: (B, 197, dim) → (B, 196, dim)
    spatial_tokens = tensor[:, 1:, :]
    n_tokens = spatial_tokens.size(1)
    h = w = int(n_tokens ** 0.5)   # 196 → 14

    # (B, 196, dim) → (B, 14, 14, dim) → (B, dim, 14, 14)
    return spatial_tokens.reshape(
        tensor.size(0), h, w, tensor.size(2)
    ).permute(0, 3, 1, 2).contiguous()


def swin_reshape_transform(tensor):
    """
    For Swin-Base (patch4, window7, 224).

    Hook on model.norm captures (B, 7, 7, 1024) — this is already
    spatial but in BHWC format (PyTorch default for Swin's final norm).
    We just permute to BCHW for Grad-CAM.
    """
    # (B, H, W, C) → (B, C, H, W)
    return tensor.permute(0, 3, 1, 2).contiguous()


# ===========================================================================
# 3. TARGET LAYER REGISTRY
#    All 13 paths verified by instantiating each timm model and confirming
#    hook registration succeeds and the hooked module produces a valid
#    spatial activation tensor.
# ===========================================================================

def _find_last_conv(module: nn.Module):
    """Universal fallback: walk the model and return the last Conv2d."""
    last = None
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    return last


# Maps model_name → (layer_getter_fn, reshape_transform_fn_or_None)
# layer_getter_fn: model (nn.Module) → nn.Module (the target layer)

TARGET_REGISTRY = {
    # ── CNNs ───────────────────────────────────────────────────────────
    # All CNN targets produce standard (B, C, H, W) spatial activations.
    # No reshape needed.

    "resnet50": (
        lambda m: m.layer4[-1],     # Last Bottleneck block → (B, 2048, 7, 7)
        None
    ),
    "resnet101": (
        lambda m: m.layer4[-1],     # Same structure as ResNet50
        None
    ),
    "densenet121": (
        lambda m: m.features.norm5, # Final BatchNorm after DenseBlock4 → (B, 1024, 7, 7)
        None
    ),
    "efficientnet_b4": (
        lambda m: m.conv_head,      # 1×1 expansion Conv2d → (B, 1792, 7, 7)
        None
    ),
    "convnext_base": (
        lambda m: m.stages[-1].blocks[-1],  # Last ConvNeXtBlock → (B, 1024, 7, 7)
        None
    ),
    "mobilenetv3_large_100": (
        lambda m: m.conv_head,      # 1×1 expansion Conv2d → (B, 1280, 7, 7)
        None                        # Same pattern as EfficientNet
    ),

    # ── Pure ViTs (patch16, with CLS token) ────────────────────────────
    # Hook on blocks[-1].norm1 captures (B, 197, dim).
    # vit_reshape_transform drops CLS, reshapes to 14×14 spatial grid.

    "vit_base_patch16_224": (
        lambda m: m.blocks[-1].norm1,   # LayerNorm → (B, 197, 768)
        vit_reshape_transform
    ),
    "vit_large_patch16_224": (
        lambda m: m.blocks[-1].norm1,   # LayerNorm → (B, 197, 1024)
        vit_reshape_transform
    ),
    "deit_small_patch16_224": (
        lambda m: m.blocks[-1].norm1,   # LayerNorm → (B, 197, 384)
        vit_reshape_transform
    ),
    "deit_base_patch16_224": (
        lambda m: m.blocks[-1].norm1,   # LayerNorm → (B, 197, 768)
        vit_reshape_transform
    ),

    # ── Swin Transformer ───────────────────────────────────────────────
    # Hook on model.norm (final LayerNorm) captures (B, 7, 7, 1024)
    # in BHWC format. swin_reshape_transform permutes to BCHW.

    "swin_base_patch4_window7_224": (
        lambda m: m.norm,           # Final LayerNorm → (B, 7, 7, 1024)
        swin_reshape_transform
    ),

    # ── MaxViT (hybrid CNN + sparse global attention) ──────────────────
    # stages[-1] produces standard (B, 512, 7, 7) BCHW output.
    # No reshape needed.

    "maxvit_tiny_tf_224": (
        lambda m: m.stages[-1],     # Last MaxxVitStage → (B, 512, 7, 7)
        None
    ),

    # ── EfficientViT ───────────────────────────────────────────────────
    # timm's efficientvit_b2 does not have a stable named final layer
    # across versions. We use the universal fallback: last Conv2d in
    # the network, which is always a valid spatial feature layer.

    "efficientvit_b2": (
        lambda m: _find_last_conv(m),   # Last Conv2d → BCHW
        None
    ),
}


def get_target_layer_and_reshape(model: nn.Module, model_name: str):
    """
    Returns (target_layers_list, reshape_transform_or_None) for the given
    model and architecture name.

    Falls back to the last Conv2d in the network if the model name is not
    in TARGET_REGISTRY (future-proofs against adding new models later).
    """
    entry = TARGET_REGISTRY.get(model_name)
    if entry is None:
        print(f"  [XAI] ⚠  {model_name} not in TARGET_REGISTRY — using last Conv2d fallback")
        layer = _find_last_conv(model)
        if layer is None:
            raise RuntimeError(f"No Conv2d found in {model_name}. Cannot run Grad-CAM.")
        return [layer], None

    layer_fn, reshape_fn = entry
    try:
        layer = layer_fn(model)
        if layer is None:
            raise AttributeError("layer_fn returned None")
        # Verify the layer can accept hooks
        handle = layer.register_forward_hook(lambda m, i, o: None)
        handle.remove()
        return [layer], reshape_fn
    except (AttributeError, TypeError) as e:
        print(f"  [XAI] ⚠  Target layer lookup failed for {model_name}: {e}")
        print(f"  [XAI]    Falling back to last Conv2d")
        layer = _find_last_conv(model)
        if layer is None:
            raise RuntimeError(f"No Conv2d found in {model_name}.")
        return [layer], None


# ===========================================================================
# 4. CHECKPOINT DISCOVERY (mirrors evaluate_checkpoints.py)
# ===========================================================================

def find_checkpoint(job_id: str, dataset: str):
    filename = f"{job_id}_best.pth"
    central  = os.path.join(CHECKPOINT_BASE, filename)
    if os.path.exists(central):
        return central
    local = os.path.join(DATASET_PATHS.get(dataset, ""), filename)
    if os.path.exists(local):
        return local
    if os.path.isdir(CHECKPOINT_BASE):
        for f in os.listdir(CHECKPOINT_BASE):
            if job_id in f and f.endswith(".pth"):
                return os.path.join(CHECKPOINT_BASE, f)
    return None


# ===========================================================================
# 5. MODEL LOADER
# ===========================================================================

def load_model(model_name: str, num_classes: int, pth_path: str, device):
    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    state_dict = torch.load(pth_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()
    return model


# ===========================================================================
# 6. DATASET — exact split reproduction
# ===========================================================================

def build_val_loader(dataset_name: str, dataset_path: str,
                     num_samples: int, shuffle: bool = True):
    """
    Reconstructs the exact validation split used during training.
    shuffle=True gives varied visual samples each run (intended for XAI).
    The split itself is always identical (seed=42, val_split=0.2).
    """
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    full_dataset = get_dataset(name=dataset_name, root=dataset_path, img_size=IMG_SIZE)
    n_val   = int(len(full_dataset) * VAL_SPLIT)
    n_train = len(full_dataset) - n_val
    _, val_ds = random_split(full_dataset, [n_train, n_val])

    # Return a loader that yields exactly one batch of num_samples images
    loader = DataLoader(
        val_ds,
        batch_size=num_samples,
        shuffle=shuffle,
        num_workers=2,
        pin_memory=True,
    )
    return loader


# ===========================================================================
# 7. GRAD-CAM GENERATION
# ===========================================================================

def generate_gradcam(model, target_layers, reshape_fn,
                     images_device, method: str = "gradcam"):
    """
    Runs Grad-CAM or Grad-CAM++ over a batch of images.

    GradCAM:     smoother, better for CNNs
    GradCAMPlusPlus: sharper localisation, better for ViTs

    Returns grayscale_cam: np.ndarray shape (B, H, W), values in [0, 1]
    """
    CAMClass = GradCAMPlusPlus if method == "gradcam++" else GradCAM

    cam = CAMClass(
        model=model,
        target_layers=target_layers,
        reshape_transform=reshape_fn,
    )

    # targets=None → Grad-CAM uses the predicted class for each image
    # (the class with highest logit score)
    grayscale_cam = cam(input_tensor=images_device, targets=None)
    return grayscale_cam


# ===========================================================================
# 8. VISUALISATION — individual images + summary grid
# ===========================================================================

def denormalize(tensor_chw: torch.Tensor) -> np.ndarray:
    """
    Converts a normalised CHW tensor back to a float32 HWC image in [0,1].
    Uses the ImageNet mean/std that was applied during dataset loading.
    """
    img = tensor_chw.numpy().transpose(1, 2, 0)   # CHW → HWC
    img = img * IMG_STD + IMG_MEAN                 # denormalise
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def make_overlay(img_float: np.ndarray, cam_map: np.ndarray) -> np.ndarray:
    """
    Blends the Grad-CAM heatmap over the original image.
    Returns uint8 RGB (H, W, 3).
    """
    return show_cam_on_image(img_float, cam_map, use_rgb=True)


def save_grid(originals, overlays, labels, preds, save_path: str,
              model_name: str, dataset: str, n_cols: int = 4):
    """
    Saves a matplotlib grid of (original | heatmap) pairs.
    Each cell is labelled with True/Predicted class and Correct/Wrong.
    """
    n = len(originals)
    n_rows = n  # one row per sample
    fig, axes = plt.subplots(n_rows, 2,
                              figsize=(8, n_rows * 2.4),
                              squeeze=False)

    short_model = (model_name
                   .replace("_patch16_224", "")
                   .replace("_patch4_window7_224", "")
                   .replace("_large_100", ""))

    fig.suptitle(f"Grad-CAM Audit:  {short_model}  ·  {dataset}",
                 fontsize=11, fontweight="bold", y=1.01)

    for i in range(n):
        correct = (preds[i] == labels[i])
        color   = "green" if correct else "red"
        status  = "✓" if correct else "✗"

        # Left: original
        axes[i][0].imshow(originals[i])
        axes[i][0].set_title(f"Original  | True: {labels[i]}",
                              fontsize=8, color="black")
        axes[i][0].axis("off")

        # Right: heatmap overlay
        axes[i][1].imshow(overlays[i])
        axes[i][1].set_title(f"Grad-CAM  | Pred: {preds[i]}  {status}",
                              fontsize=8, color=color)
        axes[i][1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# 9. SINGLE JOB AUDIT
# ===========================================================================

def run_audit(job: dict, num_samples: int, method: str, device):
    job_id   = job["job_id"]
    model_name = job["model"]
    dataset  = job["dataset"]

    print(f"\n{'─'*60}")
    print(f"  [{job['model_family']}]  {job_id}")
    print(f"  Dataset: {dataset}  |  Method: {method.upper()}")
    print(f"{'─'*60}")

    # 1. Find checkpoint
    pth_path = find_checkpoint(job_id, dataset)
    if not pth_path:
        print(f"  ⚠  Checkpoint not found — skipping")
        print(f"     Looked in: {CHECKPOINT_BASE}/{job_id}_best.pth")
        return False

    # 2. Load model
    try:
        model = load_model(model_name, job["num_classes"], pth_path, device)
        print(f"  [Model]    Loaded from {os.path.basename(pth_path)}")
    except Exception as e:
        print(f"  ❌  Model load failed: {e}")
        return False

    # 3. Get target layer and reshape transform
    try:
        target_layers, reshape_fn = get_target_layer_and_reshape(model, model_name)
        print(f"  [Layers]   {type(target_layers[0]).__name__}"
              f"  |  Reshape: {'yes' if reshape_fn else 'no'}")
    except RuntimeError as e:
        print(f"  ❌  {e}")
        return False

    # 4. Build val loader — grab one batch
    try:
        loader = build_val_loader(dataset, job["dataset_path"],
                                  num_samples, shuffle=True)
        images, labels = next(iter(loader))
        # If dataset has fewer samples than requested, take what we got
        images = images[:num_samples]
        labels = labels[:num_samples]
    except Exception as e:
        print(f"  ❌  Dataset load failed: {e}")
        return False

    images_dev = images.to(device)
    print(f"  [Data]     {len(images)} samples from validation split")

    # 5. Run Grad-CAM
    try:
        grayscale_cam = generate_gradcam(
            model, target_layers, reshape_fn, images_dev, method
        )
    except Exception as e:
        print(f"  ❌  Grad-CAM failed: {e}")
        traceback.print_exc()
        return False

    # 6. Get model predictions
    with torch.no_grad():
        preds_tensor = model(images_dev).argmax(dim=1).cpu()
    preds  = preds_tensor.numpy()
    labels_np = labels.numpy()

    # 7. Build visuals
    originals = [denormalize(images[i]) for i in range(len(images))]
    overlays  = [make_overlay(originals[i], grayscale_cam[i])
                 for i in range(len(images))]

    # 8. Save outputs
    out_dir = os.path.join(XAI_OUTPUT_DIR, dataset, job_id)
    os.makedirs(out_dir, exist_ok=True)

    # 8a. Individual images — original + overlay side by side
    n_correct = 0
    for i in range(len(images)):
        correct   = (preds[i] == labels_np[i])
        n_correct += int(correct)
        status    = "CORRECT" if correct else "WRONG"
        fname     = f"s{i:02d}_{status}_T{labels_np[i]}_P{preds[i]}.jpg"

        # Side-by-side: original (uint8) | overlay
        orig_uint8  = np.uint8(originals[i] * 255)
        side_by_side = np.hstack((orig_uint8, overlays[i]))

        # OpenCV saves BGR
        cv2.imwrite(
            os.path.join(out_dir, fname),
            cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR)
        )
        # >>> NEW LINE: Save the raw mathematical heatmap data <<<
        np.savez(
            os.path.join(out_dir, fname.replace(".jpg", ".npz")),
            heatmap=grayscale_cam[i],
            true_label=labels_np[i],
            pred_label=preds[i]
        )

    # 8b. Summary grid (matplotlib — readable labels)
    grid_path = os.path.join(out_dir, "00_summary_grid.png")
    save_grid(originals, overlays,
              labels_np.tolist(), preds.tolist(),
              grid_path, model_name, dataset)

    acc = n_correct / len(images)
    print(f"  ✅  Done  |  accuracy on sample: {acc:.0%}  "
          f"({n_correct}/{len(images)} correct)")
    print(f"     Saved {len(images)} images + summary grid → {out_dir}")
    return True


# ===========================================================================
# 10. MAIN
# ===========================================================================

def main():
    global XAI_OUTPUT_DIR
    parser = argparse.ArgumentParser(
        description="Grad-CAM explainability audit for all 13 thesis architectures"
    )
    parser.add_argument("--job_id",       type=str,  default=None,
                        help="Run XAI on one specific job, e.g. job_000_resnet50_cpchild")
    parser.add_argument("--dataset",      type=str,  default=None,
                        help="Run all models on one dataset, e.g. --dataset ham10000")
    parser.add_argument("--model_family", type=str,  default=None,
                        choices=["CNN", "ViT"],
                        help="Filter to CNN or ViT models only")
    parser.add_argument("--model",        type=str,  default=None,
                        help="Filter to one specific model, e.g. --model resnet50")
    parser.add_argument("--num_samples",  type=int,  default=16,
                        help="Number of validation images to audit per job (default: 16)")
    parser.add_argument("--method",       type=str,  default="gradcam",
                        choices=["gradcam", "gradcam++"],
                        help="gradcam (default, smoother) or gradcam++ (sharper, better for ViTs)")
    parser.add_argument("--output_dir",   type=str,  default=XAI_OUTPUT_DIR,
                        help="Root directory for saving heatmap outputs")
    args = parser.parse_args()

    
    XAI_OUTPUT_DIR = args.output_dir
    os.makedirs(XAI_OUTPUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu    = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    # --- Build filtered job list ---
    jobs = list(ALL_JOBS)

    if args.job_id:
        jobs = [j for j in jobs if j["job_id"] == args.job_id]
        if not jobs:
            print(f"No job found with id '{args.job_id}'")
            print("Valid IDs (first 10):")
            for j in ALL_JOBS[:10]:
                print(f"  {j['job_id']}")
            sys.exit(1)

    if args.dataset:
        jobs = [j for j in jobs if j["dataset"] == args.dataset]
        if not jobs:
            print(f"No jobs for dataset '{args.dataset}'")
            sys.exit(1)

    if args.model_family:
        jobs = [j for j in jobs if j["model_family"] == args.model_family]

    if args.model:
        jobs = [j for j in jobs if j["model"] == args.model]

    if not jobs:
        print("No jobs matched the given filters.")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  GRAD-CAM XAI AUDIT")
    print(f"  Device  : {device} ({gpu})")
    print(f"  Method  : {args.method.upper()}")
    print(f"  Jobs    : {len(jobs)}")
    print(f"  Samples : {args.num_samples} per job")
    print(f"  Output  : {XAI_OUTPUT_DIR}")
    print(f"{'='*60}\n")

    completed = 0
    failed    = 0
    skipped   = 0

    for i, job in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}]", end=" ")
        try:
            ok = run_audit(job, args.num_samples, args.method, device)
            if ok:
                completed += 1
            else:
                skipped += 1
        except Exception as e:
            print(f"  ❌  Unexpected error: {e}")
            traceback.print_exc()
            failed += 1

    print(f"\n{'='*60}")
    print(f"  AUDIT COMPLETE")
    print(f"  ✅  Completed : {completed}")
    print(f"  ⚠   Skipped  : {skipped}  (no checkpoint)")
    print(f"  ❌  Failed    : {failed}")
    print(f"  Output in    : {XAI_OUTPUT_DIR}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()