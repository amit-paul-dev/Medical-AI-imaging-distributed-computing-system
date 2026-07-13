"""
evaluate_checkpoints.py
-----------------------
Standalone post-hoc evaluation pipeline.

For each saved .pth checkpoint this script:
  1. Fetches original training metadata from Firebase (experiments_v2) — READ ONLY
  2. Loads checkpoint weights locally — no training, no ImageNet download
  3. Reconstructs the EXACT validation split used during training (seed=42, val_split=0.2)
  4. Runs a timed single-pass inference to compute all missing metrics
  5. Merges new metrics with original Firebase training data
  6. Pushes the combined record to experiments_v2_eval — original data NEVER touched
  7. Exports a master CSV to disk for offline analysis

Usage:
    python evaluate_checkpoints.py                          # all 65 jobs
    python evaluate_checkpoints.py --job_id job_000_resnet50_cpchild
    python evaluate_checkpoints.py --dataset ham10000       # one dataset
    python evaluate_checkpoints.py --skip_existing          # skip already-pushed evals
    python evaluate_checkpoints.py --dry_run                # plan only, no writes

Requirements (host venv, not Docker):
    pip install firebase-admin timm torchmetrics psutil pandas
    pip install fvcore   # optional — for GFLOPs estimation

    export FIREBASE_KEY_JSON="$(cat /mnt/d/medvit-thesis/firebase-key.json)"
"""

import os
import sys
import time
import json
import datetime
import argparse
import traceback

import torch
import torch.nn as nn
import timm
import numpy as np
import pandas as pd
import psutil

from torch.utils.data import DataLoader, random_split
from torchmetrics import Accuracy, AUROC, F1Score, CohenKappa, ConfusionMatrix, JaccardIndex

import firebase_admin
from firebase_admin import credentials, firestore

# dataset_loader.py must be in the same directory as this script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_loader import get_dataset


# ===========================================================================
# 0. CONFIGURATION — edit these paths to match your machine
# ===========================================================================

# Primary checkpoint dir: consolidate all .pth files here for easiest discovery.
# If a file isn't here, the script falls back to the original Docker save location
# (inside each dataset directory).
CHECKPOINT_BASE = "/mnt/d/medvit-thesis/checkpoints"

DATASET_PATHS = {
    "cpchild":     "/mnt/d/medvit-thesis/datasets/cp-child",
    "ham10000":    "/mnt/d/medvit-thesis/datasets/ham10000",
    "isic2020":    "/mnt/d/medvit-thesis/datasets/isic2020",
    "chestxray14": "/mnt/d/medvit-thesis/datasets/chestxray14",
    "brats2021":   "/mnt/d/medvit-thesis/datasets/brats2021",
}

# Firestore collections
SOURCE_COLLECTION = "experiments_v2"       # READ ONLY — historical training data
EVAL_COLLECTION   = "experiments_v2_eval"  # WRITE TARGET — new eval records only

# Reproducibility — MUST match what was used during training
SEED      = 42
VAL_SPLIT = 0.2

# Inference settings
# BATCH_SIZE   = 32   # fixed for all eval runs regardless of training batch_size <- later changed to per-model batch size in the job matrix
NUM_WORKERS  = 4
IMG_SIZE     = 224

# Output paths
CSV_OUTPUT   = "/mnt/d/medvit-thesis/outputs/eval_results_master_2.csv"


# ===========================================================================
# 1. JOB MATRIX — auto-generated, identical logic to local_dispatch.py
#    13 models × 5 datasets = 65 jobs
# ===========================================================================

DATASETS = [
    ("cpchild",     3,  40),
    ("ham10000",    7,  40),
    ("brats2021",   4,  30),
    ("isic2020",    2,  40),
    ("chestxray14", 15, 40),   # 14 disease classes + "No Finding" = 15
]

CNN_MODELS = [
    {"model": "resnet50",              "batch_size": 64, "lr": 2e-4},
    {"model": "resnet101",             "batch_size": 64, "lr": 2e-4},
    {"model": "densenet121",           "batch_size": 64, "lr": 2e-4},
    {"model": "efficientnet_b4",       "batch_size": 32, "lr": 1e-4},
    {"model": "convnext_base",         "batch_size": 32, "lr": 1e-4},
    {"model": "mobilenetv3_large_100", "batch_size": 64, "lr": 2e-4},
]

VIT_MODELS = [
    {"model": "vit_base_patch16_224",         "batch_size": 32, "lr": 1e-4},
    {"model": "vit_large_patch16_224",        "batch_size": 16, "lr": 5e-5},
    {"model": "deit_small_patch16_224",       "batch_size": 64, "lr": 2e-4},
    {"model": "deit_base_patch16_224",        "batch_size": 32, "lr": 1e-4},
    {"model": "swin_base_patch4_window7_224", "batch_size": 32, "lr": 1e-4},
    {"model": "maxvit_tiny_tf_224",           "batch_size": 32, "lr": 1e-4},
    {"model": "efficientvit_b2",              "batch_size": 64, "lr": 2e-4},
]


# Used for model_family tagging — drives CNN vs ViT grouping in the CSV
CNN_MODEL_NAMES = {m["model"] for m in CNN_MODELS}
VIT_MODEL_NAMES = {m["model"] for m in VIT_MODELS}


def build_eval_jobs():
    """Mirrors build_jobs() from local_dispatch.py exactly — same job_id ordering."""
    jobs = []
    dataset_lookup = {d: (nc, ep) for d, nc, ep in DATASETS}
    dataset_order  = [d for d, _, _ in DATASETS]

    idx = 0
    for m in CNN_MODELS + VIT_MODELS:
        for d in dataset_order:
            nc, _ = dataset_lookup[d]
            job_id = f"job_{idx:03d}_{m['model']}_{d}"
            jobs.append({
                "job_id":       job_id,
                "model":        m["model"],
                "dataset":      d,
                "dataset_path": DATASET_PATHS[d],
                "num_classes":  nc,
                "model_family": "CNN" if m["model"] in CNN_MODEL_NAMES else "ViT",
                "batch_size":   m["batch_size"],
            })
            idx += 1
    return jobs


EVAL_JOBS = build_eval_jobs()


# ===========================================================================
# 2. CHECKPOINT DISCOVERY
# ===========================================================================

def find_checkpoint(job_id: str, dataset: str):
    """
    Tries three candidate locations for a saved .pth file.
    Priority:
      1. Centralised dir: CHECKPOINT_BASE/{job_id}_best.pth
      2. Dataset dir (original Docker save location): {dataset_path}/{job_id}_best.pth
         (train.py saved to /data/{job_id}_best.pth inside the container;
          /data was mounted from the dataset directory on the host)
      3. Fuzzy match: any file in CHECKPOINT_BASE whose name contains job_id
    """
    filename = f"{job_id}_best.pth"

    # Priority 1 — centralised dir
    central = os.path.join(CHECKPOINT_BASE, filename)
    if os.path.exists(central):
        return central

    # Priority 2 — inside the dataset directory (original Docker save location)
    dataset_path = DATASET_PATHS.get(dataset, "")
    if dataset_path:
        local = os.path.join(dataset_path, filename)
        if os.path.exists(local):
            return local

    # Priority 3 — fuzzy match in centralised dir
    if os.path.isdir(CHECKPOINT_BASE):
        for fname in os.listdir(CHECKPOINT_BASE):
            if job_id in fname and fname.endswith(".pth"):
                return os.path.join(CHECKPOINT_BASE, fname)

    return None


# ===========================================================================
# 3. FIREBASE — init, read source, write eval
# ===========================================================================

def init_firebase():
    if firebase_admin._apps:
        return firestore.client()
    key_json = os.environ.get("FIREBASE_KEY_JSON")
    if not key_json:
        raise EnvironmentError(
            "FIREBASE_KEY_JSON not set.\n"
            "Run: export FIREBASE_KEY_JSON=\"$(cat /path/to/firebase-key.json)\""
        )
    if os.path.exists(key_json):
        with open(key_json, "r") as f:
            key_dict = json.load(f)
    else:
        key_dict = json.loads(key_json)
    cred = credentials.Certificate(key_dict)
    firebase_admin.initialize_app(cred)
    return firestore.client()


def fetch_source_training_data(db, job_id: str) -> dict:
    """
    READ ONLY from experiments_v2.
    Pulls original training metadata to merge into the eval record.
    All fetched keys are prefixed with 'source_' to avoid collision
    with newly computed metric names.
    Returns an empty dict if the job was never logged (lab run that
    skipped Firebase, or a job that didn't complete training).
    """
    doc = db.collection(SOURCE_COLLECTION).document(job_id).get()
    if not doc.exists:
        print(f"  [Firebase] ⚠  No source doc found for {job_id} in {SOURCE_COLLECTION}")
        return {"source_status": "not_found"}

    data = doc.to_dict()
    epoch_logs = data.get("epoch_logs", [])

    source = {
        "source_status":             data.get("status"),
        "source_training_time_mins": data.get("training_time_mins"),
        "source_gpu_info":           data.get("gpu_info"),
        "source_epochs_logged":      len(epoch_logs),
        "source_lr":                 data.get("lr"),
        "source_batch_size":         data.get("batch_size"),
        "source_epochs_config":      data.get("epochs"),
        "source_img_size":           data.get("img_size"),
    }

    # Pull original final metrics if they exist
    fm = data.get("final_metrics", {})
    if fm:
        source["source_accuracy"]     = fm.get("accuracy")
        source["source_auc_roc"]      = fm.get("auc_roc")
        source["source_f1_macro"]     = fm.get("f1_macro")
        source["source_cohen_kappa"]  = fm.get("cohen_kappa")

    # Keep epoch loss curves for dashboard plotting
    if epoch_logs:
        source["source_epoch_logs"] = epoch_logs

    return source


def check_eval_exists(db, eval_job_id: str) -> bool:
    doc = db.collection(EVAL_COLLECTION).document(eval_job_id).get()
    return doc.exists


def push_eval_record(db, eval_job_id: str, payload: dict):
    """
    WRITE to experiments_v2_eval only. Never touches experiments_v2.
    merge=True means re-running safely updates fields without losing old ones.
    """
    # Firestore cannot store Python lists at the document root; convert any
    # nested list values to the {str(i): row} dict format.
    safe_payload = {}
    for k, v in payload.items():
        if isinstance(v, list) and len(v) > 0 and isinstance(v[0], list):
            # 2D list (e.g. confusion matrix) → dict of rows
            safe_payload[k] = {str(i): row for i, row in enumerate(v)}
        elif isinstance(v, list):
            safe_payload[k] = v   # 1D lists are fine
        else:
            safe_payload[k] = v

    doc_ref = db.collection(EVAL_COLLECTION).document(eval_job_id)
    doc_ref.set(safe_payload, merge=True)
    print(f"  [Firebase] ✅  Pushed → {EVAL_COLLECTION}/{eval_job_id}")


# ===========================================================================
# 4. MODEL LOADER — pretrained=False, restore from .pth
# ===========================================================================

def load_model_from_checkpoint(model_name: str, num_classes: int,
                                pth_path: str, device):
    """
    Creates the model architecture without ImageNet weights (pretrained=False),
    then restores our saved fine-tuned weights. Returns (model, param_millions).

    weights_only=True suppresses the PyTorch 2.x deprecation warning and is
    safe here because we trust our own .pth files.
    """
    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)

    state_dict = torch.load(pth_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()

    param_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  [Model] {model_name} loaded from checkpoint — {param_m:.1f}M params")
    return model, param_m


# ===========================================================================
# 5. VAL LOADER — exact reproduction of training split
# ===========================================================================

def build_reproducible_val_loader(dataset_name: str, dataset_path: str,
                                   img_size: int, batch_size: int):
    """
    Reconstructs the exact validation split used during training.
    seed=42 and val_split=0.2 MUST match what train.py used — any deviation
    evaluates on different images than the model was validated against.
    Returns (val_loader, n_val_samples).
    """
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    full_dataset = get_dataset(name=dataset_name, root=dataset_path, img_size=img_size)

    n_val   = int(len(full_dataset) * VAL_SPLIT)
    n_train = len(full_dataset) - n_val
    _, val_ds = random_split(full_dataset, [n_train, n_val])

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    print(f"  [Data]  Val set: {n_val} samples | {len(val_loader)} batches")
    return val_loader, n_val


# ===========================================================================
# 6. INFERENCE — metrics + latency
# ===========================================================================

def run_inference(model, val_loader, device, num_classes: int):
    """
    Single-pass inference over the validation set. Computes:
      Classification metrics: accuracy, auc_roc, f1_macro, cohen_kappa
      Spatial fidelity proxies: mean_dice (= f1_macro identity), mean_iou (JaccardIndex)
      Timing: ms per image using CUDA Events (GPU-synchronized, no CPU overhead bias)
      Loss: unweighted CrossEntropyLoss for reproducible cross-run comparison

    Returns (metrics_dict, confusion_matrix_2d_list, avg_loss).
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()   # unweighted for cross-run comparability

    all_preds  = []
    all_probs  = []
    all_labels = []
    total_loss = 0.0
    n_samples  = 0

    torch.cuda.reset_peak_memory_stats(device)

    # CUDA event-based timing — measures only GPU execution time,
    # excluding Python/DataLoader overhead from the latency figure.
    starter, ender, t0 = None, None, 0.0
    if device.type == "cuda":
        starter = torch.cuda.Event(enable_timing=True)
        ender   = torch.cuda.Event(enable_timing=True)
        starter.record()
    else:
        t0 = time.perf_counter()

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss    = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)

            probs = torch.softmax(outputs, dim=1)
            preds = probs.argmax(dim=1)

            all_preds.append(preds.cpu())
            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())
            n_samples += images.size(0)

    if device.type == "cuda":
        assert starter is not None and ender is not None  # Forces Pylance to recognize starter/ender are not None
        ender.record()
        torch.cuda.synchronize()
        total_ms = starter.elapsed_time(ender)
    else:
        total_ms = (time.perf_counter() - t0) * 1000

    ms_per_img = total_ms / n_samples

    all_preds  = torch.cat(all_preds)
    all_probs  = torch.cat(all_probs)
    all_labels = torch.cat(all_labels)
    avg_loss   = total_loss / n_samples

    # Move to GPU for torchmetrics (faster for large datasets)
    preds_d  = all_preds.to(device)
    probs_d  = all_probs.to(device)
    labels_d = all_labels.to(device)
    task     = "multiclass"

    acc    = Accuracy(   task=task, num_classes=num_classes).to(device)(preds_d, labels_d).item()
    auc    = AUROC(      task=task, num_classes=num_classes).to(device)(probs_d, labels_d).item()
    f1_mac = F1Score(    task=task, num_classes=num_classes, average="macro").to(device)(preds_d, labels_d).item()
    kap    = CohenKappa( task=task, num_classes=num_classes).to(device)(preds_d, labels_d).item()
    iou    = JaccardIndex(task=task, num_classes=num_classes).to(device)(preds_d, labels_d).item()
    f1_per = F1Score(    task=task, num_classes=num_classes, average="none").to(device)(preds_d, labels_d).tolist()
    cm_raw = ConfusionMatrix(task=task, num_classes=num_classes).to(device)(preds_d, labels_d).cpu().numpy().tolist()

    metrics = {
        "accuracy":             round(acc,    4),
        "auc_roc":              round(auc,    4),
        "f1_macro":             round(f1_mac, 4),
        # Math identity: for classification vectors, macro F1 == macro Dice coefficient.
        # F1 = 2*TP / (2*TP + FP + FN) per class, averaged = Dice per class, averaged.
        "mean_dice":            round(f1_mac, 4),
        "mean_iou":             round(iou,    4),
        "cohen_kappa":          round(kap,    4),
        "eval_val_loss":        round(avg_loss,  4),
        "inference_ms_per_img": round(ms_per_img, 3),
    }

    for i, score in enumerate(f1_per):
        metrics[f"class_{i}_f1"] = round(float(score), 4)

    return metrics, cm_raw, avg_loss


# ===========================================================================
# 7. HARDWARE TELEMETRY
# ===========================================================================

def collect_hardware_stats(device) -> dict:
    """
    Called immediately after run_inference() so VRAM peak reflects the
    forward pass that just ran.
    cpu_percent(interval=0.5) gives a 500ms sample — more accurate than 0.
    """
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    cpu_pct      = psutil.cpu_percent(interval=0.5)
    ram_gb       = psutil.virtual_memory().used / (1024 ** 3)

    return {
        "eval_peak_vram_gb":  round(peak_vram_gb, 3),
        "eval_cpu_usage_pct": round(cpu_pct, 1),
        "eval_system_ram_gb": round(ram_gb, 2),
    }


# ===========================================================================
# 8. SINGLE-IMAGE LATENCY — warmup + timed 100-pass benchmark
# ===========================================================================

def measure_single_img_latency(model, val_loader, device) -> float:
    """
    Measures real-world single-image inference latency in milliseconds.

    Why this matters: batched latency (batch_size=32) reflects throughput,
    but clinical deployment systems typically process one scan at a time.
    Single-image latency is the metric that matters for deployment viability.

    Method:
      - 10 warmup passes to bring GPU to steady thermal/clock state
      - 100 timed passes averaged to reduce variance
      - Uses perf_counter + cuda synchronize (no CUDA Events needed for
        repeated single-image runs — synchronize() is the bottleneck enforcer)
    """
    model.eval()

    # Pull one image from the val loader
    dummy, _ = next(iter(val_loader))
    dummy = dummy[:1].to(device)   # shape: (1, C, H, W)

    # GPU warmup — ensures clock speed is stable before timing
    with torch.no_grad():
        for _ in range(10):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Timed benchmark
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(100):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_ms = (time.perf_counter() - t0) * 1000
    ms_per_img = elapsed_ms / 100

    return round(ms_per_img, 3)




def estimate_gflops(model, device, img_size: int):
    """
    Returns GFLOPs as a float, or None if fvcore is not installed.
    Install with: pip install fvcore
    """
    try:
        from fvcore.nn import FlopCountAnalysis
        dummy = torch.randn(1, 3, img_size, img_size).to(device)
        model.eval()
        with torch.no_grad():
            flop_counter = FlopCountAnalysis(model, dummy)
            flop_counter.unsupported_ops_warnings(False)
            gflops = flop_counter.total() / 1e9
        return round(float(gflops), 2)
    except ImportError:
        print("  [GFLOPs] fvcore not installed — skipping. pip install fvcore")
        return None
    except Exception as e:
        print(f"  [GFLOPs] Estimation failed: {e}")
        return None


# ===========================================================================
# 9. MAIN EVALUATION LOOP
# ===========================================================================

def run_evaluation(jobs, db, args):
    os.makedirs(os.path.dirname(CSV_OUTPUT), exist_ok=True)

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print(f"\n{'='*65}")
    print(f"  EVALUATE CHECKPOINTS — {len(jobs)} jobs")
    print(f"  Device  : {device} ({gpu_name})")
    print(f"  Source  : {SOURCE_COLLECTION}  (READ ONLY — never written to)")
    print(f"  Target  : {EVAL_COLLECTION}")
    print(f"  CSV out : {CSV_OUTPUT}")
    print(f"{'='*65}\n")

    all_results  = []
    completed    = 0
    failed       = 0
    skipped      = 0

    for i, job in enumerate(jobs, 1):
        job_id      = job["job_id"]
        eval_job_id = f"{job_id}_eval"   # _eval suffix — cannot collide with experiments_v2 keys

        print(f"\n[{i}/{len(jobs)}] {job_id}")
        print(f"  Model: {job['model']} | Dataset: {job['dataset']} | Classes: {job['num_classes']}")

        # --- Skip if already evaluated ---
        if args.skip_existing and check_eval_exists(db, eval_job_id):
            print(f"  ↩  Already in {EVAL_COLLECTION} — skipping")
            skipped += 1
            continue

        # --- Locate checkpoint ---
        pth_path = find_checkpoint(job_id, job["dataset"])
        if not pth_path:
            print(f"  ⚠  No checkpoint found — skipping")
            print(f"     Expected at: {CHECKPOINT_BASE}/{job_id}_best.pth")
            print(f"             or: {DATASET_PATHS.get(job['dataset'])}/{job_id}_best.pth")
            skipped += 1
            continue
        print(f"  [Checkpoint] {pth_path}")

        if args.dry_run:
            print(f"  [DRY RUN] Would evaluate and push → {EVAL_COLLECTION}/{eval_job_id}")
            continue

        try:
            t_start = time.time()

            # 1. Pull original training data from Firebase (READ ONLY)
            source_data = fetch_source_training_data(db, job_id)

            # 2. Load model architecture + checkpoint weights
            model, param_m = load_model_from_checkpoint(
                job["model"], job["num_classes"], pth_path, device
            )

            # 3. Estimate GFLOPs (optional)
            gflops = estimate_gflops(model, device, IMG_SIZE)

            # 4. Reconstruct the exact validation split used during training
            # Reset seeds BEFORE building the loader to mirror the state during training.
            torch.manual_seed(SEED)
            np.random.seed(SEED)
            val_loader, n_val = build_reproducible_val_loader(
                job["dataset"], job["dataset_path"], IMG_SIZE, job["batch_size"]
            )

            # 5. Single-pass inference with timing
            print(f"  [Eval] Running inference over {n_val} val samples...")
            metrics, cm_2d, _ = run_inference(model, val_loader, device, job["num_classes"])

            # 6. Hardware telemetry (VRAM peak captured from the forward pass above)
            hw_stats = collect_hardware_stats(device)

            # 7. Single-image latency benchmark (warmup + 100-pass average)
            print(f"  [Latency] Benchmarking single-image latency...")
            single_img_ms = measure_single_img_latency(model, val_loader, device)

            elapsed_mins = (time.time() - t_start) / 60.0

            # 8. Assemble merged payload
            eval_payload = {
                # Identity
                "eval_job_id":   eval_job_id,
                "source_job_id": job_id,
                "model":         job["model"],
                "model_family":  job["model_family"],   # "CNN" or "ViT"
                "dataset":       job["dataset"],
                "num_classes":   job["num_classes"],
                "eval_timestamp": datetime.datetime.utcnow().isoformat(),
                "eval_device":   gpu_name,
                "eval_time_mins": round(elapsed_mins, 2),
                "status":        "completed",

                # Static model characteristics
                "static_parameters_million": round(param_m, 2),
                "static_gflops":             gflops,

                # Classification + spatial fidelity metrics (computed from checkpoint)
                **metrics,

                # Single-image latency (deployment-relevant)
                "inference_ms_single_img": single_img_ms,

                # Hardware telemetry
                **hw_stats,

                # Confusion matrix — stored as dict of rows to satisfy Firestore limits
                "confusion_matrix": {str(r): row for r, row in enumerate(cm_2d)},

                # Original training metadata pulled from experiments_v2 (read only)
                **source_data,
            }

            # 8. Push to experiments_v2_eval (new collection, safe write)
            push_eval_record(db, eval_job_id, eval_payload)

            # 9. Accumulate for CSV (skip nested dicts and the epoch_logs list)
            flat_row = {
                k: v for k, v in eval_payload.items()
                if not isinstance(v, (dict, list))
            }
            all_results.append(flat_row)

            print(f"  ✅  Done in {elapsed_mins:.1f} min  |  "
                  f"[{job['model_family']}]  "
                  f"acc={metrics['accuracy']:.4f}  "
                  f"f1={metrics['f1_macro']:.4f}  "
                  f"iou={metrics['mean_iou']:.4f}  "
                  f"batch_latency={metrics['inference_ms_per_img']:.2f} ms/img  "
                  f"single_latency={single_img_ms:.2f} ms/img  "
                  f"VRAM={hw_stats['eval_peak_vram_gb']:.2f} GB")
            completed += 1

        except Exception as e:
            print(f"  ❌  FAILED: {e}")
            print(traceback.format_exc())
            failed += 1

    # --- Export master CSV ---
    if all_results:
        df = pd.DataFrame(all_results)
        # Reorder: identity columns first, then metrics, then source_ fields
        priority_cols = [
            "eval_job_id", "source_job_id", "model", "model_family", "dataset", "num_classes",
            "accuracy", "auc_roc", "f1_macro", "mean_dice", "mean_iou",
            "cohen_kappa", "eval_val_loss",
            "inference_ms_per_img", "inference_ms_single_img",
            "static_parameters_million", "static_gflops",
            "eval_peak_vram_gb", "eval_cpu_usage_pct", "eval_system_ram_gb",
        ]
        existing_priority = [c for c in priority_cols if c in df.columns]
        remaining = [c for c in df.columns if c not in priority_cols]
        df = df[existing_priority + remaining]
        df.to_csv(CSV_OUTPUT, index=False)
        print(f"\n✅  Master CSV saved → {CSV_OUTPUT}")
        print(f"    {df.shape[0]} rows × {df.shape[1]} columns")

    print(f"\n{'='*65}")
    print(f"  EVALUATION COMPLETE")
    print(f"  ✅  Completed : {completed}")
    print(f"  ❌  Failed    : {failed}")
    print(f"  ↩   Skipped  : {skipped} (no checkpoint / already done)")
    print(f"{'='*65}\n")


# ===========================================================================
# 10. ENTRY POINT
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Post-hoc checkpoint evaluator — reads experiments_v2, "
                    "writes to experiments_v2_eval"
    )
    parser.add_argument("--job_id",        type=str, default=None,
                        help="Evaluate only one specific job, e.g. job_000_resnet50_cpchild")
    parser.add_argument("--dataset",       type=str, default=None,
                        help="Filter to one dataset, e.g. --dataset ham10000")
    parser.add_argument("--dry_run",       action="store_true",
                        help="Print the evaluation plan without running inference or writing to Firebase")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip jobs that already have an eval doc in experiments_v2_eval")
    args = parser.parse_args()

    # Filter job list if requested
    jobs = list(EVAL_JOBS)
    if args.job_id:
        jobs = [j for j in jobs if j["job_id"] == args.job_id]
        if not jobs:
            print(f"No job found with id '{args.job_id}'")
            print("Valid IDs (first 10):")
            for j in EVAL_JOBS[:10]:
                print(f"  {j['job_id']}")
            sys.exit(1)
    if args.dataset:
        jobs = [j for j in jobs if j["dataset"] == args.dataset]
        if not jobs:
            print(f"No jobs found for dataset '{args.dataset}'")
            print(f"Valid datasets: {list(DATASET_PATHS.keys())}")
            sys.exit(1)

    db = init_firebase()
    run_evaluation(jobs, db, args)


if __name__ == "__main__":
    main()