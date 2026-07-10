"""
rerun_latency.py
----------------
Re-runs ONLY the single-image latency benchmark (10,000 passes)
for all 65 jobs and updates the master CSV.
Does NOT re-run inference, does NOT touch Firebase.
"""

import os
import time
import sys
import torch
import timm
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, "/mnt/d/medvit-thesis/src")
from dataset_loader import get_dataset

CHECKPOINT_BASE = "/mnt/d/medvit-thesis/checkpoints"
CSV_INPUT       = "/mnt/d/medvit-thesis/outputs/eval_results_master.csv"
CSV_OUTPUT      = "/mnt/d/medvit-thesis/outputs/eval_results_master_latency10k.csv"
SEED            = 42
IMG_SIZE        = 224
N_WARMUP        = 10
N_TIMED         = 10000

DATASET_PATHS = {
    "cpchild":     "/mnt/d/medvit-thesis/datasets/cp-child",
    "ham10000":    "/mnt/d/medvit-thesis/datasets/ham10000",
    "isic2020":    "/mnt/d/medvit-thesis/datasets/isic2020",
    "chestxray14": "/mnt/d/medvit-thesis/datasets/chestxray14",
    "brats2021":   "/mnt/d/medvit-thesis/datasets/brats2021",
}


def measure_latency(model, dataset_name, dataset_path,
                    batch_size, num_classes, device):
    # Rebuild val loader to get one real image
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    full_ds = get_dataset(name=dataset_name, root=dataset_path,
                          img_size=IMG_SIZE)
    n_val   = int(len(full_ds) * 0.2)
    n_train = len(full_ds) - n_val
    _, val_ds = random_split(full_ds, [n_train, n_val])
    loader = DataLoader(val_ds, batch_size=batch_size,
                        shuffle=False, num_workers=4)

    dummy, _ = next(iter(loader))
    dummy = dummy[:1].to(device)   # single image, shape (1, C, H, W)

    model.eval()

    # Warmup
    with torch.no_grad():
        for _ in range(N_WARMUP):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Timed passes
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(N_TIMED):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return round(elapsed_ms / N_TIMED, 3)


def main():
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Device: {gpu_name}")
    print(f"Passes: {N_WARMUP} warmup + {N_TIMED} timed\n")

    df = pd.read_csv(CSV_INPUT)

    # Add new column — keeps old 100-pass column intact for reference
    df["inference_ms_single_img_10k"] = None

    for i, row in df.iterrows():
        job_id      = row["source_job_id"]
        model_name  = row["model"]
        dataset     = row["dataset"]
        num_classes = int(row["num_classes"])
        batch_size  = int(row["source_batch_size"])

        print(f"[{i+1}/{len(df)}] {job_id}")

        # Find checkpoint
        pth = os.path.join(CHECKPOINT_BASE, f"{job_id}_best.pth")
        if not os.path.exists(pth):
            # Fallback to dataset dir
            pth = os.path.join(DATASET_PATHS[dataset], f"{job_id}_best.pth")
        if not os.path.exists(pth):
            print(f"  SKIP — checkpoint not found")
            continue

        try:
            model = timm.create_model(model_name, pretrained=False,
                                      num_classes=num_classes)
            state = torch.load(pth, map_location=device, weights_only=True)
            model.load_state_dict(state, strict=True)
            model = model.to(device)
            model.eval()

            ms = measure_latency(model, dataset,
                                 DATASET_PATHS[dataset],
                                 batch_size, num_classes, device)

            df.at[i, "inference_ms_single_img_10k"] = ms
            print(f"  {ms:.3f} ms  (was {row['inference_ms_single_img']:.3f} ms)")

            # Free VRAM between jobs
            del model
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  FAILED: {e}")

    df.to_csv(CSV_OUTPUT, index=False)
    print(f"\nSaved to {CSV_OUTPUT}")

    # Quick summary
    print("\n=== FAMILY MEANS (10k passes) ===")
    print(df.groupby("model_family")["inference_ms_single_img_10k"].mean().round(3))

    print("\n=== OLD vs NEW (per model mean) ===")
    compare = df.groupby("model")[["inference_ms_single_img",
                                   "inference_ms_single_img_10k"]].mean().round(3)
    print(compare.to_string())


if __name__ == "__main__":
    main()