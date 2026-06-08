"""
local_dispatch.py
-----------------
Runs on YOUR TRAINING PC when you don't have lab access yet.
Instead of SSH-ing into remote PCs, it runs Docker containers
locally one at a time using your RTX 5070 Ti.

Key differences from dispatch.py:
  - No SSH, no threads — just sequential local docker run commands
  - Checks Firebase before starting each job — if a job is already
    "completed" (from a previous session), it skips it automatically.
    This means you can stop and resume at any time safely.
  - Estimates remaining time based on completed jobs so far.
  - Logs everything to a local file so you can review what ran.

Usage:
    # Run all jobs (skips already completed ones automatically)
    python local_dispatch.py

    # See all jobs and their current Firebase status without running anything
    python local_dispatch.py --status

    # Test one specific job (good for verifying pipeline before full run)
    python local_dispatch.py --job_id job_000_resnet50_ham10000

    # Print all docker commands without executing (dry run)
    python local_dispatch.py --dry_run

Requirements:
    pip install firebase-admin
    export FIREBASE_KEY_JSON="$(cat /path/to/firebase-key.json)"
"""

import os
import sys
import json
import time
import argparse
import subprocess
import logging
from datetime import datetime, timedelta

import firebase_admin
from firebase_admin import credentials, firestore


# ===========================================================================
# CONFIGURATION
# ===========================================================================

DOCKER_IMAGE = "ai-model-bench:v3"

DATASET_PATHS = {
    "cpchild":     "/mnt/d/medvit-thesis/datasets/cp-child",
    "ham10000":    "/mnt/d/medvit-thesis/datasets/ham10000",
    "isic2020":    "/mnt/d/medvit-thesis/datasets/isic2020",
    "chestxray14": "/mnt/d/medvit-thesis/datasets/chestxray14",
    "brats2021":   "/mnt/d/medvit-thesis/datasets/brats2021",
}

# ===========================================================================
# MODEL & DATASET GRID
# 6 CNN models × 5 datasets = 30 CNN jobs
# 7 ViT models × 5 datasets = 35 ViT jobs
# Total: 65 jobs
# Est. time on RTX 5070 Ti: ~40 hrs sequential (run overnight across 2 nights)
# ===========================================================================

# Dataset configs: (name, num_classes, epochs)
DATASETS = [
    ("cpchild",     3,  40),   # colonoscopy, 5700 imgs  — fastest
    ("ham10000",    7,  40),   # dermoscopy,  10015 imgs
    ("brats2021",   4,  30),   # MRI,         ~50k slices
    ("isic2020",    2,  40),   # dermoscopy,  33126 imgs
    ("chestxray14", 15, 40),   # chest xray,  112k imgs  — slowest
]

# ---------------------------------------------------------------------------
# CNN family — 6 models covering classic → modern CNN architectures
# ---------------------------------------------------------------------------
# resnet50           25.6M  gold standard baseline, dominant in medical imaging papers
# resnet101          44.5M  deeper ResNet — tests whether depth alone beats ViTs
# densenet121         8.0M  dense skip connections — proven in CheXNet paper
# efficientnet_b4    19.3M  compound scaling (width+depth+resolution)
# convnext_base      88.6M  2022 modernised CNN — bridges CNN/ViT design gap
# mobilenetv3_large   5.5M  lightweight — practical deployment comparison
# ---------------------------------------------------------------------------
CNN_MODELS = [
    {"model": "resnet50",              "batch_size": 64, "lr": 2e-4},
    {"model": "resnet101",             "batch_size": 64, "lr": 2e-4},
    {"model": "densenet121",           "batch_size": 64, "lr": 2e-4},
    {"model": "efficientnet_b4",       "batch_size": 32, "lr": 1e-4},
    {"model": "convnext_base",         "batch_size": 32, "lr": 1e-4},
    {"model": "mobilenetv3_large_100", "batch_size": 64, "lr": 2e-4},
]

# ---------------------------------------------------------------------------
# ViT family — 7 models covering original → distilled → hierarchical → hybrid
# ---------------------------------------------------------------------------
# vit_base_patch16_224       86M   original ViT-B/16 — primary ViT baseline
# vit_large_patch16_224     307M   ViT-L — tests whether scale beats CNNs
# deit_small_patch16_224     22M   data-efficient distilled ViT — good on small data
# deit_base_patch16_224      86M   distilled ViT-B — fairer ViT-B comparison
# swin_base_patch4_window7   88M   Swin Transformer — hierarchical, locality-aware
# maxvit_tiny_tf_224         31M   MaxViT — multi-axis hybrid CNN+ViT attention
# efficientvit_b2            24M   EfficientViT — lightweight, deployment-friendly
#
# NOTE: vit_large uses bs=16 and lr=5e-5 — reduced to fit 307M params in 16GB VRAM
# ---------------------------------------------------------------------------
VIT_MODELS = [
    {"model": "vit_base_patch16_224",         "batch_size": 32, "lr": 1e-4},
    {"model": "vit_large_patch16_224",        "batch_size": 16, "lr": 5e-5},
    {"model": "deit_small_patch16_224",       "batch_size": 64, "lr": 2e-4},
    {"model": "deit_base_patch16_224",        "batch_size": 32, "lr": 1e-4},
    {"model": "swin_base_patch4_window7_224", "batch_size": 32, "lr": 1e-4},
    {"model": "maxvit_tiny_tf_224",           "batch_size": 32, "lr": 1e-4},
    {"model": "efficientvit_b2",              "batch_size": 64, "lr": 2e-4},
]

# ---------------------------------------------------------------------------
# Build full job list
# Order: CNN models first (faster, establish baselines early),
# then ViT models. Within each group: smallest dataset first
# so you see results quickly and catch issues early.
# ---------------------------------------------------------------------------
def build_jobs():
    jobs = []
    dataset_lookup = {d: (nc, ep) for d, nc, ep in DATASETS}
    dataset_order  = [d for d, _, _ in DATASETS]

    for m in CNN_MODELS + VIT_MODELS:
        for d in dataset_order:
            nc, ep = dataset_lookup[d]
            jobs.append({
                "model":       m["model"],
                "dataset":     d,
                "num_classes": nc,
                "epochs":      ep,
                "batch_size":  m["batch_size"],
                "lr":          m["lr"],
            })
    return jobs

JOBS = build_jobs()


# ===========================================================================
# LOGGING SETUP
# Writes to both terminal and a log file so you have a record
# ===========================================================================
LOG_FILE = f"/mnt/d/medvit-thesis/outputs/dispatch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE),
    ]
)
log = logging.getLogger(__name__)


# ===========================================================================
# JOB ID GENERATION — same logic as dispatch.py for consistency
# ===========================================================================
def make_job_id(job: dict, idx: int) -> str:
    return f"job_{idx:03d}_{job['model']}_{job['dataset']}"


# ===========================================================================
# FIREBASE — check if a job is already done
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
    cred = credentials.Certificate(json.loads(key_json))
    firebase_admin.initialize_app(cred)
    return firestore.client()


def get_job_status(db, job_id: str) -> str:
    """
    Returns the current status of a job from Firestore.
    Returns "not_found" if the document doesn't exist yet.
    Possible values: not_found | pending | running | completed | failed
    """
    doc = db.collection("experiments_v2").document(job_id).get()
    if not doc.exists:
        return "not_found"
    return doc.to_dict().get("status", "not_found")


# ===========================================================================
# DOCKER COMMAND BUILDER
# ===========================================================================
def build_docker_command(job: dict, job_id: str) -> list:
    """
    Returns the docker run command as a list of strings.
    Using a list (not a string) is safer — no shell injection risk.

    Volume mount: dataset path on your PC → /data inside container
    Environment: Firebase key passed securely as env var
    --gpus all: gives the container access to your RTX 5070 Ti
    --rm: removes the container after it exits (keeps disk clean)
    --name: names the container so you can see it in `docker ps`
    """
    dataset_name = job["dataset"]
    dataset_path = DATASET_PATHS.get(dataset_name)
    token_path = "/mnt/d/medvit-thesis/hugging_face_token.txt"
    with open(token_path, "r") as f:
        hf_token = f.read().strip()

    if not dataset_path:
        raise ValueError(f"No path configured for dataset '{dataset_name}' in DATASET_PATHS")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset path not found: {dataset_path}\n"
            f"Download {dataset_name} and place it there first."
        )

    firebase_key = os.environ.get("FIREBASE_KEY_JSON", "")

    cmd = [
        "docker", "run",
        "--gpus", "all",
        "--shm-size", "16g",  # prevent potential OOM issues with large datasets/models
        "--rm",
        "-v", f"{dataset_path}:/data",
        "-e", f"FIREBASE_KEY_JSON={firebase_key}",
        "-e", f"HF_TOKEN={hf_token}",  # <-- Passed safely through memory
        "--name", job_id,
        DOCKER_IMAGE,
        "--job_id",      job_id,
        "--model",       job["model"],
        "--dataset",     dataset_name,
        "--dataset_path", "/data",
        "--num_classes", str(job["num_classes"]),
        "--epochs",      str(job["epochs"]),
        "--batch_size",  str(job["batch_size"]),
        "--lr",          str(job["lr"]),
    ]
    return cmd


# ===========================================================================
# STATUS COMMAND — show all jobs and their Firebase status
# ===========================================================================
def show_status(jobs_with_ids, db):
    log.info("\n" + "="*65)
    log.info("  JOB STATUS")
    log.info("="*65)

    status_counts = {"completed": 0, "running": 0, "failed": 0,
                     "pending": 0, "not_found": 0}

    for job, job_id in jobs_with_ids:
        status = get_job_status(db, job_id)
        status_counts[status] = status_counts.get(status, 0) + 1

        # Colour indicators for readability
        icon = {"completed": "✅", "running": "🔄", "failed": "❌",
                "pending": "⏳", "not_found": "⬜"}.get(status, "?")

        log.info(f"  {icon} {job_id:<55} {status}")

    log.info("="*65)
    log.info(f"  Total: {len(jobs_with_ids)} | "
             f"Done: {status_counts['completed']} | "
             f"Failed: {status_counts['failed']} | "
             f"Not started: {status_counts['not_found']}")
    log.info("="*65 + "\n")


# ===========================================================================
# MAIN DISPATCHER LOOP
# ===========================================================================
def run_all(jobs_with_ids, db, dry_run=False):
    """
    Runs jobs sequentially. For each job:
      1. Check Firebase — if already "completed", skip it
      2. Check dataset path exists — if not, skip with a warning
      3. Run docker container — block until it finishes
      4. Log result and move to next job

    Why sequential (not parallel)?
      You have one GPU. Running two containers simultaneously would split
      the VRAM between them, making both slower. Sequential is optimal
      for a single-GPU machine.

    Resume behaviour:
      If you stop the dispatcher (Ctrl+C) and restart it, completed jobs
      are skipped automatically because their Firebase status is "completed".
      You never re-train a finished job.
    """
    total         = len(jobs_with_ids)
    completed     = 0
    failed        = 0
    skipped       = 0
    job_durations = []    # track how long each job takes for ETA

    log.info(f"\n{'='*65}")
    log.info(f"  LOCAL DISPATCHER STARTED")
    log.info(f"  {total} jobs queued | Image: {DOCKER_IMAGE}")
    log.info(f"  Log file: {LOG_FILE}")
    log.info(f"{'='*65}\n")

    for idx, (job, job_id) in enumerate(jobs_with_ids, 1):

        log.info(f"[{idx}/{total}] {job_id}")

        # --- Check if already completed in Firebase ---
        status = get_job_status(db, job_id)
        if status == "completed":
            log.info(f"  ↩  Already completed — skipping\n")
            skipped += 1
            continue
        if status == "running":
            log.info(f"  ⚠  Status is 'running' — may be a crashed previous run. Re-running.\n")

        # --- Build command ---
        try:
            cmd = build_docker_command(job, job_id)
        except FileNotFoundError as e:
            log.warning(f"  ⚠  Dataset not found — skipping\n     {e}\n")
            skipped += 1
            continue

        # --- Print command for transparency ---
        cmd_str = " ".join(cmd)
        log.info(f"  CMD: docker run --gpus all ... {job['model']} on {job['dataset']}")

        if dry_run:
            log.info(f"  [DRY RUN] Would execute: {cmd_str}\n")
            continue

        # --- ETA estimate ---
        if job_durations:
            avg_mins = sum(job_durations) / len(job_durations)
            remaining_jobs = total - idx - skipped
            eta = timedelta(minutes=avg_mins * remaining_jobs)
            log.info(f"  ETA for remaining jobs: ~{str(eta).split('.')[0]}")

        # --- Run the container ---
        log.info(f"  ▶  Starting at {datetime.now().strftime('%H:%M:%S')} ...")
        t_start = time.time()

        try:
            # stdout and stderr go directly to terminal so you see
            # training progress live (loss values, epoch numbers etc.)
            result = subprocess.run(cmd)
            elapsed_mins = (time.time() - t_start) / 60

            if result.returncode == 0:
                completed += 1
                job_durations.append(elapsed_mins)
                log.info(f"  ✅  Completed in {elapsed_mins:.1f} min\n")
            else:
                failed += 1
                log.error(f"  ❌  Failed (exit code {result.returncode}) "
                           f"after {elapsed_mins:.1f} min\n")

        except KeyboardInterrupt:
            # Ctrl+C pressed — stop the current container cleanly
            log.info(f"\n  ⏹  Interrupted by user. Stopping container '{job_id}'...")
            subprocess.run(["docker", "stop", job_id],
                           capture_output=True)   # suppress output
            log.info(f"  Container stopped. {completed} jobs completed before interrupt.")
            log.info(f"  Restart the dispatcher to resume from the next unfinished job.")
            sys.exit(0)

    # --- Final summary ---
    log.info(f"\n{'='*65}")
    log.info(f"  DISPATCH COMPLETE")
    log.info(f"  ✅ Completed : {completed}")
    log.info(f"  ❌ Failed    : {failed}")
    log.info(f"  ↩  Skipped  : {skipped} (already done or missing dataset)")
    if job_durations:
        avg = sum(job_durations) / len(job_durations)
        log.info(f"  ⏱  Avg job time : {avg:.1f} min")
    log.info(f"  📄 Full log saved to: {LOG_FILE}")
    log.info(f"{'='*65}\n")


# ===========================================================================
# ENTRY POINT
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Local dispatcher — runs training jobs sequentially on this PC"
    )
    parser.add_argument("--dry_run",  action="store_true",
                        help="Print commands without running them")
    parser.add_argument("--status",   action="store_true",
                        help="Show Firebase status of all jobs and exit")
    parser.add_argument("--job_id",   type=str, default=None,
                        help="Run only one specific job by its ID")
    parser.add_argument("--dataset",  type=str, default=None,
                        help="Run only jobs for this dataset, e.g. --dataset ham10000")
    args = parser.parse_args()

    # Build full job list with IDs
    all_jobs = [
        (job, make_job_id(job, idx))
        for idx, job in enumerate(JOBS)
    ]

    # Filter by dataset if requested
    if args.dataset:
        all_jobs = [(j, jid) for j, jid in all_jobs
                    if j["dataset"] == args.dataset]
        if not all_jobs:
            print(f"No jobs found for dataset '{args.dataset}'")
            return

    # Filter by specific job_id if requested
    if args.job_id:
        all_jobs = [(j, jid) for j, jid in all_jobs
                    if jid == args.job_id]
        if not all_jobs:
            print(f"No job found with ID '{args.job_id}'")
            print("Available IDs:")
            for _, jid in [(j, make_job_id(j, i)) for i, j in enumerate(JOBS)]:
                print(f"  {jid}")
            return

    # Connect to Firebase
    try:
        db = init_firebase()
        log.info("[Firebase] Connected successfully")
    except EnvironmentError as e:
        print(f"\nFirebase setup error:\n{e}")
        sys.exit(1)

    # Status-only mode
    if args.status:
        show_status(all_jobs, db)
        return

    # Run
    run_all(all_jobs, db, dry_run=args.dry_run)


if __name__ == "__main__":
    main()