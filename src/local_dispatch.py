"""
local_dispatch.py
-----------------
Runs on YOUR TRAINING PC when you don't have lab access.
Instead of SSH-ing into remote PCs, it runs Docker containers
locally one at a time using your RTX 5070 Ti.

Key differences from dispatch.py:
  - No SSH, no threads — sequential docker run commands.
  - Docker command is a list (not a string) — safer, no shell injection risk.
  - Checks Firebase before starting each job — if already "completed", skips.
  - Estimates remaining time based on completed jobs so far.
  - Logs everything to a local file.

New in this version:
  [NEW-1] Interactive Firebase collection browser with live stats on startup.
  [NEW-2] Run-type suffix (_local) auto-appended to collection name.
  [NEW-3] Handles new / partial / all-done collections (override or version bump).
  [NEW-4] --collection CLI flag to skip the interactive prompt.
  [NEW-5] COLLECTION_NAME injected into container env for firebase_logger.py.
  [NEW-6] --profile_mode flag: short hardware-telemetry sprint (50 batches,
          then exit) instead of full training, for fast VRAM/GPU profiling
          across all 13 architectures.

Usage:
    python local_dispatch.py                          # Interactive collection picker + run all
    python local_dispatch.py --status                 # Browse collections, inspect job states
    python local_dispatch.py --dry_run                # Print commands without executing
    python local_dispatch.py --dataset ham10000       # Run only ham10000 jobs
    python local_dispatch.py --job_id job_000_...     # Run one specific job
    python local_dispatch.py --collection thesis_run1 # Skip prompt: 'thesis_run1_local'
    python local_dispatch.py --profile_mode           # Hardware telemetry sprint only,
                                                        # all jobs (no full training)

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

DOCKER_IMAGE = "ai-model-bench:v3"   # ⚠️  Update to match your local image tag

# Auto-appended to the collection base name you enter at the prompt.
# Distinguishes local single-GPU runs from multi-node cluster runs.
RUN_TYPE = "local"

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
# ===========================================================================

# (dataset_key, num_classes, epochs)
DATASETS = [
    ("cpchild",     3,  40),    # colonoscopy,  ~5 700 imgs  — fastest
    ("ham10000",    7,  40),    # dermoscopy,   10 015 imgs
    ("brats2021",   4,  30),    # MRI,          ~50k slices
    ("isic2020",    2,  40),    # dermoscopy,   33 126 imgs
    ("chestxray14", 15, 40),    # chest X-ray, 112k imgs     — slowest
]

# ---------------------------------------------------------------------------
# CNN family — 6 models
# resnet50           25.6M  gold standard baseline
# resnet101          44.5M  deeper ResNet — tests depth alone vs ViT
# densenet121         8.0M  dense skip connections — proven in CheXNet
# efficientnet_b4    19.3M  compound scaling
# convnext_base      88.6M  modernised CNN bridging CNN/ViT design gap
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
# ViT family — 7 models
# vit_base_patch16_224       86M   original ViT-B/16 — primary ViT baseline
# vit_large_patch16_224     307M   ViT-L — tests whether scale beats CNNs
# deit_small_patch16_224     22M   data-efficient distilled ViT
# deit_base_patch16_224      86M   distilled ViT-B — fairer ViT-B comparison
# swin_base_patch4_window7   88M   Swin Transformer — hierarchical, locality-aware
# maxvit_tiny_tf_224         31M   MaxViT — multi-axis hybrid CNN+ViT
# efficientvit_b2            24M   EfficientViT — lightweight, deployment-friendly
# NOTE: vit_large uses bs=16, lr=5e-5 — reduced for 307M params in 16GB VRAM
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


def build_jobs() -> list:
    """
    Generates the full 65-job matrix.
    CNN models first (establish baselines early), then ViT.
    Within each model group: smallest dataset first for fast early feedback.
    """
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
# LOGGING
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
# FIREBASE INITIALISATION
# ===========================================================================

def init_firebase():
    """
    Initialises Firebase Admin SDK.
    Reads key from FIREBASE_KEY_JSON env var (also accepts a file path in that var).
    Guards against double-init.
    """
    if firebase_admin._apps:
        return firestore.client()

    key_json = os.environ.get("FIREBASE_KEY_JSON")
    if not key_json:
        raise EnvironmentError(
            "FIREBASE_KEY_JSON environment variable not set.\n"
            "Run: export FIREBASE_KEY_JSON=\"$(cat /path/to/firebase-key.json)\""
        )

    if os.path.exists(key_json):
        with open(key_json) as f:
            key_dict = json.load(f)
    else:
        try:
            key_dict = json.loads(key_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse FIREBASE_KEY_JSON as JSON: {e}")

    cred = credentials.Certificate(key_dict)
    firebase_admin.initialize_app(cred)
    return firestore.client()


# ===========================================================================
# INTERACTIVE COLLECTION SELECTOR
# ===========================================================================

def list_collections(db) -> list:
    """
    Lists all top-level Firestore collections with document and completion stats.

    Returns:
        Sorted list of (collection_id, total_docs, completed_docs) tuples.
    """
    result = []
    try:
        for col_ref in db.collections():
            col_id = col_ref.id
            docs   = list(col_ref.stream())
            total  = len(docs)
            done   = sum(1 for d in docs if d.to_dict().get("status") == "completed")
            result.append((col_id, total, done))
    except Exception as e:
        log.warning(f"[Firebase] Could not list collections: {e}")
    return sorted(result, key=lambda x: x[0])


def find_next_version(base_name: str, existing_ids: set) -> str:
    """
    Returns base_name if free.
    Otherwise increments: base_name_v2, base_name_v3, ... until a free slot.
    """
    if base_name not in existing_ids:
        return base_name
    v = 2
    while f"{base_name}_v{v}" in existing_ids:
        v += 1
    return f"{base_name}_v{v}"


def select_collection(db, run_type: str, cli_collection: str|None= None) -> str:
    """
    Interactive Firestore collection name selector.

    Flow:
      1. Prints a live stats table of every existing collection.
      2. Prompts for a base name (or uses --collection CLI arg).
      3. Auto-appends _{run_type} suffix.
      4. Handles four cases:
         - Brand new name        → create and proceed.
         - Exists, partial done  → confirm resume (completed jobs skipped).
         - Exists, all done      → offer override / version bump / rename.
         - Exists, empty         → reuse silently.

    Returns:
        Resolved collection name string (e.g. "thesis_run1_local").
    """
    collections  = list_collections(db)
    existing_ids = {c[0] for c in collections}

    # ---- Collection browser ------------------------------------------------
    print("\n" + "="*68)
    print(f"  FIREBASE COLLECTIONS  (run type: {run_type})")
    print("="*68)
    if collections:
        for col_id, total, done in collections:
            if total == 0:
                stat, icon = "empty", "⬜"
            elif done == total:
                stat, icon = f"ALL {total} done", "✅"
            else:
                stat, icon = f"{done}/{total} done", "⏳"
            print(f"  {icon}  {col_id:<46} {stat}")
    else:
        print("  (No collections found — this will be the first run)")
    print("="*68)

    # ---- Name selection loop -----------------------------------------------
    while True:
        if cli_collection:
            base_name = cli_collection.strip()
            cli_collection = None        # Only use once; loop re-prompts if needed
            print(f"\n  Using --collection flag: '{base_name}'")
        else:
            base_name = input("\n  Enter collection base name for this run: ").strip()

        if not base_name:
            print("  ⚠  Name cannot be empty. Please try again.")
            continue

        base_name = base_name.replace(" ", "_")
        full_name = f"{base_name}_{run_type}"
        print(f"  → Full collection name: '{full_name}'")

        existing = next((c for c in collections if c[0] == full_name), None)

        # Case 1: Brand new
        if existing is None:
            print(f"  ✅ New collection. Proceeding with: '{full_name}'\n")
            return full_name

        col_id, total, done = existing

        # Case 2: Exists but empty
        if total == 0:
            print(f"  ℹ  Collection '{full_name}' exists but is empty. Reusing.\n")
            return full_name

        # Case 3: Partial progress → resume
        if done < total:
            print(f"\n  ℹ  Collection '{full_name}' has {done}/{total} jobs done.")
            print("  Already-completed jobs will be skipped automatically.")
            ans = input("  Resume this collection? [yes / no]: ").strip().lower()
            if ans in ("yes", "y"):
                print(f"  ✅ Resuming '{full_name}'\n")
                return full_name
            continue

        # Case 4: All jobs completed
        versioned = find_next_version(full_name, existing_ids)
        print(f"\n  ⚠  All {total} jobs in '{full_name}' are already COMPLETED!")
        print("  What would you like to do?")
        print(f"    [1] Override  — re-run all jobs, overwrite data in '{full_name}'")
        print(f"    [2] Version   — create new collection '{versioned}'")
        print( "    [3] Rename    — enter a different base name")

        while True:
            choice = input("\n  Your choice [1 / 2 / 3]: ").strip()

            if choice == "1":
                confirm = input(
                    f"  ⚠  This will OVERWRITE all data in '{full_name}'.\n"
                    f"  Type 'yes' to confirm: "
                ).strip().lower()
                if confirm == "yes":
                    print(f"  ✅ Override confirmed. Proceeding with '{full_name}'\n")
                    return full_name
                print("  Override cancelled.")
                break

            elif choice == "2":
                print(f"  ✅ Proceeding with versioned collection: '{versioned}'\n")
                return versioned

            elif choice == "3":
                break

            else:
                print("  Invalid. Enter 1, 2, or 3.")


# ===========================================================================
# JOB ID & FIRESTORE STATUS
# ===========================================================================

def make_job_id(job: dict, idx: int) -> str:
    """
    Deterministic job primary key — identical logic in dispatch.py
    so Firebase state is shared across local and multi-node runs.
    Example: job_042_swin_base_patch4_window7_224_ham10000
    """
    return f"job_{idx:03d}_{job['model']}_{job['dataset']}"


def get_job_status(db, job_id: str, collection_name: str) -> str:
    """
    Returns the current status string from Firestore for a given job.
    Possible values: not_found | pending | running | completed | failed
    """
    doc = db.collection(collection_name).document(job_id).get()
    if not doc.exists:
        return "not_found"
    return doc.to_dict().get("status", "not_found")


# ===========================================================================
# DOCKER COMMAND BUILDER
# ===========================================================================

def build_docker_command(job: dict, job_id: str, collection_name: str,
                         profile_mode: bool = False) -> list:
    """
    Returns the docker run command as a list of strings.
    Using a list (not a string) avoids shell injection — safer than dispatch.py's
    string form, which is only necessary because the command is forwarded over SSH.

    Volume mount : dataset path on this PC → /data inside container.
    COLLECTION_NAME: injected so firebase_logger.py writes to the correct collection.
    profile_mode: if True, appends --profile_mode so train.py exits after 50
                  batches of epoch 1, logging only hardware telemetry
                  (VRAM, GPU/CPU utilization) without a full training run.
    """
    dataset_name = job["dataset"]
    dataset_path = DATASET_PATHS.get(dataset_name)

    if not dataset_path:
        raise ValueError(f"No path configured for dataset '{dataset_name}' in DATASET_PATHS")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset path not found: {dataset_path}\n"
            f"Download {dataset_name} and place it there first."
        )

    firebase_key = os.environ.get("FIREBASE_KEY_JSON", "")

    # Load HuggingFace token
    hf_token = ""
    try:
        token_path = "/mnt/d/medvit-thesis/hugging_face_token.txt"
        with open(token_path) as f:
            hf_token = f.read().strip()
    except Exception:
        log.warning("[Warning] hugging_face_token.txt not found — HF_TOKEN will be empty.")

    cmd = [
        "docker", "run",
        "--gpus",    "all",
        "--shm-size", "16g",
        "--rm",
        "-v",        f"{dataset_path}:/data",
        "-e",        f"FIREBASE_KEY_JSON={firebase_key}",
        "-e",        f"HF_TOKEN={hf_token}",
        "-e",        f"COLLECTION_NAME={collection_name}",
        "--name",    job_id,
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

    if profile_mode:
        cmd.append("--profile_mode")

    return cmd


# ===========================================================================
# STATUS DISPLAY
# ===========================================================================

def show_status(jobs_with_ids: list, db, collection_name: str):
    """Prints a full job status board for the given collection. Read-only."""
    log.info("\n" + "="*68)
    log.info(f"  JOB STATUS  [{collection_name}]")
    log.info("="*68)

    counts = {"completed": 0, "running": 0, "failed": 0, "pending": 0, "not_found": 0}
    icons  = {"completed": "✅", "running": "🔄", "failed": "❌",
              "pending": "⏳", "not_found": "⬜"}

    for job, job_id in jobs_with_ids:
        status = get_job_status(db, job_id, collection_name)
        counts[status] = counts.get(status, 0) + 1
        log.info(f"  {icons.get(status,'?')} {job_id:<55} {status}")

    log.info("="*68)
    log.info(f"  Total: {len(jobs_with_ids)} | Done: {counts['completed']} | "
             f"Failed: {counts['failed']} | Not started: {counts['not_found']}")
    log.info("="*68 + "\n")


# ===========================================================================
# MAIN SEQUENTIAL DISPATCHER
# ===========================================================================

def run_all(jobs_with_ids: list, db, collection_name: str, dry_run: bool = False,
           profile_mode: bool = False):
    """
    Runs jobs sequentially. For each job:
      1. Check Firestore — if already "completed", skip it.
      2. Verify dataset path exists — if not, skip with warning.
      3. Run docker container — block until it finishes.
      4. Log result and move on.

    Why sequential?
      One GPU. Two simultaneous containers would split VRAM, making both slower.
      Sequential gives each job 100% of the RTX 5070 Ti.

    Resume behaviour:
      Stop with Ctrl+C at any time. Restart → completed jobs auto-skipped
      via Firestore status check. Never re-trains a finished job.

    profile_mode:
      When True, every job runs as a short hardware-telemetry sprint
      (50 batches of epoch 1, then exit) instead of full training.
      Useful for collecting VRAM/GPU-utilization numbers for all 13
      architectures quickly without waiting on full training runs.
    """
    total         = len(jobs_with_ids)
    completed_cnt = 0
    failed_cnt    = 0
    skipped_cnt   = 0
    job_durations = []

    log.info(f"\n{'='*65}")
    log.info(f"  LOCAL DISPATCHER STARTED" + ("  [PROFILE MODE]" if profile_mode else ""))
    log.info(f"  {total} jobs queued  |  Collection: {collection_name}")
    log.info(f"  Image: {DOCKER_IMAGE}  |  Log: {LOG_FILE}")
    log.info(f"{'='*65}\n")

    for idx, (job, job_id) in enumerate(jobs_with_ids, 1):
        log.info(f"[{idx}/{total}] {job_id}")

        # ---- Skip if already completed -------------------------------------
        status = get_job_status(db, job_id, collection_name)
        if status == "completed":
            log.info(f"  ↩  Already completed — skipping\n")
            skipped_cnt += 1
            continue
        if status == "running":
            log.info(f"  ⚠  Status is 'running' — may be a crashed previous run. Re-running.\n")

        # ---- Build command -------------------------------------------------
        try:
            cmd = build_docker_command(job, job_id, collection_name,
                                       profile_mode=profile_mode)
        except FileNotFoundError as e:
            log.warning(f"  ⚠  Dataset not found — skipping\n     {e}\n")
            skipped_cnt += 1
            continue

        cmd_str = " ".join(cmd)
        mode_tag = " [PROFILE SPRINT]" if profile_mode else ""
        log.info(f"  CMD: docker run --gpus all ... {job['model']} on {job['dataset']}{mode_tag}")

        if dry_run:
            log.info(f"  [DRY RUN] Would execute: {cmd_str}\n")
            continue

        # ---- ETA estimate --------------------------------------------------
        if job_durations:
            avg            = sum(job_durations) / len(job_durations)
            remaining_jobs = total - idx - skipped_cnt
            eta            = timedelta(minutes=avg * max(remaining_jobs, 0))
            log.info(f"  ETA for remaining jobs: ~{str(eta).split('.')[0]}")

        # ---- Run container -------------------------------------------------
        log.info(f"  ▶  Starting at {datetime.now().strftime('%H:%M:%S')} ...")
        t_start = time.time()

        try:
            result       = subprocess.run(cmd)
            elapsed_mins = (time.time() - t_start) / 60

            if result.returncode == 0:
                completed_cnt += 1
                job_durations.append(elapsed_mins)
                log.info(f"  ✅  Completed in {elapsed_mins:.1f} min\n")
            else:
                failed_cnt += 1
                log.error(f"  ❌  Failed (exit code {result.returncode}) "
                           f"after {elapsed_mins:.1f} min\n")

        except KeyboardInterrupt:
            log.info(f"\n  ⏹  Interrupted. Stopping container '{job_id}'...")
            subprocess.run(["docker", "stop", job_id], capture_output=True)
            log.info(f"  Container stopped. {completed_cnt} jobs completed before interrupt.")
            log.info(f"  Restart the dispatcher to resume from the next unfinished job.")
            sys.exit(0)

    # ---- Final summary -----------------------------------------------------
    log.info(f"\n{'='*65}")
    log.info(f"  DISPATCH COMPLETE  [{collection_name}]")
    log.info(f"  ✅ Completed : {completed_cnt}")
    log.info(f"  ❌ Failed    : {failed_cnt}")
    log.info(f"  ↩  Skipped  : {skipped_cnt} (already done or missing dataset)")
    if job_durations:
        avg = sum(job_durations) / len(job_durations)
        log.info(f"  ⏱  Avg time : {avg:.1f} min/job")
    log.info(f"  📄 Log: {LOG_FILE}")
    log.info(f"{'='*65}\n")


# ===========================================================================
# CLI ENTRY POINT
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Local sequential dispatcher — medvit-thesis (RTX 5070 Ti)"
    )
    parser.add_argument("--dry_run",    action="store_true",
                        help="Print Docker commands without running them")
    parser.add_argument("--status",     action="store_true",
                        help="Browse all collections / show job status, then exit")
    parser.add_argument("--job_id",     type=str, default=None,
                        help="Run only one specific job by its ID")
    parser.add_argument("--dataset",    type=str, default=None,
                        help="Run only jobs for this dataset, e.g. --dataset ham10000")
    parser.add_argument("--collection", type=str, default=None,
                        help="Skip interactive prompt; use this as the collection base name")
    parser.add_argument("--profile_mode", action="store_true",
                        help="Append --profile_mode to docker run: each job exits after "
                             "50 batches of epoch 1, logging hardware telemetry only "
                             "(VRAM, GPU/CPU utilization) without a full training run. "
                             "Useful for collecting hardware numbers across all 13 "
                             "architectures quickly.")
    args = parser.parse_args()

    # ---- Firebase ----------------------------------------------------------
    try:
        db = init_firebase()
        log.info("[Firebase] Connected successfully")
    except EnvironmentError as e:
        print(f"\nFirebase setup error:\n{e}")
        sys.exit(1)

    # ---- Collection selection ----------------------------------------------
    # ---- Collection selection ----------------------------------------------
    if args.status:
        if args.collection:
            # Instantly bypass prompts and target the exact local collection name
            collection_name = f"{args.collection}_{RUN_TYPE}"
        else:
            # Show the collection browser so the user can interactively pick what to inspect
            collections = list_collections(db)
            if not collections:
                print("No collections found in Firestore.")
                return
            print("\n" + "="*68)
            print("  ALL FIRESTORE COLLECTIONS")
            print("="*68)
            for col_id, total, done in collections:
                icon = "✅" if (done == total and total > 0) else "⏳"
                print(f"  {icon}  {col_id:<46} {done}/{total} done")
            print("="*68)
            collection_name = input("\n  Enter collection name to inspect (Ctrl+C to exit): ").strip()
            if not collection_name:
                return
    else:
        # Standard execution mode: run interactive picker or consume direct CLI flag
        collection_name = select_collection(db, RUN_TYPE, cli_collection=args.collection)

    # ---- Build and filter job list -----------------------------------------
    all_jobs = [(job, make_job_id(job, idx)) for idx, job in enumerate(JOBS)]

    if args.dataset:
        all_jobs = [(j, jid) for j, jid in all_jobs if j["dataset"] == args.dataset]
        if not all_jobs:
            print(f"No jobs found for dataset '{args.dataset}'")
            return

    if args.job_id:
        all_jobs = [(j, jid) for j, jid in all_jobs if jid == args.job_id]
        if not all_jobs:
            print(f"No job found with ID '{args.job_id}'")
            print("Available IDs (first 10):")
            for _, jid in [(j, make_job_id(j, i)) for i, j in enumerate(JOBS)][:10]:
                print(f"  {jid}")
            return

    # ---- Status-only mode --------------------------------------------------
    if args.status:
        show_status(all_jobs, db, collection_name)
        return

    # ---- Run ---------------------------------------------------------------
    run_all(all_jobs, db, collection_name, dry_run=args.dry_run,
           profile_mode=args.profile_mode)


if __name__ == "__main__":
    main()