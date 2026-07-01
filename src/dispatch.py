"""
dispatch.py
-----------
Decentralized Master-Worker Orchestration Platform for Heterogeneous Edge Compute Clusters.
Runs on your central orchestration node (laptop) to manage isolated containerised training
jobs across university lab PCs via agentless SSH execution.

Fixes applied vs. original version:
  [BUG-1] threads.append(t) was missing → main thread exited immediately, killing all daemon
          worker threads before any job ran.
  [BUG-2] dispatch_all() read Firebase key only from file, ignoring FIREBASE_KEY_JSON env var.
  [BUG-3] results dict was written outside queue_lock → minor race; now protected.
  [BUG-4] DOCKER_IMAGE was a placeholder string; clearly marked for update below.

New features:
  [NEW-1] Interactive Firebase collection selector with live stats browser.
  [NEW-2] Run-type suffix (_multinode) auto-appended to collection name.
  [NEW-3] Handles: new collection / partial resume / all-done → override or version bump.
  [NEW-4] --collection CLI flag to skip interactive prompt (for scripting/cron).
  [NEW-5] COLLECTION_NAME injected into Docker container env so firebase_logger.py
          writes to the correct Firestore collection.

Usage:
    python dispatch.py                          # Interactive collection picker + run all jobs
    python dispatch.py --status                 # Browse all collections and inspect job states
    python dispatch.py --dry_run                # Validate commands without SSH execution
    python dispatch.py --dataset ham10000       # Run only one dataset across all nodes
    python dispatch.py --job_id job_042_...     # Run a single specific job
    python dispatch.py --collection thesis_run1 # Skip prompt, use 'thesis_run1_multinode'
"""

import os
import sys
import argparse
import subprocess
import threading
import time
import json
import logging
from datetime import datetime, timedelta

import firebase_admin
from firebase_admin import credentials, firestore


# ===========================================================================
# 1. CLUSTER & WORKLOAD CONFIGURATION
# ===========================================================================

# ⚠️  UPDATE before pushing image to Docker Hub and running on the cluster
DOCKER_IMAGE = "your-dockerhub-username/medvit-trainer:v1"

FIREBASE_KEY_PATH = "firebase-key.json"

# Auto-appended to whatever collection base name you enter at the prompt.
# This distinguishes multi-node results from local single-GPU results.
RUN_TYPE = "multinode"

LOG_FILE = f"./outputs/dispatch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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

# ---------------------------------------------------------------------------
# Worker Node Registry
# Update IPs / usernames to match your actual lab topology.
# ---------------------------------------------------------------------------
WORKER_NODES = [
    {
        "name":         "PC-1",
        "host":         "192.168.1.101",
        "user":         "labuser",
        "dataset_root": "/home/labuser/datasets",
        "gpu":          "RTX 3060",
    },
    {
        "name":         "PC-2",
        "host":         "192.168.1.102",
        "user":         "labuser",
        "dataset_root": "/home/labuser/datasets",
        "gpu":          "RTX 3060",
    },
    {
        "name":         "PC-3",
        "host":         "192.168.1.103",
        "user":         "labuser",
        "dataset_root": "/home/labuser/datasets",
        "gpu":          "GTX 1080 Ti",
    },
    {
        "name":         "PC-4",
        "host":         "192.168.1.104",
        "user":         "labuser",
        "dataset_root": "/home/labuser/datasets",
        "gpu":          "GTX 1080 Ti",
    },
]

# (dataset_key, num_classes, epochs)
DATASETS = [
    ("cpchild",     3,  40),
    ("ham10000",    7,  40),
    ("brats2021",   4,  30),
    ("isic2020",    2,  40),
    ("chestxray14", 15, 40),   # 14 pathology + "No Finding" = 15
]

# 6 CNN models × 5 datasets = 30 CNN jobs
CNN_MODELS = [
    {"model": "resnet50",              "batch_size": 64, "lr": 2e-4},
    {"model": "resnet101",             "batch_size": 64, "lr": 2e-4},
    {"model": "densenet121",           "batch_size": 64, "lr": 2e-4},
    {"model": "efficientnet_b4",       "batch_size": 32, "lr": 1e-4},
    {"model": "convnext_base",         "batch_size": 32, "lr": 1e-4},
    {"model": "mobilenetv3_large_100", "batch_size": 64, "lr": 2e-4},
]

# 7 ViT models × 5 datasets = 35 ViT jobs
VIT_MODELS = [
    {"model": "vit_base_patch16_224",         "batch_size": 32, "lr": 1e-4},
    {"model": "vit_large_patch16_224",        "batch_size": 16, "lr": 5e-5},
    {"model": "deit_small_patch16_224",       "batch_size": 64, "lr": 2e-4},
    {"model": "deit_base_patch16_224",        "batch_size": 32, "lr": 1e-4},
    {"model": "swin_base_patch4_window7_224", "batch_size": 32, "lr": 1e-4},
    {"model": "maxvit_tiny_tf_224",           "batch_size": 32, "lr": 1e-4},
    {"model": "efficientvit_b2",              "batch_size": 64, "lr": 2e-4},
]

# Dataset key → subdirectory name on worker nodes (under dataset_root)
DATASET_SUBPATHS = {
    "cpchild":     "cp-child",
    "ham10000":    "ham10000",
    "isic2020":    "isic2020",
    "chestxray14": "chestxray14",
    "brats2021":   "brats2021",
}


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
# 2. FIREBASE INITIALISATION
# ===========================================================================

def init_firebase():
    """
    Initialises Firebase Admin SDK.
    Priority order: FIREBASE_KEY_JSON env var → firebase-key.json file.
    Guards against double-init.
    """
    if firebase_admin._apps:
        return firestore.client()

    key_json = os.environ.get("FIREBASE_KEY_JSON")
    if not key_json:
        try:
            with open(FIREBASE_KEY_PATH) as f:
                key_json = f.read()
        except FileNotFoundError:
            raise EnvironmentError(
                "FIREBASE_KEY_JSON env var not set and firebase-key.json not found.\n"
                "Run: export FIREBASE_KEY_JSON=\"$(cat /path/to/firebase-key.json)\""
            )

    cred = credentials.Certificate(json.loads(key_json))
    firebase_admin.initialize_app(cred)
    return firestore.client()


# ===========================================================================
# 3. INTERACTIVE COLLECTION SELECTOR
# ===========================================================================

def list_collections(db) -> list:
    """
    Lists all top-level Firestore collections with document and completion stats.

    Returns:
        Sorted list of (collection_id, total_docs, completed_docs) tuples.

    Note: streams all documents to count them — fine for ≤65-doc collections,
    but would need pagination for very large collections.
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
    Returns base_name if it does not exist in existing_ids.
    Otherwise increments: base_name_v2, base_name_v3, ... until a free slot.
    """
    if base_name not in existing_ids:
        return base_name
    v = 2
    while f"{base_name}_v{v}" in existing_ids:
        v += 1
    return f"{base_name}_v{v}"


def select_collection(db, run_type: str, cli_collection: str | None = None) -> str:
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

    Args:
        db:             Firestore client.
        run_type:       "multinode" or "local" — appended to collection name.
        cli_collection: Value from --collection flag, or None for interactive.

    Returns:
        Resolved collection name string (e.g. "thesis_run1_multinode").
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
            cli_collection = None        # Only use it once; loop re-prompts if needed
            print(f"\n  Using --collection flag: '{base_name}'")
        else:
            base_name = input("\n  Enter collection base name for this run: ").strip()

        if not base_name:
            print("  ⚠  Name cannot be empty. Please try again.")
            continue

        base_name   = base_name.replace(" ", "_")           # sanitize spaces
        full_name   = f"{base_name}_{run_type}"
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

        # Case 3: Exists with partial progress → resume
        if done < total:
            print(f"\n  ℹ  Collection '{full_name}' has {done}/{total} jobs done.")
            print("  Already-completed jobs will be skipped automatically.")
            ans = input("  Resume this collection? [yes / no]: ").strip().lower()
            if ans in ("yes", "y"):
                print(f"  ✅ Resuming '{full_name}'\n")
                return full_name
            continue                      # re-prompt base name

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
                break   # back to option menu

            elif choice == "2":
                print(f"  ✅ Proceeding with versioned collection: '{versioned}'\n")
                return versioned

            elif choice == "3":
                break   # back to outer while → re-prompt base name

            else:
                print("  Invalid. Enter 1, 2, or 3.")


# ===========================================================================
# 4. FIRESTORE JOB STATUS UTILITIES
# ===========================================================================

def make_job_id(job: dict, idx: int) -> str:
    """
    Deterministic, human-readable job primary key.
    Identical logic in local_dispatch.py → Firebase state is shared between runs.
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


def show_status(jobs_with_ids: list, db, collection_name: str):
    """
    Prints a full status board for all jobs in the specified collection.
    Read-only; triggered by --status CLI flag.
    """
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
# 5. DOCKER COMMAND BUILDER
# ===========================================================================

def build_docker_command(job: dict, job_id: str, worker: dict,
                         firebase_key_json: str, hf_token: str,
                         collection_name: str) -> str:
    """
    Constructs the `docker run` shell string forwarded over SSH.

    Must be a string (not a list) because it's passed as a single argument
    to `ssh user@host "..."`.  The Firebase JSON is shell-escaped to survive
    SSH transport safely.

    COLLECTION_NAME is injected so firebase_logger.py inside the container
    writes results to the correct Firestore collection.
    """
    dataset_host_path = (
        f"{worker['dataset_root']}/"
        f"{DATASET_SUBPATHS.get(job['dataset'], job['dataset'])}"
    )
    # Shell-escape single quotes inside the Firebase JSON string
    firebase_escaped = firebase_key_json.replace("'", "'\\''")

    return (
        f"docker run --gpus all --shm-size 16g --rm "
        f"-v {dataset_host_path}:/data "
        f"-e FIREBASE_KEY_JSON='{firebase_escaped}' "
        f"-e HF_TOKEN='{hf_token}' "
        f"-e COLLECTION_NAME='{collection_name}' "
        f"--name {job_id} "
        f"{DOCKER_IMAGE} "
        f"--job_id {job_id} "
        f"--model {job['model']} "
        f"--dataset {job['dataset']} "
        f"--dataset_path /data "
        f"--num_classes {job['num_classes']} "
        f"--epochs {job['epochs']} "
        f"--batch_size {job['batch_size']} "
        f"--lr {job['lr']}"
    )


# ===========================================================================
# 6. NODE HEALTH CHECK & SSH EXECUTION
# ===========================================================================

def verify_node_health(worker: dict) -> bool:
    """
    SSH pre-flight: runs `docker ps` on the remote node.
    Returns True if SSH is reachable and Docker daemon is running.
    """
    check_cmd = [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes",
        f"{worker['user']}@{worker['host']}", "docker ps"
    ]
    # 2. Pull the latest image
    pull_cmd = [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes",
        f"{worker['user']}@{worker['host']}", f"docker pull {DOCKER_IMAGE}"
    ]
    try:
        res = subprocess.run(
            check_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10
        )
        if res.returncode != 0:
            return False  # Abort if the PC is offline or Docker is dead
            
        log.info(f"[Pre-Flight] Pulling latest Docker image on {worker['name']}...")
        
        # Execute the pull command with a 10-minute (600s) timeout
        subprocess.run(pull_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
        
        return True
    except Exception:
        return False


def run_on_pc(worker: dict, docker_cmd: str, job_id: str,
              dry_run: bool = False) -> tuple:
    """
    Sends a docker command to a worker node via SSH and blocks until it exits.
    Training logs stream live back to the orchestrator terminal.

    Hard timeout: 6 hours per job.

    Returns:
        (success: bool, elapsed_minutes: float)
    """
    ssh_cmd = [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes",
        f"{worker['user']}@{worker['host']}", docker_cmd
    ]

    log.info(f"\n[{worker['name']}] → Assigning: {job_id}")
    log.info(f"[{worker['name']}] → Command  : {docker_cmd[:95]}...")

    if dry_run:
        log.info(f"[DRY RUN] SSH target: {worker['user']}@{worker['host']}")
        return True, 0.0

    t_start = time.time()
    try:
        result  = subprocess.run(ssh_cmd, timeout=60 * 60 * 6)
        elapsed = (time.time() - t_start) / 60

        if result.returncode == 0:
            log.info(f"[{worker['name']}] ✅ {job_id} completed in {elapsed:.1f} min.")
            return True, elapsed
        else:
            log.error(f"[{worker['name']}] ❌ {job_id} exited with code {result.returncode}")
            return False, elapsed

    except subprocess.TimeoutExpired:
        log.error(f"[{worker['name']}] ⏰ {job_id} exceeded 6-hour limit.")
        return False, 0.0
    except Exception as e:
        log.error(f"[{worker['name']}] 🔌 SSH error on {job_id}: {e}")
        return False, 0.0


# ===========================================================================
# 7. MULTI-THREADED ORCHESTRATION ENGINE
# ===========================================================================

def dispatch_all(jobs_with_ids: list, db, collection_name: str,
                 dry_run: bool = False):
    """
    Spawns one persistent worker thread per node.

    Each thread:
      1. Runs a pre-flight SSH health check.
      2. Loops: atomically pops a job, skips if already completed in Firestore,
         runs it via SSH, re-queues on failure (with 15s cooldown).

    Fault tolerance: failed jobs go to the back of the shared queue.
    The loop continues until the queue is drained.

    BUG FIX: threads.append(t) was missing — daemon threads were being killed
    the moment the main thread reached the empty `for t in threads` join loop.
    """
    # Load Firebase key (env var first, file fallback) for Docker env injection
    key_json = os.environ.get("FIREBASE_KEY_JSON")
    if not key_json:
        try:
            with open(FIREBASE_KEY_PATH) as f:
                key_json = f.read()
        except FileNotFoundError:
            log.error("[CRITICAL] Firebase key not found. Aborting.")
            return
    # Re-serialize: ensures compact single-line JSON (safer for shell escaping)
    firebase_key_json = json.dumps(json.loads(key_json))

    # Load HuggingFace token
    hf_token = ""
    try:
        hf_path = os.path.join(os.path.dirname(__file__), "..", "hugging_face_token.txt")
        if not os.path.exists(hf_path):
            hf_path = os.path.join(os.path.dirname(__file__), "hugging_face_token.txt")
        with open(hf_path) as f:
            hf_token = f.read().strip()
    except Exception as e:
        log.warning(f"[Warning] Could not load hugging_face_token.txt: {e}")

    # Shared mutable state (all access guarded by queue_lock)
    job_queue     = list(jobs_with_ids)
    queue_lock    = threading.Lock()
    results       = {}           # job_id → bool
    job_durations = []           # elapsed minutes of completed jobs (for ETA)
    skipped_count = 0

    def worker_thread(worker: dict):
        nonlocal skipped_count

        log.info(f"[Pre-Flight] Checking {worker['name']} ({worker['host']})...")
        if not dry_run and not verify_node_health(worker):
            log.error(f"[Pre-Flight] ❌ {worker['name']} failed health check — removed from pool.")
            return
        log.info(f"[Pre-Flight] ✅ {worker['name']} online — {worker['gpu']}")

        while True:
            # ---- Atomically pop next job ------------------------------------
            with queue_lock:
                if not job_queue:
                    log.info(f"[{worker['name']}] Queue empty. Thread exiting.")
                    return
                job, job_id = job_queue.pop(0)

            # ---- Skip if already completed in Firestore ---------------------
            status = get_job_status(db, job_id, collection_name)
            if status == "completed":
                log.info(f"[{worker['name']}] ↩  Already done — skipping {job_id}")
                with queue_lock:
                    skipped_count += 1
                continue
            if status == "running":
                log.warning(f"[{worker['name']}] ⚠  '{job_id}' stuck as 'running' — possible crashed run. Re-running.")

            # ---- ETA estimate -----------------------------------------------
            with queue_lock:
                remaining = len(job_queue)
                if job_durations and remaining > 0:
                    avg = sum(job_durations) / len(job_durations)
                    eta = timedelta(minutes=(avg * remaining) / max(len(WORKER_NODES), 1))
                    log.info(f"[{worker['name']}] ⏱  ETA: ~{str(eta).split('.')[0]} ({remaining} jobs left)")

            # ---- Execute job ------------------------------------------------
            docker_cmd = build_docker_command(
                job, job_id, worker, firebase_key_json, hf_token, collection_name
            )
            success, elapsed = run_on_pc(worker, docker_cmd, job_id, dry_run)

            # ---- Record result (under lock for thread-safety) ---------------
            with queue_lock:
                results[job_id] = success
                if success and elapsed > 0:
                    job_durations.append(elapsed)
                elif not success:
                    # Fault tolerance: re-inject at end of queue
                    log.error(f"[{worker['name']}] 🔄 Re-queuing failed job: {job_id}")
                    job_queue.append((job, job_id))

            if not success:
                time.sleep(15)   # cooldown before this thread picks the next job

    # ---- Spawn one thread per worker node -----------------------------------
    threads = []
    for worker in WORKER_NODES:
        t = threading.Thread(target=worker_thread, args=(worker,), daemon=True)
        t.start()
        threads.append(t)        # ← FIX: was missing; main thread exited immediately
        time.sleep(1.5)          # stagger connections to prevent SSH flood

    # ---- Block main thread until all workers are done -----------------------
    for t in threads:
        t.join()

    # ---- Final summary report -----------------------------------------------
    succeeded = sum(1 for v in results.values() if v)
    failed    = sum(1 for v in results.values() if not v)

    log.info(f"\n{'='*60}")
    log.info(f"  ORCHESTRATION COMPLETE  [{collection_name}]")
    log.info(f"{'='*60}")
    log.info(f"  ✅ Succeeded  : {succeeded}")
    log.info(f"  ❌ Failed     : {failed}")
    log.info(f"  ↩  Skipped   : {skipped_count} (already completed in Firestore)")
    if failed:
        log.info(f"\n  Jobs requiring investigation:")
        for jid, ok in results.items():
            if not ok:
                log.info(f"    - {jid}")
    log.info(f"\n  📄 Full log: {LOG_FILE}")
    log.info(f"{'='*60}\n")


# ===========================================================================
# 8. CLI ENTRY POINT
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Multi-node SSH orchestration dispatcher — medvit-thesis"
    )
    parser.add_argument("--dry_run",    action="store_true",
                        help="Print SSH/Docker commands without executing them")
    parser.add_argument("--status",     action="store_true",
                        help="Browse all collections / show job status, then exit")
    parser.add_argument("--job_id",     type=str, default=None,
                        help="Run only one specific job by its ID")
    parser.add_argument("--dataset",    type=str, default=None,
                        help="Run only jobs for this dataset, e.g. --dataset ham10000")
    parser.add_argument("--collection", type=str, default=None,
                        help="Skip interactive prompt; use this as the collection base name")
    args = parser.parse_args()

    # ---- Firebase connection ------------------------------------------------
    try:
        db = init_firebase()
        log.info("[Firebase] Connected successfully")
    except EnvironmentError as e:
        print(f"\nFirebase setup error:\n{e}")
        sys.exit(1)

    # ---- Collection selection -----------------------------------------------
    # --status with no --collection → show all collections first, then let
    # the user pick one to inspect.
    if args.status and not args.collection:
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
        collection_name = select_collection(db, RUN_TYPE, cli_collection=args.collection)

    # ---- Build and filter job list -----------------------------------------
    jobs_with_ids = [(job, make_job_id(job, idx)) for idx, job in enumerate(JOBS)]

    if args.dataset:
        jobs_with_ids = [(j, jid) for j, jid in jobs_with_ids if j["dataset"] == args.dataset]
        if not jobs_with_ids:
            print(f"No jobs found for dataset '{args.dataset}'")
            return

    if args.job_id:
        jobs_with_ids = [(j, jid) for j, jid in jobs_with_ids if jid == args.job_id]
        if not jobs_with_ids:
            print(f"No job found with ID '{args.job_id}'")
            return

    # ---- Status-only mode --------------------------------------------------
    if args.status:
        show_status(jobs_with_ids, db, collection_name)
        return

    # ---- Run ---------------------------------------------------------------
    log.info(f"\n[Init] {len(jobs_with_ids)} jobs → {len(WORKER_NODES)} nodes")
    log.info(f"[Init] Collection : {collection_name}")
    log.info(f"[Init] Started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if args.dry_run:
        log.info("[Init] ── DRY RUN MODE ──\n")

    dispatch_all(jobs_with_ids, db, collection_name, dry_run=args.dry_run)


if __name__ == "__main__":
    main()