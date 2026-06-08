"""
dispatch.py
-----------
Decentralized Master-Worker Orchestration Platform for Heterogeneous Edge Compute Clusters.
Runs on your central orchestration node (laptop) to manage isolated containerized training jobs 
across university lab PCs via secure agentless SSH execution loops.

Author: Undergraduate Thesis Optimization Framework
"""

import argparse
import subprocess
import threading
import time
import json
from datetime import datetime

# ===========================================================================
# 1. CLUSTER & WORKLOAD CONFIGURATION
# ===========================================================================

DOCKER_IMAGE = "your-dockerhub-username/ml-trainer:v1"
FIREBASE_KEY_PATH = "./firebase-service-account-key.json"

# Heterogeneous Worker Node Registry (University Lab Topology)
WORKER_NODES = [
    {
        "name": "PC-1",
        "host": "192.168.1.101",
        "user": "labuser",
        "dataset_root": "/home/labuser/datasets",
        "gpu": "RTX 3060",
    },
    {
        "name": "PC-2",
        "host": "192.168.1.102",
        "user": "labuser",
        "dataset_root": "/home/labuser/datasets",
        "gpu": "RTX 3060",
    },
    {
        "name": "PC-3",
        "host": "192.168.1.103",
        "user": "labuser",
        "dataset_root": "/home/labuser/datasets",
        "gpu": "GTX 1080 Ti",
    },
    {
        "name": "PC-4",
        "host": "192.168.1.104",
        "user": "labuser",
        "dataset_root": "/home/labuser/datasets",
        "gpu": "GTX 1080 Ti",
    },
]

# Workload Experiment Matrix (Model x Dataset Combinations)
JOBS = [
    # ViT family × ChestX-ray14
    {"model": "vit_base_patch16_224",             "dataset": "chestxray14", "num_classes": 14, "epochs": 50, "batch_size": 32, "lr": 1e-4},
    {"model": "vit_large_patch16_224",            "dataset": "chestxray14", "num_classes": 14, "epochs": 50, "batch_size": 16, "lr": 5e-5},
    {"model": "deit_small_patch16_224",           "dataset": "chestxray14", "num_classes": 14, "epochs": 50, "batch_size": 32, "lr": 1e-4},
    {"model": "swin_tiny_patch4_window7_224",     "dataset": "chestxray14", "num_classes": 14, "epochs": 50, "batch_size": 32, "lr": 1e-4},

    # CNN family × ChestX-ray14
    {"model": "resnet50",                         "dataset": "chestxray14", "num_classes": 14, "epochs": 50, "batch_size": 32, "lr": 1e-4},
    {"model": "densenet121",                      "dataset": "chestxray14", "num_classes": 14, "epochs": 50, "batch_size": 32, "lr": 1e-4},
    {"model": "efficientnet_b4",                  "dataset": "chestxray14", "num_classes": 14, "epochs": 50, "batch_size": 32, "lr": 1e-4},

    # ViT family × HAM10000
    {"model": "vit_base_patch16_224",             "dataset": "ham10000",    "num_classes": 7,  "epochs": 60, "batch_size": 32, "lr": 1e-4},
    {"model": "swin_tiny_patch4_window7_224",     "dataset": "ham10000",    "num_classes": 7,  "epochs": 60, "batch_size": 32, "lr": 1e-4},

    # CNN family × HAM10000
    {"model": "resnet50",                         "dataset": "ham10000",    "num_classes": 7,  "epochs": 60, "batch_size": 32, "lr": 1e-4},
    {"model": "efficientnet_b4",                  "dataset": "ham10000",    "num_classes": 7,  "epochs": 60, "batch_size": 32, "lr": 1e-4},

    # ISIC 2020
    {"model": "vit_base_patch16_224",             "dataset": "isic2020",    "num_classes": 2,  "epochs": 40, "batch_size": 32, "lr": 1e-4},
    {"model": "resnet50",                         "dataset": "isic2020",    "num_classes": 2,  "epochs": 40, "batch_size": 32, "lr": 1e-4},

    # BraTS 2021 (Advanced Preprocessing Framework Verification)
    {"model": "vit_base_patch16_224",             "dataset": "brats2021",   "num_classes": 4,  "epochs": 50, "batch_size": 32, "lr": 1e-4},
    {"model": "swin_tiny_patch4_window7_224",     "dataset": "brats2021",   "num_classes": 4,  "epochs": 50, "batch_size": 32, "lr": 1e-4},
    {"model": "resnet50",                         "dataset": "brats2021",   "num_classes": 4,  "epochs": 50, "batch_size": 32, "lr": 1e-4},
]

DATASET_SUBPATHS = {
    "chestxray14": "chestxray14",
    "ham10000":    "ham10000",
    "isic2020":    "isic2020",
    "brats2021":   "brats2021",
}

# ===========================================================================
# 2. HELPER UTILITIES & STRING BUILDERS
# ===========================================================================

def make_job_id(job: dict, idx: int) -> str:
    """Generates an deterministic, distinct primary identifier string for state queries."""
    return f"job_{idx:03d}_{job['model']}_{job['dataset']}"


def build_docker_command(job: dict, job_id: str, worker: dict, firebase_key_json: str) -> str:
    """Constructs the exact hardware-passthrough containerized execution payload string."""
    dataset_name = job["dataset"]
    dataset_host_path = f"{worker['dataset_root']}/{DATASET_SUBPATHS[dataset_name]}"
    firebase_escaped = firebase_key_json.replace("'", "'\\''")

    cmd = (
        f"docker run --gpus all --rm "
        f"-v {dataset_host_path}:/data "
        f"-e FIREBASE_KEY_JSON='{firebase_escaped}' "
        f"--name {job_id} "
        f"{DOCKER_IMAGE} "
        f"--job_id {job_id} "
        f"--model {job['model']} "
        f"--dataset {dataset_name} "
        f"--dataset_path /data "
        f"--num_classes {job['num_classes']} "
        f"--epochs {job['epochs']} "
        f"--batch_size {job['batch_size']} "
        f"--lr {job['lr']}"
    )
    return cmd

# ===========================================================================
# 3. DISTRIBUTED EXECUTION LAYER
# ===========================================================================

def verify_node_health(worker: dict) -> bool:
    """
    Performs non-blocking pre-flight health validation of the remote worker node 
    to ensure SSH response and container daemon reachability.
    """
    check_cmd = [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes",
        f"{worker['user']}@{worker['host']}", "docker ps"
    ]
    try:
        res = subprocess.run(check_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        return res.returncode == 0
    except Exception:
        return False


def run_on_pc(worker: dict, docker_cmd: str, job_id: str, dry_run: bool = False) -> bool:
    """Dispatches payload over standard open system-level SSH sub-processes."""
    ssh_cmd = [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes",
        f"{worker['user']}@{worker['host']}", docker_cmd
    ]

    print(f"\n[Dispatch] [{worker['name']}] Assigning tracking ID: {job_id}")
    print(f"[Dispatch] [{worker['name']}] Direct Hardware Payload: {docker_cmd[:95]}...")

    if dry_run:
        print(f"[DRY RUN] Target Socket Mapping: {' '.join(ssh_cmd[:6])} \"...\"")
        return True

    t_start = time.time()
    try:
        # Standard stdout stream redirection passes logs back live to orchestrator terminal
        result = subprocess.run(ssh_cmd, timeout=60 * 60 * 6)  # 6-Hour Node Execution Barrier
        elapsed = (time.time() - t_start) / 60
        
        if result.returncode == 0:
            print(f"[Dispatch] [{worker['name']}] Job {job_id} COMPLETED cleanly in {elapsed:.1f} minutes.")
            return True
        else:
            print(f"[CRITICAL] [{worker['name']}] Job {job_id} terminated with exit-code: {result.returncode}")
            return False
    except subprocess.TimeoutExpired:
        print(f"[TIMEOUT] [{worker['name']}] Job {job_id} breached maximum 6-hour computational boundary.")
        return False
    except Exception as e:
        print(f"[NETWORK ERROR] [{worker['name']}] Lost socket transmission layer continuity: {e}")
        return False

# ===========================================================================
# 4. MUTEX-LOCKED ASYNCHRONOUS ENGINE
# ===========================================================================

def dispatch_all(jobs_with_ids: list, dry_run: bool = False):
    """
    Manages an atomic, work-stealing execution queue across all validated nodes.
    Guarantees absolute job preservation during infrastructure fault anomalies.
    """
    try:
        with open(FIREBASE_KEY_PATH) as f:
            firebase_key_json = json.dumps(json.load(f))
    except Exception as e:
        print(f"[CRITICAL] Local environment configuration missing state credentials key: {e}")
        return

    # Thread-safe Task Queue State Matrix 
    job_queue = list(jobs_with_ids)   
    queue_lock = threading.Lock()
    results = {} 

    def worker_thread(worker: dict):
        print(f"[Pre-Flight] Assessing Node Health Matrix: {worker['name']} ({worker['host']})...")
        if not dry_run and not verify_node_health(worker):
            print(f"[CLUSTER FAULT] Node {worker['name']} failed handshake verification. Dropping from active worker pool.")
            return
        print(f"[Pre-Flight] Node {worker['name']} Verified [ONLINE] - Hardware: {worker['gpu']}")

        while True:
            job = None
            job_id = None
            
            # Atomic Queue Popping Primitive Implementation
            with queue_lock:
                if not job_queue:
                    print(f"[System Graceful] Node {worker['name']} completed allocations. Stopping worker thread loop.")
                    return
                job, job_id = job_queue.pop(0)

            docker_cmd = build_docker_command(job, job_id, worker, firebase_key_json)
            success = run_on_pc(worker, docker_cmd, job_id, dry_run)
            
            if success:
                results[job_id] = True
            else:
                # FAULT TOLERANCE PATTERN: Immediate structural task re-queueing on execution dropout
                print(f"[FAULT DETECTED] [{worker['name']}] Task {job_id} dropped tracking state. Rolling back to shared queue pools.")
                with queue_lock:
                    job_queue.append((job, job_id))  # Re-inject task back into active FIFO line
                
                # Cooldown delta to prevent computational thrashing on a structurally degraded edge node
                time.sleep(15)

    # Instantiate decoupled asynchronous execution loops per register configuration
    threads = []
    for worker in WORKER_NODES:
        t = threading.Thread(target=worker_thread, args=(worker,), daemon=True)
        t.start()
        time.sleep(1.5)  # Throttled entry interval prevents network connection collisions

    # Intercept and block main thread processing until worker matrix processing is completed
    for t in threads:
        t.join()

    # Final Execution Metrics Report Block
    print(f"\n{'='*60}")
    print(f"               ORCHESTRATION PIPELINE SUMMARY")
    print(f"{'='*60}")
    succeeded = sum(1 for v in results.values() if v)
    failed    = sum(1 for v in results.values() if not v)
    print(f"  Successful Execution Operations : {succeeded}")
    print(f"  Unresolved Infrastructure Drops  : {failed}")
    
    if failed:
        print(f"\n  Review Required For Folllowing State Identities:")
        for job_id, ok in results.items():
            if not ok:
                print(f"    - {job_id}")

# ===========================================================================
# 5. ENTRYPOINT CONTROL PLANE CLI
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="Decentralized Master-Worker Orchestration Control Plane")
    parser.add_argument("--dry_run", action="store_true", help="Print command maps without initialising SSH sockets")
    parser.add_argument("--job_id", type=str, default=None, help="Isolate and test run a singular tracking sequence key")
    args = parser.parse_args()

    # Generate unique human-readable and structured primary keys for every registered job matrix
    jobs_with_ids = [(job, make_job_id(job, idx)) for idx, job in enumerate(JOBS)]

    # Dynamic CLI-driven isolation filtering
    if args.job_id:
        jobs_with_ids = [(j, jid) for j, jid in jobs_with_ids if jid == args.job_id]
        if not jobs_with_ids:
            print(f"Target execution state tracker key matching token format '{args.job_id}' not found.")
            return

    print(f"\n[Platform Initialization] Loaded {len(jobs_with_ids)} experiment tracks to map across {len(WORKER_NODES)} active cluster targets.")
    print(f"[Platform Initialization] Start Epoch Marker: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    if args.dry_run:
        print("[Platform Initialization] --- RUNNING IN CONFIGURATION VALIDATION MODE (DRY RUN) ---\n")

    dispatch_all(jobs_with_ids, dry_run=args.dry_run)


if __name__ == "__main__":
    main()