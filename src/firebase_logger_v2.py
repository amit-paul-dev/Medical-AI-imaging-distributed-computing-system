"""
firebase_logger.py
------------------
Handles all communication between a training job and Firebase Firestore.
Every training container imports this and calls it to report its status
and results. The dashboard then reads this same data in real time.

Firebase Firestore data structure this creates:
  experiments/
    {job_id}/
        status:           "pending" | "running" | "completed" | "failed"
        model:            "vit_base_patch16_224"
        dataset:          "chestxray14"
        started_at:       <timestamp>
        completed_at:     <timestamp>
        gpu_info:         "NVIDIA RTX 3060"
        epoch_logs:       [ { epoch, train_loss, val_loss, val_acc }, ... ]
        final_metrics:    { accuracy, auc_roc, f1_macro, cohen_kappa, f1_per_class_str }
        confusion_matrix: "[ [row], [row], ... ]" (JSON string representation)
        error_message:    "..." (only if failed)
"""

import os
import json
import datetime
import firebase_admin
from firebase_admin import credentials, firestore


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def init_firebase():
    key_json = os.environ.get("FIREBASE_KEY_JSON")
    if not key_json:
        raise EnvironmentError("FIREBASE_KEY_JSON environment variable not set.")

    # Fix: If it looks like a path or points to an existing file, read it!
    if os.path.exists(key_json):
        with open(key_json, 'r') as f:
            key_dict = json.load(f)
    else:
        # Otherwise, parse it as a raw inline JSON string
        try:
            key_dict = json.loads(key_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse FIREBASE_KEY_JSON as JSON object. Error: {e}")

    cred = credentials.Certificate(key_dict)
    firebase_admin.initialize_app(cred)
    return firestore.client()


# ---------------------------------------------------------------------------
# The Logger class
# ---------------------------------------------------------------------------

class FirebaseLogger:
    """
    One instance per training job.
    All methods write to:  experiments/{job_id}/  in Firestore.
    """

    def __init__(self, db, job_id: str, model: str, dataset: str,
                 extra_info: dict = None):
        self.db = db
        self.job_id = job_id
        self.doc_ref = db.collection("experiments_v2").document(job_id)

        initial_data = {
            "job_id":     job_id,
            "model":      model,
            "dataset":    dataset,
            "status":     "pending",
            "created_at": datetime.datetime.utcnow().isoformat(),
            "epoch_logs": [],
        }
        if extra_info:
            initial_data.update(extra_info)

        self.doc_ref.set(initial_data)
        print(f"[Firebase] Job document created: experiments_v2/{job_id}")


    def set_running(self, gpu_info: str = "unknown"):
        self.doc_ref.update({
            "status":     "running",
            "started_at": datetime.datetime.utcnow().isoformat(),
            "gpu_info":   gpu_info,
        })
        print(f"[Firebase] Job {self.job_id} marked as RUNNING on {gpu_info}")


    def log_epoch(self, epoch: int, train_loss: float, val_loss: float,
                  val_acc: float):
        entry = {
            "epoch":      epoch,
            "train_loss": round(float(train_loss), 5),
            "val_loss":   round(float(val_loss), 5),
            "val_acc":    round(float(val_acc), 5),
            "logged_at":  datetime.datetime.utcnow().isoformat(),
        }

        self.doc_ref.update({
            "epoch_logs": firestore.ArrayUnion([entry])
        })
        print(f"[Firebase] Epoch {epoch:03d} logged — "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_acc={val_acc:.4f}")


    def log_final(self, metrics: dict, confusion_matrix: list,
                  training_time_mins: float):
        """
        Called once after all epochs are done and final test-set evaluation is complete.
        """
        clean_metrics = {}
        for k, v in metrics.items():
            # Convert NumPy arrays to lists first so JSON doesn't choke on them
            if type(v).__name__ == 'ndarray':
                v = v.tolist()

            # If it's a list (1D, 2D, 3D, doesn't matter), FORCE it to a JSON string
            if isinstance(v, list):
                clean_metrics[f"{k}_str"] = json.dumps(v)
            # If it's a standard float, round it nicely
            elif isinstance(v, float):
                clean_metrics[k] = round(float(v), 4)
            # Otherwise (ints, strings, bools), leave it alone
            else:
                clean_metrics[k] = v

        # Convert the actual confusion matrix to a string
        if type(confusion_matrix).__name__ == 'ndarray':
            confusion_matrix = confusion_matrix.tolist()
        # stringified_confusion_matrix = json.dumps(confusion_matrix) -- IGNORE (we will store it as a dict to preserve structure in Firestore and solve nested array issue)
        # Store confusion matrix as a dict to preserve structure in Firestore and solve nested array issue

        self.doc_ref.set({
            "status":              "completed",
            "completed_at":        datetime.datetime.utcnow().isoformat(),
            "training_time_mins":  round(training_time_mins, 2),
            "final_metrics":       clean_metrics,
            "confusion_matrix":    {str(i): row for i, row in enumerate(confusion_matrix)}, # Store as dict to preserve structure in Firestore and solve nested array issue. Previous approach was to use JSONify to store it as string 
        }, merge=True)
        
        print(f"[Firebase] Job {self.job_id} COMPLETED. "
              f"acc={clean_metrics.get('accuracy')}  "
              f"auc={clean_metrics.get('auc_roc')}")


    def set_failed(self, error_message: str):
        self.doc_ref.update({
            "status":        "failed",
            "failed_at":     datetime.datetime.utcnow().isoformat(),
            "error_message": error_message,
        })
        print(f"[Firebase] Job {self.job_id} marked as FAILED: {error_message}")