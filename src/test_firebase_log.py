import json
import datetime
import numpy as np

# 1. Mock Firestore Document (Intercepts the payload instead of sending it)
class MockDocRef:
    def set(self, data, merge=False):
        print("\n" + "="*60)
        print("🚀 FINAL PAYLOAD INTERCEPTED (What goes to Firestore):")
        print("="*60)
        # We print it nicely formatted so you can easily read the structure
        print(json.dumps(data, indent=4, default=str))
        print("="*60 + "\n")

# 2. The Logger exactly as it is in your firebase_logger_v2.py
class MockFirebaseLogger:
    def __init__(self):
        self.job_id = "test_job_001"
        self.doc_ref = MockDocRef() # Connect our interceptor

    def log_final(self, metrics: dict, confusion_matrix: list, training_time_mins: float):
        
        print("\n📥 INPUT METRICS RECEIVED FROM TRAIN.PY:")
        print(metrics)
        print("\n📥 INPUT CONFUSION MATRIX RECEIVED:")
        print(confusion_matrix)

        # --- THIS IS THE EXACT LOGIC FROM YOUR V2 FILE ---
        clean_metrics = {}
        for k, v in metrics.items():
            if type(v).__name__ == 'ndarray':
                v = v.tolist()

            if isinstance(v, list):
                clean_metrics[f"{k}_str"] = json.dumps(v)
            elif isinstance(v, float):
                clean_metrics[k] = round(float(v), 4)
            else:
                clean_metrics[k] = v

        if type(confusion_matrix).__name__ == 'ndarray':
            confusion_matrix = confusion_matrix.tolist()
        stringified_confusion_matrix = json.dumps(confusion_matrix)

        # Sending to the mock document
        self.doc_ref.set({
            "status":              "completed",
            "completed_at":        datetime.datetime.utcnow().isoformat(),
            "training_time_mins":  round(training_time_mins, 2),
            "final_metrics":       clean_metrics,
            "confusion_matrix":    stringified_confusion_matrix,
        }, merge=True)


# 3. Simulate the outputs from train.py (Injecting "Suspect" Data)
if __name__ == "__main__":
    
    # We are injecting standard floats, a 1D list, a 2D nested list, and a 2D Numpy Array
    # to see how the logger handles all of them.
    dummy_metrics = {
        "accuracy": 0.9848123,
        "auc_roc": 0.9963456,
        "f1_per_class": [0.97, 0.98, 0.99],                     # 1D List
        "mystery_nested_array": [[0.1, 0.2], [0.3, 0.4]],       # 2D List (The likely culprit!)
        "numpy_matrix": np.array([[1, 2, 3], [4, 5, 6]])        # 2D Numpy Array
    }
    
    dummy_cm = [[50, 2], [1, 47]] # Standard 2x2 Confusion Matrix

    logger = MockFirebaseLogger()
    logger.log_final(dummy_metrics, dummy_cm, 4.3)