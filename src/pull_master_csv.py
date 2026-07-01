import os
import json
import pandas as pd
import firebase_admin
from firebase_admin import credentials, firestore

def main():
    # 1. Init Firebase
    key_json = os.environ.get("FIREBASE_KEY_JSON")
    if not key_json:
        raise EnvironmentError("FIREBASE_KEY_JSON environment variable is missing.")
    
    if os.path.exists(key_json):
        with open(key_json, "r") as f: key_dict = json.load(f)
    else:
        key_dict = json.loads(key_json)
        
    if not firebase_admin._apps:
        cred = credentials.Certificate(key_dict)
        firebase_admin.initialize_app(cred)
    db = firestore.client()

    print("Fetching all evaluation records from Firebase...")
    docs = db.collection("experiments_v2_eval").stream()
    
    all_results = []
    for doc in docs:
        data = doc.to_dict()
        flat_row = {k: v for k, v in data.items() if not isinstance(v, (dict, list))}
        all_results.append(flat_row)
        
    if not all_results:
        print("No records found in experiments_v2_eval!")
        return

    df = pd.DataFrame(all_results)
    
    # 2. Sort rows cleanly by whichever job ID column is present
    sort_col = next((c for c in df.columns if "job" in c.lower() or "source" in c.lower()), None)
    if sort_col:
        df = df.sort_values(by=sort_col).reset_index(drop=True)
    
    # 3. Smart Column Reordering (Fuzzy matching to handle cut-off names)
    # This looks for partial matches so it guarantees they move to Columns A, B, C, D...
    def get_column_by_prefix(prefixes):
        for prefix in prefixes:
            for col in df.columns:
                if col.lower().startswith(prefix.lower()):
                    return col
        return None

    # Define the order we WANT for the first few columns
    target_order = [
        get_column_by_prefix(["eval_job"]),
        get_column_by_prefix(["source_job", "source_jo"]),
        get_column_by_prefix(["model_fa", "model_family"]),
        get_column_by_prefix(["model"]),
        get_column_by_prefix(["dataset"]),
        get_column_by_prefix(["num_class"]),
        get_column_by_prefix(["accuracy", "acc"]),
        get_column_by_prefix(["auc_roc", "auc"]),
        get_column_by_prefix(["f1_macro"]),
        get_column_by_prefix(["mean_dice", "mean_dic"]),
        get_column_by_prefix(["mean_iou"]),
    ]
    
    # Filter out None values in case a metric doesn't exist
    ordered_cols = [c for c in target_order if c is not None]
    
    # Gather everything else
    remaining_cols = [c for c in df.columns if c not in ordered_cols]
    
    # Reconstruct dataframe with correct column order
    df = df[ordered_cols + remaining_cols]
    
    output_path = "/mnt/d/medvit-thesis/outputs/eval_results_master.csv"
    df.to_csv(output_path, index=False)
    print(f"✅ Success! Columns perfectly re-aligned to Columns A-K. Rows sorted.")

if __name__ == "__main__":
    main()