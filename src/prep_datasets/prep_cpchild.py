# prep_cpchild.py — fixed version
import os, pandas as pd

root = "/mnt/d/medvit-thesis/datasets/cp-child"

CLASS_MAP = {"Normal": 0, "Polyp": 1, "Others": 2}
records = []

for split in ["Train", "Test"]:           # capital T
    split_dir = os.path.join(root, split)
    if not os.path.exists(split_dir):
        continue
    for class_name, label in CLASS_MAP.items():
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.exists(class_dir):
            continue
        # Images are directly in the class folder — no patient subfolders
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".png", ".jpeg")):
                records.append({
                    "filename": os.path.join(split, class_name, fname),
                    "label":    label,
                    "split":    split
                })

df = pd.DataFrame(records)

if df.empty:
    print("No images found — check the path and file extensions")
else:
    df.to_csv(os.path.join(root, "labels.csv"), index=False)
    print(f"Done. {len(df)} total images.")
    print(df["label"].value_counts().rename({0:"Normal",1:"Polyp",2:"Others"}))
    print(f"\nTrain: {len(df[df.split=='Train'])} | Test: {len(df[df.split=='Test'])}")