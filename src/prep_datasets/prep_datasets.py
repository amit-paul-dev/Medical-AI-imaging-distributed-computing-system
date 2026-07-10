import os
import pandas as pd

def prep_isic2020():
    root = "/mnt/d/medvit-thesis/datasets/isic2020"
    meta_path = os.path.join(root, "train-metadata.csv")

    print("\n--- ISIC 2020 ---")
    meta = pd.read_csv(meta_path)

    # Label handling
    labels = meta["target"].astype(int)

    # Add .jpg extension
    filenames = meta["isic_id"].astype(str)
    if not filenames.iloc[0].endswith(".jpg"):
        filenames = filenames + ".jpg"

    # Write pure filenames to CSV
    df = pd.DataFrame({
        "filename": filenames,
        "label":    labels
    }).dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    out = os.path.join(root, "labels.csv")
    df.to_csv(out, index=False)
    print(f"Done. {len(df)} images.")

def prep_chestxray14():
    root = "/mnt/d/medvit-thesis/datasets/chestxray14"
    csv_path = os.path.join(root, "Data_Entry_2017.csv")

    print("\n--- ChestX-ray14 ---")
    meta = pd.read_csv(csv_path)

    img_col   = "Image Index"
    label_col = "Finding Labels"

    CLASS_MAP = {
        "No Finding": 0, "Atelectasis": 1, "Cardiomegaly": 2, "Effusion": 3,
        "Infiltration": 4, "Mass": 5, "Nodule": 6, "Pneumonia": 7,
        "Pneumothorax": 8, "Consolidation": 9, "Edema": 10, "Emphysema": 11,
        "Fibrosis": 12, "Pleural_Thickening": 13, "Hernia": 14,
    }

    def get_primary_label(finding_str):
        primary = finding_str.split("|")[0].strip()
        return CLASS_MAP.get(primary, -1)

    meta["label"] = meta[label_col].apply(get_primary_label)
    meta = meta[meta["label"] >= 0]

    # Write pure filenames to CSV
    df = pd.DataFrame({
        "filename": meta[img_col].astype(str),
        "label":    meta["label"].astype(int)
    })

    out = os.path.join(root, "labels.csv")
    df.to_csv(out, index=False)
    print(f"Done. {len(df)} images.")

if __name__ == "__main__":
    prep_isic2020()
    prep_chestxray14()
    print("\n✅ All prep done.")
