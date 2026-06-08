# prep_ham10000.py
import os, shutil, pandas as pd

root = "/mnt/d/medvit-thesis/datasets/ham10000"

CLASS_MAP = {"akiec": 0, "bcc": 1, "bkl": 2, "df": 3,
             "mel": 4, "nv": 5, "vasc": 6}

# Step 1 — consolidate images from both parts into root/images/
images_dir = os.path.join(root, "images")
os.makedirs(images_dir, exist_ok=True)

moved = 0
for part in ["HAM10000_images_part_1", "HAM10000_images_part_2"]:
    part_dir = os.path.join(root, part)
    if not os.path.exists(part_dir):
        continue
    for fname in os.listdir(part_dir):
        if fname.lower().endswith((".jpg", ".png", ".jpeg")):
            src = os.path.join(part_dir, fname)
            dst = os.path.join(images_dir, fname)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                moved += 1

print(f"Copied {moved} images to images/")

# Step 2 — generate labels.csv from metadata
meta = pd.read_csv(os.path.join(root, "HAM10000_metadata.csv"))
labels = pd.DataFrame({
    "filename": meta["image_id"] + ".jpg",
    "label":    meta["dx"].map(CLASS_MAP)
})

# Verify all images exist
missing = [f for f in labels["filename"]
           if not os.path.exists(os.path.join(images_dir, f))]
if missing:
    print(f"WARNING: {len(missing)} images in CSV not found on disk")

labels.to_csv(os.path.join(root, "labels.csv"), index=False)
print(f"Done. {len(labels)} samples.")
print(labels["label"].value_counts()
      .rename({0:"akiec",1:"bcc",2:"bkl",3:"df",4:"mel",5:"nv",6:"vasc"}))