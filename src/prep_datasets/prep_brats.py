import os
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# =========================================================================
# CONFIGURATION PATHS
# =========================================================================
src_root = "/mnt/d/medvit-thesis/datasets/BraTS2020/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"
output_root = "/mnt/d/medvit-thesis/datasets/brats2021"

images_out_dir = os.path.join(output_root, "images")
os.makedirs(images_out_dir, exist_ok=True)

records = []
patient_dirs = [d for d in os.listdir(src_root) if os.path.isdir(os.path.join(src_root, d))]

print(f"🚀 Deep scanning {len(patient_dirs)} Training patient directories...")
matched_count = 0

# =========================================================================
# PROCESSING LOOP
# =========================================================================
for patient in tqdm(patient_dirs):
    patient_dir = os.path.join(src_root, patient)
    
    t1_file = None
    seg_file = None
    
    # Locate files cleanly matching T1 and Segmentation sequences
    try:
        for f in os.listdir(patient_dir):
            if f.lower().endswith("_t1.nii") and "t1ce" not in f.lower():
                t1_file = os.path.join(patient_dir, f)
            elif f.lower().endswith("_seg.nii"):
                seg_file = os.path.join(patient_dir, f)
    except Exception:
        continue

    if not t1_file or not seg_file or not os.path.exists(t1_file) or not os.path.exists(seg_file):
        continue

    try:
        matched_count += 1
        # Load NIfTI volumes using nibabel
        t1_data = nib.load(t1_file).get_fdata()   # Shape: (240, 240, 155)
        seg_data = nib.load(seg_file).get_fdata() # Shape: (240, 240, 155)
        num_slices = t1_data.shape[2]             # Slice along Z-axis

        for z in range(num_slices):
            raw_slice_t1 = t1_data[:, :, z]
            raw_slice_seg = seg_data[:, :, z]

            # Skip completely empty background slices to reduce dataset noise
            if raw_slice_t1.max() == 0 or np.all(raw_slice_t1 == raw_slice_t1[0, 0]):
                continue

            # 💡 CRITICAL ORIENTATION CORRECTION:
            # Transpose (X,Y) to (Y,X) to match PIL row/col format, then flip vertically
            slice_t1 = np.flipud(raw_slice_t1.T)
            slice_seg = np.flipud(raw_slice_seg.T)

            # Calculate the dominant tumor class in this 2D slice
            # Labels: 0=Healthy, 1=Necrotic/Core, 2=Edema, 4=Enhancing Tumor (Remapped to 3)
            unique, counts = np.unique(slice_seg[slice_seg > 0], return_counts=True)
            if len(unique) == 0:
                label = 0  # Class 0: Healthy tissue / No tumor
            else:
                raw_label = int(unique[counts.argmax()])
                label = 3 if raw_label == 4 else raw_label

            # Robust Intensity Normalization using 99th percentile clipping
            # This shields your images against out-of-range bright artifacts 
            p99 = np.percentile(slice_t1, 99)
            s_min = slice_t1.min()
            
            if p99 > s_min:
                # Clip anything above 99th percentile to p99
                slice_clipped = np.clip(slice_t1, s_min, p99)
                # Scale smoothly to standard 8-bit image depth (0-255)
                slice_norm = ((slice_clipped - s_min) / (p99 - s_min) * 255).astype("uint8")
            else:
                continue

            # Save the correctly oriented matrix slice as a PNG
            fname = f"{patient}_z{z:03d}.png"
            Image.fromarray(slice_norm).convert("RGB").save(os.path.join(images_out_dir, fname))
            
            records.append({
                "filename": fname,
                "label": label
            })
            
    except Exception as e:
        print(f"⚠️ Skipping corrupt volume sequence for {patient}: {e}")
        continue

print(f"\n[Status] Successfully processed {matched_count}/{len(patient_dirs)} patient records.")

# =========================================================================
# EXPORT METADATA CSV INDEX
# =========================================================================
df = pd.DataFrame(records)
labels_csv_path = os.path.join(output_root, "labels.csv")
df.to_csv(labels_csv_path, index=False)

print(f"📦 Total 2D images created: {len(df)}")
print(f"📄 Verified CSV file location: {labels_csv_path}")