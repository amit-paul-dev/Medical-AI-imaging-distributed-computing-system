"""
dataset_loader.py
-----------------
Returns a PyTorch Dataset object for any supported medical imaging dataset.
train.py calls get_dataset() and gets back something it can wrap in a DataLoader.

Each dataset class follows the same pattern:
    __len__()        -> how many samples
    __getitem__(i)   -> (image_tensor, label_int)

The image_tensor is always shape (3, img_size, img_size), float32, normalised.
The label_int is always an integer class index starting from 0.

Supported datasets:
    chestxray14  — NIH ChestX-ray14, 14 thorax pathology classes
    ham10000     — HAM10000 skin lesion, 7 classes
    isic2020     — ISIC 2020 melanoma detection, 2 classes
    brats2021    — BraTS 2021 brain tumour (simplified to 4 MRI slice classes)

Expected folder structure on disk (mounted at --dataset_path):
    chestxray14/
        images/          <- all ~112k .png files
        labels.csv       <- columns: filename, label (0-13)

    ham10000/
        images/          <- .jpg files
        labels.csv       <- columns: filename, label (0-6)

    isic2020/
        images/
        labels.csv       <- columns: filename, label (0=benign, 1=malignant)

    brats2021/
        images/          <- 2-D slice .png files extracted from MRI volumes
        labels.csv       <- columns: filename, label (0-3)

For BraTS you need to pre-process the 3-D NIfTI volumes into 2-D slices.
A preprocessing script is provided at the bottom of this file.
"""

import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


# ===========================================================================
# TRANSFORMS
# ===========================================================================

def get_transforms(img_size: int, is_train: bool):
    """
    Returns a torchvision transform pipeline.

    Training transforms include data augmentation — random flips, rotations,
    colour jitter — to artificially increase the effective dataset size and
    make the model more robust to real-world variation.

    Validation transforms are deterministic (no randomness) — we only
    resize and normalise, so every run gives the same val metrics.

    Normalisation values [0.485, 0.456, 0.406] and [0.229, 0.224, 0.225]
    are the ImageNet mean and std. We use them even for medical images
    because our models start from ImageNet pretrained weights, so the
    model expects inputs in this distribution.
    """
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])

    if is_train:
        return T.Compose([
            T.Resize((img_size + 32, img_size + 32)),  # resize slightly larger
            T.RandomCrop(img_size),                    # then random crop
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.2),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            T.ToTensor(),   # converts PIL image (H,W,C) uint8 → tensor (C,H,W) float [0,1]
            normalize,
        ])
    else:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            normalize,
        ])


# ===========================================================================
# BASE DATASET CLASS
# ===========================================================================

class MedicalImageDataset(Dataset):
    """
    Generic dataset for any medical imaging dataset that follows the
    standard folder + CSV label format described at the top of this file.

    PyTorch's Dataset contract requires implementing __len__ and __getitem__.
    The DataLoader in train.py calls these automatically.
    """

    def __init__(self, root: str, img_size: int, is_train: bool = True):
        """
        root     : path to dataset folder (e.g. /data/chestxray14)
        img_size : target image dimensions (e.g. 224 for most ViT models)
        is_train : True = use augmentation, False = no augmentation
        """
        self.root      = root
        self.transform = get_transforms(img_size, is_train)

        # Read the labels CSV
        labels_path = os.path.join(root, "labels.csv")
        self.df = pd.read_csv(labels_path)
        # Expected columns: "filename", "label"
        # filename is relative to root/images/

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        Returns one (image, label) pair.

        PIL is used to open images because torchvision transforms work with
        PIL Images. convert("RGB") ensures grayscale X-rays get 3 channels
        (duplicating the single channel) — required because pretrained
        ImageNet models expect 3-channel input.
        """
        row = self.df.iloc[idx]

        img_path = os.path.join(self.root, "images", row["filename"])
        image = Image.open(img_path).convert("RGB")

        label = int(row["label"])

        image = self.transform(image)

        return image, label


# ===========================================================================
# DATASET-SPECIFIC CLASSES
# (These exist to add any dataset-specific quirks, like class label remapping)
# ===========================================================================

class ChestXray14Dataset(MedicalImageDataset):
    """
    NIH ChestX-ray14
    14 classes: Atelectasis, Cardiomegaly, Effusion, Infiltration,
                Mass, Nodule, Pneumonia, Pneumothorax, Consolidation,
                Edema, Emphysema, Fibrosis, Pleural Thickening, Hernia
    Download: https://nihcc.app.box.com/v/ChestXray-NIHCC
    ~112,000 frontal-view chest X-ray images of 30,805 patients
    """
    CLASS_NAMES = [
        "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
        "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation",
        "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"
    ]
    NUM_CLASSES = 14


class HAM10000Dataset(MedicalImageDataset):
    """
    HAM10000 (Human Against Machine with 10000 training images)
    7 classes of skin lesions:
        0: akiec  — Actinic keratoses and intraepithelial carcinoma
        1: bcc    — Basal cell carcinoma
        2: bkl    — Benign keratosis-like lesions
        3: df     — Dermatofibroma
        4: mel    — Melanoma
        5: nv     — Melanocytic nevi (most common)
        6: vasc   — Vascular lesions
    Download: https://www.kaggle.com/datasets/kmader/skin-lesion-analysis-toward-melanoma-detection
    ~10,000 dermoscopy images
    """
    CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    NUM_CLASSES = 7


class ISIC2020Dataset(MedicalImageDataset):
    """
    ISIC 2020 Challenge — Melanoma Detection
    Binary classification: 0 = benign, 1 = malignant
    ~33,000 dermoscopy images — HEAVILY imbalanced (~98% benign)
    Download: https://www.kaggle.com/c/siim-isic-melanoma-classification
    """
    CLASS_NAMES = ["benign", "malignant"]
    NUM_CLASSES = 2


class BraTS2021Dataset(MedicalImageDataset):
    """
    BraTS 2021 — Brain Tumour Segmentation
    In this simplified setup we treat it as a 4-class classification
    of 2-D MRI slices (axial plane):
        0: no tumour
        1: necrotic tumour core
        2: peritumoral edema
        3: enhancing tumour
    Raw data: 3-D NIfTI volumes (.nii.gz)
    You need to run the preprocessing script below to create 2-D slices + CSV.
    Download: https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1
    """
    CLASS_NAMES = ["no_tumour", "necrotic_core", "edema", "enhancing"]
    NUM_CLASSES = 4

class CPChildDataset(Dataset):
    """
    CP-CHILD Colonoscopy Polyp dataset
    3 classes: Normal (0), Polyp (1), Others (2)
    Structure: root/Train|Test/ClassName/image.jpg
    """
    CLASS_NAMES = ["Normal", "Polyp", "Others"]
    NUM_CLASSES = 3

    def __init__(self, root: str, img_size: int, is_train: bool = True):
        self.root      = root
        self.transform = get_transforms(img_size, is_train)

        labels_path = os.path.join(root, "labels.csv")
        df = pd.read_csv(labels_path)

        # Use the correct split
        split = "Train" if is_train else "Test"
        self.df = df[df["split"] == split].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # filename is already Train/Normal/image.jpg
        img_path = os.path.join(self.root, row["filename"])
        image = Image.open(img_path).convert("RGB")
        label = int(row["label"])
        return self.transform(image), label

# ===========================================================================
# FACTORY FUNCTION
# ===========================================================================

DATASET_REGISTRY = {
    "chestxray14": ChestXray14Dataset,
    "ham10000":    HAM10000Dataset,
    "isic2020":    ISIC2020Dataset,
    "brats2021":   BraTS2021Dataset,
    "cpchild":     CPChildDataset,
}

def get_dataset(name: str, root: str, img_size: int,
                is_train: bool = True) -> Dataset:
    """
    The function train.py actually calls.
    Returns a Dataset instance for the given name.

    Using a registry dict instead of if/elif means adding a new dataset
    only requires adding one line to DATASET_REGISTRY — no changes to train.py.
    """
    if name not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset '{name}'. "
            f"Available: {list(DATASET_REGISTRY.keys())}"
        )
    cls = DATASET_REGISTRY[name]
    return cls(root=root, img_size=img_size, is_train=is_train)


# ===========================================================================
# BRATS 2021 PRE-PROCESSING HELPER
# (Run this once on each PC before training on BraTS)
# ===========================================================================

def preprocess_brats(nifti_root: str, output_root: str, slice_axis: int = 2):
    """
    Converts BraTS 3-D NIfTI volumes into 2-D PNG slices + labels.csv.

    BraTS raw data comes as 3-D MRI volumes (x, y, z) in .nii.gz format.
    Our model expects 2-D images, so we slice along the axial (z) axis.

    Run once: python dataset_loader.py --preprocess_brats
    (or just call this function in a separate script)

    nifti_root  : folder containing BraTS patient subfolders
    output_root : where to write images/ and labels.csv
    """
    try:
        import nibabel as nib
    except ImportError:
        print("Install nibabel: pip install nibabel")
        return

    os.makedirs(os.path.join(output_root, "images"), exist_ok=True)
    records = []

    for patient in sorted(os.listdir(nifti_root)):
        patient_dir = os.path.join(nifti_root, patient)
        if not os.path.isdir(patient_dir):
            continue

        # Load the segmentation mask to get per-slice labels
        seg_file = os.path.join(patient_dir, f"{patient}_seg.nii.gz")
        t1_file  = os.path.join(patient_dir, f"{patient}_t1.nii.gz")
        if not os.path.exists(seg_file) or not os.path.exists(t1_file):
            continue

        seg = nib.load(seg_file).get_fdata()   # shape (240, 240, 155)
        t1  = nib.load(t1_file).get_fdata()

        num_slices = seg.shape[slice_axis]
        for z in range(num_slices):
            slice_seg = seg[:, :, z]
            slice_t1  = t1[:, :, z]

            # Determine the dominant tumour class in this slice
            unique, counts = np.unique(slice_seg[slice_seg > 0], return_counts=True)
            if len(unique) == 0:
                label = 0   # no tumour
            else:
                label = int(unique[counts.argmax()])  # most common tumour region

            # Normalise the T1 slice to 0-255 for saving as PNG
            s_min, s_max = slice_t1.min(), slice_t1.max()
            if s_max > s_min:
                slice_norm = ((slice_t1 - s_min) / (s_max - s_min) * 255).astype("uint8")
            else:
                slice_norm = np.zeros_like(slice_t1, dtype="uint8")

            # Save slice as PNG
            fname = f"{patient}_z{z:03d}.png"
            Image.fromarray(slice_norm).save(
                os.path.join(output_root, "images", fname)
            )
            records.append({"filename": fname, "label": label})

    pd.DataFrame(records).to_csv(
        os.path.join(output_root, "labels.csv"), index=False
    )
    print(f"[BraTS Preprocess] Done. {len(records)} slices written to {output_root}")
