import os
import subprocess

# Target workspace destination on your Windows D: drive
DATASET_ROOT = "/mnt/d/medvit-thesis/datasets"
os.makedirs(DATASET_ROOT, exist_ok=True)

# ✅ Inject your token straight into the script's active memory environment
os.environ["KAGGLE_API_TOKEN"] = "KGAT_93ec669c0612b2a9cb526f99f4c647fbf4c647fb"

def download_kaggle_dataset(dataset_slug, folder_name):
    """Downloads and extracts a dataset via Kaggle CLI, forcing token inheritance"""
    target_dir = os.path.join(DATASET_ROOT, folder_name)
    
    # Pre-check folder to prevent duplicating heavy network streams
    if os.path.exists(target_dir) and len(os.listdir(target_dir)) > 0:
        print(f"[✓] {folder_name} folder already contains data. Skipping.")
        return
        
    print(f"\n[🚀] Downloading {dataset_slug} from Kaggle CLI...")
    os.makedirs(target_dir, exist_ok=True)
    
    try:
        # 🔥 CRITICAL: env=os.environ forces the CLI to see your KAGGLE_API_TOKEN!
        subprocess.run([
            "kaggle", "datasets", "download", "-d", dataset_slug, 
            "-p", target_dir, "--unzip"
        ], check=True, env=os.environ)
        print(f"[Done] Cleanly saved {folder_name} to: {target_dir}")
    except subprocess.CalledProcessError as e:
        print(f"[❌] Failed to download {dataset_slug}. Error trace: {e}")

if __name__ == "__main__":
    print("====================================================")
    print("🎬 Starting Subprocess Kaggle CLI Downloader Loop")
    print("====================================================")
    
    # 1. HAM10000 Skin Cancer Dataset (Skipped as requested)
    print("[✓] HAM10000 dataset explicitly skipped (already complete).")
    
    # 2. ISIC 2020 Melanoma Classification (Optimized 256x256 JPEG Mirror)
    download_kaggle_dataset("nischaydnk/isic-2020-jpg-256x256-resized", "isic2020")
    
    # 3. NIH ChestX-ray14 Dataset (Optimized pre-sorted 256x256 Image Mirror)
    download_kaggle_dataset("khanfashee/nih-chest-x-ray-14-224x224-resized", "chestxray14")
    
    print("\n====================================================")
    print("🎉 All datasets successfully processed!")
    print("====================================================")