"""
train.py
--------
The single entry point for every training job.
This file runs inside the Docker container on each lab PC.

It is model-agnostic and dataset-agnostic — the actual model and dataset
are selected at runtime via command-line arguments, so the same script
handles ViT-Base on ChestX-ray14 AND ResNet-50 on HAM10000 AND every
other combination without any code changes.

Typical invocation (from dispatch.py via SSH):
    docker run --gpus all \
      -v /home/labpc/datasets:/data \
      -e FIREBASE_KEY_JSON="..." \
      ml-trainer:v1 \
      --model vit_base_patch16_224 \
      --dataset chestxray14 \
      --dataset_path /data/chestxray14 \
      --epochs 50 \
      --batch_size 32 \
      --lr 1e-4 \
      --num_classes 14 \
      --job_id job_001
"""

import argparse
import time
import traceback
import warnings
import torch
import torch.nn as nn
import timm                         # one library gives ALL ViT and CNN models
import numpy as np
from torch.amp import GradScaler, autocast   # mixed precision training
from torch.utils.data import DataLoader, random_split
from torchmetrics import Accuracy, AUROC, F1Score, CohenKappa, ConfusionMatrix

import json

from firebase_logger_v2 import init_firebase, FirebaseLogger
from dataset_loader import get_dataset        # see dataset_loader.py below


# ===========================================================================
# 1. ARGUMENT PARSING
# ===========================================================================

def parse_args():
    """
    All training hyper-parameters and job metadata come in as CLI arguments.

    Why not a config file?
      CLI args are easier to pass through SSH and docker run commands.
      dispatch.py constructs these strings programmatically.
    """
    p = argparse.ArgumentParser(description="Medical imaging model trainer")

    # --- Job identity ---
    p.add_argument("--job_id",    type=str, required=True,
                   help="Unique ID for this job, e.g. 'job_001'. "
                        "Used as the Firestore document key.")

    # --- Model ---
    p.add_argument("--model",     type=str, required=True,
                   help="Any timm model name. Examples: "
                        "vit_base_patch16_224, resnet50, "
                        "efficientnet_b4, swin_tiny_patch4_window7_224, "
                        "densenet121, deit_small_patch16_224")

    # --- Dataset ---
    p.add_argument("--dataset",      type=str, required=True,
                   help="Dataset key: chestxray14 | ham10000 | isic2020 | brats2021")
    p.add_argument("--dataset_path", type=str, required=True,
                   help="Path inside the container where the dataset is mounted. "
                        "e.g. /data/chestxray14")
    p.add_argument("--num_classes",  type=int, required=True,
                   help="Number of output classes. "
                        "chestxray14=14, ham10000=7, isic2020=2, brats2021=4")

    # --- Training hyper-parameters ---
    p.add_argument("--epochs",      type=int,   default=50)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--lr",          type=float, default=1e-4,
                   help="Initial learning rate for AdamW optimiser")
    p.add_argument("--img_size",    type=int,   default=224,
                   help="Image size to resize to. Most ViT models need 224.")
    p.add_argument("--val_split",   type=float, default=0.2,
                   help="Fraction of training data used for validation")
    p.add_argument("--patience",    type=int,   default=10,
                   help="Early stopping patience in epochs")

    # --- Misc ---
    p.add_argument("--num_workers", type=int,   default=4,
                   help="DataLoader worker processes. 4 is safe for most lab PCs.")
    p.add_argument("--seed",        type=int,   default=42)

    return p.parse_args()


# ===========================================================================
# 2. MODEL LOADING
# ===========================================================================

def load_model(model_name: str, num_classes: int) -> nn.Module:
    """
    Uses the `timm` (PyTorch Image Models) library to load any model by name.

    timm gives you ~700 pretrained models with a single function call.
    It automatically replaces the classification head with one that outputs
    `num_classes` logits, so we don't need to manually edit the model.

    pretrained=True downloads ImageNet weights — this gives us transfer
    learning for free, which is especially important for medical imaging
    where datasets are small.

    Example model names and their families:
      ViT family  : vit_base_patch16_224, vit_large_patch16_224,
                    deit_small_patch16_224, deit_base_patch16_224
      Swin family : swin_tiny_patch4_window7_224, swin_base_patch4_window7_224
      ResNet      : resnet50, resnet101
      EfficientNet: efficientnet_b0 through efficientnet_b7, efficientnet_b4
      DenseNet    : densenet121, densenet169
    """
    print(f"[Model] Loading '{model_name}' with {num_classes} output classes...")
    model = timm.create_model(
        model_name,
        pretrained=True,       # download ImageNet weights
        num_classes=num_classes
    )
    # Count parameters for logging — good to know for the thesis
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Model] {model_name} loaded — {n_params:.1f}M parameters")
    return model


# ===========================================================================
# 3. TRAINING LOOP
# ===========================================================================

def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    """
    Runs one full pass over the training DataLoader.

    Key concept — Mixed Precision Training (AMP):
      GPUs compute float16 (half precision) much faster than float32.
      But gradients can underflow to zero in float16.
      PyTorch's AMP solution:
        - Forward pass runs in float16  → fast
        - Loss scaling prevents underflow
        - Gradient unscaling before optimizer step → accurate
      Result: ~2x speedup on modern GPUs, same accuracy.

    autocast() : context manager that automatically casts ops to float16
    scaler     : GradScaler that scales the loss up before backward(),
                 then unscales before optimizer.step()
    """
    model.train()   # sets BatchNorm and Dropout to training mode
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()   # clear gradients from previous batch

        # --- Forward pass with mixed precision ---
        with autocast(device_type="cuda"):
            outputs = model(images)         # shape: (batch_size, num_classes)
            loss = criterion(outputs, labels)

        # --- Backward pass with loss scaling ---
        scaler.scale(loss).backward()       # scaled gradients
        scaler.step(optimizer)              # unscale + optimizer step
        scaler.update()                     # adjust scale factor

        # --- Accumulate metrics ---
        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

        if batch_idx % 20 == 0:
            print(f"  Batch {batch_idx}/{len(loader)} — "
                  f"loss: {loss.item():.4f}")

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


# ===========================================================================
# 4. VALIDATION LOOP
# ===========================================================================

def validate(model, loader, criterion, device, num_classes: int):
    """
    Runs one pass over the validation set with no gradient computation.

    torch.no_grad() tells PyTorch not to build the computation graph,
    saving memory and time during evaluation.

    Returns both simple accuracy AND all predictions + probabilities,
    because we need the probabilities later to compute AUC-ROC.
    """
    model.eval()    # sets BatchNorm and Dropout to evaluation mode
    total_loss = 0.0
    all_preds   = []   # will become shape (N,)
    all_probs   = []   # will become shape (N, num_classes) — for AUC-ROC
    all_labels  = []   # will become shape (N,)

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)               # raw logits
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)

            probs = torch.softmax(outputs, dim=1) # convert logits → probabilities
            preds = probs.argmax(dim=1)

            all_preds.append(preds.cpu())
            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())

    # Concatenate all batches into single tensors
    all_preds  = torch.cat(all_preds)
    all_probs  = torch.cat(all_probs)
    all_labels = torch.cat(all_labels)

    avg_loss = total_loss / len(all_labels)
    val_acc  = (all_preds == all_labels).float().mean().item()

    return avg_loss, val_acc, all_preds, all_probs, all_labels


# ===========================================================================
# 5. METRIC COMPUTATION
# ===========================================================================

def compute_metrics(preds, probs, labels, num_classes: int, device) -> dict:
    preds  = preds.to(device)
    probs  = probs.to(device)
    labels = labels.to(device)

    task = "multiclass"

    acc = Accuracy(task=task, num_classes=num_classes).to(device)
    auc = AUROC(task=task,    num_classes=num_classes).to(device)
    f1  = F1Score(task=task,  num_classes=num_classes, average="macro").to(device)
    kap = CohenKappa(task=task, num_classes=num_classes).to(device)
    cm  = ConfusionMatrix(task=task, num_classes=num_classes).to(device)
    f1_per = F1Score(task=task, num_classes=num_classes, average="none").to(device)

    # 1. Base scalar metrics (Completely safe for Firestore)
    metrics = {
        "accuracy":     acc(preds, labels).item(),
        "auc_roc":      auc(probs, labels).item(),
        "f1_macro":     f1(preds, labels).item(),
        "cohen_kappa":  kap(preds, labels).item(),
    }

    # 2. UNPACK F1_PER_CLASS INTO INDIVIDUAL SCALARS INSTEAD OF A LIST
    f1_per_list = f1_per(preds, labels).tolist()
    for class_idx, score in enumerate(f1_per_list):
        metrics[f"class_{class_idx}_f1"] = float(score)

    # 3. Convert the 2D confusion matrix to a nested list, then JSON-fy it to a string
    cm_list = cm(preds, labels).cpu().numpy().tolist()
    confusion_matrix = json.dumps(cm_list)

    return metrics, confusion_matrix

# ===========================================================================
# 6. EARLY STOPPING
# ===========================================================================

class EarlyStopping:
    """
    Stops training if validation loss doesn't improve for `patience` epochs.

    Why early stopping?
      Prevents overfitting. Medical imaging datasets are often small,
      so models can memorise the training set after too many epochs.

    How it works:
      We track the best validation loss seen so far.
      Every epoch, if val_loss is worse than best + delta, we increment
      a counter. If the counter hits `patience`, we set self.stop = True.
      If val_loss improves, we save the model weights.

    best_weights: we always save the weights from the best epoch,
      not the last epoch — this matters because the last epoch may be
      overfit. At the end we load these saved weights back.
    """
    def __init__(self, patience=10, delta=1e-4):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_loss = float("inf")
        self.stop = False
        self.best_weights = None

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss - self.delta:
            # Improvement found — reset counter and save weights
            self.best_loss = val_loss
            self.counter = 0
            # deepcopy the state_dict so we have a snapshot of these weights
            import copy
            self.best_weights = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            print(f"[EarlyStopping] No improvement for {self.counter}/{self.patience} epochs")
            if self.counter >= self.patience:
                self.stop = True


def inspect_train_outputs(metrics: dict, confusion_matrix):
    """
    🔍 CRITICAL DIAGNOSTIC: Inspects the exact data types and shapes 
    of the metrics and confusion matrix generated by train.py before 
    they hit the Firebase logger.
    """
    print("\n" + "!"*60)
    print("🚨 TRAIN.PY OUTPUT DIAGNOSTIC STARTED")
    print("!"*60)
    
    print(f"Confusion Matrix Type: {type(confusion_matrix)}")
    
    print("\n--- Inspecting Metrics Dictionary Keys and Types ---")
    for k, v in metrics.items():
        type_name = type(v).__name__
        print(f"Key: '{k}' | Type: {type(v)} | Type Name string: '{type_name}'")
        
        # If it is a dictionary, peek inside it
        if isinstance(v, dict):
            print(f"  ↳ ⚠️ WARNING: '{k}' is a nested dictionary!")
            for sub_k, sub_v in v.items():
                print(f"    ↳ Sub-Key: '{sub_k}' | Sub-Type: {type(sub_v)}")
                
        # If it is a list, PyTorch Tensor, or NumPy array, check dimensions
        try:
            import numpy as np
            import torch
            if isinstance(v, (list, np.ndarray, torch.Tensor)):
                # Safely get shape depending on the type
                if isinstance(v, torch.Tensor):
                    shape = v.shape
                    dims = len(shape)
                elif isinstance(v, np.ndarray):
                    shape = v.shape
                    dims = len(shape)
                else: # standard python list
                    arr = np.array(v)
                    shape = arr.shape
                    dims = len(shape)
                    
                if dims > 1:
                    print(f"  ↳ ❌ CRITICAL: '{k}' is a MULTI-DIMENSIONAL array! Shape: {shape}")
        except Exception as e:
            print(f"  ↳ (Could not parse shape for '{k}': {e})")

    print("!"*60)
    print("🚨 END OF TRAIN.PY DIAGNOSTIC")
    print("!"*60 + "\n")

# ===========================================================================
# 7. MAIN FUNCTION
# ===========================================================================

def main():
    args = parse_args()

    # --- Reproducibility ---
    # Setting the seed means if you re-run the same job, you get the same
    # train/val split and the same weight initialisation order.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # --- Device setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Device] Using: {device} ({gpu_info})")

    # --- Firebase setup ---
    # This is the first thing we do so we can report failures remotely too
    db = init_firebase()
    logger = FirebaseLogger(
        db=db,
        job_id=args.job_id,
        model=args.model,
        dataset=args.dataset,
        extra_info={
            "epochs":     args.epochs,
            "batch_size": args.batch_size,
            "lr":         args.lr,
            "img_size":   args.img_size,
        }
    )

    # Wrap everything in try/except so failures get reported to Firebase
    try:
        start_time = time.time()

        # --- Load dataset ---
        # get_dataset() returns a PyTorch Dataset object
        # The dataset knows how to load images and return (image_tensor, label)
        full_dataset = get_dataset(
            name=args.dataset,
            root=args.dataset_path,
            img_size=args.img_size
        )

        # Split into train / validation
        # random_split uses the seed we set above for reproducibility
        n_val   = int(len(full_dataset) * args.val_split)
        n_train = len(full_dataset) - n_val
        train_ds, val_ds = random_split(full_dataset, [n_train, n_val])

        # DataLoader: wraps the dataset with batching, shuffling, prefetching
        # pin_memory=True: keeps data in CPU RAM in a way that's faster
        #   to transfer to the GPU (pinned/page-locked memory)
        # num_workers: background processes that load images in parallel
        #   while the GPU is busy with the current batch
        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  shuffle=True, num_workers=args.num_workers,
                                  pin_memory=True)
        val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                                  shuffle=False, num_workers=args.num_workers,
                                  pin_memory=True)

        print(f"[Data] Train: {n_train} samples | Val: {n_val} samples")

        # --- Load model ---
        model = load_model(args.model, args.num_classes)
        model = model.to(device)   # move model weights to GPU memory

        # --- Loss function with class weighting ---
        # For imbalanced datasets (like CP-CHILD where Normal=65%),
        # plain CrossEntropyLoss makes the model biased toward the majority class.
        # Class weights are inversely proportional to class frequency —
        # rarer classes get higher weight so the model pays more attention to them.
        # For balanced datasets (like HAM10000) the weights will all be ~equal,
        # so this does no harm even when the dataset isn't imbalanced.
        from collections import Counter
        # Direct RAM pull to avoid sequentially opening 112k images!
        if hasattr(full_dataset, 'df'):
            all_labels = full_dataset.df['label'].tolist()
        else:
            all_labels = [full_dataset[i][1] for i in range(len(full_dataset))]
        counts = Counter(all_labels)
        total  = sum(counts.values())
        weights = torch.tensor(
            [total / (len(counts) * counts[i]) for i in range(args.num_classes)],
            dtype=torch.float
        ).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)

        
        # --- Optimiser ---
        # AdamW = Adam with weight decay (L2 regularisation decoupled from
        # the adaptive learning rate). Standard choice for ViT models.
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                      weight_decay=1e-4)

        # --- Learning rate scheduler ---
        # CosineAnnealingLR: smoothly decays the LR from `lr` down to
        # near-zero following a cosine curve over T_max epochs.
        # Better than a fixed LR — model converges more smoothly.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs
        )

        # --- Mixed precision scaler ---
        scaler = GradScaler(device="cuda")

        # --- Early stopping ---
        early_stopper = EarlyStopping(patience=args.patience)

        # --- Mark job as running in Firebase ---
        logger.set_running(gpu_info=gpu_info)

        # -----------------------------------------------------------------------
        # TRAINING LOOP
        # -----------------------------------------------------------------------
        print(f"\n{'='*60}")
        print(f"  Starting training: {args.model} on {args.dataset}")
        print(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
        print(f"{'='*60}\n")

        for epoch in range(1, args.epochs + 1):
            print(f"\n--- Epoch {epoch}/{args.epochs} ---")

            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion, scaler, device
            )
            val_loss, val_acc, _, _, _ = validate(
                model, val_loader, criterion, device, args.num_classes
            )

            # Step the LR scheduler at the end of each epoch
            scheduler.step()

            current_lr = scheduler.get_last_lr()[0]
            print(f"  train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
                  f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
                  f"lr={current_lr:.2e}")

            # Log this epoch to Firebase (dashboard shows live curves)
            logger.log_epoch(epoch, train_loss, val_loss, val_acc)

            # Check early stopping
            early_stopper(val_loss, model)
            if early_stopper.stop:
                print(f"[EarlyStopping] Triggered at epoch {epoch}")
                break

       # Restore best weights (from the epoch with lowest val_loss)
        if early_stopper.best_weights:
            model.load_state_dict(early_stopper.best_weights)
            print("[EarlyStopping] Best weights restored.")
        
        # -----------------------------------------------------------------------
        # 💾 BACKUP LOCAL WEIGHTS TO YOUR D: DRIVE
        # -----------------------------------------------------------------------
        checkpoint_path = f"/data/{args.job_id}_best.pth"
        print(f"[Backup] Saving local weights checkpoint to {checkpoint_path}...")
        try:
            torch.save(model.state_dict(), checkpoint_path)
            print("✅ Weight backup successfully saved directly to your host machine!")
        except Exception as e:
            print(f"⚠️ Warning: Could not save local weight backup: {e}")
        # -----------------------------------------------------------------------
        
        # -----------------------------------------------------------------------
        # FINAL EVALUATION on the full validation set
        # -----------------------------------------------------------------------
        print("\n[Eval] Running final evaluation...")
        _, _, preds, probs, labels = validate(
            model, val_loader, criterion, device, args.num_classes
        )

        # 🚨 YOU NEED THIS LINE HERE:
        metrics, confusion_matrix = compute_metrics(preds, probs, labels, args.num_classes, device)

        print(f"❤️❤️ printing metrics: {metrics}")

        training_time_mins = (time.time() - start_time) / 60.0

        print(f"\n[Results] accuracy={metrics['accuracy']:.4f}  "
              f"auc_roc={metrics['auc_roc']:.4f}  "
              f"f1_macro={metrics['f1_macro']:.4f}  "
              f"cohen_kappa={metrics['cohen_kappa']:.4f}")
        print(f"[Results] Training time: {training_time_mins:.1f} minutes")

        # 🔍 Call the diagnostic function here:
        print("\n[Diagnostic] Inspecting train.py outputs before logging to Firebase...")
        inspect_train_outputs(metrics, confusion_matrix)
        

        # Push final results to Firebase
        logger.log_final(metrics, confusion_matrix, training_time_mins)

    except Exception as e:
        # Any crash gets reported to Firebase with the full traceback
        # so you can debug from your laptop without SSH-ing in
        tb = traceback.format_exc()
        logger.set_failed(error_message=str(e) + "\n\n" + tb)
        raise   # re-raise so Docker records a non-zero exit code


if __name__ == "__main__":
    main()
