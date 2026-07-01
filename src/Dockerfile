# =============================================================================
# Dockerfile — updated for RTX 5070 Ti (CUDA 12.4)
# =============================================================================
# Build:   docker build -t medvit-trainer:v1 .
# Push:    docker push your-dockerhub-username/medvit-trainer:v1
# Test:    docker run --gpus all --rm medvit-trainer:v1 --help
# =============================================================================

# -----------------------------------------------------------------------------
# LAYER 1 — Base image (updated from cuda11.8 → cuda12.4)
# -----------------------------------------------------------------------------
# PyTorch 2.5.1 + CUDA 12.4 + cuDNN 9
# Your RTX 5070 Ti has CUDA 13.2 drivers installed.
# CUDA is BACKWARDS COMPATIBLE — a 13.2 driver runs 12.4 containers perfectly.
# Never match the container CUDA version to the driver version exactly —
# you just need container version <= driver version.
# -----------------------------------------------------------------------------
FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

# -----------------------------------------------------------------------------
# LAYER 2 — System dependencies
# -----------------------------------------------------------------------------
WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++ \
    python3-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# LAYER 3 — Python dependencies
# -----------------------------------------------------------------------------
# Copy requirements BEFORE code — so this layer is cached and only
# re-runs when requirements.txt changes, not on every code edit.
# -----------------------------------------------------------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# -----------------------------------------------------------------------------
# LAYER 4 — Application code
# -----------------------------------------------------------------------------
COPY train.py          .
COPY firebase_logger_v2.py .
COPY local_dispatch.py  .
COPY dataset_loader.py  .
COPY evaluate_checkpoints.py .
COPY explain_checkpoints.py .
COPY thesis_analysis.py .


# -----------------------------------------------------------------------------
# LAYER 5 — Entrypoint
# -----------------------------------------------------------------------------
ENTRYPOINT ["python", "train.py"]
CMD ["--help"]
