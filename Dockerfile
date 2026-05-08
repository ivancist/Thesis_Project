# CUDA 12.4 + cuDNN — compatibile con driver 590 (supporta fino a CUDA 13.1)
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

WORKDIR /workspace

# Python 3.10 + dipendenze di sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3.10-dev \
        python3-pip \
        gcc \
        libgl1 \
        libglib2.0-0 \
    && ln -sf python3.10 /usr/bin/python3 \
    && ln -sf python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

# PyTorch con CUDA 12.4
RUN pip install --no-cache-dir \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu124

# PyTorch Geometric — installa dopo torch così la wheel giusta viene rilevata
RUN pip install --no-cache-dir torch_geometric
RUN TORCH=$(python3 -c "import torch; v=torch.__version__.split('+')[0]; print(v)") && \
    pip install --no-cache-dir \
        pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
        -f https://data.pyg.org/whl/torch-${TORCH}+cu124.html || true

# Resto delle dipendenze
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Il codice viene montato come volume, non copiato
# (così le modifiche ai file sono istantanee senza rebuild)