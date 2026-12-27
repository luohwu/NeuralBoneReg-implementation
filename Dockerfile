# CUDA 12.8 build: its PyTorch wheels ship sm_120 (Blackwell) kernels, which the
# cu126 image lacks. Required for RTX 50-series (5080/5090, sm_120). The cu126
# image only covered up to sm_90, so those GPUs hit "no kernel image is available".
# The digest makes sure that the image stays the same: PyTorch 2.7.1, CUDA 12.8, Python 3.11, Ubuntu 22.04.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel@sha256:3d614dfd422b7e43647491cbf07d6acc516c032fc49c594a94afdebd52552fb9

WORKDIR /workspace

# Arch list for the Chamfer CUDA extension build. Covers Ampere (8.0/8.6),
# Ada / RTX 4090 (8.9), Hopper (9.0) and Blackwell / RTX 5080-5090 (12.0).
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        libgl1-mesa-glx \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Every Python package with its exact version, also those of the reconstruction.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY extensions ./extensions

RUN pip install --no-cache-dir --no-build-isolation ./extensions/chamfer_dist
