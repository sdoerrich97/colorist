# Production Dockerfile for Colorist Deep Learning Project
# Optimized for HPC cluster deployment via Apptainer

# ============================================================================
# Base Stage - System dependencies and Python environment
# ============================================================================
ARG PYTORCH_VERSION=2.9.1
ARG TORCHVISION_VERSION=0.24.1
ARG TORCHAUDIO_VERSION=2.9.1
ARG CUDA_VERSION=12.8.0
ARG PYTHON_VERSION=3.13

# Note: Using -cudnn tag which includes cuDNN 9.x (exact version managed by NVIDIA)
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu24.04 AS base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH=/opt/conda/bin:$PATH

# Install system dependencies
# libmagickwand-dev: Required by medmnistc (Wand Python package for image corruptions/augmentations)
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    git \
    build-essential \
    ca-certificates \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libmagickwand-dev \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install Miniconda
ARG PYTHON_VERSION
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh && \
    /bin/bash ~/miniconda.sh -b -p /opt/conda && \
    rm ~/miniconda.sh && \
    /opt/conda/bin/conda clean -ya && \
    ln -s /opt/conda/etc/profile.d/conda.sh /etc/profile.d/conda.sh && \
    echo ". /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc

# Accept Conda Terms of Service for required channels and create environment with Python
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \
    conda config --set channel_priority flexible && \
    conda config --set auto_activate_base false && \
    conda create -n colorist python=${PYTHON_VERSION} -y && \
    conda clean -ya

# Activate environment by default
ENV CONDA_DEFAULT_ENV=colorist \
    PATH=/opt/conda/envs/colorist/bin:$PATH

SHELL ["/bin/bash", "-c"]

# ============================================================================
# Dependencies Stage - Install Python packages
# ============================================================================
FROM base AS dependencies

ARG PYTORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCHAUDIO_VERSION
ARG CUDA_VERSION

# Install PyTorch with CUDA 12.8 support (official release supports CUDA 12.8).
# torchvision and torchaudio are pinned too: torchvision ships the Inception V3
# weights that FID is computed against, so letting pip resolve it freely means a
# rebuilt image can return different FID values for the same inputs. These are
# the versions the 2026-08-16 image was built with.
RUN pip install torch==${PYTORCH_VERSION} \
    torchvision==${TORCHVISION_VERSION} \
    torchaudio==${TORCHAUDIO_VERSION}

# Copy requirements file
WORKDIR /tmp/requirements
COPY requirements.txt ./

# scikit-image 0.23.2 is held for medmnistc compatibility, predates Python 3.13,
# and so is always compiled from source here. Its pyproject declares `pythran`
# with NO upper bound, and pythran >= 0.18.1 needs C++17 while scikit-image
# 0.23.2 compiles its pythran extensions with a hardcoded -std=c++14. Left alone,
# pip pulls the newest pythran and every pythran translation unit fails with
# "'is_integral_v' is not a member of 'std'".
#
# This was previously addressed with PIP_CONSTRAINT + constraints-build.txt.
# THAT DOES NOT WORK, and it failed silently: pip ignores PIP_CONSTRAINT when it
# resolves build dependencies, so the pin never bound and the image was never
# buildable from scratch. Demonstrated 2026-09-08 with PIP_CONSTRAINT naming a
# file containing `pythran<0.18.1`, which still installed pythran 0.19.0.
#
# So the build dependencies are installed explicitly and build isolation is
# turned off, which is the only way to make the pythran bound actually bind.
# scikit-image's own build-system.requires is mirrored here; keep the two in step
# if the scikit-image pin ever moves.
# numpy is pinned to the SAME range as requirements.txt on purpose. Without build
# isolation scikit-image compiles against whatever numpy is ambient, and the base
# image already carries the numpy that came with torch (2.5.3). Building against
# 2.5.3 and then letting requirements.txt downgrade to 2.2.6 at install time
# leaves a compiled extension running on an older numpy than it was built for,
# which is the wrong direction for numpy 2's forward-compatibility guarantee.
# Installing the runtime numpy first makes build-time and run-time numpy equal.
RUN pip install --no-cache-dir \
    "numpy>=2.2.0,<2.3.0" \
    "pythran<0.18.1" \
    "Cython>=3.0.4" \
    "meson-python>=0.15" \
    ninja \
    "setuptools>=67" \
    wheel \
    "packaging>=21"
RUN pip install --no-cache-dir --no-build-isolation -r requirements.txt

# ============================================================================
# Production Stage - Minimal runtime environment
# ============================================================================
FROM dependencies AS production

# Create working directory
WORKDIR /app

# Copy only necessary project files
COPY colorist/ /app/colorist/
COPY experiments/ /app/experiments/
COPY configs/ /app/configs/
COPY pyproject.toml README.md /app/

# Install the package itself. Dependencies are already present from the
# dependencies stage, so --no-deps keeps the resolved set exactly as pinned
# in requirements.txt rather than letting this step re-resolve anything.
RUN pip install --no-deps .

# Create directories for data and outputs
RUN mkdir -p /app/data \
    /app/checkpoints \
    /app/outputs \
    /app/wandb

# Set environment variables for production
ENV COLORIST_DATA_DIR=/app/data \
    COLORIST_CHECKPOINT_DIR=/app/checkpoints \
    COLORIST_OUTPUT_DIR=/app/outputs

# Non-root user for security
# Note: Container runs as colorist user, but on HPC the bind mounts
# will use the host user's UID, so file permissions work correctly
RUN useradd -m colorist && \
    chown -R colorist:colorist /app
USER colorist

# Default command
CMD ["python", "-c", "import colorist; print('Colorist is ready!')"]
