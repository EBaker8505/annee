#!/bin/bash

set -euo pipefail

# ============================================================
# Creates the Conda environment and then installs the required
# CUDA-enabled PyTorch wheels from the official PyTorch index.
#
# PyTorch:
#   2.6.0
# CUDA:
#   12.6
# ============================================================

ENV_NAME="annee"

PYTORCH_VERSION="2.6.0"
TORCHVISION_VERSION="0.21.0"
TORCHAUDIO_VERSION="2.6.0"

CUDA_VERSION="cu126"
PYTORCH_INDEX="https://download.pytorch.org/whl/${CUDA_VERSION}"

echo "============================================================="
echo "Creating Conda environment: ${ENV_NAME}"
echo "============================================================="

# Fail clearly if environment.yml is missing
if [[ ! -f "environment.yml" ]]; then
    echo "ERROR: environment.yml not found."
    echo "Run this script from the directory containing environment.yml."
    exit 1
fi

# Check that conda is available
if ! command -v conda &> /dev/null; then
    echo "ERROR: conda was not found in PATH."
    exit 1
fi

# Check whether the environment already exists
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "Environment '${ENV_NAME}' already exists."
    echo
    read -r -p "Remove and recreate it? [y/N] " response

    if [[ "${response}" =~ ^[Yy]$ ]]; then
        echo "Removing existing environment..."
        conda env remove -n "${ENV_NAME}" -y
    else
        echo "Keeping existing environment."
    fi
fi

# Create the Conda environment.
#
# IMPORTANT:
# environment.yml must NOT contain torch/torchvision/torchaudio
# entries. Those are installed explicitly below from the
# official PyTorch CUDA wheel repository.
conda env create -f environment.yml

echo
echo "============================================================"
echo "Installing CUDA-enabled PyTorch"
echo "============================================================"

# Conda activation does not reliably work inside a non-interactive
# shell unless conda.sh is sourced explicitly.
#
# Locate the current Conda installation and initialise it.
CONDA_BASE="$(conda info --base)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"

conda activate "${ENV_NAME}"

echo
echo "Installing:"
echo "  torch       = ${PYTORCH_VERSION}+${CUDA_VERSION}"
echo "  torchvision = ${TORCHVISION_VERSION}+${CUDA_VERSION}"
echo "  torchaudio  = ${TORCHAUDIO_VERSION}+${CUDA_VERSION}"
echo
echo "PyTorch index:"
echo "  ${PYTORCH_INDEX}"
echo

python -m pip install \
    "torch==${PYTORCH_VERSION}+${CUDA_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}+${CUDA_VERSION}" \
    "torchaudio==${TORCHAUDIO_VERSION}+${CUDA_VERSION}" \
    --index-url "${PYTORCH_INDEX}"

echo
echo "============================================================"
echo "Verifying installation"
echo "============================================================"

python - <<'PY'
import torch

print(f"PyTorch version : {torch.__version__}")
print(f"CUDA version    : {torch.version.cuda}")
print(f"CUDA available  : {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU             : {torch.cuda.get_device_name(0)}")
    print(f"GPU count       : {torch.cuda.device_count()}")
else:
    print("WARNING: CUDA is not available to PyTorch.")
PY

echo
echo "============================================================"
echo "Environment '${ENV_NAME}' successfully created."
echo "============================================================"
echo
echo "Activate it with:"
echo
echo "    conda activate ${ENV_NAME}"
echo