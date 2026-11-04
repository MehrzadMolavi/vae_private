#!/usr/bin/env bash
#SBATCH --job-name=c2mci-autoencoder
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

# Move to the repository directory
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Configuration and optional CLI arguments
CONFIG="${1:-configs/autoencoder.yaml}"
if [[ $# -gt 0 ]]; then
    shift
fi

# Python environment
PYTHON="$HOME/vae_env/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: Python not found: $PYTHON" >&2
    exit 1
fi

# Avoid CPU thread oversubscription
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# Job information
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Repository: $PWD"
echo "Config: $CONFIG"
echo "GPU: ${CUDA_VISIBLE_DEVICES:-unset}"

# Check CUDA availability
"$PYTHON" -c '
import torch
assert torch.cuda.is_available(), "CUDA is unavailable"
print(f"PyTorch: {torch.__version__}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
'

# Start training
exec "$PYTHON" -u -m cli nhc train --config "$CONFIG" "$@"
