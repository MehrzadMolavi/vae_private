#!/usr/bin/env bash
#SBATCH --job-name=c2mci-autoencoder
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%x-%j.out

# Submit from this project's root:
#   sbatch gpu.sh
#   sbatch gpu.sh configs/my_experiment.yaml --data practice/representations/my_data.npz
# C2MCI_PYENV_ENV selects a pyenv environment (default: vae_py313).
# Set C2MCI_PYENV_ENV='' to use Python from an already activated environment.
set -eo pipefail

# Slurm executes a copy from its spool directory, so use the submission
# directory to locate this project. C2MCI_ROOT can specify a shared checkout.
cluster_submit_dir="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
if [[ -n "${C2MCI_ROOT:-}" ]]; then
    cluster_repo_root="$C2MCI_ROOT"
elif [[ -f "$cluster_submit_dir/cli.py" && -f "$cluster_submit_dir/autoencoder/pipeline.py" ]]; then
    cluster_repo_root="$cluster_submit_dir"
elif cluster_repo_root="$(git -C "$cluster_submit_dir" rev-parse --show-toplevel 2>/dev/null)"; then
    :
else
    echo "Cannot locate C2MCI. Submit from this project's root or set C2MCI_ROOT." >&2
    exit 2
fi
cd "$cluster_repo_root"
if [[ ! -f cli.py || ! -f autoencoder/pipeline.py ]]; then
    echo "C2MCI_ROOT must contain the new top-level cli.py and autoencoder/pipeline.py." >&2
    exit 2
fi

cluster_config="${1:-configs/autoencoder.yaml}"
if [[ $# -gt 0 ]]; then
    shift
fi
if [[ ! -r "$cluster_config" ]]; then
    echo "Cannot read configuration: $cluster_config (relative paths use $PWD)." >&2
    exit 2
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

cluster_environment="${C2MCI_PYENV_ENV-vae_py313}"
if [[ -n "$cluster_environment" ]]; then
    export PYENV_ROOT="${PYENV_ROOT:-$HOME/.pyenv}"
    export PATH="$PYENV_ROOT/bin:$PATH"
    if ! command -v pyenv >/dev/null 2>&1; then
        echo "pyenv is unavailable. Activate your cluster environment and set C2MCI_PYENV_ENV=''." >&2
        exit 2
    fi
    export PYENV_VERSION="$cluster_environment"
    cluster_python=(pyenv exec python)
else
    cluster_python=(python)
fi

echo "Job: ${SLURM_JOB_ID:-local} | repository: $PWD"
echo "Config: $cluster_config | CPUs: ${SLURM_CPUS_PER_TASK:-unknown}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# Validate the actual CLI arguments, CUDA, and persisted input before training.
"${cluster_python[@]}" -c '
from pathlib import Path
import sys
import torch
from cli import build_parser
from config import load_config, resolve_device
from preprocessing import get_batch_adapter

args = build_parser().parse_args(["nhc", "train", "--config", sys.argv[1], *sys.argv[2:]])
settings = load_config(args.config)
get_batch_adapter(settings.data.batch_adapter)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check the GPU allocation and the PyTorch environment.")
if resolve_device(settings.device).type != "cuda":
    raise SystemExit("The GPU job requires runtime.device: auto or a CUDA device in the YAML.")
data_path = Path(args.data if args.data is not None else settings.data.path).expanduser()
if not data_path.is_file():
    raise SystemExit(
        f"Representation archive is missing: {data_path}\n"
        "Generate it once in a CPU allocation with:\n"
        "python -m cli nhc generate-representations --config configs/data.yaml"
    )
print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | GPU: {torch.cuda.get_device_name(0)}")
print(f"Representations: {data_path.resolve()}")
print(f"Checkpoint: {settings.path_model_save}")
' "$cluster_config" "$@"

exec "${cluster_python[@]}" -u -m cli nhc train --config "$cluster_config" "$@"
