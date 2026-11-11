#!/bin/bash

#SBATCH --job-name={name}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --output={name}_train_%j.out

unset CUDA_VISIBLE_DEVICE && export CUDA_VISIBLE_DEVICE=1
export PYENV_ROOT="$HOME/.pyenv" && export PATH="$PYENV_ROOT/bin/:$PATH"
eval "$(pyenv init --path)" && eval "$(pyenv init -)"
pyenv activate vae_py313

c2mci nhc train -c {train_config} -lo {latent_out}