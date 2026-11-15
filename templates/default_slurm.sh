#!/bin/bash

#SBATCH --job-name={name}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=outputs/{name}_train_%j.out

## set CUDA_VISIBLE_DEVICE to 0 when using the GPU0, and 1 when using GPU1
unset CUDA_VISIBLE_DEVICE && export CUDA_VISIBLE_DEVICE=0

## resource management
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

## add your python environment setup here. this is the example using vae_py313 environment from pyenv
export PYENV_ROOT="$HOME/.pyenv" && export PATH="$PYENV_ROOT/bin/:$PATH"
eval "$(pyenv init --path)" && eval "$(pyenv init -)"
pyenv activate vae_py313

## run the training
c2mci train {train_config}

## save the job statistics
sacct -j "$SLURM_JOB_ID" \
	    --format=JobID,JobName,State,ExitCode,Start,End,Elapsed,Timelimit,AllocNodes,AllocCPUS,ReqMem,MaxRSS,AveCPU
