#!/bin/bash
#SBATCH --job-name=ndim_20/Alpha=0.2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1 ### uses one GPU, to make it two replace 1 with 2
#SBATCH --time=00-10:00:00 ### DD-HH:MM:SS
#SBATCH --output=practice/mono_carlos_slurm-%j.out

echo "GPU allocation info:"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "SLURM_JOB_GPUS=$SLURM_JOB_GPUS"

## add your training commands here in order
python3 vae.py
