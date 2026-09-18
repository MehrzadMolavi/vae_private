#!/bin/bash
#SBATCH --job-name=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1 ### uses one GPU, to make it two replace 1 with 2

echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "SLURM_JOB_GPUS=$SLURM_JOB_GPUS"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python3 -u vae.py

