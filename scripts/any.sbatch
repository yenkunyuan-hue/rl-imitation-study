#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=11:00:00
#SBATCH --output=logs/%x_%j.out
# commands given as arguments, side by side on one card
R=$PWD; cd $R; export PYTHONPATH=$R PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2; py="singularity exec --nv $HOME/my_container.sif python"
for j in $(seq 30); do getent passwd $(id -u) >/dev/null && break; sleep 20; done          # the node sometimes does not know the user for a moment
i=0; for c in "$@"; do i=$((i + 1)); singularity exec --nv $HOME/my_container.sif bash -c "$c" & done; wait
