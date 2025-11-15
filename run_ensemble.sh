#!/bin/bash
#SBATCH -A mp94
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH --array=0-4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1

#SBATCH -N 1                  # one node
#SBATCH -G 1                  # one GPU
#SBATCH -n 1                  # one MPI task
#SBATCH --cpus-per-task=16    # 16 CPU threads for this task

#SBATCH -J cgyro_nn_debug
#SBATCH -o logs/cgyro_debug_%j.out
#SBATCH -e logs/cgyro_debug_%j.err

module load pytorch/2.8.0
module list

cd /pscratch/sd/a/arash/cgyro-nn/code/ST_RDNN

SEED=$SLURM_ARRAY_TASK_ID
echo "Running seed $SEED"


export OMP_NUM_THREADS=64
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
# (optional, can help with fragmentation)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

srun -n 1 python train_with_earlystop_rmse_reduced.py \
    --data ./mnt/data/myrun_phi_flux.npz \
    --Tc 64 --horizons 1 5 10 \
    --epochs 300 \
    --batch 32  --lr 1e-4 \
    --weight_decay 1e-3 --dropout 0.1 \
    --device cuda \
    --log_dir ./mnt/data/do1_c4_gp_${SEED} \
    --seed $SEED \
    --early_stop 10 \
    --cons_weight 0.0\
