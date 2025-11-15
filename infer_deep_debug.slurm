#!/bin/bash
#SBATCH -A mp94
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:30:00

#SBATCH -N 1                  # one node
#SBATCH -G 1                  # one GPU
#SBATCH -n 1                  # one MPI task
#SBATCH --cpus-per-task=16    # 16 CPU threads for this task

#SBATCH -J cgyro_nn_debug
#SBATCH -o logs/cgyro_debug_%j.out
#SBATCH -e logs/cgyro_debug_%j.err

module load pytorch/2.8.0
module list

cd /pscratch/sd/a/arash/cgyro-nn/code/3DCNN

export OMP_NUM_THREADS=64
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
# (optional, can help with fragmentation)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

#srun -n 1 python train_with_earlystop_rmse_deep.py \
#    --data ./mnt/data/myrun_phi_flux.npz \
#    --Tc 16 --horizons 1 5 10 \
#    --epochs 1 \
#    --batch 8 --lr 1e-4 \
#    --weight_decay 5e-3 --dropout 0.2 \
#    --device cuda \
#    --log_dir ./mnt/data/myrun_r80_1 \
#    --early_stop 20 \
#    --phys_units 1\
#    --time_split 1

srun -n 1 python resume_or_infer_deep.py \
    --data ./mnt/data/myrun_phi_flux.npz \
    --nn_path ./mnt/data/myrun_r80_1/bin.cgyro.nn \
    --Tc 16 --horizons 1 5 10 \
    --out_npz ./mnt/data/myrun_r80_1/myrun_preds_horizons.npz \
    --device cuda


#Then call:

#python analyze_horizons.py --npz ./mnt/data/myrun_preds_horizons.npz --phys_units 1



