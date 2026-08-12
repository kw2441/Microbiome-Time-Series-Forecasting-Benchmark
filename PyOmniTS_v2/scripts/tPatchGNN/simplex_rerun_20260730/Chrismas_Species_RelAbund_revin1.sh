#!/bin/bash
#SBATCH --job-name=tPatchGNN_Chrismas_Species_rerun
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --time=01:00:00
#SBATCH --array=0-11
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gpus-per-task=a40:1

# --- site configuration -------------------------------------------------------
# Set these once per shell (see README). SBATCH_ACCOUNT is read by sbatch itself.
: "${BENCHMARK_ROOT:?set BENCHMARK_ROOT to the directory containing PyOmniTS_v2/}"
: "${DATA_ROOT:?set DATA_ROOT to the directory holding the microbiome datasets}"
: "${PYOMNITS_CONDA_ENV:=pyomnits_v2}"
# ------------------------------------------------------------------------------
# Load conda module and activate environment
module purge
module load gcc/13.3.0
module load cuda/12.6.3
module load nvhpc/24.5
module load conda
eval "$(conda shell.bash hook)"
conda activate "$PYOMNITS_CONDA_ENV"
# Set working directory
cd "$BENCHMARK_ROOT/PyOmniTS_v2"
# Script parameters
use_multi_gpu=0
if [ $use_multi_gpu -eq 0 ]; then
    launch_command="python"
else
    launch_command="accelerate launch"
fi

model_name="tPatchGNN"
dataset_root_path=$DATA_ROOT/chrismas_et_al_2023/preprocessed
model_id=${model_name}_Chrismas_Species_RelAbund_revin1
dataset_name=Chrismas

# --- per-config array mapping (12 tasks = 4 seq_len x 3 pred_len) ----------
# Task ordering matches the original nested loop exactly.
SEQ_LENS=(15 30 180 360)
PRED_LENS=(3 5 10)
seq_len=${SEQ_LENS[$((SLURM_ARRAY_TASK_ID / 3))]}
pred_len=${PRED_LENS[$((SLURM_ARRAY_TASK_ID % 3))]}
echo "[array task $SLURM_ARRAY_TASK_ID] seq_len=$seq_len pred_len=$pred_len"

    $launch_command main.py \
        --is_training 1 \
        --loss "BrayCurtisLoss" \
        --d_model 64 \
        --n_layers 1 \
        --dropout 0.0 \
        --node_dim 10 \
        --collate_fn "collate_fn_patch" \
        --patch_len 6 \
        --n_heads 1 \
        --use_multi_gpu $use_multi_gpu \
        --dataset_root_path $dataset_root_path \
        --dataset_file_name "Species_table.csv" \
        --model_id $model_id \
        --model_name $model_name \
        --dataset_name $dataset_name \
        --features M \
        --seq_len $seq_len \
        --pred_len $pred_len \
        --enc_in 187 \
        --dec_in 187 \
        --c_out 187 \
        --train_epochs 300 \
        --patience 10 \
        --val_interval 1 \
        --itr 5 \
        --batch_size 16 \
        --learning_rate 1e-3 \
        --use_clr 0 \
        --use_divmean 0 \
        --save_arrays 1 \
        --save_split_arrays 1 \
        --revin 1
