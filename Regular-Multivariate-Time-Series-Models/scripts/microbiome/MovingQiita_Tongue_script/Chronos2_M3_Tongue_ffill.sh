#!/bin/bash
#SBATCH --job-name=Chronos2_M3_Tongue_ffill
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --gpus-per-task=a40:1

# --- site configuration -------------------------------------------------------
# Set these once per shell (see README). SBATCH_ACCOUNT is read by sbatch itself.
: "${BENCHMARK_ROOT:?set BENCHMARK_ROOT to the directory containing Regular-Multivariate-Time-Series-Models/}"
: "${DATA_ROOT:?set DATA_ROOT to the directory holding the microbiome datasets}"
: "${TSLIB_CONDA_ENV:=tslib}"
# ------------------------------------------------------------------------------
# Load conda module and activate environment
module purge
module load gcc/13.3.0
module load nvhpc/24.5
module load cuda/12.6.3
module load conda
eval "$(conda shell.bash hook)"
conda activate "$TSLIB_CONDA_ENV"
export PYTHONNOUSERSITE=1

# Set working directory
cd "$BENCHMARK_ROOT/Regular-Multivariate-Time-Series-Models"
# Script parameters
model_name=Chronos2
dataset_root_path=$DATA_ROOT/moving_qiita/split_by_host_site_relative_abundance/padded
dataset_file_name=M3_Tongue_otu_table_padded.csv


# MovingQiita
model_id=${model_name}_M3_Tongue_ffill

for seq_len in 15 30 180 360; do
for pred_len in 3 5 10; do
label_len=$((seq_len / 2))
python -u run.py \
  --task_name zero_shot_forecast \
  --is_training 0 \
  --root_path $dataset_root_path \
  --data_path $dataset_file_name \
  --freq d \
  --model_id ${model_id}_${seq_len}_${pred_len} \
  --model $model_name \
  --data MovingQiita \
  --impute forward_fill \
  --features M \
  --seq_len $seq_len \
  --label_len $label_len \
  --pred_len $pred_len \
  --seg_len 24 \
  --enc_in 394 \
  --d_model 512 \
  --dropout 0.5 \
  --learning_rate 0.0001 \
  --des 'Exp' \
  --itr 1 \
  --use_clr 0 \
  --save_split_arrays 1
done
done
