#!/bin/bash
#SBATCH --job-name=Nonstationary_Transformer_ParticleAssociatedProkaryotic16S_ffill_revin1
#SBATCH --output=/project2/fsun_106/kw_893/Forecasting/Time-Series-Library/scripts/microbiome/SPOT_script/logs/Nonstationary_Transformer_ParticleAssociatedProkaryotic16S_ffill_revin1_%j.out
#SBATCH --error=/project2/fsun_106/kw_893/Forecasting/Time-Series-Library/scripts/microbiome/SPOT_script/logs/Nonstationary_Transformer_ParticleAssociatedProkaryotic16S_ffill_revin1_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gpus-per-task=a40:1
#SBATCH --account=fsun_106

# Load conda module and activate environment
module purge
module load gcc/13.3.0
module load cuda/12.6.3
module load nvhpc/24.5
module load conda
eval "$(conda shell.bash hook)"
conda activate tslib
export PYTHONNOUSERSITE=1

# Set working directory
cd /project2/fsun_106/kw_893/Forecasting/Time-Series-Library

# Create logs directory if it doesn't exist
mkdir -p /project2/fsun_106/kw_893/Forecasting/Time-Series-Library/scripts/microbiome/SPOT_script/logs

# Script parameters
model_name=Nonstationary_Transformer
dataset_root_path=/project2/fsun_106/kw_893/Forecasting/Data/SPOT/mts_preprocessed
dataset_file_name=ParticleAssociatedProkaryotic16S.csv


# SPOT
model_id=${model_name}_ParticleAssociatedProkaryotic16S_ffill_revin1

for seq_len in 12 24 36 48; do
for pred_len in 3 5 10; do
label_len=$((seq_len / 2))
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path $dataset_root_path \
  --data_path $dataset_file_name \
  --freq m \
  --model_id ${model_id}_${seq_len}_${pred_len} \
  --model $model_name \
  --data SPOT \
  --features M \
  --seq_len $seq_len \
  --label_len $label_len \
  --pred_len $pred_len \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 11 \
  --dec_in 11 \
  --c_out 11 \
  --d_model 512 \
  --n_heads 8 \
  --d_ff 2048 \
  --dropout 0.1 \
  --batch_size 16 \
  --des 'Exp' \
  --itr 5 \
  --learning_rate 0.001 \
  --train_epochs 300 \
  --patience 10 \
  --use_clr 0 \
  --revin 1 \
  --loss bray_curtis \
  --impute forward_fill \
  --save_split_arrays 1
done
done
