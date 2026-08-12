#!/bin/bash
#SBATCH --job-name=MC_prediction_F4_Tongue_ffill_revin1
#SBATCH --output=/project2/fsun_106/kw_893/Forecasting/Time-Series-Library/scripts/microbiome/MovingQiita_Tongue_script/logs/MC_prediction_F4_Tongue_ffill_revin1_%j.out
#SBATCH --error=/project2/fsun_106/kw_893/Forecasting/Time-Series-Library/scripts/microbiome/MovingQiita_Tongue_script/logs/MC_prediction_F4_Tongue_ffill_revin1_%j.err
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
mkdir -p /project2/fsun_106/kw_893/Forecasting/Time-Series-Library/scripts/microbiome/MovingQiita_Tongue_script/logs

# Script parameters (data/protocol flags MATCH the sibling MovingTongue scripts;
# only the MODEL hyperparameters below differ — this is the fair-comparison axis)
model_name=MC_prediction
dataset_root_path=/project2/fsun_106/kw_893/Forecasting/Data/moving_qiita/split_by_host_site_relative_abundance/padded
dataset_file_name=F4_Tongue_otu_table_padded.csv


# MovingQiita
model_id=${model_name}_F4_Tongue_ffill_revin1

# F4_Tongue has 186 timepoints; loader needs seq_len + num_test(18) <= 186, so
# seq_len 180/360 are infeasible (border1 < 0) and are omitted deliberately.
for seq_len in 15 30; do
for pred_len in 3 5 10; do
label_len=$((seq_len / 2))
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path $dataset_root_path \
  --data_path $dataset_file_name \
  --freq d \
  --model_id ${model_id}_${seq_len}_${pred_len} \
  --model $model_name \
  --data MovingQiita \
  --features M \
  --seq_len $seq_len \
  --label_len $label_len \
  --pred_len $pred_len \
  --enc_in 293 \
  --dec_in 293 \
  --c_out 293 \
  --d_model 8 \
  --e_layers 2 \
  --n_layers 2 \
  --kernel_size 3 \
  --mc_gcn_order 1 \
  --mc_cluster_mode abund \
  --n_per_group 5 \
  --mc_use_timestamps 0 \
  --dropout 0.1 \
  --batch_size 8 \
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
