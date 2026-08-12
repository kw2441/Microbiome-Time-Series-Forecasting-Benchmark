#!/bin/bash
#SBATCH --job-name=Hi_Patch_moving_tongue_F4_Tongue_RelAbund_revin1
#SBATCH --output=/project2/fsun_106/kw_893/Forecasting/PyOmniTS_v2/scripts/Hi_Patch/logs/Hi_Patch_moving_tongue_F4_Tongue_RelAbund_%j.out
#SBATCH --error=/project2/fsun_106/kw_893/Forecasting/PyOmniTS_v2/scripts/Hi_Patch/logs/Hi_Patch_moving_tongue_F4_Tongue_RelAbund_%j.err
#SBATCH --time=2:00:00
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
conda activate pyomnits_v2

# Set working directory
cd /project2/fsun_106/kw_893/Forecasting/PyOmniTS_v2


# Script parameters
use_multi_gpu=0
if [ $use_multi_gpu -eq 0 ]; then
    launch_command="python"
else
    launch_command="accelerate launch"
fi

model_name="Hi_Patch"
dataset_root_path=/project2/fsun_106/kw_893/Forecasting/Data/moving_qiita/split_by_host_site_relative_abundance
model_id=${model_name}_moving_tongue_F4_Tongue_RelAbund_revin1
dataset_name=moving_tongue

seq_len=366
for pred_len in 3; do
    $launch_command main.py \
        --is_training 1 \
        --loss "BrayCurtisLoss" \
        --d_model 32 \
        --n_layers 4 \
        --n_heads 1 \
        --patch_len 6 \
        --patch_stride 6 \
        --task_name "short_term_forecast" \
        --use_multi_gpu $use_multi_gpu \
        --dataset_root_path $dataset_root_path \
        --dataset_file_name "F4_Tongue_otu_table.csv" \
        --model_id $model_id \
        --model_name $model_name \
        --dataset_name $dataset_name \
        --features M \
        --seq_len $seq_len \
        --pred_len $pred_len \
        --enc_in 293 \
        --dec_in 293 \
        --c_out 293 \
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
        --revin 1 \
        --collate_fn collate_fn_patch
done
