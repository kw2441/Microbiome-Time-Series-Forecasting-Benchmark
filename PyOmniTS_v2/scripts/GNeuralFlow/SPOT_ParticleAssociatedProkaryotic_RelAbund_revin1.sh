#!/bin/bash
#SBATCH --job-name=GNeuralFlow_SPOT_ParticleAssociatedProkaryotic_RelAbund_revin1
#SBATCH --output=/project2/fsun_106/kw_893/Forecasting/PyOmniTS_v2/scripts/GNeuralFlow/logs/GNeuralFlow_SPOT_ParticleAssociatedProkaryotic_RelAbund_%j.out
#SBATCH --error=/project2/fsun_106/kw_893/Forecasting/PyOmniTS_v2/scripts/GNeuralFlow/logs/GNeuralFlow_SPOT_ParticleAssociatedProkaryotic_RelAbund_%j.err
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

model_name="GNeuralFlow"
dataset_root_path=/project2/fsun_106/kw_893/Forecasting/Data/SPOT/split_datasets
model_id=${model_name}_SPOT_ParticleAssociatedProkaryotic_RelAbund_revin1
dataset_name=SPOT

for seq_len in 12 24 36 48; do
for pred_len in 3 5 10; do
    $launch_command main.py \
        --is_training 1 \
        --loss "BrayCurtisLoss" \
        --neuralflows_time_net "TimeTanh" \
        --neuralflows_flow_model "resnet" \
        --neuralflows_flow_layers 2 \
        --neuralflows_latents 20 \
        --neuralflows_time_hidden_dim 8 \
        --hidden_layers 3 \
        --d_model 50 \
        --latent_ode_rec_dims 40 \
        --latent_ode_rec_layers 3 \
        --latent_ode_gen_layers 3 \
        --latent_ode_units 50 \
        --latent_ode_gru_units 50 \
        --use_multi_gpu $use_multi_gpu \
        --dataset_root_path $dataset_root_path \
        --dataset_file_name "ParticleAssociatedProkaryotic16S.csv" \
        --model_id $model_id \
        --model_name $model_name \
        --dataset_name $dataset_name \
        --features M \
        --seq_len $seq_len \
        --pred_len $pred_len \
        --enc_in 11 \
        --dec_in 11 \
        --c_out 11 \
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
        --collate_fn collate_fn
done
done
