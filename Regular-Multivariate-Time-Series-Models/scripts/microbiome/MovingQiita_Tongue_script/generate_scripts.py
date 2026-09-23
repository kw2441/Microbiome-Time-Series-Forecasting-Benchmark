#!/usr/bin/env python3
"""Generate SBATCH scripts for MovingQiita Tongue datasets (F4_Tongue and M3_Tongue)."""

import os

import os

# Site paths come from the environment so the code is not tied to one cluster.
#   BENCHMARK_ROOT -- directory containing Regular-Multivariate-Time-Series-Models/ and Irregular-Multivariate-Time-Series-Models/
#   DATA_ROOT      -- directory holding the microbiome datasets (not distributed)
_BENCHMARK_ROOT = os.environ.get("BENCHMARK_ROOT", os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), *[".."] * 4)))
_DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(_BENCHMARK_ROOT, "Data"))

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOGS_DIR = os.path.join(SCRIPT_DIR, "logs")
WORK_DIR = os.path.join(_BENCHMARK_ROOT, "Regular-Multivariate-Time-Series-Models")
DATA_ROOT = os.path.join(
    _DATA_ROOT, "moving_qiita/split_by_host_site_relative_abundance/padded")

# (short_name, csv_filename, NaN feature count)
# Masked feature count = 2 * NaN feature count
DATASETS = [
    ("F4_Tongue", "F4_Tongue_otu_table_padded.csv", 293),
    ("M3_Tongue", "M3_Tongue_otu_table_padded.csv", 394),
]

# Training models: label_len = seq_len/2 (18)
MODELS_LABEL_HALF_SEQ = [
    "Autoformer", "Crossformer", "DLinear", "FEDformer", "MambaSimple",
    "Nonstationary_Transformer", "PatchTST", "TimeXer", "TimesNet",
    "Transformer", "iTransformer",
]

# Training models: label_len = seq_len (36)
MODELS_LABEL_EQ_SEQ = ["TSMixer"]

# Zero-shot models
ZERO_SHOT_MODELS = ["Chronos2", "Moirai", "TiRex", "TimesFM"]

DATA_TYPES = ["Masked", "NaN"]

SEQ_LEN = 36
PRED_LEN = 3

SBATCH_HEADER = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output={logs_dir}/{job_name}_%j.out
#SBATCH --error={logs_dir}/{job_name}_%j.err
#SBATCH --time={time}
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24GB
#SBATCH --gpus-per-task=a40:1


# Load conda module and activate environment
module purge
module load gcc/13.3.0
module load cuda/12.6.3
module load nvhpc/24.5
module load conda
eval "$(conda shell.bash hook)"
source ~/.bashrc
conda activate tslib

# Set working directory
cd {work_dir}

# Create logs directory if it doesn't exist
mkdir -p {logs_dir}

"""


def gen_training_script(model_name, short_name, csv_filename, data_type, n_features, label_len):
    """Generate a training model SBATCH script."""
    enc_in = n_features * 2 if data_type == "Masked" else n_features
    job_name = f"{model_name}_{short_name}_{data_type}"
    data_flag = f"MovingQiita_{data_type}"
    comment = f"# {data_type} with NoCLR"

    header = SBATCH_HEADER.format(
        job_name=job_name, logs_dir=LOGS_DIR, time="24:00:00", work_dir=WORK_DIR
    )

    body = f"""# Script parameters
model_name={model_name}
dataset_root_path={DATA_ROOT}
dataset_file_name={csv_filename}

seq_len={SEQ_LEN}
pred_len={PRED_LEN}

{comment}
model_id=${{model_name}}_MovingQiita_${{dataset_file_name%.csv}}_{data_type}

python -u run.py \\
  --task_name long_term_forecast \\
  --is_training 1 \\
  --root_path $dataset_root_path \\
  --data_path $dataset_file_name \\
  --freq d \\
  --model_id ${{model_id}}_${{seq_len}}_${{pred_len}} \\
  --model $model_name \\
  --data {data_flag} \\
  --features M \\
  --seq_len $seq_len \\
  --label_len {label_len} \\
  --pred_len $pred_len \\
  --e_layers 2 \\
  --d_layers 1 \\
  --factor 3 \\
  --enc_in {enc_in} \\
  --dec_in {enc_in} \\
  --c_out {enc_in} \\
  --batch_size 16 \\
  --des 'Exp' \\
  --itr 5 \\
  --learning_rate 0.001 \\
  --train_epochs 300 \\
  --patience 10 \\
  --use_clr 0
"""
    return header + body, job_name


def gen_zero_shot_script(model_name, short_name, csv_filename, data_type, n_features):
    """Generate a zero-shot model SBATCH script."""
    enc_in = n_features * 2 if data_type == "Masked" else n_features
    job_name = f"{model_name}_{short_name}_{data_type}"
    data_flag = f"MovingQiita_{data_type}"
    comment = f"# {data_type} with NoCLR"

    # Time and itr depend on model + data_type
    if model_name == "Chronos2" and data_type == "Masked":
        time = "1:00:00"
        itr = 5
    elif model_name == "Chronos2" and data_type == "NaN":
        time = "4:00:00"
        itr = 1
    else:
        time = "4:00:00"
        itr = 1

    # TimesFM uses seq_len=32, others use 36
    seq_len = 32 if model_name == "TimesFM" else SEQ_LEN

    header = SBATCH_HEADER.format(
        job_name=job_name, logs_dir=LOGS_DIR, time=time, work_dir=WORK_DIR
    )

    # Build the python command
    label_len_line = ""
    if model_name != "TimesFM":
        label_len_line = "  --label_len 18 \\\n"

    body = f"""# Script parameters
model_name={model_name}
dataset_root_path={DATA_ROOT}
dataset_file_name={csv_filename}

seq_len={seq_len}
pred_len={PRED_LEN}

{comment}
model_id=${{model_name}}_MovingQiita_${{dataset_file_name%.csv}}_{data_type}

python -u run.py \\
  --task_name zero_shot_forecast \\
  --is_training 0 \\
  --root_path $dataset_root_path \\
  --data_path $dataset_file_name \\
  --freq d \\
  --model_id ${{model_id}}_${{seq_len}}_${{pred_len}} \\
  --model $model_name \\
  --data {data_flag} \\
  --features M \\
  --seq_len $seq_len \\
  --pred_len $pred_len \\
{label_len_line}  --seg_len 24 \\
  --enc_in {enc_in} \\
  --d_model 512 \\
  --dropout 0.5 \\
  --learning_rate 0.0001 \\
  --des 'Exp' \\
  --itr {itr} \\
  --use_clr 0
"""
    return header + body, job_name


def main():
    os.makedirs(LOGS_DIR, exist_ok=True)
    count = 0

    for short_name, csv_filename, n_features in DATASETS:
        for data_type in DATA_TYPES:
            # Training models with label_len = 18
            for model in MODELS_LABEL_HALF_SEQ:
                content, job_name = gen_training_script(
                    model, short_name, csv_filename, data_type, n_features, label_len=18
                )
                path = os.path.join(SCRIPT_DIR, f"{job_name}.sh")
                with open(path, "w") as f:
                    f.write(content)
                os.chmod(path, 0o755)
                count += 1

            # Training models with label_len = 36
            for model in MODELS_LABEL_EQ_SEQ:
                content, job_name = gen_training_script(
                    model, short_name, csv_filename, data_type, n_features, label_len=36
                )
                path = os.path.join(SCRIPT_DIR, f"{job_name}.sh")
                with open(path, "w") as f:
                    f.write(content)
                os.chmod(path, 0o755)
                count += 1

            # Zero-shot models
            for model in ZERO_SHOT_MODELS:
                content, job_name = gen_zero_shot_script(
                    model, short_name, csv_filename, data_type, n_features
                )
                path = os.path.join(SCRIPT_DIR, f"{job_name}.sh")
                with open(path, "w") as f:
                    f.write(content)
                os.chmod(path, 0o755)
                count += 1

    print(f"Generated {count} SBATCH scripts in {SCRIPT_DIR}")


if __name__ == "__main__":
    main()
