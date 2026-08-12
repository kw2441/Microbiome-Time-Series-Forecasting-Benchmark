#!/bin/bash
#SBATCH --job-name=ARMA_baseline
#SBATCH --output=/project2/fsun_106/kw_893/Forecasting/PyOmniTS_v2/scripts/ARMA/logs/ARMA_%j.out
#SBATCH --error=/project2/fsun_106/kw_893/Forecasting/PyOmniTS_v2/scripts/ARMA/logs/ARMA_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --account=fsun_106

# Per-taxon ARMA baseline (CPU). Grid search p=0..2, q=0..2, evaluated at the
# same (seq_len, pred_len) as the neural scripts (_SEQ_PRED_BY_TOP in compute_arma.py):
#   Chrismas / Limony / moving_tongue : seq_len {15,30,180,360} x pred {3,5,10}
#   EastSound / SPOT                  : seq_len {12,24}         x pred {3,5,10}
# Big --mem because heavy Limony levels (up to 612 taxa) at seq_len 180/360 write
# ~0.5-1.1 GB input_x.npy per grid point.

module purge
module load gcc/13.3.0
module load conda
eval "$(conda shell.bash hook)"
conda activate pyomnits_v2

cd /project2/fsun_106/kw_893/Forecasting/PyOmniTS_v2
mkdir -p storage/results

python compute_arma.py \
    --results-dir storage/results \
    --data-root-dir /project2/fsun_106/kw_893/Forecasting/Data \
    --datasets EastSound SPOT Chrismas Limony moving_tongue \
    --p-max 2 --q-max 2 \
    --n-eval-steps 10 \
    --max-mem-gb 32
