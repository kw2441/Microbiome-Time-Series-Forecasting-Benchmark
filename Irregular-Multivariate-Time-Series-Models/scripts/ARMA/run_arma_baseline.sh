#!/bin/bash
#SBATCH --job-name=ARMA_baseline
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G

# --- site configuration -------------------------------------------------------
# Set these once per shell (see README). SBATCH_ACCOUNT is read by sbatch itself.
: "${BENCHMARK_ROOT:?set BENCHMARK_ROOT to the directory containing Irregular-Multivariate-Time-Series-Models/}"
: "${DATA_ROOT:?set DATA_ROOT to the directory holding the microbiome datasets}"
: "${PYOMNITS_CONDA_ENV:=pyomnits_v2}"
# ------------------------------------------------------------------------------
# Per-taxon ARMA baseline (CPU only). One univariate ARMA(p,q) is fit per taxon
# with statsmodels (exact MLE, intercept, enforced stationarity), evaluated at the
# same (seq_len, pred_len) cells as the neural scripts (_SEQ_PRED_BY_TOP in
# compute_arma.py):
#   Limony / moving_tongue : seq_len {15,30,180,360} days x pred {3,5,10}
#   EastSound              : seq_len {12,24,36,48} hours (4-hourly grid) x pred {3,5,10}
#   SPOT                   : seq_len {12,24,36,48} months x pred {3,5,10}
#
# Missing observations are NOT imputed: the state-space Kalman filter consumes
# them directly. Each taxon's (p,q) is chosen independently by forecast MAE on the
# validation windows, from fits made on the train block only; that same fit is then
# applied to the test windows, so the evaluated model is the selected model.
#
# Fitting parallelises across taxa with joblib, so runtime scales with
# --cpus-per-task. Reference: ~3 h and 6.4 GB peak for all five families at 32 cores.
# Re-running skips cells that already have results; pass --force to recompute them.

module purge
module load gcc/13.3.0
module load conda
eval "$(conda shell.bash hook)"
conda activate "$PYOMNITS_CONDA_ENV"
cd "$BENCHMARK_ROOT/Irregular-Multivariate-Time-Series-Models"
mkdir -p storage/results

# joblib parallelises over taxa; keep each worker's BLAS single-threaded so the
# workers do not each spawn a full thread pool and oversubscribe the node.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python compute_arma.py \
    --results-dir storage/results \
    --data-root-dir "$DATA_ROOT" \
    --datasets EastSound SPOT Limony moving_tongue \
    --p-max 2 --q-max 2 --d 0 \
    --n-eval-steps 10 \
    --n-jobs "${SLURM_CPUS_PER_TASK:-8}"
