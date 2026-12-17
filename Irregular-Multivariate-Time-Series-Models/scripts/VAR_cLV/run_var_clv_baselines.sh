#!/bin/bash
#SBATCH --job-name=VAR_cLV_baselines
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G

# Site configuration (sbatch reads SBATCH_ACCOUNT)
: "${BENCHMARK_ROOT:?set BENCHMARK_ROOT to the directory containing Irregular-Multivariate-Time-Series-Models/}"
: "${DATA_ROOT:?set DATA_ROOT to the directory holding the microbiome datasets}"
: "${PYOMNITS_CONDA_ENV:=pyomnits_v2}"
# Ridge VAR(1) and compositional Lotka-Volterra baselines (CPU) on the same (seq_len, pred_len)
# cells as the neural scripts. Existing cells are skipped; pass --force to recompute.
# VARstd (standardized taxa) and VARclr (centred log-ratios) can be added to --models.

module purge
module load gcc/13.3.0
module load conda
eval "$(conda shell.bash hook)"
conda activate "$PYOMNITS_CONDA_ENV"
cd "$BENCHMARK_ROOT/Irregular-Multivariate-Time-Series-Models"
mkdir -p storage/results

# Single-threaded BLAS per joblib worker.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python compute_var_clv.py \
    --gap-split \
    --results-dir storage/results \
    --data-root-dir "$DATA_ROOT" \
    --models VAR cLV \
    --n-jobs "${SLURM_CPUS_PER_TASK:-2}"
