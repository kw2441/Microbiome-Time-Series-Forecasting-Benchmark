# Microbiome Time-Series Forecasting Benchmark

A benchmark for forecasting compositional microbiome time series, which are
**irregularly sampled and often mostly missing**: padded to their native sampling grid,
the datasets here range from about 3% to over 93% missing timepoints. A unified
compositional protocol gives every method the same forecasting instances, targets and
test period, and constrains every forecast to a valid community composition. It
evaluates 35 methods in four families:

- **IMTS methods** (irregular multivariate time series) read the raw observations
  together with their timestamps and, except Warpformer and TimeCHEAT, the query times,
  via a fork of **PyOmniTS**.
- **MTS methods** (regular multivariate time series) read an imputed regular grid and
  the times of their targets. They span linear/MLP, graph, state-space, convolutional
  and attention-based backbones, including the two microbiome-specific models
  MC-prediction and MicroProphet, via a fork of **Time-Series-Library**.
- **Zero-shot foundation models** (Chronos-2, Moirai-2, TiRex, TimesFM-2.5) read the
  same regular grid with missing timepoints left as NaN, and are never trained on
  these data. They also run through the **Time-Series-Library** fork.
- **Baselines**: the learning-free MeanForecast, LastValue and SeasonalNaive
  (`compute_baselines.py` in each fork), plus three statistical models in the PyOmniTS
  fork: a per-taxon ARMA (`compute_arma.py`), a ridge vector autoregression (VAR) and the
  compositional Lotka-Volterra model (cLV) (`compute_var_clv.py`).

## Repository layout

| Path | What it is |
|---|---|
| `Irregular-Multivariate-Time-Series-Models/` | IMTS methods and the ARMA, VAR and cLV baselines; fork of PyOmniTS (see *Attribution*) |
| `Regular-Multivariate-Time-Series-Models/` | MTS methods and zero-shot foundation models; fork of Time-Series-Library (see *Attribution*) |
| `analysis/` | Per-setting Bray-Curtis scores of every method (see *Analysis*) |
| `Data/` | The four preprocessed microbiome datasets (see *Data*) |

## Key design decisions

**Compositional validity.** Inputs are renormalized to the simplex, and every forecast
passes through a clip-and-renormalize projection (`utils/simplex.py`). Trained models
learn through it end-to-end under a Bray-Curtis loss (`--loss bray_curtis`); zero-shot
forecasts receive it post hoc.

**Observation-anchored forecasting instances.** Every observed timepoint opens an input
window spanning T_in (`--seq_len`, in the dataset's own time unit); the forecast origin
is the end of that window, and the targets are the next h observed timepoints after it
(`--pred_len`). Every family is scored on the same observed targets and never on an
imputed value.

**Gapped chronological split.** The test block holds the last 10% of the instances.
Validation takes the preceding instances whose targets all fall before the first test
target, and training the earlier instances whose targets all fall before the first
validation target, so no observation is a target in two blocks (`--split_gap 1`;
`--gap-split` for the statistical models).

**Target times.** The next h observations do not fall at fixed steps after the forecast
origin. Every trained MTS model therefore also receives the time of each target
(`--target_time 1`, `layers/TargetTime.py`), and most IMTS models read the query times.

**Model versions.** The IMTS methods and the two microbiome-specific methods follow their
authors' published versions, with PyOmniTS and Time-Series-Library serving as general
wrappers for data loading, training and evaluation. The other 12 MTS methods use the
Time-Series-Library implementations.

## Analysis

`analysis/` holds the per-setting scores. A setting is `series|T_in|h`; it is admissible
when h is no larger than the median number of observed rows in the training windows.

| File | Contents |
|---|---|
| `score_matrix_braycurtis.csv` | Bray-Curtis dissimilarity (mean over seeds), 33 methods × 111 admissible settings |
| `score_matrix_braycurtis_genus_species.csv` | The same for the 16 limony Genus and Species settings, reported separately |

These scores were computed with an earlier version of the code (commit `586ff9a`), which
covered 33 methods, split the instances 80/10/10 without gaps and did not pass target times
to the MTS methods. They will be replaced by the scores of the current version.

## Data

`Data/` holds the preprocessed tables that the benchmark reads for each dataset:

| Folder | Dataset | Source |
|---|---|---|
| `limony/` | limony (Lake Mendota) | Rohwer & McMahon, bioRxiv (2022) |
| `Metagenomics_Sci_Data/` | East Sound | Nunn et al., *Scientific Data* (2024) |
| `moving_qiita/` | Moving Pictures (F4 and M3 tongue) | Caporaso et al., *Genome Biology* (2011); Qiita study 550 |
| `SPOT/` | San Pedro Ocean Time-series | Yeh & Fuhrman, *Nature Communications* (2022) |

<!--
## Reproducing

Nothing in this repository is tied to a particular cluster. Point it at your site with
these environment variables:>

```bash
export BENCHMARK_ROOT=/path/to/Microbiome-Time-Series-Forecasting-Benchmark
export DATA_ROOT=$BENCHMARK_ROOT/Data
export SBATCH_ACCOUNT=your_slurm_account     # read by sbatch itself
export TSLIB_CONDA_ENV=tslib                 # optional, this is the default
export PYOMNITS_CONDA_ENV=pyomnits_v2        # optional, this is the default
```

Each script checks these and fails with an actionable message if one is missing,
rather than running against a wrong path. SLURM logs are written as
`slurm-<jobname>-<jobid>.out` in the directory you submit from.

```bash
# MTS methods
sbatch Regular-Multivariate-Time-Series-Models/scripts/microbiome/<dataset>_script/<Model>_<series>_mrevin1.sh

# zero-shot foundation models, missing timepoints left as NaN
sbatch Regular-Multivariate-Time-Series-Models/scripts/microbiome/<dataset>_script/<Model>_<series>_nofill.sh

# IMTS methods
sbatch Irregular-Multivariate-Time-Series-Models/scripts/<Model>/<series>_RelAbund_revin1.sh

# ARMA baseline, VAR and cLV baselines
sbatch Irregular-Multivariate-Time-Series-Models/scripts/ARMA/run_arma_baseline.sh
sbatch Irregular-Multivariate-Time-Series-Models/scripts/VAR_cLV/run_var_clv_baselines.sh
```

The MTS scripts with `ffill` or `zfill` in their names (forward or zero fill, with or
without RevIN) and the options `--time_scale`, `--query_times` and `--input_grid` of the
IMTS fork (target timing withheld, regular-grid input) belong to the sensitivity analyses.
-->

## Attribution

This benchmark builds on two MIT-licensed open-source projects, vendored here with
modifications. Each retains its original `LICENSE` file in place, as the MIT license
requires. Neither fork is a complete copy of its upstream: models, layers, scripts and
dataset loaders that this benchmark never runs have been removed, leaving the
methods evaluated here and the code they depend on.

### Time-Series-Library

- **Upstream:** https://github.com/thuml/Time-Series-Library (forked at `f56ef6d`)
- **License:** MIT © 2021 THUML @ Tsinghua University — `Regular-Multivariate-Time-Series-Models/LICENSE`

Modifications: microbiome data loaders (`data_provider/micro_loader.py`) with input
renormalization and an `--impute` step (plus an optional CLR transform, disabled in
every benchmark script); clip-and-renormalize output projection (`utils/simplex.py`);
observation-anchored forecasting instances with a gapped split (`--split_gap`); target
times as a model input (`--target_time`, `layers/TargetTime.py`); experiment-level RevIN;
mask-aware RevIN (`--mask_revin`); NaN passthrough for zero-shot foundation models
(`--impute none`); two added models (`MicroProphet`, `MC_prediction`); and the analysis
tooling and SLURM script matrix under `scripts/microbiome/`.

### PyOmniTS

- **Upstream:** https://github.com/Ladbaby/PyOmniTS (forked at `2309da3`)
- **License:** MIT © 2025 Ladbaby — `Irregular-Multivariate-Time-Series-Models/LICENSE`

Modifications: microbiome IMTS datasets emitting `x_mask` alongside `x`, with the same
gapped split (`--split_gap`) and target-timing options (`utils/timing_ablation.py`);
models aligned with their authors' published code, including the pretraining stage of
PrimeNet (`utils/primenet_pretraining.py`), the graph learning of GNeuralFlow
(`utils/dag_learning.py`) and the equal-duration patches of t-PatchGNN and TimeCHEAT
(`utils/patch_edges.py`); experiment-level `MaskedRevIN` (upstream consumes `--revin`
inside individual models with the unmasked `RevIN`, so hoisting it and making it
mask-aware means batch padding is excluded from the input window statistics); the ARMA, VAR and cLV baselines
(`compute_arma.py`, `compute_var_clv.py`); and analysis tooling.

<!-- Modifications are released under the MIT license, compatible with both upstreams. -->


## Citation

License compliance and academic credit are separate obligations. If you use this
benchmark, please cite the upstream projects' papers alongside it, and the source
publication for each dataset listed under *Data*.
