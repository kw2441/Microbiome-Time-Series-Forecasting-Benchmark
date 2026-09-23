# Microbiome Time-Series Forecasting Benchmark

A benchmark for forecasting compositional microbiome time series, which are
**irregularly sampled and often mostly missing**: padded to their native sampling grid,
the datasets here range from about 3% to over 93% missing timepoints. A unified
compositional protocol gives every method the same forecasting instances, targets and
test period, and constrains every forecast to a valid community composition. It
evaluates four families of forecasting methods:

- **IMTS methods** (irregular multivariate time series) read the raw observations
  together with their timestamps and the query times, via a fork of **PyOmniTS**.
- **MTS methods** (regular multivariate time series) read an imputed regular grid.
  They span linear/MLP, graph, state-space, convolutional and attention-based
  backbones, including the two microbiome-specific models MC-prediction and
  MicroProphet, via a fork of **Time-Series-Library**.
- **Zero-shot foundation models** (Chronos-2, Moirai-2, TiRex, TimesFM-2.5) read the
  same regular grid with missing timepoints left as NaN, and are never trained on
  these data. They also run through the **Time-Series-Library** fork.
- **Baselines**: the learning-free MeanForecast, LastValue and SeasonalNaive, computed
  during results analysis in each fork (`compute_baselines.py`, with
  `analyze_results.py` filling in any missing pairs), plus a per-taxon ARMA model in
  the PyOmniTS fork (`compute_arma.py`).

## Repository layout

| Path | What it is |
|---|---|
| `Irregular-Multivariate-Time-Series-Models/` | IMTS methods and the ARMA baseline; fork of PyOmniTS (see *Attribution*) |
| `Regular-Multivariate-Time-Series-Models/` | MTS methods and zero-shot foundation models; fork of Time-Series-Library (see *Attribution*) |
| `Data/` | The four microbiome datasets and their preprocessing scripts (see *Data*) |

## Key design decisions

**Observation-anchored forecasting instances.** Every observed timepoint opens an input
window spanning T_in (`--seq_len`, in the dataset's own time unit); the forecast origin
is the end of that window, and the targets are the next h observed timepoints after it
(`--pred_len`). Instances are split chronologically 80/10/10, so every family is scored
on the same observed targets and never on an imputed value.

**Purged split (`--purge_split 1`, set in every training script).** The split is taken
over window starts, so the last training windows can have targets inside the test
period. Those windows are dropped, so no observation is both a training target and a
test target (20 windows in 9 of the 111 benchmark settings; a no-op elsewhere).
Validation and test windows are unchanged. Validation targets can still coincide with
test targets, which affects early stopping and ARMA's order selection only.

**Compositional validity.** Inputs are renormalized to the simplex, and every forecast
passes through a clip-and-renormalize projection (`utils/simplex.py`). Trained models
learn through it end-to-end under a Bray-Curtis loss (`--loss bray_curtis`); zero-shot
forecasts receive it post hoc.

**Mask-aware RevIN (`--mask_revin`).** Statistics come from observed grid points only,
and unobserved points are zeroed in normalized space, so the `--impute` fill never
reaches the model. `tests/test_fill_invariance.py` asserts this bitwise. Ported from
the `MaskedRevIN` in
[decisionintelligence/TFMixer](https://github.com/decisionintelligence/TFMixer)
(ICML'26), except that imputed positions are re-zeroed, because the MTS methods here
cannot re-mask them downstream.

**Missing timepoints for zero-shot models.** Zero-shot foundation models run no RevIN,
so they receive NaN at missing timepoints (`--impute none`) and apply their own
handling (Chronos-2 and TiRex mask them, Moirai-2 imputes a causal mean, TimesFM-2.5
interpolates).

**Target-aligned zero-shot scoring (`--zs_align_targets`, on by default).** The targets
are observations, which on a sparse grid can lie many grid steps past the window. A
zero-shot model therefore forecasts along the grid out to the furthest target and each
target is read at its own grid offset (`exp/_zs_align.py`), the rule ARMA also follows
(`compute_arma.py`). Trained MTS models instead emit h compositions scored in order
against the next h observations.

**Learning-rate schedules.** Each framework keeps its default: Time-Series-Library
halves the rate every epoch, PyOmniTS holds it for two epochs and then multiplies it by
0.8 per epoch. `scripts/microbiome/make_lr_sensitivity_scripts.py` retrains four MTS
models under the PyOmniTS schedule (`--lradj delayed_step`) to check that this does not
drive the comparison.

## Analysis

`analysis/build_score_matrix.py` rebuilds the per-setting score matrix from the two
`results_summary.csv` files that each arm's `analyze_results.py` writes: it enumerates
the designed settings, keeps the admissible ones (h no larger than the median number of
observed rows in the training windows), selects each method's reported configuration and
writes `score_matrix_braycurtis.csv`, `score_matrix_seed_sd.csv`, `settings.csv` and
`method_families.csv`. `analysis/benchmark_statistics.py` computes the statistics the
paper reports from those files.

```bash
python analysis/build_score_matrix.py      # paths default to $BENCHMARK_ROOT / $DATA_ROOT
python analysis/benchmark_statistics.py
```

## Data

`Data/` holds each dataset in raw and preprocessed form, with the scripts that
preprocess it:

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

# ARMA baseline
sbatch Irregular-Multivariate-Time-Series-Models/scripts/ARMA/run_arma_baseline.sh
```

The `_mrevin1` script matrix is generated from the `_revin1` scripts by
`Regular-Multivariate-Time-Series-Models/scripts/microbiome/make_mrevin_scripts.py`
(supports `--dry-run`), so the two variants provably share every hyperparameter, sweep
and resource request.

Aggregate and plot with `analyze_results.py` in either fork. The test suites under
`Regular-Multivariate-Time-Series-Models/tests/` run without SLURM, and print `SKIP`
when their dataset is not under `DATA_ROOT`:>

```bash
<python Regular-Multivariate-Time-Series-Models/tests/test_eastsound_grid.py>
``` -->

## Attribution

This benchmark builds on two MIT-licensed open-source projects, vendored here with
modifications. Each retains its original `LICENSE` file in place, as the MIT license
requires. Neither fork is a complete copy of its upstream: models, layers, scripts and
dataset loaders that this benchmark never runs have been removed, leaving the 33
methods evaluated here and the code they depend on.

### Time-Series-Library

- **Upstream:** https://github.com/thuml/Time-Series-Library (forked at `f56ef6d`)
- **License:** MIT © 2021 THUML @ Tsinghua University — `Regular-Multivariate-Time-Series-Models/LICENSE`

Modifications: microbiome data loaders (`data_provider/micro_loader.py`) with input
renormalization and an `--impute` step (plus an optional CLR transform, disabled in
every benchmark script); clip-and-renormalize output projection (`utils/simplex.py`);
observation-anchored forecasting instances; experiment-level RevIN; mask-aware RevIN
(`--mask_revin`); NaN passthrough for zero-shot foundation models (`--impute none`);
two added models (`MicroProphet`, `MC_prediction`); and the analysis tooling and SLURM
script matrix under `scripts/microbiome/`.

### PyOmniTS

- **Upstream:** https://github.com/Ladbaby/PyOmniTS (forked at `2309da3`)
- **License:** MIT © 2025 Ladbaby — `Irregular-Multivariate-Time-Series-Models/LICENSE`

Modifications: microbiome IMTS datasets emitting `x_mask` alongside `x`;
experiment-level `MaskedRevIN` (upstream consumes `--revin` inside individual models
with the unmasked `RevIN`, so hoisting it and making it mask-aware means batch padding
is excluded from the input window statistics); the per-taxon ARMA baseline
(`compute_arma.py`); and analysis tooling.

<!-- Modifications are released under the MIT license, compatible with both upstreams. -->


## Citation

License compliance and academic credit are separate obligations. If you use this
benchmark, please cite the upstream projects' papers alongside it, and the source
publication for each dataset listed under *Data*.
