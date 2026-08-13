# Microbiome Time-Series Forecasting Benchmark

A benchmark for forecasting compositional microbiome abundance series, which are
**irregularly sampled and mostly missing** — the panels here range from 3% to 93%
missing timepoints. It evaluates two families of models on identical data, splits and
metrics:

- **Regular-grid forecasters** (Transformer-, CNN-, RNN- and MLP-based, plus
  time-series foundation models) via a fork of **Time-Series-Library**.
- **Irregular multivariate time-series (IMTS) models** via a fork of **PyOmniTS**.

## Repository layout

| Path | What it is |
|---|---|
| `Time-Series-Library/` | Regular-grid arm (fork, see *Attribution*) |
| `PyOmniTS_v2/` | IMTS arm (fork, see *Attribution*) |

## Key design decisions

**Route B windowing.** Windows are *observation-anchored*: each starts on an observed
row, spans `seq_len` grid rows, and targets the next `pred_len` **observed** rows. The
80/10/10 split is taken over the resulting window list rather than over raw grid rows,
so no split boundary falls inside a gap and every target is real data — never an
imputed or padded value.

**Normalisation is an experiment-level concern.** Both arms hoist RevIN out of the
individual models into the experiment loop, so `--revin` means exactly the same thing
for every model rather than varying with whatever each upstream model happened to do
internally.

**Mask-aware RevIN (`--mask_revin`).** With most of a window being fill, plain RevIN
computes its mean and variance largely from imputed values. Under `--mask_revin` the
statistics come from observed timesteps only, and unobserved steps are forced to zero
in normalised space — the window mean in data space. The consequence is that the
`--impute` fill value never reaches the model: encoder input, decoder input and
outputs are *bitwise identical* across `forward_fill`, `backward_fill` and
`zero_fill`. This is asserted in
`Time-Series-Library/tests/test_fill_invariance.py`.

Ported from the `MaskedRevIN` in
[decisionintelligence/TFMixer](https://github.com/decisionintelligence/TFMixer)
(ICML'26), with one deliberate difference: TFMixer leaves imputed positions in the
tensor because its downstream layers re-mask them, whereas the regular-grid models
here cannot, so those positions are re-zeroed instead.

**Window-local mean fill (`--impute mean_fill`).** Mask-aware RevIN makes the fill
irrelevant for *trained* models, but the zero-shot arm has no such escape: Chronos 2
and Moirai run no RevIN and no training, so whatever fills a gap is read as signal.
`mean_fill` fills each unobserved row of an input window with the mean of *that
window's* observed rows — recomputed per window, not once per series, so the same
missing timepoint is filled differently depending on the window it is seen from.
Because the observed rows are compositional, their mean is too: the fill stays on the
simplex, where `zero_fill` would pull it toward the origin and `forward_fill` would
invent a flat run that looks like real signal. Asserted in
`Time-Series-Library/tests/test_mean_fill.py`.

Note that EastSound is 3% missing and all of its gaps fall outside the test split, so
its test metrics are identical across every fill — the fill comparison is informative
on Limony, MovingQiita and SPOT.

**Naming.** Result directories and `model_id`s carry a fill token — `ffill`, `zfill`
or `mfill` — and a variant suffix — `_revin0` (no normalisation), `_revin1` (canonical
RevIN), `_mrevin1` (mask-aware RevIN). `_norm1` is a legacy spelling of `_revin1` and
is still accepted on read. Zero-shot scripts carry **no** variant suffix, because
those models run no RevIN and the tag would name a variant that cannot apply.

## Reproducing

Datasets are not distributed here (see below). Nothing in this repository is tied to
a particular cluster — point it at your site with four environment variables:

```bash
export BENCHMARK_ROOT=/path/to/Microbiome-Time-Series-Forecasting-Benchmark
export DATA_ROOT=/path/to/microbiome-datasets
export SBATCH_ACCOUNT=your_slurm_account     # read by sbatch itself
export TSLIB_CONDA_ENV=tslib                 # optional, this is the default
export PYOMNITS_CONDA_ENV=pyomnits_v2        # optional, this is the default
```

Each script checks these and fails with an actionable message if one is missing,
rather than running against a wrong path. SLURM logs are written as
`slurm-<jobname>-<jobid>.out` in the directory you submit from.

```bash
# regular-grid arm
sbatch Time-Series-Library/scripts/microbiome/<panel>_script/<Model>_<panel>_mrevin1.sh

# IMTS arm
sbatch PyOmniTS_v2/scripts/<Model>/<panel>_RelAbund_revin1.sh
```

The `_mrevin1` script matrix is generated from the `_revin1` scripts by
`Time-Series-Library/scripts/microbiome/make_mrevin_scripts.py` (supports `--dry-run`),
so the two arms provably share every hyperparameter, sweep and resource request.

Aggregate and plot with `analyze_results.py` in either arm. The test suites under
`Time-Series-Library/tests/` run without SLURM and skip cleanly if `DATA_ROOT` is
unset:

```bash
python Time-Series-Library/tests/test_fill_invariance.py
```

## Attribution

This benchmark builds on two MIT-licensed open-source projects, vendored here with
modifications. Each retains its original `LICENSE` file in place, which is what the
MIT licence requires. Each was grafted in at a known upstream commit, so **the diff
against that graft is the contribution** — provenance is structural rather than a
claim in prose.

### Time-Series-Library

- **Upstream:** https://github.com/thuml/Time-Series-Library
- **Grafted at:** `f56ef6d`
- **Licence:** MIT © 2021 THUML @ Tsinghua University — `Time-Series-Library/LICENSE`

Modifications: microbiome data loaders (`data_provider/micro_loader.py`) with CLR and
simplex-projection transforms and an `--impute` step; Route B observation-anchored
windowing; experiment-level RevIN; mask-aware RevIN (`--mask_revin`); two added models
(`MicroProphet`, `MC_prediction`); and the analysis tooling and SLURM script matrix
under `scripts/microbiome/`.

### PyOmniTS

- **Upstream:** https://github.com/Ladbaby/PyOmniTS
- **Grafted at:** `2309da3`
- **Licence:** MIT © 2025 Ladbaby — `PyOmniTS_v2/LICENSE`

Modifications: microbiome IMTS datasets emitting `x_mask` alongside `x`;
experiment-level `MaskedRevIN` (upstream consumes `--revin` inside individual models
with the unmasked `RevIN`, so hoisting it and making it mask-aware means batch padding
is excluded from the window statistics); and analysis tooling.

Modifications are released under the MIT licence, compatible with both upstreams.

## What is not included

- **Datasets.** The raw and preprocessed microbiome data are not distributed here;
  they originate from their respective publications. The preprocessing that produces
  the padded grids is documented in the loaders.
- **Run outputs.** Training runs, checkpoints and SLURM job logs are excluded
  (`storage/`, `analysis_results/`, `scripts/**/logs/`). What ships is the code and
  the scripts that regenerate the results.

## Citation

Licence compliance and academic credit are separate obligations. If you use this
benchmark, please cite the upstream projects' papers alongside it, and the source
publications for each microbiome dataset.
