#!/usr/bin/env python3
"""Clone the Chronos2 ``_mfill`` zero-shot scripts for other models and fill modes.

Every ``Chronos2_*_mfill.sh`` differs from the matching ``Moirai_*_mfill.sh`` in
the handful of places that carry the model name -- ``--job-name`` and
``model_name=``, plus ``--output``/``--error`` in trees that write per-script log
paths -- because ``model_id`` is already written as
``${model_name}_<dataset>_mfill``. Everything else (SLURM profile, module/conda
preamble, seq_len x pred_len loops, ``--enc_in``, dataset paths) is per-dataset,
not per-model. So a model variant is a pure string substitution, and this script
asserts that rather than assuming it.

Two variants are produced:

* ``_mfill``  -- ``--impute mean_fill``, for models that need a filled window.
* ``_nofill`` -- ``--impute none``, leaving NaN in the input window so models that
  build an isnan-derived observation mask (Chronos2, Moirai, TiRex) see the real
  missingness pattern. Sundial and TimeMoE are excluded: Sundial's patch embedding
  builds its mask as ``torch.ones_like(x)`` without checking isnan, and TimeMoE
  embeds each step through a plain Linear, so both would return NaN forecasts.
  ``run.py`` rejects the combination too, so a stray script would fail loudly.

Usage::

    python scripts/microbiome/make_zeroshot_variant_scripts.py [--dry-run]
"""

import argparse
import os
import sys
from glob import glob

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE_MODEL = 'Chronos2'

# Models needing a filled window; Chronos2/Moirai already have _mfill scripts.
MFILL_MODELS = ['TiRex', 'Sundial', 'TimesFM']
# Models that handle raw NaN themselves (mask-based for Chronos2/TiRex,
# imputation-based for Moirai's CausalMeanImputation and TimesFM 2.5's
# linear_interpolation). Must stay in sync with _NATIVE_NAN_MODELS in run.py.
NOFILL_MODELS = ['Chronos2', 'Moirai', 'TiRex', 'TimesFM']

# The only lines allowed to carry the model name. --output/--error carry it in
# trees whose scripts write per-script log paths; here they are `slurm-%x-%j.out`,
# which takes the name from --job-name, so those two sites are simply absent.
NAME_SITES = ('#SBATCH --job-name=', '#SBATCH --output=', '#SBATCH --error=',
              'model_name=')


def check_source(text, path):
    """Refuse to generate from a script that is not shaped the way we assume."""
    # What must hold in either tree is that *every* occurrence of the model name
    # sits on one of the sites above -- that is what makes a blind string
    # substitution safe. The count itself is per-tree and so is not asserted.
    hits = text.count(SOURCE_MODEL)
    on_sites = sum(line.count(SOURCE_MODEL) for line in text.splitlines()
                   if line.startswith(NAME_SITES))
    if hits != on_sites or on_sites < 2:
        sys.exit(f'{path}: {hits} occurrences of {SOURCE_MODEL!r}, {on_sites} of '
                 f'them on a job-name/output/error/model_name line. Refusing to '
                 f'generate from an unexpected template.')
    for needle in (f'model_name={SOURCE_MODEL}',
                   '--impute mean_fill',
                   '--task_name zero_shot_forecast',
                   'export PYTHONNOUSERSITE=1',
                   'conda activate'):
        if needle not in text:
            sys.exit(f'{path}: template is missing {needle!r}. Refusing to generate.')
    # 'mfill' must not overlap 'mean_fill', or the nofill rename would corrupt the flag.
    if 'mfill' in '--impute mean_fill':
        sys.exit('internal: mfill/mean_fill overlap would corrupt --impute')


def check_output(src, out, model, impute, path):
    """The only differences may be the model name, the tag, and the impute flag."""
    if f'model_name={model}' not in out:
        sys.exit(f'{path}: model_name= was not rewritten to {model}')
    if f'--impute {impute}' not in out:
        sys.exit(f'{path}: --impute was not rewritten to {impute}')
    tag = 'mfill' if impute == 'mean_fill' else 'nofill'
    # Re-normalise the generated text back onto the template and require equality,
    # so any accidental edit to a flag, loop bound or path is caught here.
    back = out.replace(f'--impute {impute}', '--impute mean_fill') \
              .replace(tag, 'mfill') \
              .replace(model, SOURCE_MODEL)
    if back != src:
        sys.exit(f'{path}: generated script differs from the template beyond the '
                 f'model name, the {tag} tag and --impute. Refusing to write.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true',
                    help='report what would be written without writing it')
    args = ap.parse_args()

    sources = sorted(glob(os.path.join(HERE, '*_script',
                                       f'{SOURCE_MODEL}_*_mfill.sh')))
    if not sources:
        sys.exit(f'no {SOURCE_MODEL}_*_mfill.sh templates found under {HERE}')

    plan = []
    for src_path in sources:
        with open(src_path) as fh:
            src = fh.read()
        check_source(src, src_path)
        base = os.path.basename(src_path)
        out_dir = os.path.dirname(src_path)

        for model in MFILL_MODELS:
            text = src.replace(SOURCE_MODEL, model)
            name = base.replace(SOURCE_MODEL, model)
            check_output(src, text, model, 'mean_fill',
                         os.path.join(out_dir, name))
            plan.append((os.path.join(out_dir, name), text))

        for model in NOFILL_MODELS:
            text = (src.replace(SOURCE_MODEL, model)
                       .replace('mfill', 'nofill')
                       .replace('--impute mean_fill', '--impute none'))
            name = base.replace(SOURCE_MODEL, model).replace('mfill', 'nofill')
            check_output(src, text, model, 'none',
                         os.path.join(out_dir, name))
            plan.append((os.path.join(out_dir, name), text))

    for path, text in plan:
        rel = os.path.relpath(path, HERE)
        if args.dry_run:
            print(f'  would write {rel}')
            continue
        with open(path, 'w') as fh:
            fh.write(text)
        os.chmod(path, 0o755)
        print(f'  wrote {rel}')

    verb = 'would write' if args.dry_run else 'wrote'
    print(f'\n{verb} {len(plan)} scripts from {len(sources)} templates '
          f'({len(MFILL_MODELS)} mfill + {len(NOFILL_MODELS)} nofill per dataset)')


if __name__ == '__main__':
    main()
