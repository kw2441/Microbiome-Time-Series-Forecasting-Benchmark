"""Generate the learning-rate-schedule sensitivity runs (2026-09-23).

The published grid-model runs use TSLib's default --lradj type1 (halve every
epoch), while the irregular arm uses PyOmniTS's DelayedStepDecayLR (flat for two
epochs, then x0.8 per epoch) -- roughly 2 vs 7 full-rate epochs of optimisation.
These scripts retrain four grid models under the irregular arm's schedule
(--lradj delayed_step, utils/tools.py) so the IMTS-vs-MTS gap can be checked for
that confound.

Derived by text substitution from the *_mrevin1.sh scripts, so every other
hyperparameter is identical:
  * --lradj delayed_step is added;
  * model_id gains _lrds, so these runs never replace the published _mrevin1 cells
    (analysis loaders that match _mrevin1$ ignore them);
  * seq_len loops are trimmed to benchmark settings (limony drops 15; F4_Tongue
    keeps 15 30);
  * walltime 36 h (slower decay -> more epochs before early stopping);
  * job and log names gain _lrds.

Usage: python make_lr_sensitivity_scripts.py [--dry-run]
"""
import argparse
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'lr_sensitivity_20260923')
MODELS = ['DLinear', 'TSMixer', 'PatchTST', 'iTransformer']
SEQ_LOOPS = {'Limony_script': '30 180 360', 'F4_Tongue': '15 30'}


def transform(text, src):
    subs = [
        (r'(#SBATCH --job-name=\S+)', r'\1_lrds'),
        (r'#SBATCH --time=\S+', '#SBATCH --time=36:00:00'),
        (r'(model_id=\$\{model_name\}_\S+_mrevin1)\n', r'\1_lrds\n'),
        (r'(  --mask_revin 1 \\\n)', r'\1  --lradj delayed_step \\\n'),
    ]
    for key, seqs in SEQ_LOOPS.items():
        if key in src:
            subs.append((r'for seq_len in [0-9 ]+; do', f'for seq_len in {seqs}; do'))
    for pat, rep in subs:
        text, n = re.subn(pat, rep, text)
        if n != 1:
            raise ValueError(f'{src}: pattern matched {n} times: {pat}')
    # Log paths: the working tree names them <job>_%j.out, the published tree
    # slurm-%x-%j.out (which already follows the renamed job); tag either form.
    text = re.sub(r'(#SBATCH --(?:output|error)=\S+?)(_%j)?\.(out|err)', r'\1_lrds\2.\3', text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    srcs = [s for m in MODELS
            for s in sorted(glob.glob(os.path.join(HERE, '*_script', f'{m}_*_mrevin1.sh')))
            if 'Chrismas' not in s and 'Genus' not in s and 'Species' not in s]
    if not args.dry_run:
        os.makedirs(OUT, exist_ok=True)
    for src in srcs:
        new = transform(open(src).read(), src)
        dst = os.path.join(OUT, os.path.basename(src).replace('_mrevin1.sh', '_mrevin1_lrds.sh'))
        if args.dry_run:
            print(f'would write {dst}')
            continue
        with open(dst, 'w') as f:
            f.write(new)
        os.chmod(dst, 0o755)
    print(f'{len(srcs)} scripts -> {OUT}')


if __name__ == '__main__':
    main()
