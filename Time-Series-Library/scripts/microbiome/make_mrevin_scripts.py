#!/usr/bin/env python3
"""Derive the _mrevin1 (mask-aware RevIN) script matrix from the _revin1 scripts.

Usage:
    python scripts/microbiome/make_mrevin_scripts.py [--dry-run]

Each new script is a verbatim copy of the `*_ffill_revin1.sh` it came from, with
only the variant markers rewritten and `--mask_revin 1` inserted. Copying rather
than re-deriving is deliberate: every seq_len sweep, --enc_in, --freq, loss, SBATCH
block and --itr then provably matches the arm it will be compared against.

Why one arm per panel instead of ffill/zfill:
    Under --mask_revin the window statistics come from observed rows only and the
    unobserved rows are re-zeroed, so the --impute fill value never reaches the
    model -- the encoder input, the decoder input and the outputs are bitwise
    identical across fills (tests/test_fill_invariance.py). MC_prediction used to
    be the exception because its graphical-lasso adjacency is learned outside
    RevIN, but _mc_graph_series now blanks the imputed rows under --mask_revin, so
    its adjacency is fill-independent too. Hence a single fill-agnostic arm, and
    `--impute` is left in place only because the loader still requires a dense
    window (NaN * 0 == NaN).

Zero-shot models are skipped: exp_zero_shot_forecasting.py applies no RevIN at
all, so --mask_revin is meaningless for them (and run.py rejects it there).
"""
import argparse
import os
import re
import stat
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # scripts/microbiome
SRC_SUFFIX = '_ffill_revin1.sh'
OLD_TOKEN = '_ffill_revin1'
NEW_TOKEN = '_mrevin1'

# exp_zero_shot_forecasting.py has no RevIN; run.py rejects --mask_revin for it.
ZERO_SHOT = ('Chronos2', 'Moirai', 'TiRex', 'TimesFM')

# --impute is dropped from the generated scripts: under --mask_revin the window
# statistics come from observed rows only and the unobserved rows are re-zeroed, so
# the fill value cannot influence the result. Dropping the flag falls back to run.py's
# default (forward_fill), which still gives the loader the dense window it requires
# (NaN * 0 == NaN would poison the masked reduction), so behaviour is unchanged --
# the flag simply no longer implies a choice that matters.


def is_zero_shot(name: str) -> bool:
    return any(name.startswith(m + '_') for m in ZERO_SHOT)


def convert(text: str, src_name: str) -> str:
    """Rewrite one script. Raises if an expected marker is missing."""
    if OLD_TOKEN not in text:
        raise ValueError(f'{src_name}: no {OLD_TOKEN!r} token to rewrite')
    out = text.replace(OLD_TOKEN, NEW_TOKEN)

    # Insert --mask_revin 1 immediately after --revin 1, preserving indentation.
    pat = re.compile(r'^(?P<i>[ \t]*)--revin 1( \\)?$', re.M)
    m = pat.search(out)
    if not m:
        raise ValueError(f'{src_name}: no "--revin 1" line found')
    out, n = pat.subn(
        lambda mm: f'{mm.group("i")}--revin 1 \\\n{mm.group("i")}--mask_revin 1'
                   + (' \\' if mm.group(2) else ''),
        out, count=1)
    if n != 1:
        raise ValueError(f'{src_name}: expected exactly 1 --revin line, patched {n}')

    # Drop --impute. Deleting the whole line is safe because it is always a middle
    # argument ending in a continuation, so the surrounding splices still join up.
    ipat = re.compile(r'^[ \t]*--impute [A-Za-z_]+ \\\n', re.M)
    out, n_imp = ipat.subn('', out)
    if n_imp != 1:
        raise ValueError(f'{src_name}: expected exactly 1 --impute line, removed {n_imp}')

    _check_args_survive(out, text, src_name)
    return out


def _flags(script_text: str) -> list:
    """Flags reachable by the interpreter, after backslash splicing and comments.

    Guards the failure mode that `bash -n` misses: a comment line spliced onto a
    continued line silently truncates the command.
    """
    spliced = script_text.replace('\\\n', ' ')
    out = []
    for line in spliced.splitlines():
        code = line.split('#', 1)[0]           # '#' starts a comment once spliced
        out.extend(re.findall(r'(?<![\w-])--[a-zA-Z_][\w-]*', code))
    return out


def _check_args_survive(new_text: str, old_text: str, src_name: str) -> None:
    before, after = _flags(old_text), _flags(new_text)
    lost = sorted(set(before) - set(after))
    if lost != ['--impute']:
        raise ValueError(f'{src_name}: expected to drop only --impute, dropped {lost} '
                         f'(a comment truncating a continued command looks like this)')
    gained = sorted(set(after) - set(before))
    if gained != ['--mask_revin']:
        raise ValueError(f'{src_name}: expected to add only --mask_revin, added {gained}')
    if len(after) != len(before):
        raise ValueError(f'{src_name}: flag count {len(before)} -> {len(after)}, '
                         f'expected unchanged (-1 impute, +1 mask_revin)')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true',
                    help='report what would be written without touching disk')
    args = ap.parse_args()

    # One level deep only: rglob would also sweep up missing_reruns/batch_*/ copies.
    sources = sorted(HERE.glob(f'*_script/*{SRC_SUFFIX}'))
    if not sources:
        print(f'No {SRC_SUFFIX} scripts under {HERE}', file=sys.stderr)
        return 1

    written, skipped, per_panel = 0, 0, {}
    for src in sources:
        if is_zero_shot(src.name):
            skipped += 1
            continue
        dst = src.with_name(src.name.replace(OLD_TOKEN, NEW_TOKEN))
        try:
            text = convert(src.read_text(), src.name)
        except ValueError as e:
            print(f'  ERROR {e}', file=sys.stderr)
            return 1

        if not args.dry_run:
            dst.write_text(text)
            dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        written += 1
        per_panel[src.parent.name] = per_panel.get(src.parent.name, 0) + 1

    verb = 'would write' if args.dry_run else 'wrote'
    print(f'{verb} {written} _mrevin1 scripts ({skipped} zero-shot skipped)\n')
    for panel in sorted(per_panel):
        print(f'  {panel:<30} {per_panel[panel]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
