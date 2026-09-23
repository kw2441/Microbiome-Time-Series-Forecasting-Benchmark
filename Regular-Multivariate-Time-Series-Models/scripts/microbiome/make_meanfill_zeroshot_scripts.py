#!/usr/bin/env python3
"""Derive the zero-shot `_mfill` (--impute mean_fill) arm from the `_zfill` scripts.

Usage:
    python scripts/microbiome/make_meanfill_zeroshot_scripts.py [--dry-run]

Scope: Chronos2 and Moirai only, on EastSound / Limony / MovingQiita / SPOT.
Each new script is a verbatim copy of the `*_zfill*.sh` it came from, with only
`zero_fill` -> `mean_fill` and the `zfill` name token -> `mfill`. Copying rather
than re-deriving is deliberate: every seq_len sweep, --enc_in, --freq, --pred_len,
SBATCH block and --itr then provably matches the arms it will be compared against.

Why this arm exists, and why only for the zero-shot models:
    exp_zero_shot_forecasting.py applies no RevIN and does no training -- Chronos2
    and Moirai consume the raw input window straight from the loader (both models
    read only x_enc; x_dec is ignored). So for them the imputed value IS the signal,
    unlike the trained arms where --mask_revin can make the fill irrelevant. zero_fill
    pulls the filled rows off the simplex toward the origin and forward_fill invents a
    flat run that reads as real signal; mean_fill instead hands the model that
    window's own centre, which stays on the simplex (a convex combination of rows
    that each sum to 1) and adds no trend.

The mean is window-local, not series-level: micro_loader._window_mean_fill recomputes
it per sampled window over that window's observed rows. See tests/test_mean_fill.py.

Derived from the zfill arm rather than ffill because the two differ only in these
tokens, and zfill's `zero_fill` -> `mean_fill` is a one-token swap on the semantics
being replaced.

Naming: zero-shot scripts carry no RevIN variant suffix. These models run no RevIN
at all, so a `_revin1` tag would name a variant that cannot apply; analyze_results
already forces variant=None for zero-shot rows, so the suffix-free names land in
every variant panel exactly as the tagged ones did.
"""
import argparse
import re
import stat
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # scripts/microbiome

PANELS = ('EastSound_script', 'Limony_script',
          'MovingQiita_Tongue_script', 'SPOT_script')
ZERO_SHOT = ('Chronos2', 'Moirai')

OLD_NAME_TOKEN, NEW_NAME_TOKEN = 'zfill', 'mfill'
OLD_IMPUTE, NEW_IMPUTE = 'zero_fill', 'mean_fill'


def is_zero_shot(name: str) -> bool:
    return any(name.startswith(m + '_') for m in ZERO_SHOT)


def convert(text: str, src_name: str) -> str:
    """Rewrite one script. Raises if an expected marker is missing or extra."""
    # --impute first: 'zero_fill' contains no 'zfill', so order is not load-bearing,
    # but doing the semantic swap explicitly keeps the count check meaningful.
    ipat = re.compile(rf'^(?P<i>[ \t]*)--impute {OLD_IMPUTE}(?P<t>.*)$', re.M)
    out, n = ipat.subn(lambda m: f'{m.group("i")}--impute {NEW_IMPUTE}{m.group("t")}',
                       text, count=0)
    if n != 1:
        raise ValueError(f'{src_name}: expected exactly 1 "--impute {OLD_IMPUTE}" line, '
                         f'patched {n}')

    n_tok = out.count(OLD_NAME_TOKEN)
    if n_tok == 0:
        raise ValueError(f'{src_name}: no {OLD_NAME_TOKEN!r} name token to rewrite')
    out = out.replace(OLD_NAME_TOKEN, NEW_NAME_TOKEN)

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
    """The two arms must differ only in the fill; every other flag is identical."""
    before, after = _flags(old_text), _flags(new_text)
    if before != after:
        lost = sorted(set(before) - set(after))
        gained = sorted(set(after) - set(before))
        raise ValueError(f'{src_name}: flag list changed (lost {lost}, gained {gained}); '
                         f'expected identical flags, only the fill value differs')
    # Sanity: the only textual differences should be the fill token and the name token.
    for old_line, new_line in zip(old_text.splitlines(), new_text.splitlines()):
        if old_line == new_line:
            continue
        if old_line.replace(OLD_NAME_TOKEN, NEW_NAME_TOKEN) == new_line:
            continue
        if old_line.replace(OLD_IMPUTE, NEW_IMPUTE) == new_line:
            continue
        raise ValueError(f'{src_name}: unexpected change\n  - {old_line}\n  + {new_line}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true',
                    help='report what would be written without touching disk')
    args = ap.parse_args()

    sources = sorted(s for panel in PANELS
                     for s in HERE.glob(f'{panel}/*{OLD_NAME_TOKEN}*.sh')
                     if is_zero_shot(s.name))
    if not sources:
        print(f'No zero-shot *{OLD_NAME_TOKEN}*.sh scripts under {HERE}', file=sys.stderr)
        return 1

    written, per_panel = 0, {}
    for src in sources:
        dst = src.with_name(src.name.replace(OLD_NAME_TOKEN, NEW_NAME_TOKEN))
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
    print(f'{verb} {written} zero-shot _{NEW_NAME_TOKEN} scripts\n')
    for panel in sorted(per_panel):
        print(f'  {panel:<30} {per_panel[panel]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
