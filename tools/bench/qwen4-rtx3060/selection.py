import json
import sys
from pathlib import Path

from summary import CONTEXTS, ROOT, rates


SHORT_ARMS = ('ranking', 'prefill2048', 'prefill8192', 'reserve384', 'lookup0', 'lookup4', 'expert90pct', 'expert90actual',
              'split20', 'split24')
MID_ARMS = ('ranking', 'stream20k', 'prefill8192', 'split20', 'split24')
LONG_ARMS = ('stream20k', 'auto32k', 'stream8k', 'stream20k-k8v4', 'stream20k-fp8', 'stream20k-yarn')


def cell_for(gpu, context, arm):
    return ROOT / arm / f'{gpu}gpu' / str(context)


def change_args(base, candidate):
    before = json.loads((base / 'config.json').read_text())
    after = json.loads((candidate / 'config.json').read_text())
    base_args = dict(zip(before['args'][::2], before['args'][1::2], strict=True))
    new_args = dict(zip(after['args'][::2], after['args'][1::2], strict=True))
    changes = [f'{key[2:]}={value}' for key, value in new_args.items() if base_args.get(key) != value]
    if after.get('layer_split') != before.get('layer_split'):
        changes.append(f'layer_split={after["layer_split"]}')
    return changes


def improvement(before, after):
    if before is None or after is None or before[0] != after[0]:
        return False
    prefill = after[1] / before[1]
    decode = after[2] / before[2]
    return min(prefill, decode) >= 0.99 and max(prefill, decode) >= 1.02


def select(gpu, context):
    if context <= 32768:
        anchor, repeats, choices = 32768, 2, SHORT_ARMS
    elif context <= 262144:
        anchor, repeats, choices = 262144, 2, MID_ARMS
    else:
        anchor, repeats, choices = context, 2 if context == 524288 else 1, LONG_ARMS
    base = cell_for(gpu, anchor, 'upstream')
    base_rates = rates(base, repeats)
    eligible = []
    for arm in choices:
        cell = cell_for(gpu, anchor, arm)
        result = rates(cell, repeats)
        if result is None or result[0] != repeats:
            continue
        if base_rates is None or base_rates[0] < repeats or improvement(base_rates, result):
            eligible.append((result[1] * result[2], arm, cell))
    if eligible:
        _, arm, cell = max(eligible)
        return arm, change_args(base, cell)
    if base_rates is not None:
        return 'upstream', []
    return 'unavailable', []


def validate(gpu, context, candidate):
    baseline = rates(cell_for(gpu, context, 'upstream'))
    result = rates(cell_for(gpu, context, candidate))
    repeats = 1 if context == 1048576 else 3
    return result is not None and result[0] == repeats and (
        baseline is None or baseline[0] < repeats or improvement(baseline, result))


def ram_choices(gpu, context):
    base = cell_for(gpu, context, 'upstream')
    repeats = 2 if context == 524288 else 1
    eligible = []
    for arm in LONG_ARMS:
        cell = cell_for(gpu, context, arm)
        result = rates(cell, repeats)
        if result is not None and result[0] == repeats:
            eligible.append((result[1] * result[2], arm, cell))
    if eligible:
        _, arm, cell = max(eligible)
        return arm, change_args(base, cell)
    return 'unavailable', []


def presets(source, target):
    regressions_path = ROOT / 'quality-regressions.json'
    regressions = json.loads(regressions_path.read_text()) if regressions_path.exists() else {}
    decisions = [line.split('\t') for line in source.read_text().splitlines()[1:]]
    gated = {gpu: opts for gpu, ctx, _, opts in decisions if ctx == '262144' and regressions.get(gpu)}
    with target.open('w') as stream:
        print('GPU\tctx\tarm\toptions', file=stream)
        for gpu, ctx, arm, opts in decisions:
            if opts and opts == gated.get(gpu):
                baseline = rates(cell_for(gpu, int(ctx), 'upstream'))
                if baseline is None or baseline[0] < (1 if int(ctx) == 1048576 else 3):
                    continue
                arm, opts = 'upstream-quality', ''
            print(f'{gpu}\t{ctx}\t{arm}\t{opts or "-"}', file=stream)


def main():
    command = sys.argv[1]
    if command == 'presets':
        presets(Path(sys.argv[2]), Path(sys.argv[3]))
        return 0
    if command in {'select', 'ram'}:
        for gpu in (1, 2):
            contexts = CONTEXTS if command == 'select' else CONTEXTS[-2:]
            for context in contexts:
                arm, args = select(gpu, context) if command == 'select' else ram_choices(gpu, context)
                if arm == 'unavailable' and command == 'ram':
                    continue
                print(f'{gpu}\t{context}\t{arm}\t{" ".join(args)}')
        return 0
    gpu, context = map(int, sys.argv[2:4])
    if command == 'validate':
        return 0 if validate(gpu, context, sys.argv[4]) else 1
    raise ValueError(command)


if __name__ == '__main__':
    sys.exit(main())
