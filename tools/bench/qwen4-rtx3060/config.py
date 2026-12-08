import json
import sys
from pathlib import Path


results = Path.home() / 'work/results'
gpu_count, context, *settings = sys.argv[1:]
config = json.loads((results / f'qwen4-base/{gpu_count}gpu/262144/config.json').read_text())
# 既存の品質ゲートは未設定の場合も env キーを参照する
config.setdefault('env', {})


def set_arg(flag, value):
    args = config['args']
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args.extend((flag, value))


set_arg('--max-context', context)
for setting in settings:
    key, value = setting.split('=', 1)
    if key == 'layer_split':
        config[key] = value
    elif key.startswith('STRATA_'):
        config['env'][key] = value
    elif key == 'conversation-spill-persist' and value == '1':
        config['args'].append('--conversation-spill-persist')
    elif key in {'kv', 'kv-resident', 'expert-cache', 'expert-profile', 'prefill', 'spec', 'vram-reserve-mib',
                 'conversation-cache-mib', 'conversation-cache-slots', 'conversation-spill-dir',
                 'conversation-spill-mib', 'dump-routing', 'rope-scaling', 'rope-scale', 'suffix-draft'}:
        set_arg(f'--{key}', value)
    else:
        raise ValueError(f'未対応の設定: {key}')
print(json.dumps(config, indent=2))
