import json
import subprocess
import sys
from pathlib import Path

from fast_config import cap_profile


def main() -> None:
    gpu, ctx, state_name, profile_name = sys.argv[1:5]
    root = Path(__file__).resolve().parent
    state, profile = Path(state_name), Path(profile_name)
    presets = json.loads((root / 'enpitsu-presets.json').read_text())
    key = f'{gpu}/{ctx}'
    if key not in presets['cells']:
        raise SystemExit(f'未登録の本番プリセット: {gpu} GPU / {ctx} tokens')
    chosen = presets['cells'][key]
    iq4_ple = profile.with_name('enpitsu-iq4xs-00002-of-00002.gguf')
    iq4_xs = iq4_ple.is_file()
    cli_args = sys.argv[5:]
    agent = cli_args == ['--agent']
    if agent:
        if gpu != '2' or ctx not in ('32768', '131072') or not iq4_xs:
            raise SystemExit(f'--agent は 2GPU・IQ4_XS の 32K / 128K に対応: {gpu} GPU / {ctx} tokens')
        cli_args = ['--parallel', '4', '--cache', 'ram']
    subprocess.run([sys.executable, '-B', str(root / 'fast_config.py'), *sys.argv[1:5], *cli_args], check=True)
    output = state / 'config.json'
    cfg = json.loads(output.read_text())
    args = dict(zip(cfg['args'][::2], cfg['args'][1::2], strict=True))
    if iq4_xs:
        args['--ple-gguf'] = '/models/' + iq4_ple.name
        if gpu == '2' and cfg['parallel'] == 1:
            chosen = {**chosen, **presets['iq4_xs_single'].get(key, {})}
    else:
        args['--ple-gguf'] = '/models/Qwen4-35B-A3B-Enpitsu-JA-v2.1-Q4_K_M-00002-of-00002.gguf'
    selected_profile = profile.with_name(chosen['profile_name']) if 'profile_name' in chosen else profile
    args['--expert-cache'] = str(chosen['cache'][0])
    args['--spec'] = str(chosen.get('spec', 4))
    if int(gpu) == 2:
        split = chosen['split']
        args['--layer-split'] = str(split)
        cap_profile(selected_profile, state / 'expert-profile.bin', split, *chosen['cache'])
    else:
        cap_profile(selected_profile, state / 'expert-profile.bin', 40, chosen['cache'][0], 0)
        args['--expert-profile'] = '/cell/expert-profile.bin'
    if 'head' in chosen:
        args['--native-head-gguf'] = '/models/' + chosen['head']
    if chosen.get('draft') == 'none':
        del args['--mtp']
        del args['--mtp-draft-vocab']
        cfg['drafting'] = 'off'
    args.update({'--' + key: str(value) for key, value in chosen.get('args', {}).items()})
    if agent:
        args['--conversation-cache-slots'] = '4'
    if cfg['parallel'] == 4:
        # スロット用のVRAMを先に確保し、残容量の範囲でexpertを配置する
        args['--expert-cache'] = 'auto'
        if int(gpu) == 2:
            args['--batch-groups'] = '2'
        if cfg['drafting'] != 'off':
            cfg['env'].update(STRATA_BATCH_MTP='1', STRATA_PIPED_MTP='1')
    cfg['args'] = [item for pair in args.items() for item in pair] + chosen.get('flags', [])
    cfg['env'].update(chosen.get('env', {}))
    cfg['sampling'].update(presets['sampling'])
    cfg['model_name'] = 'qwen4-35b-a3b-enpitsu-ja-v2.1'
    if iq4_xs:
        cfg['model_name'] += '-iq4-xs'
    output.write_text(json.dumps(cfg, indent=2) + '\n')


if __name__ == '__main__':
    main()
