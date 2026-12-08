import re
from collections import defaultdict

from summary import ROOT, read_if


def highest(phases):
    return ', '.join(f'{key} {ms:.2f}' for key, ms in sorted(phases.items(), key=lambda item: -item[1])[:5])


def parse_prefill(engine):
    totals = defaultdict(float)
    for tokens, phases in re.findall(r'strata prefill timing(?: \(layer-major\))?: (\d+) tokens,[^\n]*?ms:([^\n]+)', engine):
        if int(tokens) >= 1024:
            for name, ms in re.findall(r'\s+(.+?)\s+(\d+(?:\.\d+)?) \([\d.]+%\)', phases):
                totals[name.strip()] += float(ms)
    return totals


def parse_decode(engine):
    by_stage = {}
    for stage, report in re.findall(r'strata decode GPU stages(?:, stage (\d+))? \(ms/window\):([^\n]+)', engine):
        phases = defaultdict(float)
        for section in report.split('|')[:2]:
            _, _, phase_list = section.partition('layers:')
            for phase, ms in re.findall(r'\s+(.+?)\s+(\d+\.\d+)(?=\s|$)', phase_list):
                phases[phase.strip()] += float(ms)
        by_stage[stage or '0'] = phases
    return by_stage


def stage_wait(engine, stages):
    pattern = (r'stage (\d+): \d+ windows; per window: wait for the GPU ([\d.]+) ms, '
               r'pool \+ plan ([\d.]+) ms, host staging ([\d.]+) ms, commit ([\d.]+) ms')
    return re.findall(pattern, engine)[-stages:]


def main():
    print('## プロファイル\n')
    print('262K の実測 1 回。prefill は GPU タイムラインの位相別合計 ms、decode は GPU 段別 ms/window。'
          '計装時の数値で、GPU の並行区間や kernel 間待ちも含む。\n')
    print('| GPU | 区間 | 上位 5 位相 |')
    print('|---:|---|---|')
    candidates = []
    gemv_timings = []
    for gpu in (1, 2):
        engine = read_if(ROOT / f'profile-tuned/{gpu}gpu/262144/engine.log')
        prefill = parse_prefill(engine)
        print(f'| {gpu} | prefill | {highest(prefill) or "未計測"} |')
        for stage, phases in parse_decode(engine).items():
            print(f'| {gpu} | decode 段 {stage} | {highest(phases) or "未計測"} |')
            if 'q8+qkv/q-idx gemv' in phases:
                gemv_timings.append((phases['q8+qkv/q-idx gemv'], gpu, stage))
        for stage, wait, pool, host, commit in stage_wait(engine, gpu):
            print(f'| {gpu} | decode 段 {stage} CPU (ms/window) | GPU 待ち {wait}, pool + plan {pool}, '
                  f'host staging {host}, commit {commit} |')
        for group, names in (
            ('QSA の indexer・候補選択・attention の中間書き出し', ('qsa indexer', 'qsa select', 'qsa attn')),
            ('MoE gate/up と down GEMM の小グループ処理', ('gemm gate/up', 'gemm down')),
        ):
            ms = sum(prefill.get(name, 0) for name in names)
            if ms and prefill:
                candidates.append((ms / sum(prefill.values()), gpu, group, ms))
    print('\n### 2 GPU の段別待ち\n')
    print('| 分割 | 段 | GPU 待ち | pool + plan | host staging | commit |')
    print('|---|---:|---:|---:|---:|---:|')
    for split in ('auto', '20', '24'):
        engine = read_if(ROOT / f'split-timing-{split}/2gpu/32768/engine.log')
        for stage, wait, pool, host, commit in stage_wait(engine, 2):
            print(f'| {split} | {stage} | {wait} | {pool} | {host} | {commit} |')
    if candidates or gemv_timings:
        print('\n### カーネル候補\n')
        seen = set()
        for fraction, gpu, group, ms in sorted(candidates, reverse=True):
            if group not in seen:
                print(f'- {group}: {gpu} GPU の prefill で該当位相の合計 {ms:.0f} ms ({fraction:.1%})。')
                seen.add(group)
        if gemv_timings:
            ms, gpu, stage = max(gemv_timings)
            print(f'- Decode の QKV・Q indexer GEMV の活性量子化と読み出しの共有: {gpu} GPU の段 {stage} で {ms:.2f} ms/window。')


if __name__ == '__main__':
    main()
