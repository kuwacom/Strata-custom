import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import median


ROOT = Path.home() / 'work/results/qwen4-tune'
CONTEXTS = (4096, 32768, 131072, 262144, 524288, 1048576)
GIB_KIB = 1024**2


def read_if(path):
    return path.read_text(encoding='utf-8', errors='replace') if path.exists() else ''


def rows(cell, kind):
    text = read_if(cell / 'requests.jsonl')
    parsed = [json.loads(line) for line in text.splitlines(keepends=True) if line.endswith('\n')]
    return [row for row in parsed if row['type'] == kind]


def rates(cell, repeats=None):
    metrics = [row['metrics'] for row in rows(cell, 'measurement')[:repeats] if row['valid'] and row['needle_ok']]
    if not metrics:
        return None
    return len(metrics), median(row['prompt_tps'] for row in metrics), median(row['decode_tps'] for row in metrics)


def show_rates(cell):
    result = rates(cell)
    state = read_if(cell / 'status.txt').strip() or ('実行中' if cell.exists() else '未測定')
    if result is None:
        return state
    n, pp, dec = result
    suffix = '' if state == 'complete' else f'、{state}'
    return f'{pp:.1f} / {dec:.1f} (n={n}{suffix})'


def peak_ram(cell):
    records = list(csv.DictReader(read_if(cell / 'memory.tsv').splitlines(), delimiter='\t'))
    if not records:
        return ['—'] * 5
    peak = max(int(record['MemTotal_kB']) - int(record['MemAvailable_kB']) for record in records)
    free = min(int(record['MemAvailable_kB']) for record in records)
    locked = max(int(record['Mlocked_kB']) for record in records)
    pin = max(int(record.get('FOLL_PIN_live_kB') or 0) for record in records)
    counts = {key: int(value) for key, value in (line.split() for line in read_if(cell / 'vmstat-start.txt').splitlines())}
    initial_pin = counts.get('page_kib', 4) * (counts['nr_foll_pin_acquired'] - counts['nr_foll_pin_released']) if counts else None
    swap_start = re.search(r'^SwapFree:\s+(\d+)', read_if(cell / 'meminfo-start.txt'), re.M)
    swap_min = min(int(record['SwapFree_kB']) for record in records)
    swap_delta = max(0, int(swap_start[1]) - swap_min) / 1024 if swap_start else 0
    return [f'{peak / GIB_KIB:.2f}', f'{free / GIB_KIB:.2f}', f'{locked / GIB_KIB:.2f}',
            f'{(pin - initial_pin) / GIB_KIB:.2f}' if pin and initial_pin is not None else '—', f'{swap_delta:.1f}']


def peak_vram(cell):
    devices = {}
    for record in csv.reader(read_if(cell / 'vram.csv').splitlines()):
        if len(record) > 2 and record[2].strip().isdigit():
            index, used = int(record[1]), int(record[2])
            devices[index] = max(devices.get(index, 0), used)
    return ' / '.join(str(devices[index]) for index in sorted(devices)) or '—'


def hit_from(engine):
    return [float(hit) for hit in re.findall(r'decode expert cache hit rate: ([\d.]+)%', engine)]


def cell_details(cell):
    engine = read_if(cell / 'engine.log')
    slots = ' / '.join(re.findall(r'expert cache (\d+) slots', engine)) or '—'
    hits = hit_from(engine)[2:]
    measurements = rows(cell, 'measurement')
    needled = [row for row in measurements if row['needle_expected'] is not None]
    needles = f'{sum(row["needle_ok"] for row in needled)}/{len(needled)}' if needled else '—'
    hit_rate = f'{median(hits):.1f}%' if hits else '—'
    kv = re.search(r'KV streaming: (\d+) of \d+ cells per QSA layer in VRAM, the K/V in ([\d.]+) GiB of pinned RAM', engine)
    return slots, hit_rate, needles, (f'{kv[1]} / {kv[2]}' if kv else '—')


def time_s(cell):
    start, end = (read_if(cell / f'{which}.txt').strip() for which in ('started', 'ended'))
    if start and end:
        return f'{(datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds():.0f}'
    return '—'


def percentage(left, right):
    if left is None or right is None:
        return '—'
    differences = (round(100 * (new / old - 1), 1) for old, new in zip(left[1:], right[1:]))
    return ' / '.join(f'{difference:+.1f}%' if difference else '0.0%' for difference in differences)


def matrix(root):
    print('# Qwen4-35B-A3B チューニング実測')
    print('\nprefill / decode は engine 計測の tok/s。n は有効試行数。長文セルの中央値には needle 正答を要求する。\n')
    decisions = csv.DictReader(read_if(root / 'preset-decisions.tsv').splitlines(), delimiter='\t')
    changes = {(row['GPU'], row['ctx']): row['options'] or ('同一設定' if row['arm'] == 'upstream' else row['arm'])
               for row in decisions}
    print('| ctx | GPU | upstream | tuned | 差 (prefill / decode) | 計測時の変更 |')
    print('|---:|---:|---:|---:|---:|---|')
    for context in CONTEXTS:
        for gpu in (1, 2):
            relative = Path(f'{gpu}gpu') / str(context)
            base, tuned = root / 'upstream' / relative, root / 'tuned' / relative
            setting = changes.get((str(gpu), str(context)), '—')
            print(f'| {context:,} | {gpu} | {show_rates(base)} | {show_rates(tuned)} | '
                  f'{percentage(rates(base), rates(tuned))} | {setting} |')

    print('\n## 各条件の計測\n')
    print('| 条件 | GPU/ctx | prefill / decode | expert 枠 | decode ヒット中央値 | needle | KV 常駐セル / 先頭段 pinned GiB | VRAM ピーク MiB (GPU0/1) | RAM 使用ピーク GiB | RAM 最小空き GiB | Mlocked GiB | FOLL_PIN 増加 GiB | swap 増加 MiB | 起動を含む秒 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    cells = sorted(config.parent for config in root.glob('*/*gpu/*/config.json'))
    for cell in cells:
        kind, gpu, context = cell.relative_to(root).parts
        slots, hits, needles, kv = cell_details(cell)
        ram = ' | '.join(peak_ram(cell))
        print(f'| {kind} | {gpu}/{context} | {show_rates(cell)} | {slots} | {hits} | {needles} | {kv} | {peak_vram(cell)} | {ram} | {time_s(cell)} |')

    print('\n## 長文の試行\n')
    print('| 条件 | GPU/ctx | 試行 | 入力 tok | 深さ | needle | TTFT 秒 | 実時間 秒 | prefill / decode tok/s |')
    print('|---|---|---:|---:|---:|---|---:|---:|---:|')
    for cell in cells:
        kind, gpu, context = cell.relative_to(root).parts
        for row in rows(cell, 'measurement'):
            if row['needle_depth'] is None:
                continue
            m = row['metrics']
            mark = ('正答' if row['needle_ok'] else '不正答') if row['valid'] else ('正答・無効' if row['needle_ok'] else '無効')
            print(f'| {kind} | {gpu}/{context} | {row["trial"]} | {m["prompt_tokens"]} | {row["needle_depth"]:.0%} | '
                  f'{mark} | {m["ttft_s"]} | {m["total_s"]} | {m["prompt_tps"]} / {m["decode_tps"]} |')

    print('\n## 到達した最大コンテキスト\n')
    for gpu in ('1gpu', '2gpu'):
        reached = [cell for cell in cells if cell.parent.name == gpu and rates(cell)]
        if reached:
            largest = max(int(cell.name) for cell in reached)
            arms = ', '.join(cell.parent.parent.name for cell in reached if int(cell.name) == largest)
            print(f'- {gpu}: {largest:,} ({arms})。実測済みの最大値。')
        else:
            print(f'- {gpu}: 未計測。')

    failures = []
    for cell in cells:
        status = read_if(cell / 'status.txt').strip()
        if not status or status == 'complete':
            continue
        engine = read_if(cell / 'engine.log')
        if status == 'memory-guard':
            reason = 'ホスト RAM または swap の停止閾値'
        elif re.search(r'cannot pin|pinned-memory-exhausted', engine, re.I):
            reason = 'pinned RAM の確保失敗'
        elif re.search(r'out of memory|session state allocation failed|does not fit|not enough VRAM', engine, re.I):
            reason = 'VRAM または GPU 領域の割当失敗'
        elif any(not row['needle_ok'] and row['valid'] for row in rows(cell, 'measurement')):
            reason = 'needle 不正答'
        else:
            reason = '詳細は engine.log、docker.log、client.log'
        failures.append((cell.relative_to(root), status, reason))
    if failures:
        print('\n## 失敗の内訳\n')
        for cell, status, reason in failures:
            print(f'- `{cell}`: {status}、{reason}。')

    print('\n## 会話キャッシュ\n')
    print('| 条件 | ターン | 入力 tok | 再利用 tok | 新規 tok | TTFT 秒 | 実時間 秒 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for cell in sorted(config.parent for config in root.glob('conversation-*/*gpu/*/config.json')):
        for row in rows(cell, 'conversation'):
            m = row['metrics']
            print(f'| {cell.relative_to(root).parts[0]} | {row["turn"]} | {m["prompt_tokens"]} | '
                  f'{m["reused_tokens"]} | {m["read_tokens"]} | {m["ttft_s"]} | {m["total_s"]} |')
    spill = read_if(root / 'disk-file-sizes.tsv').strip()
    if spill:
        print(f'\n再起動前の保存ファイル (バイト):\n\n```text\n{spill}\n```')
    for tag, label, pattern in (
        ('seed', '書き込み', r'spilled (\d+) tokens to the SSD tier \([^\n]+\) in ([\d.]+) ms'),
        ('restore', '読み込み', r'read (\d+) tokens back from the SSD tier in ([\d.]+) ms'),
    ):
        engine = read_if(root / f'conversation-disk-{tag}/1gpu/262144/engine.log')
        for tokens, elapsed in re.findall(pattern, engine):
            print(f'\nSSD {label}: {tokens} tokens、{elapsed} ms。')


if __name__ == '__main__':
    matrix(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
