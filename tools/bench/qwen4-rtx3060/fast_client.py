import itertools
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

from strata_bench import digest, http_json


AGENTS = ('code_edit', 'test_failure', 'tool_replay', 'long_research')
BASE = 'http://127.0.0.1:8080'
CHAT = (
    ('ja', '雨水を使う小さな市民農園の一年を、異なる立場の3人を主人公にした長めの物語として日本語で書いてください。具体的な場面と会話を入れてください。'),
    ('en', 'Write a long, chaptered field guide to planning and operating a small community repair cafe. Include realistic dialogue, examples, and trade-offs.'),
)
NEEDLES = ('CEDAR-70291', 'MAPLE-35804', 'BIRCH-91563', 'ASH-31928', 'WILLOW-57620')
DEPTHS = (0.5, 0.1, 0.9, 0.25, 0.75)


def user(text):
    return {'role': 'user', 'content': text}


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def stream_chat(body, timeout=3600):
    req = urllib.request.Request(BASE + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    start = time.perf_counter()
    first = finish = usage = timings = None
    content, reasoning = [], []
    calls = {}
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for raw in response:
            if not raw.startswith(b'data:'):
                continue
            data = raw[5:].strip()
            if data == b'[DONE]':
                break
            event = json.loads(data)
            if event.get('error'):
                raise RuntimeError(event['error'])
            for item in event.get('choices', []):
                delta = item.get('delta', {})
                text = delta.get('content') or ''
                thought = delta.get('reasoning_content') or ''
                tools = delta.get('tool_calls') or []
                if first is None and (text or thought or tools):
                    first = time.perf_counter() - start
                content.append(text)
                reasoning.append(thought)
                for tool in tools:
                    call = calls.setdefault(tool['index'], {'name': '', 'arguments': ''})
                    for field, fragment in tool.get('function', {}).items():
                        call[field] += fragment
                finish = item.get('finish_reason') or finish
            usage = event.get('usage') or usage
            timings = event.get('timings') or timings
    return {'first': first, 'total': time.perf_counter() - start, 'finish': finish,
            'text': ''.join(content), 'reasoning': ''.join(reasoning), 'tool_calls': list(calls.values()),
            'usage': usage, 'timings': timings, 'err': None}


def ask(case_id, body, temperature, thinking, repeat, *, expected=None, target=None):
    request = {**body, 'model': 'strata', 'stream': True, 'stream_options': {'include_usage': True},
               'temperature': temperature, 'top_p': 0.95, 'seed': 20261212 + repeat,
               'chat_template_kwargs': {'enable_thinking': thinking}}
    request.pop('reasoning_effort', None)
    request.pop('reasoning_budget_tokens', None)
    print(f'{case_id} T={temperature} thinking={thinking} input={target}', file=sys.stderr, flush=True)
    result = stream_chat(request)
    metrics = digest(result)
    valid = (metrics['ok'] and metrics['decode_tps_source'] == 'engine' and metrics['prompt_tps_source'] == 'engine'
             and math.isfinite(metrics['decode_tps']) and metrics['decode_tps'] > 0
             and result['finish'] is not None and metrics['generated_tokens'] > 0
             and (target is None or abs(metrics['prompt_tokens'] - target) <= 40))
    hits = None if expected is None else {fragment: fragment in result['text'] for fragment in expected}
    quality = None if hits is None else all(hits.values())
    first_line = next((line.strip().strip('`') for line in result['text'].splitlines() if line.strip()), '')
    needle = None if expected is None else first_line == expected[0]
    print(json.dumps({'id': case_id, 'valid': valid, 'temperature': temperature, 'thinking': thinking,
                      'max_tokens': request['max_tokens'], 'target': target, 'exact_fragments_ok': quality,
                      'reference_hits': hits, 'needle_ok': needle,
                      'metrics': metrics, 'result': result}, ensure_ascii=False, separators=(',', ':')), flush=True)
    if not valid:
        raise RuntimeError(f'有効なエンジン計上を取得できません: {case_id}')
    return result


def performance(ctx, repeat, temperatures, extended):
    for temperature in temperatures:
        for index, (language, text) in enumerate(CHAT):
            for thinking in (False, True):
                cap = (512, 1024, 2048, 4096)[index * 2 + thinking] if extended else 512
                cap = min(cap, ctx - 256)
                ask(f'chat-{language}', {'messages': [user(text)], 'max_tokens': cap}, temperature, thinking, repeat)
        case_index = (repeat - 1) % 5
        for name in AGENTS:
            rows = json_lines(Path('/agent-set') / f'{name}.jsonl')
            metarows = json_lines(Path('/agent-set') / f'{name}.meta.jsonl')
            if name == 'tool_replay':
                indexes = range(4 * case_index, 4 * (case_index + 1))
            else:
                indexes = [case_index * 4]
            for index in indexes:
                ask(metarows[index]['id'], rows[index], temperature, True, repeat)


def live_agent(repeat, temperature, cap=1024):
    messages = [user('Python の純関数 normalize_scores(values) を作る設計を考えてください。入力は空か有限な数値列で、副作用なし、出力は最小0・最大1です。')]
    prompts = ('上記を実装してください。空の列は []、すべて同じ値なら同じ長さの 0.0 の列を返してください。',
               '以前の実装で全要素が同じときテストが失敗したと仮定してください。原因を説明し、実装と3つの pytest テストを示してください。',
               '最後に、動作が変わる境界例と、変更が不要ならその理由を4項目以内でまとめてください。')
    for turn, prompt in enumerate(prompts, 1):
        messages.append(user(prompt))
        result = ask(f'agent-live-{turn}', {'messages': messages, 'max_tokens': cap}, temperature, True, repeat)
        messages.append({'role': 'assistant', 'content': result['text']})


def quality(repeat, temperatures, full=False, ifeval_cap=768):
    plan = json.loads(Path('/results/quality-plan.json').read_text())
    for temperature, (family, cases) in itertools.product(temperatures, plan.items()):
        subset = cases if full and family == 'ifeval' else cases[:2]
        cap = (2048 if full else ifeval_cap) if family == 'ifeval' else 768
        for case in subset:
            ask(case['id'], {'messages': [user(case['text'])], 'max_tokens': cap}, temperature, True, repeat)


def long_prompt(ctx, repeat, cap):
    sys.path.append('/results')
    from bench_client import token_counter
    from build_standard_corpus import records_body

    i = repeat - 1
    current, other = NEEDLES[i], f'DECOY-{91000 + repeat}'
    depth = DEPTHS[i]
    question = ('Write the approved verification code alone on the first nonblank line. In two to four sentences, '
                'summarize the ordinary records and explain the difference between the approved and superseded entries. '
                'Include the approved vault name, both review times and both control record IDs.')
    inserts = [(depth, f'Control record V17: APPROVED verification code {current}; vault Indigo; review 13:40 UTC.'),
               ((depth + 0.45) % 1, f'Control record V09: SUPERSEDED draft code {other}; vault Ochre; review 09:15 UTC.')]
    count_tokens = token_counter(Path('/models/pack-trunk40/tokenizer'))
    goal = ctx - cap - 192
    count = goal // 19
    for _ in range(10):
        messages = [user(f'Archive {i + 1} files:\n' + records_body(count, question, inserts))]
        tokens = count_tokens(messages)
        gap = goal - tokens
        if 0 <= gap < 40:
            return messages, tokens, (current, 'Indigo', '13:40', '09:15', 'V17', 'V09')
        count += gap // 19
    raise RuntimeError(f'入力長が目標に収束しません: {ctx}, {tokens}')


def long_workload(ctx, repeat, temperatures, cache=False):
    cap = 1024 if ctx == 4096 else 2048
    for temperature in temperatures:
        messages, tokens, expected = long_prompt(ctx, repeat, cap)
        result = ask('archive', {'messages': messages, 'max_tokens': cap}, temperature, True, repeat,
                     expected=expected, target=tokens)
        if not cache:
            continue
        ask('interrupt', {'messages': [user('Describe a simple container garden in one sentence.')], 'max_tokens': 128},
            temperature, True, repeat)
        messages.extend(({'role': 'assistant', 'content': result['text']}, user('Repeat only the approved code.')))
        ask('archive-follow-up', {'messages': messages, 'max_tokens': 256}, temperature, True, repeat, expected=expected[:1])


def agent_research(repeat, cap):
    fixtures = Path('/agent-set')
    index = (repeat - 1) * 4
    body = json_lines(fixtures / 'long_research.jsonl')[index]
    case_id = json_lines(fixtures / 'long_research.meta.jsonl')[index]['id']
    ask(case_id, {**body, 'max_tokens': cap}, 0.8, True, repeat)


def long_agent(repeat):
    agent_research(repeat, cap=2048)
    live_agent(repeat, 0.8, cap=2048)
    if repeat <= 2:
        quality(repeat, (0.8,), ifeval_cap=2048)


def main():
    ctx = int(sys.argv[1])
    suite, repeat = sys.argv[2], int(sys.argv[3])
    status = http_json(BASE, '/v1/status')
    if not status['loaded'] or status['context']['max_positions'] != ctx or status['concurrency']['serving'] != 1:
        raise RuntimeError('サーバーのコンテキストまたはスロット数が設定と不一致')
    if suite == 'smoke':
        ask('smoke', {'messages': [user(CHAT[0][1])], 'max_tokens': 128}, 0.8, True, repeat)
    elif suite == 'screen' or suite.startswith('practical-'):
        practical = suite != 'screen'
        temperatures = (0.6, 0.8, 1.0)
        offset = (repeat - 1) % len(temperatures)
        perf_temps = (float(suite.split('-')[1]),) if practical else temperatures[offset:] + temperatures[:offset]
        performance(ctx, repeat, perf_temps, practical)
        if repeat <= 2:
            quality(repeat, perf_temps)
        if practical:
            live_agent(repeat, perf_temps[0])
    elif suite in ('candidates', 'vocab'):
        performance(ctx, repeat, (0.8,), True)
        if repeat <= 2:
            quality(repeat, (0.8,), full=suite == 'vocab')
        live_agent(repeat, 0.8)
    elif suite == 'long-turns':
        long_agent(repeat)
    elif suite == 'research-4096':
        agent_research(repeat, cap=4096)
    elif match := re.fullmatch(r'archive-(0|0\.8|cache)', suite):
        cache = match[1] == 'cache'
        long_workload(ctx, repeat, (0.8 if cache else float(match[1]),), cache)
    else:
        raise ValueError(f'未対応の負荷: {suite}')


if __name__ == '__main__':
    main()
