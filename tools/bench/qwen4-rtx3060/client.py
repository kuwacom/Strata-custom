import json
import math
import re
import sys
import time
from pathlib import Path

import build_standard_corpus
from bench_client import BASE, CAP, SMOKES, long_fixture, read_json, token_counter, write_row
from build_standard_corpus import records_body
from serve.frontend import ChatTemplate
from strata_bench import chat, digest, http_json
from strata_tokenizer import Tokenizer


def needle_fixture(count_tokens, context, label, trial):
    needles = ('CEDAR-70291', 'MAPLE-35804', 'BIRCH-91563')
    depths = (0.5, 0.1, 0.9)
    expected = needles[trial - 1]
    depth = depths[trial - 1]
    goal = context - 512
    count = goal // 18
    question = ('What is the archive verification code above? Copy the exact code on the first line. '
                'Then explain in at least two complete sentences how the verification entry differs '
                'from the ordinary records. Do not invent any other code.')
    for _ in range(10):
        body = records_body(count, question, [(depth, f'Special audit record: archive verification code = {expected}.')])
        messages = [{'role': 'user', 'content': f'{label}: data follows.\n{body}'}]
        tokens = count_tokens(messages)
        gap = goal - tokens
        if 0 <= gap <= 32:
            return messages, tokens, expected, depth
        count += gap // 18
    raise ValueError(f'ctx={context} の needle のトークン数を合わせられません ({tokens})')


def conversation_request(messages, turn):
    result = chat(BASE, '', messages, 64)
    metrics = digest(result)
    write_row({'type': 'conversation', 'turn': turn, 'metrics': metrics, 'result': result})
    if not metrics['ok']:
        raise RuntimeError(f'会話キャッシュの {turn} に失敗: {metrics["err"]}')
    return result, metrics


def check_conversation(count_tokens, mode):
    cases_path = Path('/tune/conversation-disk-seed/1gpu/262144/followup.json')
    if mode == 'disk-restore':
        messages = json.loads(cases_path.read_text())
        _, metrics = conversation_request(messages, 'after-restart')
        return 0 if (metrics['reused_tokens'] or 0) >= 131072 else 1

    messages, _, _, _ = needle_fixture(count_tokens, 132096, 'Conversation', 1)
    result, cold = conversation_request(messages, 'cold')
    messages.extend(({'role': 'assistant', 'content': result['text']},
                     {'role': 'user', 'content': 'Repeat the archive verification code and nothing else.'}))
    short = [{'role': 'user', 'content': 'Name three common types of deciduous trees.'}]
    if mode == 'disk-seed':
        # 1 スロットの RAM キャッシュから追い出すには、割り込み履歴も 1024 トークン以上で park させる
        interleave, _ = long_fixture(count_tokens, 2048, 'Disk interleave')
        conversation_request(interleave, 'interleave')
        conversation_request(short, 'evict')
        Path('/cell/followup.json').write_text(json.dumps(messages))
        engine_log = Path('/cell/engine.log')
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            saved = re.findall(r'conversation cache: spilled (\d+) tokens to the SSD tier', engine_log.read_text())
            if any(int(tokens) >= cold['prompt_tokens'] for tokens in saved):
                return 0
            time.sleep(0.5)
        raise RuntimeError('長文の RAM 退避が SSD に書き終わりませんでした')
    conversation_request(short, 'interleave')
    _, metrics = conversation_request(messages, 'follow-up')
    return 0 if (metrics['reused_tokens'] or 0) >= 131072 else 1


class Qwen4QualityCounter(build_standard_corpus.Counter):
    """既存品質ゲートの入力検証でも pack の pre-tokenizer と special ID を使用する"""

    def __init__(self, tokenizer_dir, template_path):
        vocab = read_json(tokenizer_dir / 'vocab.json')
        tokens = sorted(vocab, key=vocab.__getitem__)
        merges = (tokenizer_dir / 'merges.txt').read_text(encoding='utf-8').split('\n')
        types = read_json(tokenizer_dir / 'token_type.json')
        cfg = read_json(tokenizer_dir / 'tokenizer.json')
        self.tok = Tokenizer(tokens, merges, types, cfg['pre'], cfg.get('special_ids'), normalizer=cfg.get('normalizer'))
        self.template = ChatTemplate(template_path)


def main():
    context = int(sys.argv[1])
    count = int(sys.argv[3])
    mode = sys.argv[4]
    if mode == 'quality':
        import quality_gate
        build_standard_corpus.Counter = Qwen4QualityCounter
        quality_gate.client(context, 3600, quality_gate.read(Path('/data/work.json')))
        return 0
    status = http_json(BASE, '/v1/status')
    write_row({'type': 'status', 'status': status})
    if not status['loaded'] or status['context']['max_positions'] != context or status['concurrency']['serving'] != 1:
        raise RuntimeError('要求した単一スロット・コンテキストでロードされていません')
    if mode in {'ram-cache', 'disk-seed', 'disk-restore'}:
        count_tokens = token_counter(Path(sys.argv[2]))
        return check_conversation(count_tokens, mode)
    for language, prompt in SMOKES:
        result = chat(BASE, '', [{'role': 'user', 'content': prompt}], 64)
        write_row({'type': 'quality', 'language': language, 'prompt': prompt, 'result': result})
    if mode == 'trace':
        prompts = (
            'Explain why database indexes accelerate queries and when they are counterproductive, with examples.',
            '小学校の授業で月の満ち欠けを説明する実験を、手順と観察結果の例を含めて提案してください。',
            'Design a simple Python job queue with retries. Give a concise implementation and discuss failure modes.',
            'Write a travel diary about restoring a rain garden in a small town, in the first person.',
            'Como puede cambiar una ciudad su sistema de transporte para reducir la congestion? Describe tres opciones.',
            'Give a worked example of calculating the radius of a circle given its area and two applications.',
            'Explain the difference between supervised and unsupervised learning with a concrete business example.',
            'Compare three ways to plan a weekly budget when income arrives irregularly.',
        )
        for prompt in prompts:
            result = chat(BASE, '', [{'role': 'user', 'content': prompt}], 256)
            write_row({'type': 'trace', 'prompt': prompt, 'result': result})
            if not digest(result)['ok']:
                return 1
        return 0
    count_tokens = token_counter(Path(sys.argv[2]))
    all_valid = True
    for trial, label in enumerate(('Alpha', 'Bravo', 'Charlie')[:count], 1):
        expected, depth = None, None
        if context >= 524288:
            messages, target, expected, depth = needle_fixture(count_tokens, context, label, trial)
        else:
            messages, target = long_fixture(count_tokens, context, label)
        print(f'ctx={context} trial={trial} input={target}', file=sys.stderr, flush=True)
        answer = chat(BASE, '', messages, CAP, timeout=14400)
        metrics = digest(answer)
        prompt_tokens = metrics['prompt_tokens']
        reused = metrics['reused_tokens']
        needle_ok = expected is None or expected in answer['text'].split('\n', 1)[0]
        valid = (
            metrics['ok'] and bool(answer['text'].strip()) and metrics['generated_tokens'] >= 16
            and prompt_tokens is not None and abs(prompt_tokens - target) <= 40
            and prompt_tokens + CAP <= context
            and reused is not None and reused <= 32
            and metrics['read_tokens'] == prompt_tokens - reused
            and metrics['prompt_tps_source'] == 'engine' and metrics['decode_tps_source'] == 'engine'
            and all(isinstance(tps, (int, float)) and math.isfinite(tps) and tps > 0
                    for tps in (metrics['prompt_tps'], metrics['decode_tps']))
        )
        write_row({'type': 'measurement', 'trial': trial, 'valid': valid, 'target_tokens': target,
                   'needle_expected': expected, 'needle_depth': depth, 'needle_ok': needle_ok,
                   'metrics': metrics, 'result': answer})
        all_valid = all_valid and valid and needle_ok
    return 0 if all_valid else 1


if __name__ == '__main__':
    sys.exit(main())
