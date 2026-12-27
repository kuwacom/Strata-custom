import argparse
import csv
import json
import struct
from pathlib import Path


def cap_profile(source, destination, split, first, second):
    # 後段は --expert-cache を参照しないため、各段の候補数を元の順位順で固定する
    blob = source.read_bytes()
    magic, version, layers, experts, _, count = struct.unpack_from('<4s5I', blob)
    if (magic, version, layers, experts) != (b'STRP', 1, 40, 256):
        raise ValueError(f'未対応の expert profile: {source}')
    limits = [first, second]
    ranked = []
    slots = [-1] * (layers * experts)
    for layer, expert in struct.iter_unpack('<HH', blob[24:24 + 4 * count]):
        card = int(layer >= split)
        if limits[card]:
            limits[card] -= 1
            slots[layer * experts + expert] = len(ranked)
            ranked.append((layer, expert))
    if any(limits):
        raise ValueError(f'expert profile の順位が不足: {source}')
    index = struct.pack(f'<{len(slots)}i', *slots)
    pairs = b''.join(struct.pack('<HH', *pair) for pair in ranked)
    destination.write_bytes(struct.pack('<4s5I', magic, version, layers, experts, len(ranked), len(ranked)) + pairs + index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('gpu', type=int, choices=(1, 2))
    parser.add_argument('ctx', type=int)
    parser.add_argument('state', type=Path)
    parser.add_argument('profile', type=Path)
    parser.add_argument('--parallel', type=int, choices=(1, 4), default=1)
    parser.add_argument('--temperature', type=float, choices=(0, 0.6, 0.8, 1.0), default=0.8)
    parser.add_argument('--spec', type=int, choices=(2, 3, 4, 5))
    parser.add_argument('--spec-min-p', choices=('0.3', '0.5', '0.7'))
    parser.add_argument('--draft-sampling', choices=('greedy', 'coupled', 'gumbel', 'prob'))
    parser.add_argument('--suffix', type=int, choices=(0, 3), default=0)
    parser.add_argument('--lookup-max-t', type=int, choices=(0, 8, 12, 16), default=0)
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--two-tier', action='store_true')
    parser.add_argument('--cache', choices=('off', 'ram', 'ssd'), default='off')
    parser.add_argument('--engine', default='/opt/strata/components/shapes/q4_lite/engine/0.1.96-linux-x86_64-cuda-cuda13/strata')
    opt = parser.parse_args()
    with Path(__file__).with_name('fast-presets.tsv').open() as handle:
        rows = csv.DictReader(handle, delimiter='\t')
        preset = next((r for r in rows if (int(r['gpu']), int(r['ctx'])) == (opt.gpu, opt.ctx)), None)
    if preset is None:
        parser.error(f'未登録のプリセット: {opt.gpu} GPU / {opt.ctx}')
    if opt.gpu == 2 and opt.lookup_max_t > 8:
        parser.error('2GPU の lookup 窓は最大 8')

    spec, min_p, draft_sampling = 4, '0.5', 'greedy'
    tuning = Path(__file__).with_name('fast-spec.tsv')
    if tuning.is_file() and opt.temperature > 0:
        with tuning.open() as handle:
            rows = csv.DictReader(handle, delimiter='\t')
            selected = next((r for r in rows if (int(r['gpu']), float(r['temperature'])) == (opt.gpu, opt.temperature)), None)
        if selected is None:
            parser.error(f'採用済み設定がありません: {opt.gpu} GPU / 温度 {opt.temperature}')
        spec, min_p, draft_sampling = int(selected['spec']), selected['min-p'], selected['draft-sampling']
    spec = opt.spec or spec
    min_p = opt.spec_min_p or min_p
    draft_sampling = opt.draft_sampling or draft_sampling

    args = {
        'pack': '/models/pack-trunk40', 'native': '/models/qwen4-35b-a3b-trunk40.gguf',
        'native-dense-gguf': '/models/qwen4-35b-a3b-trunk40.gguf',
        'ple-gguf': '/models/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf',
        'expert-profile': '/models/expert-profile.bin', 'expert-cache': preset['cache0'],
        'prefill': preset['prefill'], 'max-context': opt.ctx, 'kv': 'int8', 'kv-resident': preset['kv_resident'],
        'vram-reserve-mib': preset['reserve_mib'], 'pcie-frac': preset['pcie_frac'],
        'mtp': '/draft-root/mtp-rt', 'mtp-draft-vocab': '/draft-root/mtp-rt/draft_vocab.bin',
        'spec': spec, 'spec-min-p': min_p, 'suffix-draft': opt.suffix,
        'lookup-max-t': opt.lookup_max_t, 'lookup-chain': 0, 'prompt-cache': 0,
    }
    opt.state.mkdir(parents=True, exist_ok=True)
    if opt.gpu == 2:
        cap_profile(opt.profile, opt.state / 'expert-profile.bin', int(preset['split']),
                    int(preset['cache0']), int(preset['cache1']))
        args.update({'layer-split': preset['split'], 'split-device': 1, 'expert-profile': '/cell/expert-profile.bin'})
    if opt.cache != 'off':
        args.update({'prompt-cache': 3, 'conversation-cache-mib': 4096, 'conversation-cache-slots': 1})
    if opt.cache == 'ssd':
        args.update({'conversation-spill-dir': '/cell/spill', 'conversation-spill-mib': 4096})

    env = {'STRATA_SELECT_TWO_PASS': preset['two_pass'], 'STRATA_KV_PREFETCH': preset['kv_prefetch'],
           'STRATA_SELECT_F16_EXACT': preset['f16_exact'], 'STRATA_SPEC_COUPLED': '0', 'STRATA_SPEC_GUMBEL': '0', 'STRATA_SPEC_PROB': '0',
           'STRATA_SPEC_MIN_TEMP': '0', 'STRATA_SPEC_DEPTH': '1'}
    # upstream が sm_86 の既定で有効にする未評価の高速化 (丸めが変わるものを含む) を止め、検証済みの経路に固定する
    env.update(dict.fromkeys((
        'STRATA_RTX30_Q4', 'STRATA_KQP_CUDA', 'STRATA_HC_BF16TC', 'STRATA_K256_CPASYNC', 'STRATA_PA_I8_TR',
        'STRATA_DQ_FAST', 'STRATA_Q8_V70', 'STRATA_MMVQ_IL_86Q', 'STRATA_ATTN_PF', 'STRATA_UC_SWZ'), '0'))
    if opt.gpu == 1 and opt.ctx == 262144:
        env['STRATA_L3_PF'] = '0'
    if draft_sampling in ('coupled', 'gumbel'):
        env['STRATA_SPEC_COUPLED'] = '1'
    if draft_sampling == 'gumbel':
        env['STRATA_SPEC_GUMBEL'] = '1'
    if draft_sampling == 'prob':
        env.update(STRATA_SPEC_PROB='1', STRATA_SPEC_PROB_GATE='top')
    if opt.two_tier:
        env['STRATA_MTP_2TIER_VOCAB'] = '1'
    if opt.trace:
        env['STRATA_SPEC_TRACE'] = '/cell/spec.tsv'
    cfg = {'exe': opt.engine, 'lib_dirs': [str(Path(opt.engine).parent)],
           'args': [str(item) for key, value in args.items() for item in (f'--{key}', value)],
           'arch': 'qwen4exp_q4_lite', 'model_name': 'qwen4-35b-a3b-ud-iq4_xs', 'backend': 'cuda',
           'gpu': list(range(opt.gpu)), 'parallel': opt.parallel, 'drafting': 'manual', 'thinking': 'on',
           'sampling': {'temperature': opt.temperature, 'top_p': 0.95}, 'tokenizer': '/models/pack-trunk40/tokenizer',
           'cwd': '/cell', 'log': '/cell/engine.log', 'api_key': 'none', 'env': env}
    (opt.state / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')


if __name__ == '__main__':
    main()
