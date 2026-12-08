import json
import sys
from pathlib import Path

from summary import ROOT, rows


PORT = Path.home() / 'work/results/port'
sys.path.insert(0, str(PORT / 'quality-bin'))
import quality_eval


def main():
    plan = json.loads((PORT / 'quality-smoke-plan.json').read_text())
    cases = {case['id']: case for family in plan['quality'].values() for case in family}
    cache = {}
    regressions = {}
    print('## 実回答の品質\n')
    print('r02 の移植時に使用した r01 比較用 smoke ケースと採点器を使用。温度 0。Qwen4 の token replay/KL は未比較。\n')
    print('| GPU | ケース | upstream | tuned | 出力の完全一致 |')
    print('|---:|---|---|---|---|')
    for gpu in (1, 2):
        cells = [ROOT / name / f'{gpu}gpu/262144' for name in ('quality-upstream', 'quality-tuned')]
        inputs = {(row['tokenizer_sha256'], row['template_sha256']) for cell in cells for row in rows(cell, 'configuration')}
        if len(inputs) > 1:
            raise ValueError(f'{gpu} GPU: 語彙またはテンプレートが不一致')
        base, tuned = ({row['id']: row for row in rows(cell, 'result')} for cell in cells)
        worse = []
        for case_id, case in cases.items():
            if case_id in base and case_id in tuned and base[case_id]['prompt_key'] != tuned[case_id]['prompt_key']:
                raise ValueError(f'{gpu} GPU の {case_id}: 入力トークンが不一致')
            arm_results = []
            texts = []
            for arm in (base, tuned):
                row = arm.get(case_id)
                if row is None:
                    arm_results.append('未測定')
                    texts.append(None)
                else:
                    text = row['evidence']['final_answer']
                    passed = row['record']['status'] == 'completed' and bool(text.strip()) and quality_eval.score(case, text, cache)
                    arm_results.append('正答' if passed else '不正答')
                    texts.append(text)
            if arm_results == ['正答', '不正答']:
                worse.append(case_id)
            match = '—' if None in texts else '一致' if texts[0] == texts[1] else '差あり'
            print(f'| {gpu} | {case_id} | {arm_results[0]} | {arm_results[1]} | {match} |')
        regressions[gpu] = worse
    (ROOT / 'quality-regressions.json').write_text(json.dumps(regressions, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
