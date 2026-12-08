#!/usr/bin/env bash
set -uo pipefail
export TZ=UTC
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
results="$HOME/work/results/qwen4-tune"
cd "$results" || exit

report() {
    python3 -B "$root/summary.py" > table.next.md && mv table.next.md table.md
}

run() {
    local gpu=$1 ctx=$2 arm=$3
    local cell="$results/$arm/${gpu}gpu/$ctx"
    if [[ ! -s $cell/status.txt ]]; then
        "$root/run.sh" "$@"
    fi
    report
    [[ -f $cell/status.txt && $(<"$cell/status.txt") == complete ]]
}

while [[ ! -s screening-completed.txt ]]; do
    if ! kill -0 "$(<campaign.pid)" 2>/dev/null; then
        printf '%s スクリーニングが停止したため、後続を中止\n' "$(date -Is)"
        exit 1
    fi
    sleep 30
done
python3 -B "$root/selection.py" select > selected.tsv || exit

decisions="$results/preset-decisions.tsv"
printf 'GPU\tctx\tarm\toptions\n' > "$decisions"
while IFS=$'\t' read -r gpu ctx arm options; do
    prefix="${gpu}gpu/$ctx"
    if [[ $arm == unavailable ]]; then
        printf '%s\t%s\t不成立\t\n' "$gpu" "$ctx" >> "$decisions"
        continue
    fi
    if [[ $ctx == 1048576 && $arm != upstream ]]; then
        mkdir -p "tuned/${gpu}gpu"
        ln -s "../../$arm/$prefix" "tuned/$prefix"
        printf '%s\t%s\t%s\t%s\n' "$gpu" "$ctx" "$arm" "$options" >> "$decisions"
        report
        continue
    fi
    if [[ $arm != upstream ]]; then
        read -r -a args <<< "$options"
        if run "$gpu" "$ctx" tuned-check 3 measure "${args[@]}" &&
           python3 -B "$root/selection.py" validate "$gpu" "$ctx" tuned-check; then
            mkdir -p "tuned/${gpu}gpu"
            ln -s "../../tuned-check/$prefix" "tuned/$prefix"
            printf '%s\t%s\t%s\t%s\n' "$gpu" "$ctx" "$arm" "$options" >> "$decisions"
            report
            continue
        fi
    fi
    repeats=3
    [[ $ctx != 1048576 ]] || repeats=1
    if run "$gpu" "$ctx" tuned "$repeats" measure; then
        printf '%s\t%s\tupstream\t\n' "$gpu" "$ctx" >> "$decisions"
    fi
done < selected.tsv

lookup() {
    awk -F '\t' -v gpu="$1" -v ctx="$2" '$1==gpu && $2==ctx {print $4}' "$decisions"
}
for gpu in 1 2; do
    read -r -a args <<< "$(lookup "$gpu" 262144)"
    run "$gpu" 262144 profile-tuned 1 measure "${args[@]}" STRATA_PREFILL_TIMING=1 STRATA_DECODE_TIMING=1 \
        STRATA_VERIFY_PROFILE=1 STRATA_SPLIT_TIMING=1 || true
    run "$gpu" 262144 quality-upstream 0 quality || true
    run "$gpu" 262144 quality-tuned 0 quality "${args[@]}" || true
done

python3 -B "$root/profiles.py" > profiles.md
if ! "$HOME/work/results/port/quality-venv/bin/python" -B "$root/score_quality.py" > quality.md 2> quality-error.log; then
    printf '\n品質の採点が中断した。詳細は `quality-error.log`。\n' >> quality.md
fi
python3 -B "$root/selection.py" presets "$decisions" "$root/presets.tsv" || exit
python3 -B "$root/selection.py" ram > "$root/presets-ram.tsv" || exit
ln -s "$root/preset.sh" "$HOME/work/bin/strata-qwen4-tuned-1gpu"
ln -s "$root/preset.sh" "$HOME/work/bin/strata-qwen4-tuned-2gpu"
{
    printf '\n'
    cat profiles.md quality.md
    printf '\n## 採用した設定\n\n'
    printf "\`preset-decisions.tsv\` は性能の採否、worktree の \`presets.tsv\` は品質判定を反映した配布値。\n"
} >> NOTES.md
report
date -Is > finalize-completed.txt
