#!/usr/bin/env bash
set -uo pipefail
export TZ=UTC
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
results="$HOME/work/results/qwen4-tune"
source_dir="$HOME/work/wt/qwen4-base"
cd "$results" || exit

report() {
    python3 -B "$root/summary.py" > "$results/table.next.md" && mv "$results/table.next.md" "$results/table.md"
}

run() {
    local gpu=$1 ctx=$2 arm=$3
    local cell="$results/$arm/${gpu}gpu/$ctx"
    if [[ -s $cell/status.txt ]]; then
        printf '%s 記録済み %s\n' "$(date -Is)" "$cell"
    else
        "$root/run.sh" "$@"
    fi
    report
    [[ -f $cell/status.txt && $(<"$cell/status.txt") == complete ]]
}

while [[ ! -f initial-completed.txt ]]; do
    if ! kill -0 "$(<initial.pid)" 2>/dev/null; then
        printf '%s 初期計測が停止したため、後続を中止\n' "$(date -Is)"
        exit 1
    fi
    sleep 30
done
report

# 1M 完走を優先し、同じ 20K 窓で int8 が不成立の場合だけ KV 形式を替える
for gpu in 1 2; do
    if ! run "$gpu" 1048576 stream20k 1 measure kv-resident=20480; then
        run "$gpu" 1048576 stream20k-k8v4 1 measure kv-resident=20480 kv=k8v4 ||
            run "$gpu" 1048576 stream20k-fp8 1 measure kv-resident=20480 kv=fp8 ||
            run "$gpu" 1048576 stream20k-yarn 1 measure kv-resident=20480 rope-scaling=yarn rope-scale=4 ||
            run "$gpu" 983040 stream20k 1 measure kv-resident=20480 ||
            run "$gpu" 917504 stream20k 1 measure kv-resident=20480 ||
            run "$gpu" 786432 stream20k 1 measure kv-resident=20480 || true
    fi
done

for gpu in 1 2; do
    for ctx in 4096 32768 131072 262144; do
        run "$gpu" "$ctx" upstream 3 measure || true
    done
done

if run 1 32768 routing-retry 0 trace dump-routing=/cell/routing.bin expert-cache=0 suffix-draft=0 &&
   [[ -s routing-retry/1gpu/32768/routing.bin ]]; then
    python3 -B "$source_dir/terminal/tools/make_profile.py" routing-retry/1gpu/32768/routing.bin \
        --no-base --n-layer 40 --n-expert 256 --out expert-profile-routing.bin > ranking.log
fi

for gpu in 1 2; do
    for ctx in 32768 262144; do
        if [[ -s expert-profile-routing.bin ]]; then
            run "$gpu" "$ctx" ranking 2 measure expert-profile=/tune/expert-profile-routing.bin || true
        fi
    done
    run "$gpu" 262144 stream20k 2 measure kv-resident=20480 || true
    run "$gpu" 32768 prefill2048 2 measure prefill=2048 || true
    run "$gpu" 32768 prefill8192 2 measure prefill=8192 || true
    run "$gpu" 262144 prefill8192 2 measure prefill=8192 || true
    run "$gpu" 32768 reserve384 2 measure vram-reserve-mib=384 || true
    run "$gpu" 32768 lookup0 2 measure suffix-draft=0 || true
    run "$gpu" 32768 lookup4 2 measure spec=4 || true
    slots=$(awk '/expert cache [0-9]+ slots,/ {print $5; exit}' "upstream/${gpu}gpu/32768/engine.log")
    if [[ $slots =~ ^[0-9]+$ ]]; then
        run "$gpu" 32768 expert90pct 2 measure "expert-cache=$((slots * 9 / 10))" || true
    fi
done
run 1 32768 expert90actual 2 measure expert-cache=3010 || true

for split in 20 24; do
    for ctx in 32768 262144; do
        run 2 "$ctx" "split$split" 2 measure "layer_split=$split" || true
    done
done
for split in auto 20 24; do
    run 2 32768 "split-timing-$split" 1 measure "layer_split=$split" STRATA_SPLIT_TIMING=1 || true
done

run 1 262144 conversation-ram 0 ram-cache conversation-cache-mib=4096 conversation-cache-slots=1 || true
spill=(conversation-cache-mib=4096 conversation-cache-slots=1 conversation-spill-dir=/conversation-disk \
       conversation-spill-mib=4096 conversation-spill-persist=1)
if run 1 262144 conversation-disk-seed 0 disk-seed "${spill[@]}"; then
    if [[ ! -f disk-file-sizes.tsv ]]; then
        find "$HOME/cache/strata-conv" -type f -printf '%s\t%p\n' > disk-file-sizes.tsv
    fi
    run 1 262144 conversation-disk-restore 0 disk-restore "${spill[@]}" || true
fi

for gpu in 1 2; do
    # 32K 窓は、セットアップが RAM 条件を満たす場合に auto で書く値と同一
    for resident in 20480 32768 8192; do
        case $resident in
            20480) arm=stream20k ;;
            32768) arm=auto32k ;;
            8192) arm=stream8k ;;
        esac
        run "$gpu" 524288 "$arm" 2 measure "kv-resident=$resident" || true
        if (( resident != 20480 )); then
            run "$gpu" 1048576 "$arm" 1 measure "kv-resident=$resident" || true
        fi
    done
done

date -Is > screening-completed.txt
report
