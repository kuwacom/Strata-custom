#!/usr/bin/env bash
set -Eeuo pipefail
root=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
case $(basename -- "$0") in
    strata-qwen4-fast-1gpu) gpu=1 ;;
    strata-qwen4-fast-2gpu) gpu=2 ;;
    *) gpu=${1:?GPU}; shift ;;
esac
ctx=${1:?CTX}; shift
case $ctx in
    4k|4K) ctx=4096 ;; 32k|32K) ctx=32768 ;; 128k|128K) ctx=131072 ;;
    256k|256K) ctx=262144 ;; 512k|512K) ctx=524288 ;; 1m|1M) ctx=1048576 ;;
esac
mode=${FAST_MODE:-serve}
image=${FAST_IMAGE:-strata:qwen4-main3-sm86}
models=${FAST_MODEL_DIR:-$HOME/models/qwen4-35b-a3b-iq4xs}
draft=${FAST_DRAFT_DIR:-$HOME/models/qwen4-35b-a3b}
if [[ $mode == serve ]]; then
    results=${FAST_RESULTS:-$HOME/work/results/qwen4-loop16}
else
    results=${FAST_RESULTS:-$HOME/work/results/qwen4-loop14}
fi
if [[ $mode == bench && ${FAST_SUITE:-} == screen && $gpu == 2 && -e $results/prioritize-1gpu ]]; then
    printf '1GPU の温度掃引を優先し、2GPU の候補を後段へ移す\n'
    exit 76
fi
if [[ $mode == config ]]; then
    state=${FAST_STATE:?出力先が必要}
elif [[ $mode == bench ]]; then
    state=${FAST_STATE:?計測セルの出力先が必要}
else
    mkdir -p "$results"
    state=${FAST_STATE:-$(mktemp -d "$results/serve.XXXXXXXX")}
fi
if [[ $mode == bench ]]; then
    mkdir -p "$(dirname -- "$state")"
    if ! mkdir -m 700 -- "$state"; then
        [[ -d $state ]] && exit 76
        exit 1
    fi
else
    mkdir -p "$state"
fi
python3 -B "${FAST_CONFIG_PATH:-$root/fast_config.py}" "$gpu" "$ctx" "$state" "$models/expert-profile.bin" "$@"
if [[ $mode == config ]]; then
    cat "$state/config.json"
    exit
fi
test -s "$draft/mtp-rt/draft_vocab.bin"
date -u -Is > "$state/queued.txt"
batch_lock=${FAST_BATCH_LOCK:-0}
if [[ $batch_lock == 1 ]]; then
    [[ $(readlink /proc/$$/fd/9) == /tmp/strata-gpu.lock ]]
    flock -n 9
else
    exec 9>>/tmp/strata-gpu.lock
    flock 9
fi
date -u -Is > "$state/started.txt"

options=(--no-healthcheck --user "$(id -u):$(id -g)" --ulimit memlock=-1:-1 --shm-size 2g
    --stop-timeout 30 --log-driver local --log-opt max-size=2m --log-opt max-file=1 --log-opt compress=false
    -v "$state:/cell" -v "$state:/data" -v "$models:/models:ro" -v "$draft:/draft-root:ro")
# 物理 GPU を UUID で固定し、CUDA の可視順を PCI バス順に揃える
gpus=GPU-34f93166-71f7-25ff-a422-ffe6cabb2f3c
[[ $gpu != 2 ]] || gpus='"device=GPU-34f93166-71f7-25ff-a422-ffe6cabb2f3c,GPU-965b78a4-5b7d-96e8-f6f7-5291a6b3e58a"'
[[ $gpu != 1 ]] || gpus="device=$gpus"
options+=(--gpus "$gpus" -e CUDA_DEVICE_ORDER=PCI_BUS_ID)
host=127.0.0.1
port=8080
if [[ $mode == serve ]]; then
    options+=(--network host)
    port=${FAST_PORT:-8080}
else
    options+=(--network none -v "$root:/harness:ro" -v "$results:/results:ro"
        -v "$HOME/work/results/agent-set:/agent-set:ro"
        -v "$HOME/work/results/qwen4-base/bench_client.py:/harness-base/bench_client.py:ro")
fi
container='' guard=''
finish() {
    rc=$?
    if [[ -n $guard ]]; then
        kill "$guard" 2>/dev/null || true
        wait "$guard" 2>/dev/null || true
    fi
    if [[ -n $container ]]; then
        docker stop "$container" >/dev/null 2>&1 || true
        if (( rc != 0 )); then
            docker logs --tail 16 "$container" > "$state/docker.log" 2>&1 || true
        fi
        docker rm "$container" >/dev/null 2>&1 || true
    fi
    if [[ $batch_lock == 0 ]]; then flock -u 9; fi
    df -h /
    if [[ $mode == bench ]]; then
        if ! "$HOME/work/results/port/quality-venv/bin/python" -B "$results/report.py" compact "$state" "$rc"; then
            rc=1
        fi
        rm -f -- "$state/spec.tsv" "$state/engine.log" "$state/docker.log" "$state/requests.jsonl" "$state/client.log"
    fi
    printf '%s\n' "$rc" > "$state/exit.txt"
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
df -h /
if (( $(df -BM --output=avail / | tail -1 | tr -dc '0-9') < 30 * 1024 )); then
    printf 'ルートの空きが 30 GiB 未満のため停止\n' >&2
    exit 1
fi
container=$(docker run -d "${options[@]}" "$image" strata serve --config /cell/config.json \
    --host "$host" --port "$port" --offline --ready-file /cell/ready.json)
printf '%s\n' "$container" > "$state/container-id.txt"
if [[ $mode == bench ]]; then
    (
        read -r swap_start < <(awk '/^SwapFree:/ {print $2}' /proc/meminfo)
        while sleep 5; do
            read -r available swap_now < <(awk '/^MemAvailable:/ {m=$2} /^SwapFree:/ {s=$2} END {print m, s}' /proc/meminfo)
            if (( available < 8 * 1024 * 1024 || swap_start - swap_now > 1024 * 1024 )); then
                printf 'MemAvailable=%s KiB, swap_growth=%s KiB\n' "$available" "$((swap_start - swap_now))" > "$state/memory-guard.txt"
                docker stop -t 15 "$container" >/dev/null
                break
            fi
        done
    ) 9>&- &
    guard=$!
fi
deadline=$((SECONDS + 900))
while [[ ! -s $state/ready.json ]]; do
    [[ $(docker inspect -f '{{.State.Running}}' "$container") == true ]] || exit 1
    (( SECONDS < deadline )) || exit 1
    sleep 2
done
if [[ $mode == serve ]]; then
    printf 'http://127.0.0.1:%s/v1 (%s)\n' "${FAST_PORT:-8080}" "$state"
    docker logs -f "$container"
else
    read -r primary secondary < <(awk -F '\t' -v g="$gpu" -v c="$ctx" '$1==g && $2==c {print $3, $4}' "$root/fast-presets.tsv")
    grep -Fq "expert cache $primary slots" "$state/engine.log"
    if (( gpu == 2 )); then
        grep -Eq "CUDA1 runs layers .*, expert cache $secondary slots" "$state/engine.log"
    fi
    grep -Fq 'strata mtp: draft layer loaded' "$state/engine.log"
    case " $* " in
        *' --draft-sampling coupled '*|*' --draft-sampling gumbel '*)
            grep -Fq 'coupled draft sampling on' "$state/engine.log" ;;
        *' --draft-sampling prob '*)
            grep -Fq 'probabilistic draft acceptance on' "$state/engine.log" ;;
    esac
    if [[ " $* " == *' --two-tier '* ]]; then
        grep -Fq 'STRATA_MTP_2TIER_VOCAB=1: 2-tier draft head' "$state/engine.log"
    fi
    docker exec -e PYTHONPATH=/opt/strata/terminal:/opt/strata/terminal/tools:/harness-base "$container" \
        /opt/strata/terminal/python/bin/python3 -B /harness/fast_client.py "$ctx" "${FAST_SUITE:?}" "${FAST_REPEAT:?}" \
        > "$state/requests.jsonl" 2> "$state/client.log"
fi
