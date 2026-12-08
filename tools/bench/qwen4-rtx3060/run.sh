#!/usr/bin/env bash
set -Eeuo pipefail
export TZ=UTC
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
results="$HOME/work/results/qwen4-tune"
base="$HOME/work/results/qwen4-base"
models="$HOME/models/qwen4-35b-a3b"
source_dir="$HOME/work/wt/qwen4-base/terminal"
image=strata:qwen4-base-sm86
python=/opt/strata/terminal/python/bin/python3
tokenizer=/models/pack-trunk40/tokenizer
port_results="$HOME/work/results/port"

gpu_count=$1 context=$2 name=$3 repeats=$4 mode=$5
shift 5
cell="$results/$name/${gpu_count}gpu/$context"
mkdir -p "$(dirname "$cell")"
mkdir -m 700 "$cell"
mkdir "$cell/data"
python3 "$root/config.py" "$gpu_count" "$context" "$@" > "$cell/config.json"

exec 9>>/tmp/strata-gpu.lock
flock 9
printf '%s 開始 %s\n' "$(date -Is)" "$cell"
date -Is > "$cell/started.txt"
container='' gpu_sampler='' host_sampler=''
finish() {
    if [[ -n $container ]]; then
        docker stop -t 45 "$container" >/dev/null || true
        docker logs --timestamps "$container" > "$cell/docker.log" 2>&1 || true
    fi
    for sampler in "$gpu_sampler" "$host_sampler"; do
        if [[ -n $sampler ]]; then
            kill "$sampler" 2>/dev/null || true
            wait "$sampler" 2>/dev/null || true
        fi
    done
    if [[ -n $container ]]; then docker rm "$container" >/dev/null; fi
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

nvidia-smi --query-gpu=timestamp,index,memory.used,memory.free,temperature.gpu,clocks.sm,power.draw,utilization.gpu,pcie.link.gen.current,pcie.link.width.current \
    --format=csv,noheader,nounits --loop-ms=200 > "$cell/vram.csv" 9>&- &
gpu_sampler=$!
awk '/^(SwapTotal|SwapFree|MemTotal|MemAvailable|Unevictable|Mlocked):/ {print}' /proc/meminfo > "$cell/meminfo-start.txt"
awk '/^nr_foll_pin_/' /proc/vmstat > "$cell/vmstat-start.txt"
page_kib=$(( $(getconf PAGESIZE) / 1024 ))
printf 'page_kib %s\n' "$page_kib" >> "$cell/vmstat-start.txt"
initial_swap=$(awk '/^SwapFree:/ {print $2}' "$cell/meminfo-start.txt")
mounts=()
client=(/cell/client.py "$context" "$tokenizer" "$repeats" "$mode")
case $mode in
    disk-*)
        mkdir -p "$HOME/cache/strata-conv"
        mounts+=(-v "$HOME/cache/strata-conv:/conversation-disk")
        ;;
    quality)
        mkdir -p "$cell/data/state/strata/launch"
        cp "$cell/config.json" "$cell/data/state/strata/launch/baseline-bench.json"
        : > "$cell/bench-key"
        python3 -B "$port_results/quality-bin/quality_gate.py" work "$port_results/quality-smoke-plan.json" quality "$cell/data"
        mounts+=(-v "$port_results/quality-bin:/quality-tools:ro" -v "$cell/bench-key:/bench-key:ro")
        ;;
esac
if ! container=$(docker run -d --no-healthcheck --network none --gpus all --user "$(id -u):$(id -g)" \
    --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 45 \
    -v "$cell:/cell" -v "$cell/data:/data" -v "$models:/models:ro" -v "$results:/tune:ro" \
    -v "$source_dir:/bench-src:ro" -v "$base/bench_client.py:/cell/bench_client.py:ro" \
    -v "$root/client.py:/cell/client.py:ro" "${mounts[@]}" "$image" \
    strata serve --config /cell/config.json --host 127.0.0.1 --port 8080 --offline \
    --ready-file /cell/ready.json 2> "$cell/docker-run.err"); then
    echo docker-run-failed > "$cell/status.txt"
    exit 1
fi
printf '%s\n' "$container" > "$cell/container-id.txt"
(
    printf 'utc\tMemTotal_kB\tMemAvailable_kB\tSwapTotal_kB\tSwapFree_kB\tUnevictable_kB\tMlocked_kB\tcontainer_VmPin_kB\tcontainer_VmLck_kB\tcontainer_memory_B\tcontainer_anon_B\tcontainer_file_B\tFOLL_PIN_live_kB\n'
    host_pid=$(docker inspect --format '{{.State.Pid}}' "$container")
    cgroup="/sys/fs/cgroup$(awk -F: '$1 == 0 {print $3}' "/proc/$host_pid/cgroup")"
    while [[ -d /proc/$host_pid ]]; do
        read -r total available swap_total swap_free unevictable mlocked < <(
            awk '/^MemTotal:/ {t=$2} /^MemAvailable:/ {a=$2} /^SwapTotal:/ {s=$2} /^SwapFree:/ {f=$2}
                /^Unevictable:/ {u=$2} /^Mlocked:/ {m=$2} END {print t,a,s,f,u,m}' /proc/meminfo)
        mapfile -t pids < "$cgroup/cgroup.procs"
        state_files=()
        for pid in "${pids[@]}"; do
            [[ -r /proc/$pid/status ]] && state_files+=("/proc/$pid/status")
        done
        read -r pinned locked < <(awk '/^VmPin:/ {p+=$2} /^VmLck:/ {l+=$2} END {print p+0,l+0}' "${state_files[@]}" 2>/dev/null)
        read -r memory < "$cgroup/memory.current"
        read -r anon file < <(awk '$1=="anon" {a=$2} $1=="file" {f=$2} END {print a,f}' "$cgroup/memory.stat")
        foll_pin=$(awk -v kib="$page_kib" '$1=="nr_foll_pin_acquired" {a=$2} $1=="nr_foll_pin_released" {r=$2}
            END {printf "%.0f", (a-r)*kib}' /proc/vmstat)
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$(date -Is)" "$total" "$available" "$swap_total" "$swap_free" "$unevictable" "$mlocked" "$pinned" "$locked" "$memory" "$anon" "$file" "$foll_pin"
        if (( available < 8 * 1024 * 1024 || initial_swap - swap_free > 1024 * 1024 )); then
            printf '%s RAM 保護停止: available=%s KiB swap_growth=%s KiB\n' \
                "$(date -Is)" "$available" "$((initial_swap - swap_free))" > "$cell/memory-guard.txt"
            docker stop -t 15 "$container" >/dev/null
            break
        fi
        sleep 2
    done
) > "$cell/memory.tsv" 2> "$cell/memory.log" 9>&- &
host_sampler=$!
deadline=$((SECONDS + 1200))
status=startup-timeout
while (( SECONDS < deadline )); do
    if [[ -s $cell/ready.json ]]; then
        status=ready
        break
    fi
    if [[ $(docker inspect --format '{{.State.Status}}' "$container") != running ]]; then
        status="startup-exit-$(docker inspect --format '{{.State.ExitCode}}' "$container")"
        break
    fi
    sleep 2
done
if [[ $status == ready ]]; then
    printf '%s ready %s\n' "$(date -Is)" "$cell"
    if docker exec -e PYTHONPATH=/bench-src:/bench-src/tools:/quality-tools "$container" \
        "$python" -B "${client[@]}" > "$cell/requests.jsonl" 2> "$cell/client.log"; then
        status=complete
    else
        status=benchmark-failed
    fi
fi
[[ ! -s $cell/memory-guard.txt ]] || status=memory-guard
docker inspect --format '{{json .State}}' "$container" > "$cell/container-state.json"
printf '%s\n' "$status" > "$cell/status.txt"
date -Is > "$cell/ended.txt"
printf '%s %s %s\n' "$(date -Is)" "$status" "$cell"
[[ $status == complete ]]
