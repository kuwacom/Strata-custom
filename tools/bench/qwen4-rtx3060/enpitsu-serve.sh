#!/usr/bin/env bash
set -Eeuo pipefail
root=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
case $(basename -- "$0") in
    strata-qwen4-enpitsu-1gpu) gpu=1 ;;
    strata-qwen4-enpitsu-2gpu) gpu=2 ;;
    *) gpu=${1:?GPU数を指定してください}; shift ;;
esac
usage() {
    printf '利用法: strata-qwen4-enpitsu-{1gpu,2gpu} <ctx> [--q4-k] [--parallel 4 | --agent]\n' >&2
    exit 64
}
(( $# )) || usage
ctx=$1; shift
fast_args=()
use_q4k=0
use_agent=0
while (( $# )); do
    case $1 in
        --q4-k) use_q4k=1; shift ;;
        --agent) use_agent=1; shift ;;
        --parallel)
            [[ ${2:-} == 4 ]] || usage
            fast_args+=(--parallel 4)
            shift 2 ;;
        *) usage ;;
    esac
done
if (( use_agent )); then
    [[ $gpu == 2 && $use_q4k == 0 && ${#fast_args[@]} == 0 ]] || usage
    fast_args+=(--agent)
fi
case ${FAST_MODE:-serve} in serve|config) ;; *) exit 64;; esac
export FAST_CONFIG_PATH=$root/enpitsu_config.py
export FAST_RESULTS=${FAST_RESULTS:-$HOME/work/results/qwen4-loop22/serve}
case $ctx in
    4k|4K) ctx=4096 ;; 32k|32K) ctx=32768 ;; 128k|128K) ctx=131072 ;;
    256k|256K) ctx=262144 ;; 512k|512K) ctx=524288 ;; 1m|1M) ctx=1048576 ;;
esac
preset=$(jq -ce --arg cell "$gpu/$ctx" '.cells[$cell]' "$root/enpitsu-presets.json")
model_root=$HOME/models/qwen4-35b-a3b-unc
if (( use_q4k )); then
    FAST_MODEL_DIR=$model_root/X3
else
    FAST_MODEL_DIR=${STRATA_ENPITSU_MODEL_DIR:-$model_root/$(jq -r '.model_dir // "X3"' <<<"$preset")}
fi
export FAST_MODEL_DIR
export FAST_DRAFT_DIR=$FAST_MODEL_DIR
export FAST_IMAGE=${FAST_IMAGE:-$(jq -er .image <<<"$preset")}
exec bash "$root/fast-serve.sh" "$gpu" "$ctx" "${fast_args[@]}"
