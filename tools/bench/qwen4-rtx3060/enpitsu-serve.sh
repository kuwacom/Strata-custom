#!/usr/bin/env bash
set -Eeuo pipefail
root=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
case $(basename -- "$0") in
    strata-qwen4-enpitsu-1gpu) gpu=1 ;;
    strata-qwen4-enpitsu-2gpu) gpu=2 ;;
    *) gpu=${1:?GPU数を指定してください}; shift ;;
esac
[[ $# == 1 ]] || { printf '利用法: strata-qwen4-enpitsu-{1gpu,2gpu} <ctx>\n' >&2; exit 64; }
ctx=${1:?コンテキスト長を指定してください}
case ${FAST_MODE:-serve} in serve|config) ;; *) exit 64;; esac
export FAST_MODEL_DIR=${STRATA_ENPITSU_MODEL_DIR:-$HOME/models/qwen4-35b-a3b-unc/X3}
export FAST_DRAFT_DIR=$FAST_MODEL_DIR
export FAST_CONFIG_PATH=$root/enpitsu_config.py
export FAST_RESULTS=${FAST_RESULTS:-$HOME/work/results/qwen4-loop22/serve}
case $ctx in
    4k|4K) ctx=4096 ;; 32k|32K) ctx=32768 ;; 128k|128K) ctx=131072 ;;
    256k|256K) ctx=262144 ;; 512k|512K) ctx=524288 ;; 1m|1M) ctx=1048576 ;;
esac
if [[ -z ${FAST_IMAGE:-} ]]; then
    FAST_IMAGE=$(jq -er --arg cell "$gpu/$ctx" '.cells[$cell].image' "$root/enpitsu-presets.json")
fi
export FAST_IMAGE
exec bash "$root/fast-serve.sh" "$gpu" "$ctx"
