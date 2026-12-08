#!/usr/bin/env bash
set -euo pipefail
root=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
if (( $# < 1 || $# > 2 )); then
    printf 'strata-qwen4-tuned-{1gpu,2gpu} CTX [ram]\n' >&2
    exit 2
fi
case $(basename -- "$0") in
    strata-qwen4-tuned-1gpu) gpu=1 ;;
    strata-qwen4-tuned-2gpu) gpu=2 ;;
    *) printf 'strata-qwen4-tuned-{1gpu,2gpu} CTX [ram]\n' >&2; exit 2 ;;
esac
case ${2:-tuned} in
    tuned) presets="$root/presets.tsv" ;;
    ram) presets="$root/presets-ram.tsv" ;;
    *) printf 'モードは tuned または ram を指定してください\n' >&2; exit 2 ;;
esac
ctx=$1
line=$(awk -F '\t' -v gpu="$gpu" -v ctx="$ctx" '$1==gpu && $2==ctx && $3!="不成立" {print "ok " ($4=="-" ? "" : $4); exit}' "$presets")
if [[ -z $line ]]; then
    printf '%s GPU / ctx %s の検証済みプリセットがありません\n' "$gpu" "$ctx" >&2
    exit 2
fi
read -r -a args <<< "${line#ok }"
exec python3 -B "$root/config.py" "$gpu" "$ctx" "${args[@]}"
