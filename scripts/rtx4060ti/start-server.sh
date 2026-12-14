#!/usr/bin/env bash
set -euo pipefail

preset=${1:-}
case "$preset" in
    1gpu|1gpu-qsab|2gpu|2gpu-qsab|2gpu-no-qsab) ;;
    *) printf '使い方: %s {1gpu|1gpu-qsab|2gpu|2gpu-qsab|2gpu-no-qsab} CONTEXT MODEL_SUBDIR [safe|fast|turbo] [SPILL_DIR]\n' "$0" >&2; exit 2 ;;
esac
context=${2:?コンテキスト長を指定してください}
model_subdir=${3:?STRATA_MODELS_DIR からのモデルディレクトリを指定してください}
mode=${4-safe}
spill_dir=${5:-${STRATA_SPILL_DIR:-}}
tail_skip=0
case "$mode" in
    safe|fast) ;;
    turbo) tail_skip=7 ;;
    *) printf '起動モードは safe、fast、turbo のいずれかを指定してください: %s\n' "$mode" >&2; exit 2 ;;
esac
preset_dir=$(cd -- "$(dirname -- "$0")" && pwd)
source "$preset_dir/preset-$preset.env"

launch_preset="rtx4060ti-$preset"
dflash_mount=()
mode_settings='STRATA_PIPELINE_AUTO=0'
if [[ $mode == safe ]]; then
    drafting=off
    mode_settings+=' pipeline-windows=0'
elif [[ $gpus == *,* ]]; then
    drafting=mtp
    mode_settings+=' pipeline-windows=0 spec=4 spec-min-p=0.5'
else
    drafting=dflash2
    # 旧プリセットに保存された pipeline-windows=0 でも launcher は DFlash2 を無効にする
    launch_preset+=-dflash2
    spec=4
    draft_conf=0.5
    normalized_context=${context//[ _,]/}
    if [[ $normalized_context =~ ^(0*4096(\.0+)?|0*4(\.0+)?[kK])$ ]]; then
        spec=6
    elif [[ $mode == fast && $normalized_context =~ ^(0*32768(\.0+)?|0*32(\.0+)?[kK])$ ]]; then
        spec=6
        draft_conf=0.65
    elif [[ $mode == fast && $normalized_context =~ ^(0*524288(\.0+)?|0*512(\.0+)?[kK]|0+\.50*[mM])$ ]]; then
        spec=8
        draft_conf=0.65
    fi
    dflash_pack=/data/Strata-data/dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack
    mode_settings+=" spec=$spec draft-conf=$draft_conf draft-model=$dflash_pack"
fi

case "$mode:$preset" in
    fast:2gpu|fast:2gpu-qsab) mode_settings+=' STRATA_SPLIT_MTP_BATCH=1' ;;
    safe:1gpu-qsab|safe:2gpu|safe:2gpu-qsab) mode_settings+=' STRATA_HC_Q8_MID=1 STRATA_PF_BATCH=64' ;;
esac

model_dir=$(realpath -e -- "${STRATA_MODELS_DIR:?モデル格納先を指定してください}/$model_subdir")
data_dir=$(realpath -e -- "${STRATA_DATA_DIR:?既存のデータディレクトリを指定してください}")
key_file=$(realpath -e -- "${STRATA_API_KEY_FILE:?API キーファイルを指定してください}")
image=${STRATA_IMAGE:?統合エンジン入りの Docker イメージを指定してください}

# HC のチャンク作業域を確保した統合測定と、同じ CPU share 設定を使う
settings="STRATA_PREFILL_CPU_SHARE=0 STRATA_ROUTE_TAIL_SKIP=$tail_skip suffix-draft=0 lookup-max-t=0 $prefill_settings $mode_settings"

if [[ $drafting == dflash2 ]]; then
    host_pack="$data_dir${dflash_pack#/data}"
    if [[ ! -f $host_pack || ! -r $host_pack ]]; then
        printf 'DFlash2 の pack を読み込めません: %s\n' "$host_pack" >&2
        exit 2
    fi
    dflash_mount=(--mount "type=bind,src=${host_pack%/*},dst=${dflash_pack%/*},readonly")
fi

spill_mount=()
if [[ -n $spill_dir ]]; then
    if [[ $gpus == *,* ]]; then
        printf '会話キャッシュの SSD 層は 1 GPU のみ有効です: %s\n' "$preset" >&2
    fi
    spill_mib=${STRATA_SPILL_MIB:-80000}
    if [[ ! $spill_mib =~ ^[0-9]+$ ]]; then
        printf 'STRATA_SPILL_MIB は 0 以上の整数を指定してください: %s\n' "$spill_mib" >&2
        exit 2
    fi
    spill_dir=$(cd -- "$spill_dir" && pwd -P)
    spill_mount=(--mount "type=bind,src=$spill_dir,dst=/conversation-spill")
    settings+=" conversation-spill-dir=/conversation-spill conversation-spill-mib=$spill_mib conversation-spill-persist=on"
else
    # エンジンの保存先自動検出を使わず、保存先が未指定なら SSD 層を無効にする
    settings+=' conversation-spill-mib=0'
fi

exec docker run --rm --pull=never --gpus all --ulimit memlock=-1:-1 \
    --shm-size 2g --stop-timeout 120 --name "${STRATA_CONTAINER_NAME:-strata-rtx4060ti-$preset}" \
    -p "127.0.0.1:${STRATA_PORT:-8080}:8080" \
    --mount "type=bind,src=$data_dir,dst=/data" \
    "${dflash_mount[@]}" \
    "${spill_mount[@]}" \
    --mount "type=bind,src=$model_dir,dst=/models,readonly" \
    --mount "type=bind,src=$key_file,dst=/run/strata-api-key,readonly" \
    -e API_KEY_FILE=/run/strata-api-key -e FAMILY=unsloth -e MODEL=UD-IQ4_XS-v31 -e MODEL_PATH=/models \
    -e "CONTEXT=$context" -e "GPUS=$gpus" -e PARALLEL=1 -e VISION=off -e TUNE=skip -e KV=int8 \
    -e "DRAFTING=$drafting" -e "STRATA_SET=$settings" -e "PRESET=$launch_preset" "$image"
