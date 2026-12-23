#!/usr/bin/env bash
set -euo pipefail

preset=${1:-}
case "$preset" in
    1gpu-pack|2gpu-pack|1gpu-gguf|2gpu-gguf) ;;
    *) printf '使い方: %s {1gpu-pack|2gpu-pack|1gpu-gguf|2gpu-gguf} CONTEXT\n' "$0" >&2; exit 2 ;;
esac
context=${2:?コンテキスト長を指定してください}

preset_dir=$(cd -- "$(dirname -- "$0")" && pwd)
source "$preset_dir/preset-nemochonk-$preset.env"

src_dir=$(cd -- "$preset_dir/../.." && pwd)
bin_dir=$(realpath -e -- "${STRATA_NEMOCHONK_BIN_DIR:?ncx と strata-nemochonk のあるディレクトリを指定してください}")
pack_dir=$(realpath -e -- "${STRATA_NEMOCHONK_PACK_DIR:?Ultra / DMTP5 pack のあるディレクトリを指定してください}")
# 公式の tokenizer/(tokenizer.json, chat_template.jinja)。pack には入っておらず、GGUF にも同じものを使う
tokenizer_dir=$(realpath -e -- "${STRATA_NEMOCHONK_TOKENIZER_DIR:?公式 tokenizer のディレクトリを指定してください}")
data_dir=$(realpath -e -- "${STRATA_DATA_DIR:?既存のデータディレクトリを指定してください}")
key_file=$(realpath -e -- "${STRATA_API_KEY_FILE:?API キーファイルを指定してください}")
# serve が使う Python パッケージと CUDA ランタイムを持つイメージ
image=${STRATA_IMAGE:?python3 と CUDA ランタイム入りの Docker イメージを指定してください}

pack=/pack/NemoChonk-Nano-95B-A7B-Ultra.strata
model_mount=()
if [[ $engine == ncx ]]; then
    model_args=(--model "$pack")
    model_name=nemochonk-ultra
else
    gguf_dir=$(realpath -e -- "${STRATA_NEMOCHONK_GGUF_DIR:?Unsloth GGUF のあるディレクトリを指定してください}")
    model_mount=(--mount "type=bind,src=$gguf_dir,dst=/models,readonly")
    model_args=(--model /models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf)
    model_name=nemochonk-ud-q4kxl
fi

# 追加の起動引数は後勝ち、追加の環境変数はエンジンにだけ渡る
read -ra extra_args <<< "${STRATA_NEMOCHONK_ENGINE_ARGS:-}"
read -ra extra_env <<< "${STRATA_NEMOCHONK_ENGINE_ENV:-}"
args=("${model_args[@]}" --ctx "$context" "${engine_args[@]}" "${extra_args[@]}")
env_json=$(jq -n '$ARGS.positional | map(split("=") | {(.[0]): .[1]}) | add // {}' --args "${engine_env[@]}" "${extra_env[@]}")

# serve は実行ファイル名で NemoChonk エンジンを判定するため、ncx も strata-nemochonk の名前でマウントする
jq -n --argjson env "$env_json" --argjson gpu "[$gpus]" --arg model_name "$model_name" --arg dmtp5 "$dmtp5" \
    '{exe: "/engine/strata-nemochonk", args: $ARGS.positional, cwd: "/data", tokenizer: "/data/tokenizer",
      model_name: $model_name, arch: "nemochonk", backend: "cuda", gpu: $gpu, log: "/data/engine.log", drafting: "off", env: $env}
     + (if $dmtp5 == "" then {} else {nemochonk_dmtp5: $dmtp5} end)' \
    --args -- "${args[@]}" > "$data_dir/config.json"

STRATA_API_KEY=$(<"$key_file") exec docker run --rm --pull=never --runtime=nvidia --ulimit memlock=-1:-1 \
    --stop-timeout 120 --name "${STRATA_CONTAINER_NAME:-strata-nemochonk-$preset}" \
    -p "127.0.0.1:${STRATA_PORT:-8080}:8080" -u "$(id -u):$(id -g)" \
    --mount "type=bind,src=$src_dir,dst=/src,readonly" \
    --mount "type=bind,src=$bin_dir/$engine,dst=/engine/strata-nemochonk,readonly" \
    --mount "type=bind,src=$pack_dir,dst=/pack,readonly" \
    --mount "type=bind,src=$tokenizer_dir,dst=/tokenizer,readonly" \
    --mount "type=bind,src=$data_dir,dst=/data" \
    "${model_mount[@]}" \
    -e "NVIDIA_VISIBLE_DEVICES=$gpus" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e HOME=/data -e STRATA_DATA_DIR=/data \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/src/terminal:/src/terminal/tools -e STRATA_API_KEY \
    --entrypoint bash "$image" -c 'python3 /src/terminal/tools/nemochonk_tokenizer.py --dir /tokenizer --out /data/tokenizer > /dev/null && exec python3 -u /src/terminal/serve/server.py --engine strata --config /data/config.json --host 0.0.0.0 --port 8080'
