#!/usr/bin/env bash
# compose 用の入口: 既存の起動スクリプトを FAST_MODE=config で呼んで設定を作り、strata serve を前面で動かす
# 引数があれば、設定を作ったあとにそのコマンドを実行する (例: cat /cell/config.json)
set -Eeuo pipefail

die() { printf '[X] %s\n' "$1" >&2; exit 2; }

model_root=${MODEL_ROOT:?MODEL_ROOT が未設定}
model=${MODEL:-enpitsu-iq4xs}
gpus=${GPUS:-0,1}
IFS=, read -ra ids <<<"$gpus"

script=enpitsu-serve.sh
flags=()
case $model in
    enpitsu-iq4xs)
        models=$model_root/qwen4-35b-a3b-unc/X3-IQ4_XS
        draft=$models
        export STRATA_ENPITSU_MODEL_DIR=$models ;;
    enpitsu-q4k)
        models=$model_root/qwen4-35b-a3b-unc/X3
        draft=$models
        flags+=(--q4-k) ;;
    main3)
        script=fast-serve.sh
        models=$model_root/qwen4-35b-a3b-iq4xs
        draft=/main3-draft ;;
    *) die "MODEL=$model は enpitsu-iq4xs / enpitsu-q4k / main3 のいずれか" ;;
esac
[[ -f $models/expert-profile.bin ]] || die "$models/expert-profile.bin がない (MODEL_ROOT=$model_root を確認)"
[[ ${PARALLEL:-1} == 1 ]] || flags+=(--parallel "$PARALLEL")
case ${AGENT:-off} in
    on) flags+=(--agent) ;;
    off) ;;
    *) die "AGENT=$AGENT は on / off のいずれか" ;;
esac

# 起動スクリプトは $HOME/models を、生成される設定は /models /draft-root /cell を参照する
mkdir -p /tmp/home /data/cell /data/state
ln -sfn "$model_root" /tmp/home/models
ln -sfn "$models" /models
ln -sfn "$draft" /draft-root
ln -sfn /data/cell /cell
HOME=/tmp/home FAST_MODE=config FAST_STATE=/cell bash "/opt/strata/qwen4/$script" "${#ids[@]}" "${CONTEXT:-32k}" "${flags[@]}" >/dev/null
# 設定の gpu は 0 からの連番なので、GPUS で指定した番号に置き換える
jq --argjson gpus "[$gpus]" '.gpu = $gpus' /cell/config.json >/cell/config.json.new
mv /cell/config.json.new /cell/config.json
(( $# == 0 )) || exec "$@"

# コンテナ内は全アドレスで待ち受けるため、キーは常に有効 (upstream の entrypoint と同じ方針)
key=${API_KEY:-}
key_file=/data/state/api-key
# "none" はサーバーが「キーなし」と解釈する
word=${key//[[:space:]]/}
[[ ${word,,} != none ]] || die "API_KEY=none は指定不可"
if [[ -z $key ]]; then
    [[ -s $key_file ]] || (umask 077; python3 -c 'import secrets; print(secrets.token_hex(24))' >"$key_file")
    key=$(<"$key_file")
    printf 'API_KEY が未指定のため保存済みのキーを使用: docker compose exec strata cat %s\n' "$key_file"
else
    (( ${#key} >= 16 )) || printf '[!] API_KEY が短い (%s 文字)。16 文字以上を推奨\n' "${#key}" >&2
    (umask 077; printf '%s\n' "$key" >"$key_file")
fi
export STRATA_API_KEY=$key

printf 'Strata: MODEL=%s CONTEXT=%s AGENT=%s PARALLEL=%s GPUS=%s\n' \
    "$model" "${CONTEXT:-32k}" "${AGENT:-off}" "${PARALLEL:-1}" "$gpus"
exec /opt/strata/terminal/bin/strata serve --config /cell/config.json --host 0.0.0.0 --port "${PORT:-8080}" --offline
