# RTX 4060 Ti で NemoChonk Nano を使う

r02gpu01(RTX 4060 Ti 16 GiB × 2)で、`strata serve` の OpenAI 互換 API を起動します。`start-nemochonk.sh` は設定 JSON を作り、コンテナ内で `terminal/serve/server.py` を実行します。

| プリセット | エンジン / モデル | 構成 |
|---|---|---|
| `1gpu-pack` | `ncx` / Ultra pack | CPU expert 28 スレッド、DMTP5、conversation cache 2048 MiB |
| `2gpu-pack` | `ncx` / Ultra pack | 部分常駐の peer pool、DMTP5、`--tmax 4096`、conversation cache 2048 MiB |
| `1gpu-gguf` | `strata-nemochonk` / Unsloth `UD-Q4_K_XL` | `--promote 32 --chunk 512` |
| `2gpu-gguf` | `strata-nemochonk` / Unsloth `UD-Q4_K_XL` | peer-direct、`--promote 32 --chunk 512`、MTP + lookup |

`strata launch` は GGUF を受け付けず、pack も 16 GiB × 2 では 1 GPU だけを使い DMTP5 を切るため、このスクリプトで直接指定しています。

## 常用の推奨

| GPU | プリセット | 理由 |
|---|---|---|
| 1 枚 | `1gpu-pack` | 毎回内容が違う要求では、GGUF の prefill が pack の約 4 割で、合計時間が約 1.8〜1.9 倍でした |
| 2 枚 | `2gpu-pack` | 長い入力を含む負荷の合計時間が短く、TTFT の p95 も短いです |
| 2 枚で出力が長い用途 | `2gpu-gguf` | decode は温度 0 で +21%、0.7 で +55% です。prefill は約 25% 遅くなります |

pack の DMTP5 は温度 0 のときだけ働きます。温度を指定しない要求はモデルカードの既定(1.0)でサンプリングになるため、速度を優先する場合は `temperature: 0` を指定してください。

`--promote 32` は GGUF の既定 3 より、実負荷の decode が 1 GPU で +23%、2 GPU で +13% でした。pack の対応する `NCX_CPU_ADMIT` は 32 にしても変わらないため、既定のままです。

測定条件と表は r02gpu01 の `~/work/results/nemochonk/practical/summary.md` にあります。

## 起動

```bash
export STRATA_IMAGE=38af6efff1e5   # python3 と CUDA 13 ランタイムを持つビルド用イメージ
export STRATA_NEMOCHONK_BIN_DIR=$HOME/work/wt/nemochonk/build   # ncx / strata-nemochonk
export STRATA_NEMOCHONK_PACK_DIR=/mnt/sdb/models/nemochonk-nano-ultra
export STRATA_NEMOCHONK_GGUF_DIR=/mnt/sdb/models/nemochonk-unsloth-q4kxl   # gguf のみ
export STRATA_NEMOCHONK_TOKENIZER_DIR=$HOME/work/results/nemochonk/baseline/tokenizer
export STRATA_DATA_DIR=$HOME/strata-nemochonk-data
export STRATA_API_KEY_FILE="$STRATA_DATA_DIR/api-key"
mkdir -p "$STRATA_DATA_DIR"
if [[ ! -e $STRATA_API_KEY_FILE ]]; then
    (umask 077; openssl rand -hex 24 > "$STRATA_API_KEY_FILE")
fi

flock --close /tmp/strata-gpu.lock scripts/rtx4060ti/start-nemochonk.sh 2gpu-pack 32768
```

接続先は `http://127.0.0.1:8080/v1` です(`STRATA_PORT` で変更)。localhost だけで公開します。停止は Ctrl+C または `docker stop strata-nemochonk-2gpu-pack` です。起動はモデルの読み込みで 2〜4 分かかります。エンジンのログは `$STRATA_DATA_DIR/engine.log` です。

追加の起動引数は `STRATA_NEMOCHONK_ENGINE_ARGS`(後勝ち)、エンジンの環境変数は `STRATA_NEMOCHONK_ENGINE_ENV`(`K=V` の空白区切り)で指定します。

GGUF の expert profile は `$STRATA_DATA_DIR/expert.eprof` に置きます。測定では `unsloth/tuning/eprof/q.eprof` の写しを使いました。

## API

- `/v1/chat/completions`: ストリーム、`tools` / `tool_calls`、`usage`、`timings`
- 思考は `reasoning_content` に返ります。`reasoning_effort` は `none` / `low` / `high` / `max` で、指定がないときは `high` です
- 同時実行は 1 です。`logprobs`、`logit_bias`、各種 penalty は 400 になります
- 画像入力は、このプリセットでは読み込んでいません
