# Qwen4 RTX 3060 の Docker 起動

## 起動手順

```sh
cd tools/docker/qwen4-rtx3060
cp .env.example .env      # MODEL_ROOT は必須
docker compose up -d
docker compose logs -f
docker compose down       # 停止
```

- API は `http://127.0.0.1:8080/v1`
- ホストのソースツリーは起動に不要 (`docker-compose.yml` と `.env` のみで可)

## 設定

| 変数 | 内容 | 既定 |
| --- | --- | --- |
| `MODEL_ROOT` | モデル置き場の絶対パス | 必須 |
| `MODEL` | `enpitsu-iq4xs` / `enpitsu-q4k` / `main3` | `enpitsu-iq4xs` |
| `CONTEXT` | `4k` / `32k` / `128k` / `256k` / `512k` / `1m` | `32k` |
| `AGENT` | `on`: 4 スロット + prompt cache + 会話キャッシュ<br>2GPU・`enpitsu-iq4xs`・32k / 128k のみ | `off` |
| `PARALLEL` | `1` / `4` | `1` |
| `GPUS` | `nvidia-smi` のカード番号 (`0,1` または `0`) | `0,1` |
| `API_KEY` | 16 文字以上を推奨 | 初回起動時に生成 |
| `STRATA_BIND` | `0.0.0.0` で他の PC から接続可 | `127.0.0.1` |
| `STRATA_PORT` | ホスト側のポート | `8080` |
| `MAIN3_MTP_DIR` | `main3` の `mtp-rt` | `${MODEL_ROOT}/qwen4-35b-a3b/mtp-rt` |
| `STRATA_IMAGE` | 使用イメージ | `ghcr.io/kuwacom/strata-custom:perf-rtx3060-qwen4-enpitsu` |

起動構成の値は `tools/bench/qwen4-rtx3060` のプリセット (イメージに同梱、変更時は再ビルド)

## モデル置き場

```text
MODEL_ROOT/
  qwen4-35b-a3b-unc/X3-IQ4_XS/     enpitsu-iq4xs
  qwen4-35b-a3b-unc/X3/            enpitsu-q4k (IQ4_XS の expert profile の参照先)
  qwen4-35b-a3b-iq4xs/             main3
  qwen4-35b-a3b/mtp-rt/            main3
```

## API キー

コンテナ内は全アドレスで待ち受けるため、キーは常に有効

```sh
docker compose exec strata cat /data/state/api-key     # 使用中のキー
curl http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <key>"
```

## 更新

```sh
docker compose pull
docker compose up -d
```

## イメージのビルド

`perf/**` への push で `.github/workflows/perf-docker-image.yml` が実行され、次の tag を push

- `ghcr.io/kuwacom/strata-custom:<ブランチ名>` (`/` は `-`)
- `ghcr.io/kuwacom/strata-custom:<ブランチ名>-<短い SHA>`

手元でのビルド (リポジトリのルート)

```sh
docker build -t strata:qwen4-engine --build-arg STRATA_COMMIT=$(git rev-parse HEAD) \
    --build-arg CUDA_ARCHITECTURES=86 --build-arg STRATA_GEOMETRY=q4_lite \
    --build-arg BUILD_HY4=0 --build-arg BUILD_INKLING=0 --build-arg BUILD_VISION=0 \
    -f tools/docker/Dockerfile.src .
docker build -t ghcr.io/kuwacom/strata-custom:perf-rtx3060-qwen4-enpitsu --build-arg BASE_IMAGE=strata:qwen4-engine \
    -f tools/docker/qwen4-rtx3060/Dockerfile tools
```

## 注意

- 常駐中は GPU を占有 (`/tmp/strata-gpu.lock` は取得しないため、計測前に `docker compose down`)
- `ulimits.memlock` と `shm_size` の指定は変更禁止、コンテナへのメモリ上限も指定禁止
