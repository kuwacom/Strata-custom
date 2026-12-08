# Qwen4 RTX 3060 計測

`strata:qwen4-base-sm86` と `~/models/qwen4-35b-a3b` の変換済み pack を使用する。同 GPU で別の計測と重ねないよう、各セルは `/tmp/strata-gpu.lock` で排他する。成果物と計測条件は `~/work/results/qwen4-tune/{table,NOTES}.md`。

## プリセットの起動

`finalize.sh` は計測完了後に `presets.tsv` と `presets-ram.tsv` を出力し、`~/work/bin/strata-qwen4-tuned-1gpu` と `~/work/bin/strata-qwen4-tuned-2gpu` を作る。引数はトークン単位の ctx。512K / 1M で RAM 常駐構成を明示する場合は、ctx に続けて `ram` を指定する。測定に成功して登録された ctx の設定だけを出力する。

```bash
results="$HOME/work/results/qwen4-tune"
cell=$(mktemp -d "$results/serve.XXXXXX")
mkdir "$cell/data"
"$HOME/work/bin/strata-qwen4-tuned-2gpu" 1048576 ram > "$cell/config.json"
flock /tmp/strata-gpu.lock docker run --rm --gpus all --user "$(id -u):$(id -g)" \
    --ulimit memlock=-1:-1 --shm-size 2g -p 127.0.0.1:8080:8080 \
    -v "$cell:/cell" -v "$cell/data:/data" -v "$results:/tune:ro" \
    -v "$HOME/models/qwen4-35b-a3b:/models:ro" strata:qwen4-base-sm86 \
    strata serve --config /cell/config.json --host 0.0.0.0 --port 8080 --offline
```

## 結果の確認

- `run.sh`: GPU 数、ctx、条件名、反復数、測定モードと `key=value` 形式の追加設定を受け取る。1 セルずつ検証する。同名セルのデータは上書きしない。
- `campaign.sh`: 同日比較、routing trace の生成、expert ランキングの作成とスクリーニング、会話キャッシュの検証。
- `finalize.sh`: スクリーニングの完了後、最終セルの再測定、プロファイル・品質確認とプリセット化。
- `python3 -B summary.py` は結果ディレクトリを読み、標準出力に格子と各試行の表を出す。
