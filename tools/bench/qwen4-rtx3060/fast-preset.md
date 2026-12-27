# Qwen4 fast プリセット

RTX 3060 12 GiB x2 向けの Qwen4-35B-A3B UD-IQ4_XS、公式 `mtp-rt` と同梱 `draft_vocab.bin`、int8 KV、単一スロット、`strata:qwen4-main3-sm86`（エンジン基点 `7a9d153f4`）。API 既定は温度 0.8 / `top_p=0.95` / thinking on。`--spec` は verify 窓幅の上限で、MTP の追加草案は最大 `K-1`。

`fast-presets.tsv` は 4K / 32K / 128K / 256K / 512K / 1M と GPU 数ごとの固定設定。loop14 の固定 expert 枠を基本とし、loop12 に従って 1GPU 256K は 2234 枠、1GPU 4K は VRAM 予約を 510 MiB とし、2GPU 1M は 22/18 分割を維持する。256K 以上の二段階 QSA では確定 top-k の候補を再利用し、2GPU RAM プリセットの 512K / 1M では KV を先読みする。KV `0` は全セルを VRAM に置く。

1GPU はカード 0、2GPU は PCI バス順で 0 -> 1 (`FAST_GPU_DEVICES` で変更)。2GPU の `--expert-cache` は CUDA0 にしか効かないので、既存の順位を維持して各段の候補数を切った STRP v1 ファイルを生成する。予定枠が確保されなかった計測セルは除外する。`--pcie-frac` は両段共通で明示し、自動プローブによる変更を止める。prefill、KV 常駐枠、層分割、VRAM 余裕は表の値を使う。

```bash
~/work/bin/strata-qwen4-fast-1gpu 32k
FAST_PORT=8081 ~/work/bin/strata-qwen4-fast-2gpu 256k
```

GPU ロック取得後、ホストの `127.0.0.1` に OpenAI 互換 API を公開する。起動結果は `~/work/results/qwen4-loop16/serve.*`。設定のみの出力は `FAST_MODE=config FAST_STATE=<出力ディレクトリ>`。`--temperature 0|0.6|0.8|1.0` は API の既定温度と `fast-spec.tsv` の起動設定を選ぶ。リクエストで API 温度を上書きしても K・min-p・draft 方式は起動時の値を使う。温度 0 は両 GPU 数で K=4 / min-p 0.5 / greedy。`--spec`、`--spec-min-p`、`--draft-sampling` で明示的に上書きできる。二段語彙は採用しない。

| GPU | 温度 0.6 | 温度 0.8 | 温度 1.0 |
|---:|---|---|---|
| 1 | K4 / 0.7 / greedy | K5 / 0.7 / sampled | K5 / 0.7 / sampled |
| 2 | K4 / 0.5 / greedy | K4 / 0.5 / greedy | K4 / 0.5 / greedy |

`--cache ram` は会話キャッシュを有効にする。1GPU / 128K / 温度 0.8 の実測 1 点で、割り込みリクエスト後の 2 ターン目は 128,810 トークンを再利用し、TTFT は 56.475 秒から 0.760 秒。比較用の `--cache ssd` は SSD 枠も指定する。

## コード編集の N-gram

1GPU・32K・温度 0.8 のコード編集専用オプションは `--suffix 3 --lookup-max-t 16`。5 対の中央値で decode **+8.12%**（5/5 対で改善）、ターン時間 **-18.75%**、参照適合 **3 -> 5/5**。エージェント全体の decode は -0.42% のため、混在用途や既定には適用しない。

```bash
~/work/bin/strata-qwen4-fast-1gpu 32k --temperature 0.8 --suffix 3 --lookup-max-t 16
```
