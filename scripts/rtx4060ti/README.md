# RTX 4060 Ti プリセット

Linux 上の RTX 4060 Ti 16 GiB で、Unsloth Qwen3.8-Flash-Next `UD-IQ4_XS-v31` を 1 リクエストずつ実行する構成です。KV は `int8` のままです。

## 起動

このブランチのエンジンを含む CUDA イメージを用意します。配布版イメージには、2 GPU の fused expert 転送や QSAB の変更が含まれません。ビルド方法は [Docker ガイド](../../docs/DOCKER.md#build-it-yourself)を参照してください。HC up の事前集約を使う場合は、この変更を含むエンジンからイメージをビルドしてください。`r02gpu01` の旧 `1492fce93` イメージには含まれません。

```bash
export STRATA_IMAGE=strata:rtx4060ti-local  # ビルドしたローカルタグに置き換える
: "${STRATA_MODELS_DIR:?GGUF を格納する親ディレクトリを指定}"
export STRATA_DATA_DIR="$HOME/strata-rtx4060ti-data"
export STRATA_API_KEY_FILE="$STRATA_DATA_DIR/api-key"
mkdir -p "$STRATA_DATA_DIR"
# 初回だけ生成。以後は同じキーを使う
if [[ ! -e $STRATA_API_KEY_FILE ]]; then
    (umask 077; openssl rand -hex 24 > "$STRATA_API_KEY_FILE")
fi

flock --close /tmp/strata-gpu.lock scripts/rtx4060ti/start-server.sh \
    1gpu-qsab 32768 qwen38-ud-iq4-xs-v31
```

引数はプリセット、コンテキスト長、`STRATA_MODELS_DIR` 直下の全 GGUF シャードが入ったディレクトリ名、任意の起動モード、任意の SSD 保存先です。QSAB を使うには 1 GPU では `1gpu-qsab`、2 GPU では `2gpu` を選びます。`1gpu` と `2gpu-no-qsab` は QSAB 無効です。

起動モードの既定は drafter と tail skip を無効にする `safe` です。decode 速度を優先する場合は第 4 引数に `fast` を指定します。1 GPU の `1gpu` / `1gpu-qsab` は DFlash2、2 GPU は MTP（`spec=4`、`spec-min-p=0.5`）を使います。

`2gpu` / `2gpu-qsab` の `fast` は MTP の K/V を一括処理します（`STRATA_SPLIT_MTP_BATCH=1`）。従来の `fast` 比で prefill の中央値は 4K で +1.76%、32K で +7.05% でした。

1 GPU の `fast` / `turbo` を使うには、`$STRATA_DATA_DIR/Strata-data/dflash2/` に `qwen3.8-flash-next-dflash2.q4_0-selq4.pack` を用意してください。コンテナにはこのディレクトリを読み取り専用でマウントし、既存の GGUF シャードから launcher が `--native` を設定します。DFlash2 の起動設定は旧プリセットの pipeline 設定を引き継がないよう、末尾に `-dflash2` が付く別の名前で保存します。

Docker の起動処理が `strata launch` を呼び出します。接続先は `127.0.0.1:8080`、変更する場合は `STRATA_PORT` を指定します。停止は Ctrl+C または `docker stop strata-rtx4060ti-1gpu-qsab`（末尾はプリセット名）です。

### 投機デコードの速度

最良設定どうしの decode 比較では、1 GPU の DFlash2 は MTP より 4K で +4.3%、128K で +3.8% でした。2 GPU では DFlash2 が MTP より 4K で -9.8%、128K で -8.1% だったため、MTP を維持します。1 GPU の `fast` は 4K で `spec=6` / `draft-conf=0.5`。下表の 32K・512K と 4K 以外は、128K と同じ `spec=4` / `draft-conf=0.5` を使います。

| ctx | DFlash2 `spec` / `draft-conf` | DFlash2 中央値［範囲］ (tok/s) | MTP 中央値［範囲］ (tok/s) | DFlash2 / MTP スコア比 |
|---:|---|---:|---:|---:|
| 32K | `6` / `0.65` | 49.34［49.18–49.49］ | 44.15［43.86–44.82］ | 1.120x |
| 512K | `8` / `0.65` | 42.95［42.93–43.43］ | 41.22［40.98–41.51］ | 1.044x |

32K・512K は code、math、日本語、要約を対象に、各 ctx で同日 3 回を比較しました。表の中央値と範囲は反復ごとの 4 内容の幾何平均、スコア比は内容別中央値の幾何平均どうしの比です。MTP は `spec=4`、`spec-min-p=0.5`。512K は同じ入力の KV prefix を反復で再利用した decode 測定です。
512K の DFlash2 上位 2 設定は丸め前のスコア差が 0.01 tok/s 未満で、反復範囲は重なりました。
更新後の `1gpu fast` は 32K・512K ともに DFlash2 の起動と短問への応答を確認しました。測定・短問の詳細は `~/work/results/s2-dflash2-tune/results.md` を参照してください。

従来の 4K・128K 比較で DFlash2 と MTP はともに品質ゲートで不合格でした。今回の設定ではゲートの再測定は未実施です。32K の短問正答数は `spec=6` / `8` の DFlash2 が 98 / 99 問、MTP が 97 問（各 110 問）でした。2 GPU の同日測定では、MTP を使う `fast` の prefill は `safe` より約 4〜9% 遅くなりました（32K で -9.1%）。投機デコードを有効にすると、`safe` の出力とはビット一致しません。

### Tail skip の切り替え

`turbo` は `STRATA_ROUTE_TAIL_SKIP=7` を使います。1 GPU の DFlash2 は 4K で `spec=6`、それ以外で `spec=4`、`draft-conf=0.5` です。tail skip 単独の測定では、無効時に比べて decode が 1 GPU の DFlash2 で +22.6%、1 GPU の MTP で +12.8%、2 GPU の MTP で +4.5% でした（幾何平均）。1 GPU の MTP は比較用の設定です。tail skip を最良設定に組み合わせた場合の速度と品質は未測定です。

品質ゲートは 3 構成すべてで不合格でした。短問の差は小さい一方、日本語・指示追従の全語彙 KL がノイズ対照の 2.1〜4.0 倍だったため、tail skip は既定で無効です。[公式資料](../../docs/DETAILS.md#route-tail-skip-strata_route_tail_skip-off-by-default-since-0217) の RTX 5090 での別測定では、正確なルーティングとの top-1 一致は約 97% でした。測定の詳細は `~/work/results/s2-dflash2/tuned.md`、`s2-dflash2.md`、`quality-impact.md` を参照してください。

### 会話キャッシュの SSD 保存

SSD 層は既定で無効です。`1gpu` または `1gpu-qsab` で、第 5 引数か `STRATA_SPILL_DIR` に既存の書き込み可能な SSD ディレクトリを指定すると有効になります。両方を指定した場合は第 5 引数が優先されます。

```bash
flock --close /tmp/strata-gpu.lock scripts/rtx4060ti/start-server.sh \
    1gpu-qsab 131072 qwen38-ud-iq4-xs-v31 safe /mnt/sdb/kv-spill
```

保存上限は既定で `80000` MiB です。変更するには `STRATA_SPILL_MIB` を指定します（`0` は無効）。会話は RAM キャッシュから追い出されるときに保存対象になり、同じモデル・設定で再起動した後も再利用できます。永続保存では、同じ保存先にある別モデルのキャッシュが起動時に削除されるため、モデルごとに保存先を分けてください。2 GPU プリセットは層を分割するため、SSD 層は動作しません。

## 設定と測定結果

| プリセット | prefill 上限 | KV prefetch / HC 作業域共用 | routed stream | QSAB |
| --- | --- | --- | --- | --- |
| `1gpu` | `auto:32768` | on / on | off | off |
| `1gpu-qsab` | `auto:32768` | on / on | off | `FP16=2`、`BOUNDARY=0.002` |
| `2gpu`（`2gpu-qsab` も同じ） | `auto:16384` | on / on | on | `FP16=2`、`BOUNDARY=0.002` |
| `2gpu-no-qsab` | `auto:16384` | on / on | on | off |

- **チャンク拡大と KV prefetch:** expert の再転送が減ります。`~/work/results/stage1/stage1.md`、`settings.md` の 16K〜512K では、両設定を合わせて 1 GPU +76.4〜141.0%、2 GPU +22.2〜81.1%。KV prefetch は RAM から移す KV があるときに働きます。
- **HC 作業域共用と routed stream:** HC は作業域を共有して VRAM を空け、routed stream は選ばれなかった expert のうち未転送のものを送らない仕組みです。HC の選定条件に合わせて CPU prefill share は off、2 GPU は検証済みの 24 層ずつの分割です。`~/work/results/s2-prefill/table.md`、`~/work/results/integrated/grid.md` と `RUNBOOK.md` を参照。後者の stage1 構成比は 32K / 128K の順に、1 GPU +2.38% / +20.51%、2 GPU +9.27% / +11.56% です。2 GPU の HC と routed の効果はほぼ加算でした。
- **実チャンク:** `auto` は空き VRAM などに合わせて上限を切り下げます。プリセット初回起動の実上限は 32K / 128K の順に 1 GPU 31,232 / 29,952、2 GPU 16,384 / 16,384 トークン（`~/work/results/custom-adopt/first-attempt/`）。統合格子の K1 条件では 1 GPU は 26,624 / 26,112 でした。リクエスト中は短い末尾を避けるため、さらに小さく分割することがあります。
- **T3:** `STRATA_SELECT_LONG` は Ada でエンジンの既定が on。65,536 セル以降の decode に適用され、プリセットからは上書きしません。512K decode は 1 GPU +5.44%、2 GPU +7.81%（`~/work/results/s2-qsa2/table.md`）。
- **QSAB:** FP16 スコアの選択境界だけを高精度で再計算します。統合測定の 512K prefill では、QSAB 無効比で 1 GPU が +15.7%、2 GPU は routed stream 併用で `safe` が +12.5%、`fast` が +11.2% でした。2 GPU の 4K〜128K は両モードで -1.03〜+0.02% の範囲でした（`~/work/results/integrated/qsab.md`）。

- **HC up の事前集約:** QSAB の `safe`（`1gpu-qsab`、`2gpu`、`2gpu-qsab`）で `STRATA_HC_Q8_MID=1` を設定します。対象の単一トークン CUDA 経路で、既存の作業域を使って HC up の前処理を一度だけ計算します。1/2 GPU・4K〜512K の単独比較では decode の幾何平均が +0.47% でした。
- **Expert バッチ:** 同じ QSAB の `safe` で `STRATA_PF_BATCH=64` を使います。単独比較の prefill は全 8 点で +0.04〜+0.52%（幾何平均 +0.27%）。追加の 1 GPU・512K 測定では RAM 増加は再現しませんでした。
- **組み合わせの結果:** 595.112.07・165 W の RTX 4060 Ti で 1/2 GPU・32K/128K/512K を各 3 回比較。幾何平均は decode +0.196%、prefill +0.289%、全 12 点 +0.242% でした。1 GPU・128K の decode は -0.58% で 3 回の範囲が重なりました。生成 ID は全 18 ペアで一致し、VRAM と RAM に再現性のある増加はありませんでした。
- **再測定の設定:** 温度 0、`drafting=off`、`STRATA_IQ_MT_MIN=1`、`prompt-cache=0 adapt-swaps=0 pcie-frac=0 expert-cache=3100`、2 GPU は `peer-adapt-swaps=0`。プリセットのチャンクや QSAB 設定は A/B で固定します。これらは再現用の追加設定です。

## 対象外

N-gram 投機（suffix/lookup）、`STRATA_DECODE_ROUTE_*` による近似ルーティング、KV の低精度化は取り入れません。GPU の OC は安定性、電力上限の引き上げは発熱と HP の電力目安を理由に見送り、165 W を維持します。チャンクの分け方が変わるため、生成結果のビット一致は保証しません。

T4 の AVX2 CPU プール改善は見送りました。未指定時の decode は幾何平均 +0.70% でしたが、同じ閾値を選ぶ明示指定 `STRATA_IQ_MT_MIN=2` では 2 GPU・32K が -0.65% で、悪化の原因は切り分けられていません。
