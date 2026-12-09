# Baseline measurements

The baseline uses upstream `main` at
`8db8753d55850a1e36cf61db19faf8f08fa90f30`, Strata 0.2.23 / Qwen engine
0.1.70, and the `strata:baseline-8db8753d-sm89` image. gpu-unlock was enabled.

## Model choice

Use [Unsloth Qwen3.8-Flash-Next Dynamic v3.1](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/d96201194f103c906994f283f504209dc8d2a10c/UD-IQ4_XS),
selected in Strata as `UD-IQ4_XS-v31`. This is the four-shard 93.67 GB pack;
the Hub folder is `UD-IQ4_XS`. At this commit, Strata pins the four shard
hashes and accepts this model in the launch plan. It was the highest-bit
catalog option with revised v3.1 tensors supported by this build and fitting this host.
Host RAM backs the expert weights; the two GPUs split layers and each has
its own cache. The full model does not reside in VRAM.

## Throughput by context

Median of three valid runs per cell. Prefill and decode rates are tokens per
second. TTFT is measured by the streaming client. Source:
`~/work/results/baseline/baseline.md`, with raw requests in the matching
`1gpu/<ctx>/` and `2gpu/<ctx>/` directories.

| Set context | Input tokens | 1 GPU prefill | 1 GPU decode | 1 GPU TTFT (s) | 2 GPU prefill | 2 GPU decode | 2 GPU TTFT (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3,561 | 733.7 | 34.0 | 4.89 | 816.6 | 44.4 | 4.39 |
| 16,384 | 15,855 | 841.4 | 33.9 | 18.91 | 1,185.2 | 43.5 | 13.42 |
| 32,768 | 32,233 | 869.7 | 35.0 | 37.13 | 1,481.4 | 43.0 | 21.82 |
| 65,536 | 65,008 | 816.8 | 32.7 | 79.69 | 1,562.6 | 43.1 | 41.68 |
| 131,072 | 130,540 | 801.7 | 32.6 | 162.97 | 1,622.0 | 41.7 | 80.61 |
| 262,144 | 261,621 | 765.8 | 32.1 | 341.86 | 1,489.6 | 39.1 | 175.86 |
| 524,288 | 523,764 | 697.0 | 29.1 | 751.94 | 1,448.9 | 37.1 | 361.94 |

Both configurations used int8 KV, `--ple-io ram`, drafting off, and an
8,192-token automatic prefill chunk. At 512K the engine used YaRN factor 2
and a 32,768-cell GPU KV window. Decode expert cache hit rates at 512K were
66.0-68.5% on 1 GPU and 90.6-91.9% on 2 GPUs.

All 42 trial requests had zero prefix reuse and reached the 512-token output
cap. These runs establish capacity and speed. Long-context retrieval accuracy
and answer completion were not established. See the [runbook](runbook.md).

## Integrated comparison

Source: `~/work/results/integrated/{same-day.md,RUNBOOK.md}`. This is a
separate greedy A/B against upstream `8db8753d5`, with the integrated
`1492fce93` engine. Both sides use K1 settings; rates differ from the
original sampled baseline above. `safe` includes QSAB and has drafting off.
The measured `fast` uses MTP on both layouts. It predates DFlash2 on 1 GPU
and the two small QSAB `safe` changes in the current presets.

Rates are tok/s, with changes vs the matching upstream run in parentheses.
Each row uses two upstream runs and three runs per candidate, with the same
UTC date, driver and input within that row. The 1 GPU 4K and 512K rows used
595.99.02; the rest used 595.112.07. The 512K server restarted between runs.

| GPUs | Context | Upstream prefill | Safe prefill | Fast prefill | Upstream decode | Safe decode | Fast decode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4K | 381.06 | 384.17 (+0.82%) | 382.81 (+0.46%) | 29.10 | 28.51 (-2.03%) | 35.91 (+23.39%) |
| 1 | 16K | 836.60 | 1538.89 (+83.94%) | 1532.46 (+83.18%) | 28.47 | 28.78 (+1.09%) | 36.51 (+28.26%) |
| 1 | 32K | 865.59 | 1626.35 (+87.89%) | 1617.00 (+86.81%) | 28.89 | 28.59 (-1.02%) | 35.36 (+22.41%) |
| 1 | 64K | 814.30 | 1999.88 (+145.59%) | 1994.86 (+144.98%) | 28.31 | 28.51 (+0.68%) | 34.70 (+22.57%) |
| 1 | 128K | 798.91 | 2146.76 (+168.71%) | 2143.05 (+168.25%) | 28.33 | 28.30 (-0.10%) | 34.34 (+21.20%) |
| 1 | 256K | 763.39 | 2055.97 (+169.32%) | 2054.64 (+169.15%) | 26.69 | 26.94 (+0.95%) | 34.33 (+28.62%) |
| 1 | 512K | 701.15 | 1920.97 (+173.98%) | 1877.35 (+167.75%) | 25.23 | 26.57 (+5.33%) | 30.75 (+21.89%) |
| 2 | 4K | 443.46 | 524.80 (+18.34%) | 503.34 (+13.50%) | 35.66 | 35.92 (+0.74%) | 49.92 (+40.00%) |
| 2 | 16K | 1207.22 | 1615.70 (+33.84%) | 1504.93 (+24.66%) | 35.95 | 35.52 (-1.22%) | 48.16 (+33.94%) |
| 2 | 32K | 1510.56 | 2267.85 (+50.13%) | 2060.54 (+36.41%) | 35.78 | 36.18 (+1.12%) | 46.14 (+28.96%) |
| 2 | 64K | 1573.00 | 2762.78 (+75.64%) | 2564.79 (+63.05%) | 35.19 | 35.89 (+2.01%) | 45.55 (+29.45%) |
| 2 | 128K | 1634.49 | 3137.82 (+91.98%) | 2959.45 (+81.06%) | 35.03 | 35.51 (+1.37%) | 43.93 (+25.41%) |
| 2 | 256K | 1603.69 | 3298.72 (+105.70%) | 3161.50 (+97.14%) | 32.95 | 34.21 (+3.83%) | 45.02 (+36.63%) |
| 2 | 512K | 1482.11 | 3203.54 (+116.15%) | 3090.50 (+108.52%) | 30.48 | 32.69 (+7.26%) | 41.71 (+36.83%) |

In these QSAB rows, 2 GPU `fast` prefill was 3.53-9.14% slower than `safe`
(calculated from the displayed rates). Against upstream, `fast` decode rose
21.20-28.62% on 1 GPU and 25.41-40.00% on 2 GPUs. The separate 2 GPU
no-QSAB arm reached +41.44% at 4K (`~/work/results/integrated/qsab.md`).
The [driver check](hardware-and-setup.md#driver-update) is a narrower A/B.
