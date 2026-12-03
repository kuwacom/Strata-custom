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
