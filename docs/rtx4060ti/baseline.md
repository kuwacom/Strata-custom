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

## Earlier default-prefill comparison

Source: `~/work/results/integrated/{same-day.md,RUNBOOK.md}`. This is a
separate greedy A/B against upstream `8db8753d5`, with the integrated
`1492fce93` engine. Both sides use K1 controls for decode. The upstream arm uses default
prefill, so this comparison includes launch-setting effects. Rates differ
from the original sampled baseline above. `safe` includes QSAB and has drafting off.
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

## Fast versus tuned upstream

The Dec 12 same-day rerun separates launch settings from engine and drafter
effects. Upstream `8db8753d5` runs with the same operational `safe` settings
sent by the current launcher, including larger chunks, KV prefetch, and
normal expert-cache policy. Upstream uses no drafter in this control and
cannot use the custom paths. The candidate is `e5860ba15` with the
`d7182e69a` engine: DFlash2 on 1 GPU and MTP on 2 GPUs. The comparison
therefore includes both custom engine changes and drafting; it does not
isolate the speed of the patch set or the drafter by itself.

Three-run medians in tok/s, with ratios to the operational upstream control.
Same input, driver 595.112.07, one request at a time, greedy, zero KV reuse,
and up to 512 generated tokens. 512K runs restarted the server per trial.
Source: `~/work/results/remeasure-e5860ba15/same-day.md` (first table and
operational main reference).

| Context | 1 GPU prefill | 1 GPU decode | 2 GPU prefill | 2 GPU decode |
| ---: | ---: | ---: | ---: | ---: |
| 4K | 380.26 (0.984x) | 49.08 (1.449x) | 523.88 (1.112x) | 59.80 (1.459x) |
| 16K | 1516.21 (0.984x) | 47.38 (1.407x) | 1515.73 (0.935x) | 56.61 (1.381x) |
| 32K | 1612.92 (0.981x) | 41.36 (1.240x) | 2041.77 (0.910x) | 64.38 (1.588x) |
| 64K | 1979.62 (0.974x) | 43.09 (1.292x) | 2520.40 (0.951x) | 55.58 (1.385x) |
| 128K | 2122.61 (1.001x) | 43.45 (1.337x) | 2923.43 (0.985x) | 55.47 (1.430x) |
| 256K | 2024.92 (1.030x) | 42.50 (1.387x) | 3071.53 (1.020x) | 54.24 (1.463x) |
| 512K | 1832.07 (1.080x) | 38.49 (1.351x) | 3071.23 (1.116x) | 49.35 (1.473x) |

Decode improved +24.0-44.9% on 1 GPU and +38.1-58.8% on 2 GPUs. At 512K
prefill improved +8.0% and +11.6%, respectively. The 512K custom `safe`
arms were skipped. This sweep predates `08402555f`; the later
[split MTP K/V batching](adopted.md#split-mtp-kv-batching) is a separate A/B.

The earlier +173.98% 1 GPU `safe` prefill result at 512K used the
upstream default-prefill control, with the old K1 harness. Much of that
gain is available by enabling existing upstream settings. For example,
at 1 GPU / 128K the new upstream operational control reached 2,120.94
prefill tok/s vs 2,139.90 for custom `safe` (1.009x); the same-day
upstream K1/default-prefill arm reached 798.22 tok/s. The remaining custom
contributions are tracked separately: QSAB at long contexts, fused routed
stream, T3, HC up, 64-expert batches, and drafting. Some apply only to
specific modes; their effects should not be added together.

## Operational settings and K1

K1 is a diagnostic control. It pins `expert-cache=3100`, `pcie-frac=0` and
`adapt-swaps=0` to help reproduce generated IDs. For practical `fast`,
leave expert-cache sizing, PCIe allocation and adaptive swaps at their
normal defaults; the launcher also disables suffix/lookup and uses the
model's int8 KV. The historical [profile](profile.md) used auto cache and
adaptation, closer to practical operation than K1.

In the 1 GPU / 4K `safe` audit, the same `55b4f1def` build reached 33.70
decode tok/s with operational settings, versus 28.87 with all K1 overrides.
Holding the other settings fixed, disabling adaptive swaps cost 14.82%,
fixing the expert cache at 3100 cost 4.65%, and setting `pcie-frac=0`
changed decode by +0.16%, all relative to the operational build. These are
one-at-a-time measurements in the direction of the K1 override, not
additive gains. Generated output lengths and cache hit rates can change.
Source: `~/work/results/remeasure-e5860ba15/audit-4k-decode.md`.
