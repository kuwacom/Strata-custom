# Time breakdown

The baseline engine (`8db8753d5`, gpu-unlock enabled) was profiled at 4K,
128K, and 512K on each GPU configuration, once per configuration and method
with the same baseline fixture (`r1`). The sources are
`~/work/results/profile/{profile,builtin-table,trace-table}.md`.

This was not a K1 run. The original engine logs show automatic expert
cache sizing and live swaps (for example, 4,272 cache slots on 1 GPU at
4K). That makes these profiles closer to [operational settings](baseline.md#operational-settings-and-k1)
than to later deterministic A/B controls. Some follow-up trials used K1;
do not treat their expert waits or hit rates as the operating baseline.
Sources: `~/work/results/profile/builtin/1gpu/4096/engine.log` and
`~/work/results/astra-research/next-steps.md`.

## Decode and prefill

Decode percentages use decode wall time. Prefill percentages use the sum of
measured compute-stream intervals across stages, which can overlap. The
selected columns do not add up to 100%; see `builtin-table.md` for the other
intervals and per-chunk times.

| GPUs / ctx | Decode ms/token | QSA (attention alone) | GDN | Expert compute | Expert prep wait | CPU plan/output wait | Prefill expert copy wait | Prefill KV staging |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 / 4K | 31.04 | 7.7% (0.9%) | 23.5% | 12.8% | 4.6% | 17.6% | 59.4% | 0.0% |
| 1 / 128K | 32.27 | 11.9% (0.8%) | 22.6% | 12.3% | 4.7% | 16.8% | 39.1% | 21.2% |
| 1 / 512K | 33.37 | 20.3% (0.9%) | 19.9% | 12.9% | 5.3% | 13.7% | 34.6% | 22.7% |
| 2 / 4K | 21.28 | 9.1% (1.2%) | 27.2% | 21.9% | 3.3% | 4.5% | 55.6% | 0.0% |
| 2 / 128K | 25.06 | 14.3% (1.0%) | 27.4% | 19.5% | 2.0% | 3.8% | 29.9% | 22.6% |
| 2 / 512K | 29.13 | 24.5% (0.9%) | 24.3% | 17.1% | 1.9% | 3.4% | 26.8% | 23.6% |

- **Prefill:** Expert H2D was active on at least one GPU for 67.5-95.7% of
  prefill wall time, at 6.10-6.12 GB/s per GPU during copies. The activity
  includes copies hidden by compute. Larger chunks reduce repeated transfers;
  long-context KV staging is a separate cost.
- **Decode:** `scores+topk` grew from 0.07-0.08 ms/token at 4K to 2.40-2.54
  ms/token at 512K. Attention alone stayed at 0.25-0.29 ms/token. CPU plan and
  output waits matter more on one GPU; on two GPUs the stages run in order
  for each token. The handoff itself is small (see [Rejected changes](rejected.md)).
- **GPU activity:** The trace recorded both GPUs inactive at once for
  9.7-13.6% of dual-GPU decode. Per-device inactivity was much higher because
  the stages take turns. CUDA activity includes spin kernels and copies.
- **Tensor Core paths:** SASS and kernel names identified FP16/BF16 Tensor
  Core candidates in 8.7-19.3% of prefill time and none in measured decode.
  The project has no measured end-to-end stock vs unlocked speed ratio.
  TF32 was outside that classification.

## Measurement limits

Built-in stamps account for 98.8-99.5% of decode wall time. Nsight Systems
reported possible missing events with its CUPTI version. Traced decode was
6.9-21.2% slower; the timings were left uncorrected. Measure A/B throughput
without profiling; use separate profiled runs to explain any change.

## Routed transfer follow-up

The later 2 GPU / 128K routed-stream trace (`886467e60`) skipped 7,630 of
174,256 candidate copies across both stages. The summed host `d2h_sync`
time includes earlier compute and overlaps across stages. It is not an
estimate of how much wall time removing the synchronization would save.
Source: `~/work/results/s2-prefill-followup/table.md`. See
[Integrated prefill](adopted.md#integrated-prefill) for the throughput A/B.
