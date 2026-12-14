# Adopted settings

## Prefill chunk size and KV prefetch

These two settings were first tested on upstream `main` (`8db8753d5`; no
engine patch) and are now included in all custom presets. With the benchmark
harness, set `STRATA_SET` before launching the model as shown in the [runbook](runbook.md):

```sh
# 1 GPU
STRATA_SET='prefill=auto:32768 STRATA_KV_PREFETCH=1'
# 2 GPUs
STRATA_SET='prefill=auto:16384 STRATA_KV_PREFETCH=1'
```

Each line is an alternative. Pass it in the runner's environment or use the
equivalent engine settings (`--prefill auto:...` and `STRATA_KV_PREFETCH=1`).
To revert, use `prefill=auto` and omit `STRATA_KV_PREFETCH`. The numeric
suffix is an upper bound. For 1 GPU at 32K, both tested upper bounds led to
an estimated 16,114 + 16,114 tokens in the main input span; the startup cap
and the actual partition differ. Source: `~/work/results/stage1k/k0.md`.

Same-day sampled prefill, median of three candidate runs. Rates are tok/s;
percentages compare to the same-day sampled control. Source:
`~/work/results/stage1/{stage1.md,settings.md,RUNBOOK.md}`.

| Context | 1 GPU prefill | 2 GPU prefill |
| --- | ---: | ---: |
| 4K | 718.2 (+1.7%) | 804.3 (-1.1%) |
| 16K | 1,484.5 (+76.4%) | 1,451.1 (+22.2%) |
| 32K | 1,591.5 (+82.8%) | 2,039.4 (+37.9%) |
| 64K | 1,969.5 (+140.0%) | 2,454.1 (+56.4%) |
| 128K | 1,934.0 (+141.0%) | 2,778.1 (+71.7%) |
| 256K | 1,815.1 (+136.7%) | 2,705.0 (+81.1%) |
| 512K | 1,476.2 (+111.7%) | 2,557.9 (+76.5%) |

Larger chunks reduce repeated expert transfers. KV prefetch alone gave +5.2%
at 128K on each configuration; on top of the chosen chunk sizes it added
+12.4% / +10.2% (1 / 2 GPUs) versus the paired chunk-only runs. The selected
profiles passed 20/20 short-answer and needle trials at 32K/128K, with
108/108 API token fragments matching. K0 found no reuse in 674 engine log
entries. Decode went down in 11/14 cells (median -1.44%); the cause remains
unconfirmed. The later integrated presets use these settings with the
additional changes below. They do not change upstream defaults.

## Long-context QSA selection

The branch `perf/rtx4060ti-s2-qsa` uses multi-CTA radix selection for
long-context top-k and aggregates a KV lookup counter within each warp.
Selection keeps the same tie order. Implementation: `449300146`; audit fixes:
`495b3b475`; Ada default on: `429b6c37a`. On the final build, leave
`STRATA_SELECT_LONG` unset or set it to `1` to enable it on Ada; set it to
`0` for the off control. The long path starts at 65,536 cells. This default
is in the experiment branch; it is absent from the baseline `main` build.

| Context / GPUs | Off tok/s | Ada default tok/s | Same-day change |
| --- | ---: | ---: | ---: |
| 128K / 1 | 27.76 | 27.95 | +0.69% |
| 128K / 2 | 34.91 | 35.39 | +1.36% |
| 512K / 1 | 25.22 | 26.59 | +5.44% |
| 512K / 2 | 30.27 | 32.63 | +7.81% |

Source: `~/work/results/s2-qsa2/table.md`. All four default comparisons
matched 3/3 token streams. Separate tests covered 32K, 64K and 96K, a
window crossing the threshold, and MTP multi-row windows. Both long-select
parity runs reported 198 cases with zero differences; top-k, scores and KV
stream parity passed, and the sm_61 build passed.

The first screen (`~/work/results/s2-qsa/results.md`) observed +7.80% /
+8.81% at 512K but had 0/18 matching streams; baseline repeats also diverged.
The controlled recheck at `449300146` gave +4.02% / +5.42% at 512K, with
matching streams (`~/work/results/s2-recheck/table.md`). The initial local
audit (`r02gpu01/research/audit-t3.md`) recommended opt-in until the short,
boundary and multi-row checks were done; the final results above follow those
checks. The KV counter change was not timed in isolation.

## Original MTP trial

This is the original stage 1 trial. To reproduce that
configuration, use `DRAFTING=mtp` in the benchmark harness (engine
`--drafting mtp`), temperature 0 and the default pipeline setting. Prepare the
pinned draft pack and check that the engine actually loads MTP. The initial
1 GPU 32K run fell back to DFlash2; use the `mtp_verified` run instead.

The pure MTP configuration improved greedy decode +21.7-34.3% on 1 GPU and
+30.3-48.2% on 2 GPUs; 2 GPU prefill fell by as much as 7.7%. This was a
separate A/B on `8db8753d5` (`~/work/results/stage1/stage1.md`), without the
selected prefill tuning. Short checks passed (20/20, 108/108 API token
fragments); the longer generations matched 0/36. See the [quality policy](quality-policy.md)
for the fixed-prefix diagnosis and the off flags.

## Integrated prefill

The current presets enable `STRATA_PF_HC_REGION=1` and set
`STRATA_PREFILL_CPU_SHARE=0`. Sharing the HC workspace frees VRAM for the
prefill chunk. The 2 GPU presets also set `STRATA_PREFILL_ROUTED_STREAM=1`
with the fused-path transfer change (`2052d8226`, follow-up `886467e60`).
It skips copies that have yet to be issued for unselected experts. The
2 GPU presets keep the 24-layer split.

Compared with the stage 1 settings in the controlled integrated grid (two runs per arm),
adding HC sharing on 1 GPU gave +2.38% / +20.51% prefill at 32K / 128K;
HC sharing plus routed stream on 2 GPUs gave +9.27% / +11.56%. With the
separate stage 2 candidates at 512K, the recorded available-RAM minima
were 25.45 GiB for 1 GPU HC sharing and 23.26 GiB for 2 GPU routed stream
(three-run confirmations). Sources: `~/work/results/integrated/grid.md`,
`~/work/results/s2-prefill/table.md` and `~/work/results/s2-prefill-followup/table.md`.

## QSA boundary correction

QSAB is a prefill setting, independent of long QSA selection in decode.
`1492fce93` adds high-precision re-scoring near the FP16 selection boundary.
The QSAB presets set `STRATA_QSA_PREFILL_FP16=2` and
`STRATA_QSA_PREFILL_FP16_BOUNDARY=0.002`. With routed stream held on, the
2 GPU three-run comparison measured the following prefill changes versus
QSAB off (`~/work/results/integrated/qsab.md`):

| Context | Safe | Fast (MTP) |
| --- | ---: | ---: |
| 256K | +4.27% | +2.94% |
| 512K | +12.50% | +11.19% |

At 4K-128K, changes across those modes were -1.03% to +0.02%. The 1 GPU
512K screen saw +15.69% in one matched pair; it is not a three-run result.
The integrated record also contains an earlier 2 GPU 512K confirmation
against routed-only (+12.96%, from 2,836.59 to 3,204.21 tok/s), separate
from the updated full-context comparison shown above.

## Small changes in safe

`94d3d539b` adds HC up pre-aggregation (`STRATA_HC_Q8_MID=1`), and
`d7182e69a` adds 64-expert batches (`STRATA_PF_BATCH=64`). The presets enable
them together only in `safe` with QSAB. HC up alone was not adopted: its
initial decode screen averaged +0.47% geometrically, but the QSAB trial
at 2 GPUs / 512K fell by 1.90%. The batch change alone improved prefill
by +0.27% geometrically across eight points in the later screen.

The combined A/B against `55b4f1def` used 1 and 2 GPUs at 32K, 128K and
512K, three runs per arm and driver 595.112.07. Geometric means: **+0.2424%**
across 12 throughput measurements, **+0.1961%** for decode and **+0.2888%**
for prefill. All 18 paired generated-ID streams matched; peak VRAM was
unchanged and no repeatable host or container RAM increase was found.
At 1 GPU / 128K, decode fell 0.5816% with overlapping run ranges. The
final adoption decision supersedes the older automated rejection in
`final.md`. Sources: `~/work/results/small-gains/integration-595-112-07/{decision,final}.md`.

## DFlash2 and MTP

The best-of-sweep confirmation used identical prompts on the same day.
Rates are geometric means across four workloads, each with three-run
medians. The tests used `886467e60`; the preset switch is `f3fcae528`.
Source: `~/work/results/s2-dflash2/{s2-dflash2,tuned}.md`.

| GPUs | Context | DFlash2 tok/s | MTP tok/s | DFlash2 vs MTP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4K | 50.56 | 48.47 | +4.3% |
| 1 | 128K | 44.78 | 43.13 | +3.8% |
| 2 | 4K | 58.79 | 65.15 | -9.8% |
| 2 | 128K | 54.49 | 59.30 | -8.1% |

Use `fast` for practical operation. On 1 GPU it uses the following
DFlash2 settings (`e5860ba15`); on 2 GPUs it uses MTP `spec=4`,
`spec-min-p=0.5`, pipeline off. The earlier 2 GPU MTP 128K sweep favored
`spec=5`, but the later operational A/B kept `spec=4`.

| 1 GPU context | `spec` | `draft-conf` |
| ---: | ---: | ---: |
| 4K | 6 | 0.5 |
| 32K | 6 | 0.65 |
| 512K | 8 | 0.65 |
| Other | 4 | 0.5 |

In `~/work/results/s2-dflash2-tune/results.md`, the chosen settings scored
1.120x MTP at 32K and 1.044x at 512K. The 512K tuning ran with prefix reuse;
the leading DFlash2 settings were nearly tied, and the cold three-run
sweep was not done. The operational 512K sweep measured the selected
setting without reuse. The earlier drafter variants failed the unchanged
[quality gate](quality-policy.md#drafting-quality); no new full gate was
run for the tuned 32K/512K variants.

## Split MTP K/V batching

`08402555f` enables `STRATA_SPLIT_MTP_BATCH=1` only for `2gpu` and
`2gpu-qsab` in `fast`. This batches MTP K/V processing within a single
request, separate from batching multiple agents. The same-day three-run
comparison against prior `fast` found +1.76% / +7.05% prefill and
-0.34% / +7.61% decode at 4K / 32K. The **+3.96%** geometric mean is
across all four throughput measurements. Peak VRAM did not increase.
The larger quality follow-up did not reproduce the initial increase in
incompletes. The bounded gate passed with drafting off; the MTP-on
checks used short tasks and forced replay. Source:
`~/work/results/fast-quality-followup/report.md`.

## Tail skip

`turbo` enables `STRATA_ROUTE_TAIL_SKIP=7` for comparison. It does not
inherit the tuned 1 GPU 32K/512K drafter settings or the 2 GPU `fast` K/V
batching setting. The switch skips
compute and transfer for nonresident experts whose highest rank in the
verify window is in the last three positions of the top ten. In tests
with the drafter held fixed, decode gains (geometric mean) were +22.63%
for 1 GPU DFlash2, +12.78% for 1 GPU MTP (comparison only) and +4.54% for
2 GPU MTP. Same-day cells used three runs where confirmed and two otherwise.
Some 2 GPU inputs slowed down (minimum -1.30%). All three arms failed the
quality gate, so this is opt-in. The tuned best settings combined with
tail skip have not been benchmarked or quality-tested. Source:
`~/work/results/s2-dflash2/{s2-dflash2,quality-impact}.md`.

## KV reuse from SSD

These two workflows use the SATA SSD at `/mnt/sdb`. Sequential direct I/O
medians were 145.8 MB/s write and 400.9 MB/s read, three runs each. Random
4 KiB reads were not measured. Sources: `~/work/results/kv-ssd/methods.md`
and `~/work/results/kv-ssd/samples/report.md` (engine `d7182e69a`).

### Manual session files

The slot SAVE/RESTORE trial used `1gpu-qsab safe`. The client timed
cold TTFT and compared it with RESTORE wall time plus post-restore TTFT.
It excluded SAVE and server startup. File pages were nonresident before
RESTORE. Values below are three-run medians, in seconds except as indicated.

| Context | Cold TTFT | SAVE | RESTORE | TTFT after RESTORE | TTFT saved (including RESTORE) | File (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128K | 60.684 | 14.721 | 12.300 | 0.372 | 79.2% | 1.948 |
| 512K | 267.868 | 52.195 | 47.137 | 0.729 | 82.1% | 7.154 |

The next 32 generated IDs matched in all three pairs at each context.
Including server restart, the reported median saving was -136.520 s
at 128K and +35.394 s at 512K (positive means faster). File-size growth
was estimated at 14,216 bytes/token plus 225.20 MiB from just two points.

### Conversation cache spill

The optional SSD tier saves conversations when the RAM cache evicts them.
In a single 128K trial, cold/resend TTFT was 60.449 -> 15.479 s
(`kv-ssd/samples/report.md`). The dedicated preset test independently
measured 60.51 -> 15.46 s (medians of three runs, **74.45%** reduction, 130,493
reused tokens, all three 32-ID streams matched). Those times exclude
startup and the wait for the SSD write. One post-restart resend took
30.55 s, with 130,493 reused tokens. The 2 GPU split had no SSD reuse;
a 1,024 MiB cap also prevented reuse for this 128K conversation.
Source: `~/work/results/kv-spill-preset/{report,methods}.md` (`e08a4c1cb`
launcher and `d7182e69a` engine). Its one `fast` arm used the older MTP
configuration. The later DFlash2 result is below.
See [Launch presets](runbook.md#launch-presets) to enable spill.

## Practical workloads

The `e5860ba15` harness ran the same 120 agent-style requests once per
condition at 32K and 128K, concurrency 1. All requests completed at the
protocol level. Client metrics below show median / p95. Source:
`~/work/results/fast-practical/report.md`.

| Fast layout | TTFT (s) | Client decode (tok/s) | Total (s) |
| --- | ---: | ---: | ---: |
| 1 GPU / 32K | 7.71 / 11.48 | 45.03 / 70.11 | 11.44 / 20.25 |
| 2 GPUs / 32K | 5.69 / 14.46 | 59.47 / 81.91 | 8.77 / 19.64 |
| 1 GPU / 128K | 7.76 / 11.53 | 42.48 / 54.87 | 11.66 / 20.63 |
| 2 GPUs / 128K | 5.80 / 14.99 | 59.27 / 81.81 | 8.92 / 20.49 |

On 1 GPU at 32K, `fast` finished sooner on 116/120 requests than `safe`.
The output-cap rate on the four `fast` arms was 19.2-20.0%; the study
reported no empty responses or flagged repetition. The 512K practical
smoke used five requests per layout at a 512K allocation; it was not a
full-length 512K input test.

Each layout ran an hour of continuous requests, completing 295/295 on
1 GPU and 377/377 on 2 GPUs. VRAM was flat from minute 10 to 60 and
available host RAM changed by -0.12 / +0.08 GiB. No memory leak, Xid or
OOM was observed in these runs. Longer endurance was not measured here.

At 128K on 1 GPU, DFlash2 and automatic SSD spill worked together:
TTFT fell from 61.06 s cold to 15.39 s on resend (three-run medians).
All three reused 130,493 IDs, matched the 32 generated IDs, and recorded
an SSD read. One post-restart resend took 15.38 s. These TTFTs do not
include the time to evict and save the conversation.
