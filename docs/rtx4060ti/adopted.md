# Adopted settings

## Prefill chunk size and KV prefetch

Use this explicit performance profile on the baseline build (upstream `main`,
`8db8753d5`; no engine patch). With the benchmark harness, set `STRATA_SET`
before launching the model as shown in the [runbook](runbook.md):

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
unconfirmed. Keep upstream defaults pending the longer quality and 512K RAM
checks in [Work in progress](status.md).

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

## Greedy MTP candidate

MTP is an opt-in experiment pending the quality decision. To try the
measured configuration, use `DRAFTING=mtp` in the benchmark harness (engine
`--drafting mtp`), temperature 0 and the default pipeline setting. Prepare the
pinned draft pack and check that the engine actually loads MTP. The initial
1 GPU 32K run fell back to DFlash2; use the `mtp_verified` run instead.

The pure MTP configuration improved greedy decode +21.7-34.3% on 1 GPU and
+30.3-48.2% on 2 GPUs; 2 GPU prefill fell by as much as 7.7%. This was a
separate A/B on `8db8753d5` (`~/work/results/stage1/stage1.md`), without the
selected prefill tuning. Short checks passed (20/20, 108/108 API token
fragments); the longer generations matched 0/36. See the [quality policy](quality-policy.md)
for the fixed-prefix diagnosis and the off flags.
