# Rejected changes

These results apply to this host and workload. Check the execution path,
precision, cache layout and control before retrying any of these ideas.

## Launch settings

All rows use upstream `main` at `8db8753d5`. Source:
`~/work/results/stage1/{stage1.md,settings.md}`.

| Trial | Same-day result | Decision |
| --- | --- | --- |
| T1: `STRATA_PREFILL_LAYER_MAJOR=1`, 32K target | The fused expert layout fell back to chunk-major. On 1 GPU with `STRATA_PF_FUSED=0`, layer-major prefill changed by -38.4% / -33.8% / -30.8% at 32K / 128K / 512K | Reject this path. The fused-off control alone lost only 0.7% / 1.1% at 32K / 128K. Fallback rows give no layer-major result |
| `STRATA_L3_PF=1` | Enabled on 1 GPU; decode -4.6% at 32K and +2.0% at 128K | No consistent gain |
| `STRATA_QSA_ROWS=1` | Decode -5.1% to +2.4% across the 32K/128K screen | Below adoption threshold; separate from long top-k |
| `kv-resident=65536` | At 128K, prefill -0.8% / -5.9% and decode -1.8% / -3.7% (1 / 2 GPUs) | Keep baseline resident width |
| `STRATA_PREFILL_CPU_SHARE_MAX=8192` | Prefill at best +4.0% (1 GPU, 32K); +0.1% at 128K in both configurations | Below the prefill adoption threshold |
| `STRATA_PREFILL_ROUTED_STREAM=1` | 1 GPU prefill changed by -0.0% / -0.1% at 32K / 128K | No prefill gain |
| MTP with `pipeline-windows=2` | 2 GPU decode -0.2% / +4.3% versus MTP alone at 32K / 128K | Below the +10% incremental threshold |

## CPU expert pool

T4 (`perf/rtx4060ti-s2-cpupool`, `5b16642a4`) reduced loads in the AVX2
IQ3_XXS and IQ4_XS dot products. The first 1 GPU screen showed -2.58%,
+1.81%, and +5.65% decode at 4K, 128K, and 512K. The streams matched 0/9
and baseline repeats diverged too. At 4K, GPU wait for the CPU fell by only
0.05 ms/token. Estimated expert bandwidth was about 38.5 GB/s, compared with
68.86 GB/s STREAM read and a 76.8 GB/s theoretical four-channel ceiling.
Sources: `~/work/results/s2-cpupool/{table.md,s2-cpupool.md}`.

With deterministic A/A and single-token AVX2 active, the 512K retest gave
+0.87% on 1 GPU and +0.16% on 2 GPUs, with 3/3 matching streams per cell.
The +5.65% result did not reproduce. Source: `~/work/results/s2-recheck/table.md`.

## Dual-GPU decode

On each token the two layer groups run in sequence. The 4K built-in timer
assigned 8.91 ms/token to GPU0 and 10.16 to GPU1 excluding waits, out of
21.28 in total. Nsight measured 0.026 ms per single-row window for the
handoff payload; removing that cost entirely was estimated to give only
+0.12%. CUDA P2P was unavailable. Splitting individual layers' experts
was not implemented: preserving the original summation order would require
about 2.1 ms of measured round trips over 48 layers, leaving a projected
+1.2-1.5% ceiling with serial transfers.

| 2 GPU / 4K candidate | Decode change | Matching streams |
| --- | ---: | ---: |
| Device-side expert hit planning | +0.01% | 3/3 |
| Graph-side GDN/QSA parallelism | -0.03% | 3/3 |
| Move split from layer 24 to 26 | -0.48% | 0/3 |
| CPU expert L3 lookahead | -1.75% | 3/3 |
| Packed Q6_K output head | -2.25% | 0/3 |
| Static CPU task slices alone | -3.03% | 3/3 |

No candidate advanced to 128K/512K. Moving the split and repacking the head
also changed expert cache placement. Sources: `~/work/results/s2-dual/{report.md,e2e.md}`;
branch `perf/rtx4060ti-s2-dual` at `8db8753d5`, trial patches in the result directory.

## GDN and HC

T2 used `perf/rtx4060ti-s2-gdn` (`df9b06a52` for HC, `0f4839498` for GDN),
with `8db8753d5` as control. At 2 GPUs / 4K, all six candidates matched
3/3 outputs: HC up pre-aggregation +0.46%, HC down `cp.async` -0.02%, both
-0.28%, GDN single-row -1.26%, GDN vec2 -0.25%, and Q6_K row allocation
-0.21%. None reached +1.5%. GDN projection reads already ran at roughly
246-268 GB/s against 288 GB/s nominal. HC up pre-aggregation cut L2 reads
by 32.2% including the added kernel, with essentially unchanged DRAM reads.
Sources: `~/work/results/s2-gdn/{report.md,e2e.md,bandwidth.md,counters.md}`.

## GPU clock offsets

With gpu-unlock still enabled and the stage 1 image/configurations, offsets
of +120 / +90 MHz core (GPU0 / GPU1) and +250 MHz memory via NVML on both
passed a 7,857-second soak with zero Xid logs. Same-day throughput over
12 end-to-end cells had a geometric mean gain of +0.35%; 128K/512K ranged
from -0.52% to +0.51%. A higher core pair (+240 / +180 MHz) passed concurrent
synthetic load but failed the Strata soak after 837 seconds (Xid 13/43/31).
No offsets were kept; both cards were restored to 0/0 and 165 W.
Sources: `~/work/results/gpu-oc/{gpu-oc.md,soak-table.md,measured-table.md}`;
engine baseline `8db8753d5`.

## Follow-up rejections

| Trial | Result and decision | Source under `~/work/results/` |
| --- | --- | --- |
| T4 on current QSAB settings | Decode geometric mean +0.70% with no override. Explicit `STRATA_IQ_MT_MIN=2` gave -0.65% at 2 GPUs / 32K, with overlapping ranges. The cause is unconfirmed; excluded from adoption | `small-gains/integration-595-112-07/decision.md` |
| Higher power limits | 180/175 W yielded +0.18% geometrically over 1/2 GPUs at 32K/128K (two trials per arm). The combined 355 W setting exceeds HP's 335 W guidance; the speed criterion was not met and no soak followed. Keep 165 W per GPU | `gpu-pl/measured-table.md` |
| KV format changes | At 2 GPUs / 512K, prefill vs int8 was -7.29% (`k8v4`), -20.48% (`fp16`) and -3.54% (`q4_0`). A separate packed FP16 scorer trial improved prefill but slowed decode and did not meet the combined speed/quality requirement. Keep int8 KV; this is separate from adopted boundary-corrected QSAB | `s2-lowprec/{e2e,decision}.md` |
| Expert DMA bandwidth tuning | Measured pinned H2D reached 6.14-6.16 GB/s. An estimated +0.95% ceiling did not justify further changes to pinning, copy sizes or streams | `s2-prefill/table.md` |
| Larger prefill ring | At 128K, 768 slots at the same chunk cap reduced prefill by 3.71% on 1 GPU with HC sharing and by 4.17% on 2 GPUs | `s2-prefill/table.md` |
| 25 layers in the first stage | 2 GPU prefill at 128K fell 2.53%. Keep 24 layers per stage | `s2-prefill/table.md` |
| Generic MTP window changes | The earlier tuning study found no general replacement. MTP `spec=5` fell 3.0% at 1 GPU / 4K with suffix lookup enabled. `pipeline-windows=2 spec=2` gained 6.8% at 2 GPUs / 4K, but identical settings did not reproduce the output. A lookup gain on a repetitive rewrite did not justify turning suffix/lookup on across presets | `s2-spec/s2-spec.md` |

The later [small-change integration](adopted.md#small-changes-in-safe)
keeps HC up and 64-expert batches together only in QSAB `safe`. It does
not adopt HC down or undo the earlier trial results. Approximate decode
routing (`STRATA_DECODE_ROUTE_*`) is outside the presets. Its report has
no confirmed speed-and-quality pass (`s2-route/report.md`). Tencent DFly2
was set aside in the project assessment because there were no usable Qwen
weights and its KV sharing assumes MLA rather than this model's GQA; no
host measurement is on record (`~/work/mgmt/{implemented,status}.md`).
