# RTX 4060 Ti optimization notes

These notes cover Qwen3.8-Flash-Next on `r02gpu01`, an HP Z440 with a Xeon
E5-2690 v4, 121 GiB of RAM and two RTX 4060 Ti 16 GB cards on PCIe Gen3 x8.
The workload uses Unsloth `UD-IQ4_XS-v31`, int8 KV and RAM-backed experts.
The upstream baseline is `main` at `8db8753d5`. The current launch settings
are from `custom/rtx4060ti` at `08402555f`.

## Result

Use `fast` for practical single-request workloads: DFlash2 on 1 GPU and MTP
on 2 GPUs. Pass `fast` explicitly; omitting the mode still selects `safe`.
Use `safe` and `turbo` as comparison modes. In the operational sweep,
`fast` improved decode by **24.0-58.8%** across both layouts and prefill
by **8.0% / 11.6%** at 512K (1 / 2 GPUs) versus operational upstream
without drafting. The earlier **+173.98%** 1 GPU `safe` prefill figure used
upstream default prefill under K1 and includes the large effect of existing
upstream settings. The earlier drafter variants and tail skip failed their
quality gates; the practical evaluation measures request behavior, not
output equivalence.

| Change | How it is used |
| --- | --- |
| Larger chunks, KV prefetch and shared HC workspace | Included in all presets; chunk caps are `auto:32768` on 1 GPU and `auto:16384` on 2 GPUs |
| Routed expert transfer reduction | Included on 2 GPUs with the custom engine |
| Long QSA selection and QSA boundary correction (QSAB) | Long selection defaults on in the Ada engine; the preset selects QSAB independently |
| Split MTP K/V batching | Enabled in `2gpu` and `2gpu-qsab` `fast` |
| HC up pre-aggregation and 64-expert batches | Enabled together in QSAB `safe` presets |
| SSD-backed conversation cache | Optional on 1 GPU; pass a writable SSD directory |

See [Fast versus tuned upstream](baseline.md#fast-versus-tuned-upstream) for
all seven contexts, [Practical workloads](adopted.md#practical-workloads) for
serving results, and [Launch presets](runbook.md#launch-presets) for commands.

## Contents

- [Hardware and setup](hardware-and-setup.md): slots, drivers, storage and gpu-unlock.
- [Baseline measurements](baseline.md): model choice, original baseline, operational A/B and K1.
- [Time breakdown](profile.md): what limits prefill and decode.
- [Adopted settings](adopted.md): engine changes, speculative decode and SSD results.
- [Rejected changes](rejected.md): results to check before repeating a trial.
- [Output quality policy](quality-policy.md): controls, gates and measured drift.
- [Reproduction runbook](runbook.md): presets, benchmark, quality and profiling commands.
- [Open measurements](status.md): remaining questions and source paths.

Paths under `~/work/results/` refer to artifacts on `r02gpu01` under the
benchmark account. Those artifacts and the host harness are outside this checkout.
