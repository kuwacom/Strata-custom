# RTX 4060 Ti optimization notes

These notes cover Qwen3.8-Flash-Next on `r02gpu01`, an HP Z440 with a Xeon
E5-2690 v4, 121 GiB of RAM and two RTX 4060 Ti 16 GB cards on PCIe Gen3 x8.
The workload uses Unsloth `UD-IQ4_XS-v31`, int8 KV and RAM-backed experts.
The upstream baseline is `main` at `8db8753d5`. The current launch settings
are from `custom/rtx4060ti` at `f3fcae528`.

## Result

Start with `safe`. In the integrated comparison, it improved prefill by
**173.98% on 1 GPU and 116.15% on 2 GPUs at 512K**. The measured MTP `fast`
profile increased decode on both setups but reduced prefill on 2 GPUs.
The current `fast` preset selects DFlash2 on 1 GPU and MTP on 2 GPUs.
Both drafters failed the unchanged quality gate; `turbo` additionally opts
into tail skip, which also failed the gate.

| Change | How it is used |
| --- | --- |
| Larger chunks, KV prefetch and shared HC workspace | Included in all presets; chunk caps are `auto:32768` on 1 GPU and `auto:16384` on 2 GPUs |
| Routed expert transfer reduction | Included on 2 GPUs with the custom engine |
| Long QSA selection and QSA boundary correction (QSAB) | Long selection defaults on in the Ada engine; the preset selects QSAB independently |
| HC up pre-aggregation and 64-expert batches | Enabled together in QSAB `safe` presets |
| SSD-backed conversation cache | Optional on 1 GPU; pass a writable SSD directory |

See [Integrated comparison](baseline.md#integrated-comparison) for all
seven contexts and [Launch presets](runbook.md#launch-presets) for commands.

## Contents

- [Hardware and setup](hardware-and-setup.md): slots, drivers, storage and gpu-unlock.
- [Baseline measurements](baseline.md): model choice, original baseline and integrated A/B.
- [Time breakdown](profile.md): what limits prefill and decode.
- [Adopted settings](adopted.md): engine changes, speculative decode and SSD results.
- [Rejected changes](rejected.md): results to check before repeating a trial.
- [Output quality policy](quality-policy.md): controls, gates and measured drift.
- [Reproduction runbook](runbook.md): presets, benchmark, quality and profiling commands.
- [Open measurements](status.md): remaining questions and source paths.

Paths under `~/work/results/` refer to artifacts on `r02gpu01` under the
benchmark account. Those artifacts and the host harness are outside this checkout.
