# RTX 4060 Ti optimization notes

These notes cover Qwen3.8-Flash-Next on `r02gpu01`, an HP Z440 with a Xeon
E5-2690 v4, 121 GiB of RAM and two RTX 4060 Ti 16 GB cards on PCIe Gen3 x8.
The measurements use the Unsloth `UD-IQ4_XS-v31` pack with experts backed by
host RAM. The upstream baseline is `main` at `8db8753d5`.

## Result

Larger prefill chunks and KV prefetch give the largest measured gains on this
host. Use them as an explicit performance profile. For long-context decode,
use the Ada QSA build on `perf/rtx4060ti-s2-qsa`. Greedy MTP improves throughput
but remains a candidate pending quality evaluation. These results come from
separate A/B tests; combined speedups have not been verified.

| Change | How to enable | Measured result |
| --- | --- | --- |
| Prefill chunk limit and KV prefetch | `prefill=auto:32768` on 1 GPU, `prefill=auto:16384` on 2 GPUs; `STRATA_KV_PREFETCH=1` on both | At 512K, prefill +111.7% / +76.5% (1 / 2 GPUs) |
| Long-context QSA selection | Build `429b6c37a` on `perf/rtx4060ti-s2-qsa`; Ada defaults to on. Set `STRATA_SELECT_LONG=0` for the control | At 512K, decode +5.44% / +7.81% (1 / 2 GPUs) |

The figures are same-day comparisons from `~/work/results/stage1/stage1.md`
and `~/work/results/s2-qsa2/table.md`. See [Adopted settings](adopted.md)
for validation, rollback and the effect on decode.

## Contents

- [Hardware and setup](hardware-and-setup.md): slots, driver, model storage and gpu-unlock.
- [Baseline measurements](baseline.md): model choice and 4K through 512K throughput.
- [Time breakdown](profile.md): what limits prefill and decode.
- [Adopted settings](adopted.md): activation, commits and validation.
- [Rejected changes](rejected.md): results to check before repeating a trial.
- [Output quality policy](quality-policy.md): controls, gates and MTP rounding.
- [Reproduction runbook](runbook.md): benchmark, quality and profiling commands.
- [Work in progress](status.md): open decisions and source paths.

Paths under `~/work/results/` refer to artifacts on `r02gpu01` under the
benchmark account. Those artifacts and the host harness are outside this checkout.
