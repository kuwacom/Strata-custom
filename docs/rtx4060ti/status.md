# Open measurements

Practical preset reference: `custom/rtx4060ti` at `08402555f`. Use `fast`
for single-request operation and `safe` / `turbo` as comparison modes.
Paths below are under `~/work/results/` on `r02gpu01`.

| Item | What remains unverified | Evidence |
| --- | --- | --- |
| Full context sweep with split MTP K/V batching | The current-drafter sweep is complete at `e5860ba15`. The later 2 GPU batching switch was measured at 4K / 32K; no full sweep with it is recorded | `remeasure-e5860ba15/same-day.md`, `fast-quality-followup/report.md` |
| Drafter quality and tuning | Full quality gates for the tuned 32K/512K 1 GPU variants, cold 512K setting sweep, tuned settings combined with tail skip, and broad non-inferiority | `s2-dflash2-tune/results.md`, `s2-dflash2/quality-impact.md` |
| Long-running and SSD workloads | Beyond the one-hour soak; automatic spill beyond the tested 128K workload; random 4 KiB SSD reads. 1 GPU DFlash2 plus SSD spill is confirmed at 128K | `fast-practical/report.md`, `kv-ssd/samples/report.md` |
| Upstream v0.2.29 | Cause of the old-base/trial output divergence | `upstream-trial/{measurements,replay-results}.md` |
| Parallel agents | 128K was stopped before measurement; the 32K test did not exercise active MTP in the 2 GPU batch path | `parallel-bench/{notes,table}.md` |
| Approximate decode routing | No verified speed-and-quality pass | `s2-route/report.md` |
| Prefill quality and transfer | Broad quality non-inferiority and savings from replacing routed count synchronization are unverified | `quality-mtp/quality-prefill.md`, `s2-prefill-followup/table.md` |
| gpu-unlock | End-to-end Strata stock vs unlocked A/B remains unverified | `profile/profile.md` |

## Research outlook

`astra-research/next-steps.md` estimates single-digit percentage headroom
for the remaining targeted changes, such as choosing verify windows based
on nonresident expert cost or improving initial cache placement. These
were engineering estimates, not measured gains or a guarantee of total
headroom. The subsequent operational tuning rejected the tested swap and
VRAM-reserve overrides. Any new comparison should hold the operational
cache policy constant and measure throughput and output quality together.
