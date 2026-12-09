# Open measurements

Current preset reference: `custom/rtx4060ti` at `f3fcae528`. The seven-context
integration sweep, driver control, small-gain decision, tuned 4K/128K
comparison and SSD trials are recorded in the linked pages. Result paths
below are relative to `~/work/results/` on `r02gpu01`.

| Item | What remains unverified | Evidence |
| --- | --- | --- |
| Full context sweep on the current presets | The integrated sweep predates 1 GPU DFlash2 and the later QSAB `safe` changes. No matched seven-point rerun of the final launcher is in these records | `integrated/{same-day,qsab}.md`, `small-gains/integration-595-112-07/decision.md` |
| Draft tuning | Best DFlash2/MTP settings at 32K and 512K; tuned settings with tail 7; general non-inferiority of either drafter. A separate 2 GPU MTP extension was inconclusive | `s2-dflash2/{tuned,quality-impact}.md`, `quality-mtp-ext/quality-mtp-ext-2gpu.md` |
| SSD reuse | Automatic spill beyond the recorded 128K workload, spill with current 1 GPU DFlash2, and 4 KiB random-read throughput. Layer-split SSD spill is unsupported | `kv-ssd/samples/report.md`, `kv-spill-preset/{report,methods}.md` |
| Approximate decode routing | sm_89 build exists; no verified speed-and-quality pass. Leave it out of the presets | `s2-route/report.md` |
| Prefill quality and transfer | Broad quality non-inferiority remains unproven. Benefit from replacing the routed count synchronization is an estimate and needs a controlled measurement | `quality-mtp/quality-prefill.md`, `s2-prefill-followup/table.md` |
| gpu-unlock | End-to-end Strata stock vs unlocked A/B remains unverified | `profile/profile.md` |

The quality-gate smoke check is complete (chunk-noise pass and degraded
KV fail). The 512K RAM check passed for the two stage 2 prefill candidates.
The higher power limit, low-precision KV, and T4 follow-ups did not meet
adoption criteria; see [Rejected changes](rejected.md).
