# Work in progress

The table records the state at this documentation snapshot. Update the
associated page when a result and its comparison are final. Paths in the
last column are relative to `~/work/results/` on `r02gpu01`. Commit IDs
identify the recorded build or branch; a branch head alone does not
establish that the benchmark used it.

| Work | State | Evidence and decision still needed |
| --- | --- | --- |
| GPU power limits | In progress; results not included | `gpu-pl/measured-table.md`. Decide from throughput, thermal and power checks. Separate from the rejected clock offsets. Campaign image `strata:baseline-8db8753d-sm89` |
| Prefill expert overlap | In progress; results not included | `s2-prefill/table.md`, `bench-table.md` and timelines; `perf/rtx4060ti-s2-prefill`, profile base `429b6c37a`. Finish E2E and quality; continuously measure available host RAM at 512K before making the stage 1 profile the default |
| Speculative decode tuning | In progress; results not included | `s2-spec/{s2-spec.md,settings.md,table.md}`, measured base `429b6c37a`. Find improvements over stock MTP per workload and verify acceptance and output quality; separate branch unverified |
| MTP and prefill quality | In progress; results not included | `quality-mtp/{preregistration.md,quality-mtp.md,quality-prefill.md}`, base `8db8753d5`. Finish off/off/MTP, teacher forcing, and default vs tuned prefill on both GPU layouts |
| Generic quality gate | In progress; results not included | `quality-gate/RUNBOOK.md`, `perf/rtx4060ti-gate` at `6d2b65901`. Confirm the chunk-noise pass and deliberately degraded KV failure before using the gate verdict for adoption |
| Cache-aware routing and dynamic top-k | In progress; results not included | `s2-route/report.md`, `perf/rtx4060ti-s2-route` at `6c2edbbe8`. Require decode gains and a quality-gate pass on the same setting |
| Low-precision KV and selection | In progress; results not included | `s2-lowprec/{report.md,e2e.md}`, `perf/rtx4060ti-s2-lowprec` at `c90b0bda6`. Confirm path coverage, long-context retrieval and end-to-end throughput before adoption |

## Next candidates

- For prefill, reduce expert transfers or hide exposed waits with a new
  mechanism. The current layer-major implementation was screened out.
  Measure the tuned chunk baseline and separate capacity gains from
  improvement at the same chunk partition.
- For decode, prioritize repeatable 1-GPU CPU expert wait reductions or
  sharing expert reads across verified tokens. The tested AVX2 packing and
  GDN/HC micro-optimizations did not make a useful end-to-end difference.
- Consider stock/unlocked end-to-end A/B if the measured Tensor Core share
  justifies a reboot. For additional long-context work, reprofile after the
  QSA change before investing in a different scorer or KV format.

Candidate background and constraints are in the local records
`r02gpu01/research/{prior-art.md,next-steps.md,audit-t3.md}`. Results on
other cards or quantizations are not estimates for this host.
