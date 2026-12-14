# Output quality policy

Bitwise equality is not required for adoption. Matching generated IDs are
still useful for catching regressions. If a stream diverges, record the
first differing generated position, both top-1 choices and logit margins,
and compare the logits on a common prefix. Judge approximation candidates
using both distribution drift and task quality.

## Quality gate

Keep model, tokenizer, prompt template, fixtures and GPU layout fixed.
Run two independent unmodified free-generation controls. In teacher forcing,
replay the same token IDs and compare full-vocabulary KL, selected-token
logprob differences and top-1 agreement. Calibrate the numerical noise with
a control that only changes the prefill chunk partition. Score math, code,
Japanese/general and long-context tasks; compare accuracy and incomplete
answers to the two unmodified runs.

The gate runbook specifies these checks per task group: mean KL within twice
the chunk-control mean (floor `1e-6` nat, cap `0.05` nat); forced-ID logprob
MAE no greater than the control (floor `1e-6` nat, cap `0.10` nat); top-1
agreement within 1 percentage point of the control. Short-task accuracy may
drop by at most the one-sided 95% exact upper bound on off/off scoring
disagreement, capped at 5 percentage points. Incompletes may not increase;
long tasks allow no candidate-only wrong or incomplete answers. All checks
must pass. A small sample alone does not establish non-inferiority.

Source: `~/work/results/quality-gate/RUNBOOK.md` (`perf/rtx4060ti-gate`,
`6d2b65901`). The smoke test passed the chunk-only control and rejected
the deliberately degraded `q4_0` KV candidate (see `calibration-smoke/noise-report.md`
and `degraded-smoke/candidate-report.md` under the same result directory).
The generic runner excludes MTP; drafter comparisons use a separate
harness. FP32 vocabulary dumps change the head path, so score free
generation with dumping disabled.

## Deterministic controls

Temperature 0 and a seed alone do not ensure repeatable output. For the
K1 control, disable prefix caching, adaptive swaps, PCIe expert sharing,
prefill CPU share, route tail skip, and suffix lookup. Confirm the actual
expert slot count and prompt-buffer loans in startup logs; the configured
cache value is a budget. Match prompt ID and payload hash, then require
zero prefix reuse, zero draft proposals for the off arm, and matching
A/A generated IDs before interpreting exact A/B parity. The deterministic
T3/T4 recheck met the A/A condition at 32K, 128K and 512K on both GPU
layouts, with 3/3 streams matching in each control. The exact settings are
in the [runbook](runbook.md) and `~/work/results/s2-recheck/table.md`.

## MTP rounding

At 1 GPU / 32K, K1 on `8db8753d5` matched within each arm after fixing the
expert cache to 3,608 actual slots. All four off/MTP pairs first diverged
at generated token 79, with top-1/top-2 gaps of 0.094051 nat (off) and
0.057852 nat (MTP). Source: `~/work/results/stage1k/k1.md`.

On the fixed prefix, enabling multi-row verify only at that window
reproduced the top-1 reversal, without earlier rejections or rollbacks.
In the first multi-row window, a 1-ULP FP32 divergence (`3.72529e-9`) at the
layer 10 FFN update grew to `0.085657` at layer 46 and `0.562325` in the
head logits. The exact operation responsible for the first difference was
not identified. Sequential verify matched all 248,320 logits per row for
85 rows and ran at 27.24 tok/s versus 28.13 without MTP and 36.47 with
multi-row MTP in this single, instrumented experiment. Source:
`~/work/results/s2-mtp/mtp-study-notes.md` (`perf/rtx4060ti-s2-mtp` at
`8db8753d5`, uncommitted diagnostic patch saved with the results).

For an exact-output control, use engine flags
`--drafting off --suffix-draft 0 --lookup-max-t 0` and confirm A/A; disabling
MTP alone leaves other drafting paths possible. Use the task-quality and
teacher-forced results to decide whether the faster MTP path is acceptable.

## Drafting quality

Neither DFlash2 nor MTP passed the unchanged gate in the tuned comparison.
Failures included small forced-ID logprob MAE increases or a top-1
agreement drop beyond the tolerance. For example, the 1 GPU DFlash2
`spec=4` 128K arm had KL 0.00213239 -> 0.00296193 and MAE 0.016710 ->
0.018605 nat (chunk control -> candidate), with unchanged 97.73% top-1.
The 1 GPU `spec=6` arm at 32K had lower KL and MAE than its noise control
but top-1 agreement dropped from 100.00% to 98.84%. On 2 GPUs, MTP
`spec=4` code MAE rose from 0.012913 to 0.013462 nat while top-1 agreement
rose from 98.85% to 98.97%. These are examples; the gate uses all task groups.

The separate short-task set found the following. Counts are correct answers;
parentheses give incompletes where nonzero. DFlash2 rows use `draft-conf=0.5`;
MTP uses `spec-min-p=0.5`. These samples do not establish non-inferiority.

| GPUs | Drafter | Math | Code | Japanese / instruction following |
| ---: | --- | ---: | ---: | ---: |
| 1 | Off | 30/30 | 26/30 | 41/50 (1) |
| 1 | DFlash2, spec 4 | 30/30 | 26/30 | 43/50 |
| 1 | DFlash2, spec 6 | 30/30 | 25/30 | 42/50 |
| 1 | MTP, spec 4 | 30/30 | 26/30 | 42/50 |
| 1 | MTP, spec 3 | 30/30 | 26/30 | 41/50 (1) |
| 2 | Off | 30/30 | 26/30 | 42/50 |
| 2 | DFlash2, spec 4 | 30/30 | 27/30 | 41/50 (1) |
| 2 | DFlash2, spec 6 | 30/30 | 26/30 | 42/50 |
| 2 | MTP, spec 4 | 30/30 | 25/30 | 40/50 (1) |
| 2 | MTP, spec 5 | 30/30 | 26/30 | 41/50 (1) |

With tail skip 7, all three drafter/layout pairs failed. In the Japanese /
instruction-following group, full-vocabulary KL rose to 3.33x noise on
1 GPU DFlash2, 4.04x on 1 GPU MTP and 2.06x on 2 GPU MTP. The same groups'
separate short-task scores changed from 42/50 to 41/50, 42/50 to 42/50 and
40/50 to 43/50, respectively. Keep the short-task outcomes and the numerical
gate verdict separate. Sources: `~/work/results/s2-dflash2/{quality-impact,tuned,s2-dflash2}.md`.

## Prefill quality

HC workspace sharing held IDs fixed in the fixed-chunk follow-up; the
larger auto chunks can change rounding. For routed expert transfer, the
first short prompts were below the streaming threshold and did not exercise
that path. The prefixed follow-up exercised it in all 30 cases; answers
and reasoning matched, with the same correct counts in all three groups.
The candidates met the stage 2 acceptance checks. The separate stage 1
prefill quality evaluation did not establish broad non-inferiority.
Sources: `~/work/results/s2-prefill/table.md`,
`~/work/results/s2-prefill-followup/table.md`, and
`~/work/results/quality-mtp/quality-prefill.md`.

## Split MTP follow-up

The first split K/V batching screen had more incomplete responses at 32K.
In the expanded 2 GPU MTP-on comparison (200 JNLI questions in each of
three passes), median accuracy was 70.0% off and 72.0% on; median
incompletes fell from 30 to 27. The differences were within the off-run
variation. The early extra incompletes reached the 512-token cap during
reasoning; forced replay still showed some top-1 changes. The separate
bounded quality gate passed with drafting off, so that pass is not a
full MTP-on gate result. No direct comparison against quantization error
was made. Source: `~/work/results/fast-quality-followup/report.md`.
