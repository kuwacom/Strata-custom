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
`6d2b65901`). The gate is defined; its validation is tracked in
[Work in progress](status.md). Its generic runner excludes MTP; use the
separate MTP evaluation in the [runbook](runbook.md). FP32 vocabulary dumps
change the head path, so score free generation with dumping disabled.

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
