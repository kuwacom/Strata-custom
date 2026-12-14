# Reproduction runbook

Run on `r02gpu01` as `manager`. These commands use the existing host harness
in `~/work/bin` and archived scripts in `~/work/results`. Start from the
same model pack, image and GPU layout as the comparison. Use a fresh output
directory for each repeat. The baseline runner and the group-based harnesses
already acquire `/tmp/strata-gpu.lock`; avoid a second outer lock unless a
command below calls for it. Do not run heavy builds during measurement.

## Launch presets

Run from a checkout of `custom/rtx4060ti` at `08402555f`. Build a local CUDA
image from that checkout first; the release image lacks the custom fused
transfer and QSAB changes. See [Build it yourself](../DOCKER.md#build-it-yourself).
The source build shown here targets Ada and omits the other model engines.

```bash
export STRATA_IMAGE=strata:rtx4060ti-local
docker build -t "$STRATA_IMAGE" --build-arg STRATA_COMMIT="$(git rev-parse HEAD)" \
  --build-arg CUDA_ARCHITECTURES=89 --build-arg BUILD_VISION=0 \
  --build-arg BUILD_HY4=0 --build-arg BUILD_INKLING=0 -f tools/docker/Dockerfile.src .
: "${STRATA_MODELS_DIR:?Set the parent directory containing the model subdirectory}"
export STRATA_MODELS_DIR
export STRATA_DATA_DIR="$HOME/strata-rtx4060ti-data"
export STRATA_API_KEY_FILE="$STRATA_DATA_DIR/api-key"
mkdir -p "$STRATA_DATA_DIR"
if [[ ! -e $STRATA_API_KEY_FILE ]]; then
  (umask 077; openssl rand -hex 24 > "$STRATA_API_KEY_FILE")
fi
flock --close /tmp/strata-gpu.lock scripts/rtx4060ti/start-server.sh \
  1gpu-qsab 32768 qwen38-ud-iq4-xs-v31 fast
```

The command takes `PRESET CONTEXT MODEL_SUBDIR [MODE] [SPILL_DIR]`.
`MODEL_SUBDIR` is a directory directly under `STRATA_MODELS_DIR` and must
contain all GGUF shards. The service binds to `127.0.0.1:8080`
by default (`STRATA_PORT` overrides it); stop the foreground command with
Ctrl+C or stop its container. It uses one request slot and int8 KV.

| Preset | Chunk cap | Routed stream | QSAB |
| --- | --- | --- | --- |
| `1gpu` | `auto:32768` | Off | Off |
| `1gpu-qsab` | `auto:32768` | Off | On |
| `2gpu`, `2gpu-qsab` | `auto:16384` | On | On |
| `2gpu-no-qsab` | `auto:16384` | On | Off |

- `safe` (launcher default) is the no-drafter comparison; it also disables tail skip. QSAB `safe` also
  enables the HC up and 64-expert changes.
- Pass `fast` for practical operation. It uses context-specific DFlash2 on
  1 GPU and MTP `spec=4 spec-min-p=0.5` on 2 GPUs. QSAB-enabled 2 GPU
  `fast` also enables split MTP K/V batching. Install the pinned drafter
  assets before launch. For DFlash2 place
  `qwen3.8-flash-next-dflash2.q4_0-selq4.pack` in
  `$STRATA_DATA_DIR/Strata-data/dflash2/`; the launcher binds it read-only.
  Confirm the actual drafter in the engine log.
- `turbo` is the tail-skip comparison, with different settings from `fast`
  at 1 GPU / 32K and 512K and without split MTP K/V batching. See
  [Drafting quality](quality-policy.md#drafting-quality) for the gate results.

To enable automatic SSD spill, pass an existing writable directory as the
fifth argument (takes precedence over `STRATA_SPILL_DIR`). The launcher
uses persistent spill and defaults to `STRATA_SPILL_MIB=80000`; `0` disables
it. Use a different directory per model: starting a different model in the
same directory can delete its predecessor's spill files. Spill is inactive
with the 2 GPU layer split. The preset option controls the conversation
cache, not the manual slot SAVE/RESTORE path.

```bash
flock --close /tmp/strata-gpu.lock scripts/rtx4060ti/start-server.sh \
  1gpu-qsab 131072 qwen38-ud-iq4-xs-v31 fast /mnt/sdb/kv-spill
```

## Reproduce operational results

For the operational A/B, use the artifacts under
`~/work/results/remeasure-e5860ba15/`. Run upstream `8db8753d5` with the
operational `safe` launch settings and the candidate with `e5860ba15`
`fast`. Keep driver, input, greedy sampling and zero prefix reuse matched,
and use three runs per arm. Restart for every 512K trial. Keep this
comparison separate from K1, and from an A/B of the later `08402555f`
K/V batching switch. For the 120-request suite, SSD and endurance
conditions, see `~/work/results/fast-practical/report.md`.

## Reproduce integrated results

Use `~/work/results/integrated/RUNBOOK.md` for the original grid and seven-point
campaign scripts. Match its `1492fce93` image, driver per row, K1 settings and
greedy fixtures. That campaign used MTP in both `fast` arms; the current 1 GPU
DFlash2 preset cannot reproduce it. For the two small QSAB `safe` changes,
use the deterministic A/B settings in the preset README and
`~/work/results/small-gains/integration-595-112-07/decision.md`.

For the SSD measurements, use the saved `~/work/results/kv-ssd/` harness
and `d7182e69a` image. In that directory, `python3 -B run.py NEW_RUN_NAME`
with an unused run name exercises the recorded manual SAVE/RESTORE and
spill test under its own GPU lock. It expects the archived `start-server.sh`,
`server.py`, presets and prompt helper, plus writable `/mnt/sdb/kv-slots`.
For the separate preset spill measurement, see
`~/work/results/kv-spill-preset/methods.md`: evict the conversation from
RAM, wait for the SSD write, verify that file pages are nonresident, and
confirm an SSD read in the engine log before counting a resend. Record
startup and write time separately from client TTFT.

## Prepare the benchmark

The measured baseline image was `strata:baseline-8db8753d-sm89` with ID
`sha256:ae559c446125f2ea727a9b4862add54a6f856d7f436f2ee824ab35c21e6245bd`.
If the model or image is missing, follow `~/work/results/baseline/RUNBOOK.md`
for the pinned shard hashes and build prerequisites. The build script reads
`/mnt/sdb/Strata-custom`; confirm its commit before building. It uses CUDA
13.0 and targets `sm_89`. Package updates can change a rebuilt image ID.

```bash
ssh manager@r02gpu01
git -C /mnt/sdb/Strata-custom rev-parse HEAD
docker image inspect --format '{{.Id}}' strata:baseline-8db8753d-sm89
# Only if the pinned assets or image are missing:
bash -l -c 'python3 -B ~/work/bin/strata-baseline-download.py'
bash ~/work/bin/strata-baseline-build.sh
```

## Benchmark throughput

```bash
image=strata:baseline-8db8753d-sm89
run="$HOME/work/bin/strata-baseline-run.sh"
out=$(mktemp -d "$HOME/work/rtx4060ti-repeat.XXXXXX")
contexts=(4096 16384 32768 65536 131072 262144 524288)
for gpus in 0,1 0; do
  KV=int8 DRAFTING=off STRATA_SET='' \
    bash "$run" "$image" "$gpus" "$out/base-$gpus" "${contexts[@]}"
done
KV=int8 DRAFTING=off STRATA_SET='prefill=auto:32768 STRATA_KV_PREFETCH=1' \
  bash "$run" "$image" 0 "$out/prefill-1gpu" "${contexts[@]}"
KV=int8 DRAFTING=off STRATA_SET='prefill=auto:16384 STRATA_KV_PREFETCH=1' \
  bash "$run" "$image" 0,1 "$out/prefill-2gpu" "${contexts[@]}"
python3 -B ~/work/bin/strata-baseline-summary.py "$out/base-0,1" "$out/base-0"
```

For a same-day A/B, pair each candidate with a new control in that UTC day;
interleave per context if a whole sweep would cross midnight. Keep the same
prompt, seed, output cap, KV mode, sampling and GPU selection. The sampled
lane uses temperature 1.0, thinking on and a 512-token cap. Use two repeats
for screening (add a third if the span exceeds 3%) and the median of three runs for
final candidates. The original baseline used three repeats per cell. Get
actual settings and cache reuse from `engine.log` and `requests.jsonl`. TTFT
is client time to first streamed content. Throughput uses engine prompt
and decode timings. Sources: `~/work/results/{baseline,stage1}/RUNBOOK.md`.

For the exact stage 1 greedy setup, use its stage runner and verify the MTP
load in `engine.log`. If the draft pack is missing, use its `prepare-mtp`
subcommand before running, as documented in `stage1/RUNBOOK.md` and the
runner. Copy the stage harness before generating runner files for a repeat:

```bash
stage="$HOME/work/results/stage1"
cp -a "$stage/strata-stage1-batch.sh" "$stage/harness" "$out/"
bash "$out/strata-stage1-batch.sh" cell greedy baseline 0 32768 off '' int8 final
bash "$out/strata-stage1-batch.sh" cell greedy mtp 0 32768 mtp '' int8 final
```

## Check deterministic parity

Use `~/work/results/s2-recheck/{run.sh,check.py,report.py,harness/}`
with its original images (baseline `8db8753d5`, T3 `449300146`, T4
`5b16642a4`). This example runs the 32K, 1 GPU K1 cell. Use `0,1` for
2 GPUs, `131072` or `524288` for longer contexts, and `singleton` to
exercise T4's single-row dot path.

```bash
recheck=$(mktemp -d "$HOME/work/rtx4060ti-recheck.XXXXXX")
src="$HOME/work/results/s2-recheck"
cp -a "$src/run.sh" "$src/check.py" "$src/report.py" "$src/harness" "$recheck/"
flock --close /tmp/strata-gpu.lock bash "$recheck/run.sh" locked 0 32768 k1 \
  > "$recheck/batch.log" 2>&1
```

K1 uses `STRATA_IQ_MT_MIN=1 STRATA_PREFILL_CPU_SHARE=0 STRATA_ROUTE_TAIL_SKIP=0`
and `prompt-cache=0 adapt-swaps=0 pcie-frac=0 expert-cache=3100 suffix-draft=0
lookup-max-t=0` with `DRAFTING=off`. On 2 GPUs it fixes `layer-split=24
peer-adapt-swaps=0`. The runner checks A/A before trying B, retries with
fixed-size prefill if the first control fails, and attempts a fixed-prefix
logit dump on divergence. Check the generated table and JSON; a completed
runner process alone does not imply parity. For the final QSA default
comparison use `~/work/results/s2-qsa2/` (`build-default.sh`, `run.sh`,
`table.md` and the archived `strata:s2-qsa2-default-sm89` image). The final
A/B compares `STRATA_SELECT_LONG=0` against leaving it unset on that same
`429b6c37a` build.

## Evaluate quality

The generic gate uses Bash config files. The stock examples below compare
a baseline with a deliberately lower-precision KV control. Use a separate
candidate config for actual experiments. Keep the GPU count and baseline
config identical when reusing a calibration. The gate requires the MTP
quality harness, its virtualenv, and NumPy as described in
`~/work/results/quality-gate/RUNBOOK.md`.

```bash
gate="$HOME/work/bin/quality-gate.sh"
configs="$HOME/work/results/quality-gate"
bash "$gate" run 2 "$configs/base.env" "$configs/degraded.env" "$out/first-gate"
bash "$gate" check-noise "$out/first-gate/calibration"
# With your own candidate.env:
# bash "$gate" check 2 "$configs/base.env" "$out/candidate.env" \
#   "$out/first-gate/calibration" "$out/second-candidate"
```

A deliberate degradation may return 1. Exit 0 means all checks passed;
a missing report or an aborted run does not establish a result. Preserve
`thresholds.md`, `candidate-report.md`, and per-token TSVs.

MTP evaluation has a separate preregistered three-arm runner. On the
original host it resumes the active result tree, so use the following
only when resuming that campaign with no other instance running. For a
fresh run, use an isolated workspace and follow the preparation and plan
freezing commands in `~/work/results/quality-mtp/RUNBOOK.md`; the scripts
assume `~/work/results/quality-mtp` under the benchmark account. The
`base-off-run` arm compares stock prefill with the stage 1 settings and
requires the frozen `prefill-groups.txt` manifest.

```bash
bash ~/work/bin/quality-eval.sh run
bash ~/work/bin/quality-eval.sh base-off-run
bash ~/work/bin/quality-eval.sh report
```

## Profile time breakdown

Use the baseline image and matched baseline `r1` input. The timer batch
runs both GPU layouts. Nsight collects the measured request after warm-up.
Copy the prepared runners to avoid regenerating the archived versions.
For a missing Nsight CLI, see `~/work/results/profile/RUNBOOK.md` for the
exact package and extraction path.

```bash
profile="$HOME/work/results/profile"
cp -a "$profile/strata-profile-batch.sh" "$profile/strata-profile-run.sh" \
  "$profile/strata-baseline-client.py" "$out/"
cp -a "$profile/trace-tools" "$out/trace-tools"
bash "$out/strata-profile-batch.sh" "$out/builtin" 4096 131072 524288
python3 -B "$profile/summarize-profile.py" "$profile" \
  --measurement "$out/builtin" --json "$out/builtin-table.json" > "$out/builtin-table.md"
capture=$(mktemp -d /mnt/sdb/cache/strata-nsight/captures/repeat.XXXXXX)
for gpus in 0 0,1; do
  bash "$out/trace-tools/strata-trace-batch.sh" "$out/trace-$gpus" \
    "$capture" "$gpus" 4096 131072 524288
done
pack=/mnt/sdb/cache/strata-baseline/data/Strata-data/packs/unsloth-ud-iq4_xs-v31/native_experts.txt
python3 -B "$profile/summarize-trace.py" "$out/trace-0/4096/requests.jsonl" \
  "$capture/0/4096/request.sqlite" --expert-pack "$pack"
```

The timer batch enables `STRATA_DECODE_TIMING`, `STRATA_VERIFY_PROFILE`,
`STRATA_PREFILL_TIMING` and `STRATA_SPLIT_TIMING`. Nsight enables only
`STRATA_DECODE_TIMING`. Compare each profile with the corresponding
unprofiled run. Keep copy-active time separate from exposed copy waits.
