# Hardware and setup

| Part | Measured host |
| --- | --- |
| Workstation | HP Z440, Ubuntu 26.04.1 |
| CPU | Xeon E5-2690 v4 (Broadwell-EP), one socket, 28 logical CPUs, AVX2 |
| Memory | 121 GiB visible, eight DDR4-2400 DIMMs across four memory channels |
| GPU0 | RTX 4060 Ti 16 GB (sm_89), 165 W default, `02:00.0` in slot 2 |
| GPU1 | RTX 4060 Ti 16 GB (sm_89), 165 W default, `03:00.0` in slot 5 |
| Driver | NVIDIA open kernel modules: 595.99.02 for the original baseline, later updated to 595.112.07 |
| Model storage | SATA SSD mounted at `/mnt/sdb` (Btrfs) |

Sources: `~/work/results/baseline/baseline.md` and `RUNBOOK.md` (upstream
`8db8753d5`); DIMM and channel mapping in
`~/work/results/s2-cpupool/s2-cpupool.md` (`5b16642a4`); slots in the host ledger
and PCI addresses in `~/work/results/gpu-oc/gpu-oc.md`.

Both slots are electrically x16 and CPU-connected. The cards support Gen4 x8;
the Z440 host tops out at Gen3. The resulting Gen3 x8 link is expected. The
current generation can drop while idle; check the maxima with `nvidia-smi -q`.
Active expert H2D copies measured 6.10-6.12 GB/s per GPU
(`~/work/results/profile/profile.md`, `8db8753d5`). CUDA peer access is
unavailable in both directions (`~/work/results/s2-dual/e2e.md`).

Model shards are stored in `/mnt/sdb/models/qwen38-ud-iq4-xs-v31/`, and the
benchmark pack and data are under `/mnt/sdb/cache/strata-baseline/data/`.
The host sets `STRATA_MODELS_DIR=/mnt/sdb/models` and cache locations under
`/mnt/sdb/cache` in `/etc/profile.d/strata-paths.sh`.

## GPU unlock

The benchmark used [gpu-unlock](https://github.com/Zagitta/gpu-unlock). This
host has `gpu-unlock-dkms` and `gpu-unlock-firmware` version `2.0.0` installed.
The DKMS module loads before NVIDIA. The GRUB drop-in selects the cards:

```sh
# Content of /etc/default/grub.d/gpu-unlock.cfg on r02gpu01
GRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT gpu_unlock.targets=0000:02:00.0,0000:03:00.0"
```

For a new installation, follow the upstream package instructions for the
matching kernel, then configure the actual PCI addresses, run
`sudo update-grub`, and reboot. The original package acquisition and install
commands on this host are unverified. To check the active target list, read
`/sys/module/gpu_unlock/parameters/targets` and `/proc/cmdline`.

| GEMM path | GPU0 stock -> unlocked (TFLOPS) | GPU1 stock -> unlocked (TFLOPS) |
| --- | ---: | ---: |
| FP16, FP32 accumulation | 47.1 -> 75.0 | 47.7 -> 75.5 |
| BF16, FP32 accumulation | 47.0 -> 76.8 | 48.0 -> 76.9 |
| TF32 | 22.4 -> 33.0 | 22.6 -> 33.4 |
| FP32 CUDA cores | 12.4 -> 12.3 | 12.5 -> 12.5 |

Source: `r02gpu01/{bench_gemm.py,stock.txt,unlocked.txt}` in the local record;
this is a standalone GEMM test with no Strata commit applicable. The
end-to-end stock vs unlocked Strata comparison is unverified. The
[profile](profile.md) describes how much of this workload could benefit.

Ada support is experimental. This changes pre-driver hardware initialization;
kernel or driver updates can affect compatibility, and boot or GPU failures
can make a rollback necessary. To disable it on this host, move
`/etc/default/grub.d/gpu-unlock.cfg` out of the GRUB drop-in directory, run
`sudo update-grub`, reboot, and check that `/proc/cmdline` has no
`gpu_unlock.targets=`. Obtain approval before rebooting the benchmark host.

## Driver update

The driver update was checked on the 1 GPU, 32K HC control with QSAB off.
Using the same image, settings and 26,624-token chunk cap, prefill rose
from 1,630.10 to 1,632.08 tok/s (+0.12%; two runs per driver). The old
QSAB `safe` run did not start, so the result only applies to the HC
control. Keep each throughput comparison within one driver version.
Source: `~/work/results/integrated/{same-day.md,driver-check.md}`.
