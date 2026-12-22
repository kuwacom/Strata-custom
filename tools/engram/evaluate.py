"""凍結した Engram の残差をネイティブ出力ヘッドで採点する。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import torch
from donor import lookup, shuffled_row_ids
from fit import BATCH_SIZE, GROUPS, HIDDEN_DIM, load_split, project_delta, read_bf16
from torch.nn import functional as F

ARTICLES = {"dev": 64, "test": 256}
POSITIONS = 256
CONTROLS = ("bypass", "shuffle", "no_table")
THRESHOLD = -0.002


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_summary(output: Path, report: dict) -> None:
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (output / "summary.json").write_text(text + "\n")
    print(text, flush=True)


def native_score(
    args: argparse.Namespace,
    split: str,
    output: Path,
    group: str,
    delta: Path | None = None,
    compare: bool = False,
) -> tuple[np.ndarray, int | None]:
    root = args.root
    nll_path = output / f"{group}-nll.npy"
    cmd = [str(args.ncx)]
    if args.image:
        cmd = [
            "docker",
            "run",
            "--rm",
            "--read-only",
            "--gpus",
            "all",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--network",
            "none",
            "--ulimit",
            "memlock=-1:-1",
            "-v",
            f"{args.ncx.parent}:{args.ncx.parent}:ro",
            "-v",
            f"{args.model.parent}:{args.model.parent}:ro",
            "-v",
            f"{root}:{root}",
            "-v",
            f"{root / 'container-tmp'}:/tmp",
            args.image,
            str(args.ncx),
        ]
    cmd += [
        "engram-score",
        "--model",
        str(args.model),
        "--ctx",
        "4096",
        "--peer-device",
        "1",
        "--peer-pool",
        "--spec",
        "0",
        "--ids-file",
        str(root / "data" / f"{split}_tokens.npy"),
        "--engram-h",
        str(root / "h" / f"{split}.npy"),
        "--out",
        str(nll_path),
    ]
    if delta is not None:
        cmd += ["--engram-delta", str(delta)]
    if compare:
        cmd.append("--engram-compare")
    log_path = output / f"{group}-native.log"
    print(f"{split}: native {group}", flush=True)
    with log_path.open("w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    nll = np.load(nll_path).astype(np.float64)
    if nll.shape != (ARTICLES[split] * POSITIONS,) or not np.isfinite(nll).all():
        raise ValueError(f"NLL の行数または有限性が不正: {nll_path}")
    changed = None
    if compare:
        m = re.search(r"changed logits: (\d+)/\d+", log_path.read_text())
        if m is None:
            raise ValueError(f"logits 比較が出力されなかった: {log_path}")
        changed = int(m[1])
    return nll.reshape(ARTICLES[split], POSITIONS), changed


@torch.inference_mode()
def proxy_dev(root: Path) -> float:
    weight = read_bf16(root / "W.npy").to("cuda:0")
    hidden = read_bf16(root / "h" / "dev.npy")
    with np.load(root / "data" / "dev.npz") as data:
        target = torch.from_numpy(data["next_id"])
    total = 0.0
    for start in range(0, len(target), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        logits = hidden[batch].to("cuda:0") @ weight.T
        loss = F.cross_entropy(
            logits.float(),
            target[batch].to("cuda:0", dtype=torch.long),
            reduction="sum",
        ).item()
        if not math.isfinite(loss):
            raise FloatingPointError(f"非有限代理 NLL: dev row={start}")
        total += loss
    return total / len(target)


def preflight(args: argparse.Namespace, output: Path) -> None:
    delta = output / "zero-delta.npy"
    zeros = np.lib.format.open_memmap(
        delta,
        mode="w+",
        dtype=np.float32,
        shape=(ARTICLES["dev"] * POSITIONS, HIDDEN_DIM),
    )
    zeros[:] = 0
    zeros.flush()
    native, changed = native_score(args, "dev", output, "bypass", delta, compare=True)
    if changed != 0:
        raise ValueError(f"ゼロ差で {changed} logits が変化")
    proxy = proxy_dev(args.root)
    native_mean = float(native.mean())
    difference = abs(proxy - native_mean)
    print(
        f"dev: native={native_mean:.9f}, proxy={proxy:.9f}, abs={difference:.9f}",
        flush=True,
    )
    if difference > 0.001:
        raise ValueError("代理 head と native の dev NLL 差が 0.001 nat/token を超過")
    write_summary(
        output,
        {
            "native": native_mean,
            "proxy": proxy,
            "absolute_difference": difference,
            "zero_changed_logits": changed,
        },
    )


@torch.inference_mode()
def make_delta(root: Path, split: str, group: str, path: Path) -> dict:
    data = load_split(root, split, group, lookup, shuffled_row_ids)
    with np.load(root / "fit" / f"{group}.npz") as checkpoint:
        a = torch.from_numpy(checkpoint["A"])
        b = torch.from_numpy(checkpoint["B"])
        epoch = int(checkpoint["epoch"])
    out = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=tuple(data.hidden.shape)
    )
    valid = int(data.keep.sum())
    sum_delta_sq = 0.0
    for start in range(0, len(data.keep), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        keep = data.keep[batch]
        delta = project_delta(data.features[batch], a, b).float()
        if not torch.isfinite(delta).all():
            raise FloatingPointError(f"非有限残差: {split}/{group} row={start}")
        delta[~keep] = 0
        out[batch] = delta.numpy()
        sum_delta_sq += delta.double().square().sum().item()
    out.flush()
    return {
        "epoch": epoch,
        "kept": valid,
        "rows": len(data.keep),
        "a_frobenius": torch.linalg.vector_norm(a.double()).item(),
        "b_frobenius": torch.linalg.vector_norm(b.double()).item(),
        "ba_frobenius": torch.linalg.matrix_norm(b.double() @ a.double()).item(),
        "delta_rms_valid": math.sqrt(sum_delta_sq / (valid * HIDDEN_DIM)),
    }


def get_differences(scores: dict[str, np.ndarray]) -> np.ndarray:
    return np.column_stack(
        [(scores["real"] - scores[group]).mean(axis=1) for group in CONTROLS]
    )


def evaluate(args: argparse.Namespace, output: Path, split: str, frozen: dict) -> None:
    scores = {}
    metrics = {}
    if split == "dev":
        scores["bypass"] = (
            np.load(output.parent / "preflight" / "bypass-nll.npy")
            .reshape(ARTICLES[split], POSITIONS)
            .astype(np.float64)
        )
    else:
        scores["bypass"], _ = native_score(args, split, output, "bypass")
    metrics["bypass"] = {}
    for group in GROUPS:
        delta = output / f"{group}-delta.npy"
        print(f"{split}: 射影 {group}", flush=True)
        metric = make_delta(args.root, split, group, delta)
        scores[group], changed = native_score(
            args, split, output, group, delta, compare=split == "dev"
        )
        if split == "dev":
            if metric["delta_rms_valid"] == 0 and changed != 0:
                raise ValueError(f"ゼロ差で {changed} logits が変化: {group}")
            if metric["delta_rms_valid"] > 0 and changed == 0:
                raise ValueError(f"非ゼロ差が logits に反映されなかった: {group}")
            metric["changed_logits"] = changed
        metrics[group] = metric
    for group, values in scores.items():
        metrics[group]["nll"] = float(values.mean())
        metrics[group]["ppl"] = math.exp(metrics[group]["nll"])
    diffs = get_differences(scores)
    means = diffs.mean(axis=0)
    report = {"frozen": frozen, "groups": metrics}
    if split == "dev":
        sd = diffs.std(axis=0, ddof=1)
        widths = 2.13 * sd / math.sqrt(ARTICLES["test"])
        report["comparisons"] = {
            group: {
                "diff": float(means[i]),
                "article_sd": float(sd[i]),
                "test_expected_width": float(widths[i]),
            }
            for i, group in enumerate(CONTROLS)
        }
    else:
        rng = np.random.Generator(np.random.PCG64(2026))
        indices = rng.integers(0, ARTICLES[split], size=(20_000, ARTICLES[split]))
        boot = diffs[indices].mean(axis=1)
        upper = np.quantile(boot, 1 - 0.05 / 3, axis=0)
        report["comparisons"] = {
            group: {
                "diff": float(means[i]),
                "upper": float(upper[i]),
                "pass": bool(upper[i] < THRESHOLD),
            }
            for i, group in enumerate(CONTROLS)
        }
        report["pass"] = bool((upper < THRESHOLD).all())
    write_summary(output, report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "dev", "test"))
    parser.add_argument("root", type=lambda p: Path(p).resolve())
    parser.add_argument("--ncx", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--model", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--image", help="ncx で使用するローカル CUDA イメージ")
    args = parser.parse_args()
    parent = args.root / "evaluation"
    output = parent / args.phase
    frozen = {}
    if args.phase != "preflight":
        frozen = {group: sha256(args.root / "fit" / f"{group}.npz") for group in GROUPS}
        if (
            args.phase == "dev"
            and not (parent / "preflight" / "summary.json").is_file()
        ):
            parser.error("dev 評価には preflight の合格が必要")
        if args.phase == "test":
            dev = json.loads((parent / "dev" / "summary.json").read_text())
            if dev["frozen"] != frozen:
                parser.error("dev 評価後に凍結重みが変化")
    # test の作業先を再利用すると評価を繰り返せてしまう
    output.mkdir(parents=True, exist_ok=False)
    if args.phase == "preflight":
        preflight(args, output)
    else:
        evaluate(args, output, args.phase, frozen)


if __name__ == "__main__":
    main()
