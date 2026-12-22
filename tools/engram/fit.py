"""凍結した出力射影で Engram の rank 32 残差を学習する。"""

import argparse
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

FEATURE_DIM = 768
HIDDEN_DIM = 3072
RANK = 32
BATCH_SIZE = 128
EPOCHS = 3
GROUPS = ("real", "shuffle", "no_table")


@dataclass
class Split:
    hidden: torch.Tensor
    target: torch.Tensor
    keep: torch.Tensor
    features: torch.Tensor


def read_bf16(path: Path) -> torch.Tensor:
    # コピーオンライトで NPY のビット列を変換せずに参照する
    return torch.from_numpy(np.load(path, mmap_mode="c")).view(torch.bfloat16)


def rms_normalize(features: torch.Tensor) -> torch.Tensor:
    rms = features.square().mean(dim=1, keepdim=True).sqrt()
    return (features / rms.masked_fill(rms == 0, 1)).to(torch.bfloat16)


def load_split(
    root: Path,
    name: str,
    group: str,
    lookup: Callable[[np.ndarray], np.ndarray],
    shuffled_row_ids: Callable[..., np.ndarray],
) -> Split:
    hidden = read_bf16(root / "h" / f"{name}.npy")
    with np.load(root / "data" / f"{name}.npz") as data:
        target = torch.from_numpy(data["next_id"])
        keep = torch.from_numpy(data["keep"])
        if group != "no_table":
            row_ids = data["row_ids"][keep.numpy()]

    features = torch.zeros((len(target), FEATURE_DIM), dtype=torch.bfloat16)
    if keep.any():
        if group == "no_table":
            values = hidden[keep].float().reshape(-1, 4, FEATURE_DIM).mean(dim=1)
        else:
            if group == "shuffle":
                row_ids = shuffled_row_ids(row_ids, seed=42)
            values = torch.from_numpy(lookup(row_ids))
        features[keep] = rms_normalize(values)
    return Split(hidden, target, keep, features)


def project_delta(
    features: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """学習と採点で両段の行列積を同じ精度に揃える"""
    projected = features @ a.to(torch.bfloat16).T
    return projected @ b.to(torch.bfloat16).T


def adapted_hidden(
    hidden: torch.Tensor,
    features: torch.Tensor,
    keep: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    delta = project_delta(features, a, b)
    # 残差加算の最後だけを BF16 に丸め、無効位置は元の値を使う
    updated = (hidden.float() + delta.float()).to(torch.bfloat16)
    return torch.where(keep[:, None], updated, hidden)


def run_epoch(
    split: Split,
    weight: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    training = optimizer is not None
    total_nll = 0.0
    device = weight.device
    with torch.set_grad_enabled(training):
        for start in range(0, len(split.target), BATCH_SIZE):
            batch = slice(start, start + BATCH_SIZE)
            hidden = split.hidden[batch].to(device)
            target = split.target[batch].to(device, dtype=torch.long)
            features = split.features[batch].to(device)
            keep = split.keep[batch].to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            updated = adapted_hidden(hidden, features, keep, a, b)
            logits = updated @ weight.T
            loss = F.cross_entropy(logits.float(), target)
            batch_nll = loss.item()
            if not math.isfinite(batch_nll):
                raise FloatingPointError(f"非有限 NLL: batch={start // BATCH_SIZE}")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_nll += batch_nll * len(target)
    return total_nll / len(split.target)


def fit_group(
    group: str, train: Split, dev: Split, weight: torch.Tensor, output: Path
) -> None:
    rng = torch.Generator().manual_seed(17)
    a = torch.nn.Parameter(
        (torch.randn(RANK, FEATURE_DIM, generator=rng) / math.sqrt(FEATURE_DIM)).to(
            weight.device
        )
    )
    b = torch.nn.Parameter(torch.zeros(HIDDEN_DIM, RANK, device=weight.device))
    optimizer = torch.optim.AdamW((a, b), lr=0.0003, weight_decay=0.01)

    dev_nll = [run_epoch(dev, weight, a, b)]
    train_nll = []
    best_epoch = 0
    best_a = a.detach().cpu().clone()
    best_b = b.detach().cpu().clone()
    print(f"{group} epoch=0 dev_nll={dev_nll[0]:.8f}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        train_nll.append(run_epoch(train, weight, a, b, optimizer))
        dev_nll.append(run_epoch(dev, weight, a, b))
        print(
            f"{group} epoch={epoch} train_nll={train_nll[-1]:.8f} "
            f"dev_nll={dev_nll[-1]:.8f}",
            flush=True,
        )
        if dev_nll[epoch] < dev_nll[best_epoch]:
            best_epoch = epoch
            best_a = a.detach().cpu().clone()
            best_b = b.detach().cpu().clone()

    np.savez(
        output / f"{group}.npz",
        A=best_a.numpy(),
        B=best_b.numpy(),
        epoch=best_epoch,
        train_nll=train_nll,
        dev_nll=dev_nll,
    )
    print(f"{group} selected_epoch={best_epoch}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="engram-exp (data/, h/, W.npy)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, help="保存先（既定: root/fit）")
    args = parser.parse_args()

    from donor import lookup, shuffled_row_ids

    device = torch.device(args.device)
    output = args.output if args.output is not None else args.root / "fit"
    output.mkdir(parents=True, exist_ok=True)
    weight = read_bf16(args.root / "W.npy").to(device)
    for group in GROUPS:
        train = load_split(args.root, "train", group, lookup, shuffled_row_ids)
        dev = load_split(args.root, "dev", group, lookup, shuffled_row_ids)
        fit_group(group, train, dev, weight, output)


if __name__ == "__main__":
    main()
