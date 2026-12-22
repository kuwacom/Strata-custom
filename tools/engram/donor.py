"""固定版 DeepSeek-V4.1-Flash の層 1 Engram の行検索と取得"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from functools import cache, lru_cache
from math import isqrt
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import numpy as np
    from tokenizers import Tokenizer

revision = "314113f8a7dadb388215396ba5fbee2c610a04d6"
base_url = f"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/{revision}"
shard_url = f"{base_url}/model-00047-of-00048.safetensors"
shard_bytes = 101_535_150_936
donor_path = Path("/mnt/sdb/models/engram-donor-v41")
source_path = donor_path / "sources"
columns = (0, 8, 16)
head_dim = 256
block_dim = 32
chunk_size = 64 * 1024**2
rate_limit = 20 * 1024**2
# コーパス・tokenizer・依存関係用の枠を残す
range_budget = 13_000_000_000


class Interval(NamedTuple):
    column: int
    name: str
    first: int
    size: int
    row_bytes: int

    @property
    def path(self) -> Path:
        return donor_path / f"col{self.column:02d}.{self.name}.bin"


def bucket_sizes() -> tuple[int, ...]:
    sizes = []
    candidate = 15_999_999
    while len(sizes) < 24:
        candidate += 2
        if all(candidate % divisor for divisor in range(3, isqrt(candidate) + 1, 2)):
            sizes.append(candidate)
    return tuple(sizes)


sizes = bucket_sizes()
offsets = tuple(sum(sizes[:column]) for column in range(len(sizes)))


class DonorHasher:
    """### DonorHasher
    ドナーの圧縮語彙と層 1 の全 24 列を使って絶対行番号を求める
    """

    def __init__(self, tokenizer: Tokenizer):
        import numpy as np
        from tokenizers import Regex, normalizers

        sentinel = "\ue000"
        normalize = normalizers.Sequence(
            [
                normalizers.NFKC(),
                normalizers.NFD(),
                normalizers.StripAccents(),
                normalizers.Lowercase(),
                normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                normalizers.Replace(Regex(r"^ $"), sentinel),
                normalizers.Strip(),
                normalizers.Replace(sentinel, " "),
            ]
        )
        keys = {}
        self.token_map = []
        for token_id in range(tokenizer.get_vocab_size()):
            text = tokenizer.decode([token_id], skip_special_tokens=False)
            key = (
                tokenizer.id_to_token(token_id)
                if "\ufffd" in text
                else normalize.normalize_str(text) or text
            )
            self.token_map.append(keys.setdefault(key, len(keys)))
        if len(keys) != 99_092:
            raise ValueError(f"compressed vocab: {len(keys)}")
        self.pad_id = self.token_map[2]
        self.multipliers = (
            np.random.default_rng(10_007).integers(
                0,
                (np.iinfo(np.int64).max // len(keys)) // 2,
                size=4,
                dtype=np.int64,
            )
            * 2
            + 1
        ).tolist()

    def row_ids(
        self, token_ids: list[int], selected: tuple[int, ...] = columns
    ) -> tuple[int, ...]:
        recent = [self.token_map[token_id] for token_id in token_ids[-4:][::-1]]
        recent.extend([self.pad_id] * (4 - len(recent)))
        rolling = [recent[0] * self.multipliers[0]]
        for token_id, multiplier in zip(recent[1:], self.multipliers[1:]):
            rolling.append(rolling[-1] ^ (token_id * multiplier))
        return tuple(
            offsets[col] + rolling[col // 8 + 1] % sizes[col] for col in selected
        )


def read_range(first: int, count: int) -> bytearray:
    import requests

    last = first + count - 1
    with requests.get(
        shard_url,
        params={"engram_range": f"{first}-{last}"},
        headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"},
        stream=True,
        timeout=(15, 90),
    ) as response:
        original = response.history[0] if response.history else response
        expected_range = f"bytes {first}-{last}/{shard_bytes}"
        if (
            original.headers.get("X-Repo-Commit") != revision
            or response.status_code != 206
            or response.headers.get("Content-Range") != expected_range
            or response.headers.get("Content-Length") != str(count)
        ):
            raise RuntimeError(
                f"不正な Range 応答: status={response.status_code}, "
                f"range={response.headers.get('Content-Range')}, "
                f"length={response.headers.get('Content-Length')}, "
                f"revision={original.headers.get('X-Repo-Commit')}"
            )
        payload = bytearray()
        started = time.monotonic()
        for part in response.iter_content(chunk_size=256 * 1024):
            payload.extend(part)
            if len(payload) > count:
                raise ValueError(f"Range 超過: {first} + {len(payload)}")
            time.sleep(max(0, len(payload) / rate_limit - (time.monotonic() - started)))
        if len(payload) != count:
            raise ValueError(f"Range 短縮: {first} + {len(payload)} != {count}")
        return payload


def intervals(header: dict) -> list[Interval]:
    total_rows = sum(sizes)
    table = []
    for name, dtype, row_bytes, tensor_start in (
        ("weight", "F8_E4M3", 256, 0),
        ("scale", "F8_E8M0", 8, 98_305_579_008),
    ):
        tensor = header[f"layers.1.engram.embed.{name}"]
        expected = {
            "dtype": dtype,
            "shape": [total_rows, row_bytes],
            "data_offsets": [tensor_start, tensor_start + total_rows * row_bytes],
        }
        if tensor != expected:
            raise ValueError(f"{name} のヘッダー不一致: {tensor}")
        for column in columns:
            table.append(
                Interval(
                    column,
                    name,
                    664 + tensor_start + offsets[column] * row_bytes,
                    sizes[column] * row_bytes,
                    row_bytes,
                )
            )
    return table


class RangeBudget:
    def __init__(self):
        self.path = donor_path / "range-requests.jsonl"
        self.reserved = 0
        if self.path.exists():
            with self.path.open() as stream:
                self.reserved = sum(json.loads(line)["bytes"] for line in stream)

    def check(self, count: int) -> None:
        if self.reserved + count > range_budget:
            raise RuntimeError(
                f"Range 取得上限: {self.reserved + count:,} B > {range_budget:,} B"
            )

    def read(self, first: int, count: int) -> bytearray:
        self.check(count)
        # 途中失敗した要求も再実行時に最大受信量で計上する
        with self.path.open("a") as stream:
            stream.write(json.dumps({"first": first, "bytes": count}) + "\n")
        self.reserved += count
        return read_range(first, count)


def load_intervals(budget: RangeBudget) -> list[Interval]:
    header_path = donor_path / "shard-header.bin"
    if not header_path.exists():
        raw_header = budget.read(0, 664)
        if int.from_bytes(raw_header[:8], "little") != 656:
            raise ValueError("safetensors ヘッダー長が 656 B ではない")
        header_path.write_bytes(raw_header)
    return intervals(json.loads(header_path.read_bytes()[8:]))


def download() -> None:
    budget = RangeBudget()
    parts = load_intervals(budget)
    existing = [part.path.stat().st_size if part.path.exists() else 0 for part in parts]
    for part, start in zip(parts, existing):
        if start > part.size or (start != part.size and start % chunk_size):
            raise ValueError(f"区間の既存ファイル長が不正: {part.path}: {start}")
    budget.check(sum(part.size - start for part, start in zip(parts, existing)))
    for part, start in zip(parts, existing):
        print(f"{part.path.name}: {start:,}/{part.size:,} B", flush=True)
        if start == part.size:
            continue
        with part.path.open("ab") as stream:
            while start < part.size:
                count = min(chunk_size, part.size - start)
                stream.write(budget.read(part.first + start, count))
                start += count
                if start == part.size or start % (16 * chunk_size) == 0:
                    print(f"  {start:,}/{part.size:,} B", flush=True)
    print(f"Range 予約合計: {budget.reserved:,} B", flush=True)


@cache
def raw_table(column: int):
    import numpy as np

    weight = np.fromfile(donor_path / f"col{column:02d}.weight.bin", dtype=np.uint8)
    scale = np.fromfile(donor_path / f"col{column:02d}.scale.bin", dtype=np.uint8)
    rows = sizes[column]
    return weight.reshape(rows, head_dim), scale.reshape(rows, head_dim // block_dim)


@lru_cache(maxsize=1)
def fp8_tables():
    import numpy as np

    value = np.arange(256, dtype=np.int32)
    exponent = (value >> 3) & 15
    fraction = value & 7
    mantissa = np.where(exponent == 0, fraction, fraction + 8).astype(np.float32)
    magnitude = np.ldexp(mantissa, np.maximum(exponent, 1) - 10)
    weight = np.copysign(magnitude, np.where(value < 128, 1, -1)).astype(np.float32)
    weight[(value & 127) == 127] = np.nan
    scale = np.ldexp(np.ones(255, dtype=np.float32), value[:255] - 127)
    return weight, np.append(scale, np.float32(np.nan))


def restore(weight: np.ndarray, scale: np.ndarray) -> np.ndarray:
    import numpy as np

    weight_lut, scale_lut = fp8_tables()
    values = weight_lut[weight].reshape(-1, head_dim // block_dim, block_dim)
    with np.errstate(invalid="ignore", over="ignore"):
        values *= scale_lut[scale][..., None]
    bits = values.view(np.uint32)
    # BF16 の最近接偶数丸めを行い、返却型は float32 のままにする
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return np.where(
        np.isnan(values), np.float32(np.nan), rounded.view(np.float32)
    ).reshape(-1, head_dim)


def lookup(row_ids: np.ndarray) -> np.ndarray:
    """### lookup
    3 列の絶対行番号を BF16 相当に丸めた float32[N, 768] で返す

    @param row_ids - int32[N, 3]。無効位置は全列 -1
    @returns 3 head を連結した検索結果。無効位置はゼロ
    """
    import numpy as np

    result = np.zeros((len(row_ids), len(columns) * head_dim), dtype=np.float32)
    for index, column in enumerate(columns):
        keep, local = local_rows(row_ids[:, index], column)
        if local.size:
            weight, scale = raw_table(column)
            result[keep, index * head_dim : (index + 1) * head_dim] = restore(
                weight[local], scale[local]
            )
    return result


def local_rows(row_ids: np.ndarray, column: int) -> tuple[np.ndarray, np.ndarray]:
    keep = row_ids != -1
    local = row_ids[keep] - offsets[column]
    if ((local < 0) | (local >= sizes[column])).any():
        raise ValueError(f"列 {column} の範囲外の行 ID")
    return keep, local


@cache
def permutation(column: int, seed: int) -> np.ndarray:
    import numpy as np

    rows = np.arange(sizes[column], dtype=np.uint32)
    np.random.Generator(np.random.PCG64(seed + column)).shuffle(rows)
    return rows


def shuffled_row_ids(row_ids: np.ndarray, seed: int = 42) -> np.ndarray:
    """### shuffled_row_ids
    bucket 内の固定全行置換を絶対行番号に適用する。-1 はそのまま返す
    """
    import numpy as np

    result = np.full(row_ids.shape, -1, dtype=np.int32)
    for index, column in enumerate(columns):
        keep, local = local_rows(row_ids[:, index], column)
        if local.size:
            result[keep, index] = offsets[column] + permutation(column, seed)[local]
    return result


def verify() -> None:
    import ast

    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F

    budget = RangeBudget()
    entries = []
    rows_by_column = {}
    rng = np.random.default_rng(42)
    for column in columns:
        random_rows = rng.choice(sizes[column] - 2, size=128, replace=False) + 1
        rows_by_column[column] = np.asarray([0, sizes[column] - 1, *random_rows])
    for part in load_intervals(budget):
        if part.path.stat().st_size != part.size:
            raise ValueError(f"取得区間サイズ不一致: {part.path}")
        with part.path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            # 全復元標本の一部を独立した Range で再取得する
            for row in rows_by_column[part.column][:10]:
                first = int(row) * part.row_bytes
                stream.seek(first)
                if stream.read(part.row_bytes) != budget.read(
                    part.first + first, part.row_bytes
                ):
                    raise ValueError(f"独立 Range 比較不一致: {part.path}, row={row}")
        entries.append(
            {
                "column": part.column,
                "file": part.path.name,
                "first": part.first,
                "bytes": part.size,
                "sha256": digest,
                "compared_rows": 10,
            }
        )
        print(f"{part.path.name} sha256={digest}", flush=True)

    # 公式クラスだけを読み込み、GPU 用の残りのモデルを import しない
    model = (source_path / "official_model.py").read_bytes()
    model_blob = hashlib.sha1(f"blob {len(model)}\0".encode() + model).hexdigest()
    if model_blob != "46cc8310bb64852f3c36c9cc5dd13d47acabf6ee":
        raise ValueError(f"固定版の公式 model.py と不一致: {model_blob}")
    tree = ast.parse(model)
    body = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ParallelEngramEmbedding"
    ]
    namespace = {
        "torch": torch,
        "nn": nn,
        "F": F,
        "world_size": 1,
        "rank": 0,
        "fp8_block_size": 32,
        "scale_dtype": torch.float8_e8m0fnu,
    }
    exec(  # noqa: S102
        compile(ast.Module(body=body, type_ignores=[]), "official_model.py", "exec"),
        namespace,
    )
    absolute = np.column_stack(
        [offsets[col] + rows_by_column[col] for col in columns]
    ).astype(np.int32)
    actual = lookup(absolute)
    for index, column in enumerate(columns):
        rows = rows_by_column[column]
        weight, scale = raw_table(column)
        with torch.inference_mode():
            reference = namespace["ParallelEngramEmbedding"](len(rows), head_dim)
            reference.weight.view(torch.uint8).copy_(torch.from_numpy(weight[rows]))
            reference.scale.view(torch.uint8).copy_(torch.from_numpy(scale[rows]))
            expected = reference(torch.arange(len(rows))).float().numpy()
        actual_bits = actual[:, index * head_dim : (index + 1) * head_dim].view(
            np.uint32
        )
        np.testing.assert_array_equal(actual_bits, expected.view(np.uint32))
        if not np.isfinite(expected).all():
            raise ValueError(f"非有限な復元値: column={column}")
        perm = permutation(column, 42)
        if not np.bincount(perm, minlength=sizes[column]).all():
            raise ValueError(f"全行置換ではない: column={column}")
    shuffled = shuffled_row_ids(absolute)
    np.testing.assert_array_equal(shuffled, shuffled_row_ids(absolute))
    np.testing.assert_array_equal(
        lookup(np.full((1, 3), -1, np.int32)), np.zeros((1, 768))
    )
    report = {
        "revision": revision,
        "shard": shard_url,
        "interval_bytes": sum(x["bytes"] for x in entries),
        "reserved_range_bytes": budget.reserved,
        "intervals": entries,
        "restored_rows": len(absolute) * 3,
        "restored_values": actual.size,
        "shuffle": {
            "rng": "PCG64",
            "seeds": [42 + c for c in columns],
            "numpy": np.__version__,
            "columns": list(columns),
        },
    }
    (donor_path / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"公式 BF16 復元一致: {actual.size:,} 要素", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "verify"))
    args = parser.parse_args()
    if args.action == "download":
        download()
    else:
        verify()
