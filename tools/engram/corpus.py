"""WikiText-103 と TriviaQA を NemoChonk Tekken で固定分割する"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tiktoken
from pyarrow import parquet
from tokenizers import Tokenizer

if __package__:
    from . import donor
else:
    import donor

output_path = Path.home() / "work/results/nemochonk/engram-exp/data"
wikitext_revision = "b08601e04326c79dfdd32d625aee71d232d685c3"
trivia_revision = "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"
tekken_revision = "d0bfcb0caf0f74feb6537c84bc82a1efff98fb36"
source_sha256 = {
    "wiki-00000.parquet": "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
    "wiki-00001.parquet": "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720",
    "trivia-validation.parquet": "48a5005c0eb4f8a4ae5b9868644297fd5bf1e694aeb3dc9c8ab958cac0d5b201",
    "tekken.json": "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c",
}
donor_blobs = {
    "donor-tokenizer.json": "6a15814dd25c934028034531da744c689f87ff21",
    "donor-config.json": "09917a9139b22d5bf8be52132787f435147b1020",
    "official_engram.py": "a36bc6c6b8cbf2d3dbac850863c23b55a7ecb5c7",
    "official_model.py": "46cc8310bb64852f3c36c9cc5dd13d47acabf6ee",
}
article_counts = {"train": 256, "dev": 64, "test": 256}
positions = 256
top_heading = re.compile(r"^\s*= +([^\s=](?:.*?[^\s=])?) +=\s*$")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def verify_sources() -> None:
    for name, expected in source_sha256.items():
        with (donor.source_path / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"取得元 SHA256 不一致: {name}: {actual}")
    for name, expected in donor_blobs.items():
        data = (donor.source_path / name).read_bytes()
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if actual != expected:
            raise ValueError(f"固定版 Git blob 不一致: {name}: {actual}")


class Tekken:
    """### Tekken
    固定版 Tekken の学習済み BPE 順位と生バイトを利用する
    """

    def __init__(self):
        raw = json.loads((donor.source_path / "tekken.json").read_text())
        config = raw["config"]
        self.special_count = config["default_num_special_tokens"]
        count = config["default_vocab_size"] - self.special_count
        ranks = {
            base64.b64decode(item["token_bytes"]): item["rank"] + self.special_count
            for item in raw["vocab"][:count]
        }
        self.special_ids = {
            entry["token_str"]: entry["rank"] for entry in raw["special_tokens"]
        }
        self.encoding = tiktoken.Encoding(
            name="nemochonk-n4-v6",
            pat_str=config["pattern"],
            mergeable_ranks=ranks,
            special_tokens=self.special_ids,
            explicit_n_vocab=config["default_vocab_size"],
        )
        self.byte_ids = {
            piece: token_id for piece, token_id in ranks.items() if len(piece) == 1
        }

    def encode(self, text: str) -> list[int]:
        return self.encoding.encode_ordinary(text)

    def piece(self, token_id: int) -> bytes:
        return self.encoding.decode_single_token_bytes(token_id)


class PrefixState:
    """### PrefixState
    現在位置までの Tekken 生バイトだけからドナー ID を求める
    """

    def __init__(self, tekken: Tekken, tokenizer: Tokenizer, hasher: donor.DonorHasher):
        self.tekken = tekken
        self.tokenizer = tokenizer
        self.hasher = hasher
        self.raw = bytearray()

    def push(
        self, token_id: int, columns: tuple[int, ...] = donor.columns
    ) -> tuple[int, ...] | None:
        if token_id < self.tekken.special_count:
            self.raw.clear()
            return None
        self.raw.extend(self.tekken.piece(token_id))
        try:
            text = self.raw.decode("utf-8")
        except UnicodeDecodeError:
            # 分断されたコードポイントは次の piece で完結し得る
            return None
        if not text:
            return None
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return self.hasher.row_ids(ids, columns) if ids else None


@dataclass(frozen=True)
class Article:
    title: str
    body: str
    source_index: int


def wiki_articles():
    title = None
    body = []
    source_index = 0
    for filename in ("wiki-00000.parquet", "wiki-00001.parquet"):
        source = parquet.ParquetFile(donor.source_path / filename)
        for batch in source.iter_batches(
            batch_size=8192, columns=["text"], use_threads=False
        ):
            for line in batch.column(0).to_pylist():
                heading = top_heading.fullmatch(line)
                if heading:
                    if title is not None:
                        yield Article(title, "".join(body).strip("\n"), source_index)
                        source_index += 1
                    title = heading[1]
                    body = []
                elif title is not None:
                    # 空行の Parquet 行には改行自体が入っていない
                    body.append(line or "\n")
    if title is not None:
        yield Article(title, "".join(body).strip("\n"), source_index)


def select_articles(tekken: Tekken) -> list[tuple[Article, str, list[int]]]:
    articles = sorted(wiki_articles(), key=lambda article: digest(article.title))
    titles, bodies = set(), set()
    selected = []
    for article in articles:
        name, body_hash = article.title.casefold(), digest(article.body)
        if name in titles or body_hash in bodies:
            continue
        titles.add(name)
        bodies.add(body_hash)
        tokens = tekken.encode(article.body)
        if len(tokens) >= positions + 1:
            selected.append((article, body_hash, tokens[: positions + 1]))
            if len(selected) == sum(article_counts.values()):
                return selected
    raise ValueError(
        f"必要な記事数に未到達: {len(selected)} / {sum(article_counts.values())}"
    )


def verify_prefixes(
    tekken: Tekken,
    tokenizer: Tokenizer,
    hasher: donor.DonorHasher,
    article_tokens: list[list[int]],
) -> dict:
    import runpy

    import torch

    official = runpy.run_path(donor.source_path / "official_engram.py")
    config = json.loads((donor.source_path / "donor-config.json").read_text())[
        "text_config"
    ]
    args = SimpleNamespace(
        **config,
        engram_pad_id=config["engram_pad_token_id"],
        max_batch_size=1,
        max_seq_len=2048,
    )

    class OfficialTokenizer:
        backend_tokenizer = tokenizer

        def __len__(self):
            return tokenizer.get_vocab_size()

    layout = official["EngramLayout"].from_args(args)
    if tuple(p for ngram in layout.primes[0] for p in ngram) != donor.sizes:
        raise ValueError("公式 bucket 配置不一致")
    reference = official["NgramHashState"](args, layout, OfficialTokenizer())
    np.testing.assert_array_equal(reference.token_map.numpy(), hasher.token_map)

    byte_parts = [tekken.byte_ids[bytes([byte])] for byte in "日🙂本".encode()]
    fixture = [
        tekken.special_ids["<s>"],
        *tekken.encode(" An English Prefix   \n"),
        *byte_parts,
        *tekken.encode("\t 日本語  cafés\r\n"),
        tekken.special_ids["</s>"],
        *tekken.encode("New beginning 東京 and spaces \n"),
    ]
    unmatched = 0
    matched = 0
    causal = 0
    reset = 0
    incomplete = 0
    selected_columns = tuple(range(24))
    for sequence in [fixture, *article_tokens[:8]]:
        state = PrefixState(tekken, tokenizer, hasher)
        changed = PrefixState(tekken, tokenizer, hasher)
        start = 0
        # 指定位置の次から先を別の token 列に置き換えて照合する
        altered = tekken.encode(" A Different Future_日本語 🙂")
        for t, token_id in enumerate(sequence):
            if matched >= 1000:
                break
            actual = state.push(token_id, selected_columns)
            control = token_id < tekken.special_count
            if control:
                start = t + 1
                reset += 1
            raw = b"".join(tekken.piece(x) for x in sequence[start : t + 1])
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = ""
                incomplete += 1
            ids = tokenizer.encode(text, add_special_tokens=False).ids if text else []
            if ids:
                expected = reference(torch.tensor([ids]), start_pos=0)[
                    0, -1, 0
                ].tolist()
                if actual != tuple(expected):
                    raise ValueError(f"公式行 ID 不一致: fixture={matched}, t={t}")
                matched += 1
            else:
                if actual is not None:
                    raise ValueError(f"無効 prefix で検索: t={t}")
                unmatched += 1

            # 変更前の状態を保持したまま別の suffix を処理しても、後続に依存しない
            alternative = [*sequence[: t + 1], *altered]
            alternate_state = PrefixState(tekken, tokenizer, hasher)
            alternate_state.raw.extend(changed.raw)
            altered_results = [
                alternate_state.push(x, selected_columns) for x in alternative[t:]
            ]
            if actual != altered_results[0] or actual != changed.push(
                token_id, selected_columns
            ):
                raise ValueError(f"未来 suffix を変更すると行 ID が変わる: t={t}")
            causal += 1
    if matched != 1000 or not reset or not incomplete:
        raise ValueError(f"prefix fixture が不足: {matched=}, {reset=}, {incomplete=}")
    return {
        "official_prefixes": matched,
        "official_row_ids": matched * 24,
        "causal_prefixes": causal,
        "invalid_prefixes": unmatched,
        "control_positions": reset,
        "incomplete_utf8": incomplete,
    }


def split_data(
    tekken: Tekken,
    tokenizer: Tokenizer,
    hasher: donor.DonorHasher,
    selected: list[tuple[Article, str, list[int]]],
) -> dict:
    start = 0
    metrics = {}
    for split, count in article_counts.items():
        records = selected[start : start + count]
        tokens = np.asarray([ids for _, _, ids in records], dtype=np.int32)
        ids = np.full((count, positions, len(donor.columns)), -1, dtype=np.int32)
        for index, (_, _, article_tokens) in enumerate(records):
            prefix = PrefixState(tekken, tokenizer, hasher)
            for t, token_id in enumerate(article_tokens[:-1]):
                rows = prefix.push(token_id)
                if rows is not None:
                    ids[index, t] = rows
        keep = ids[:, :, 0] >= 0
        valid = int(keep.sum())
        total = keep.size
        fraction = valid / total
        print(
            f"{split}: {count} 記事、{valid:,}/{total:,} 有効 ({fraction:.4%})",
            flush=True,
        )
        if fraction < 0.95:
            raise ValueError(f"有効率が 95% 未満: {split} {fraction:.4%}")
        np.savez(
            output_path / f"{split}.npz",
            article_id=np.repeat(
                np.arange(start, start + count, dtype=np.int32), positions
            ),
            t=np.tile(np.arange(positions, dtype=np.int32), count),
            token_id=tokens[:, :-1].reshape(-1),
            next_id=tokens[:, 1:].reshape(-1),
            keep=keep.reshape(-1),
            row_ids=ids.reshape(total, len(donor.columns)),
        )
        np.save(output_path / f"{split}_tokens.npy", tokens)
        metrics[split] = {
            "articles": count,
            "positions": total,
            "valid": valid,
            "keep_rate": fraction,
            "split_ids": [
                {
                    "article_id": index,
                    "source_index": article.source_index,
                    "title": article.title,
                    "title_sha256": digest(article.title),
                    "body_sha256": body_hash,
                }
                for index, (article, body_hash, _) in enumerate(records, start)
            ],
        }
        start += count
    return metrics


def write_qa(tekken: Tekken) -> list[str]:
    source = parquet.ParquetFile(donor.source_path / "trivia-validation.parquet")
    questions = {}
    for batch in source.iter_batches(
        columns=["question_id", "question", "answer.aliases"], use_threads=False
    ):
        for row in batch.to_pylist():
            questions.setdefault(row["question_id"], row)
    selected = sorted(questions, key=digest)[:256]
    if len(selected) != 256:
        raise ValueError(f"TriviaQA 問題数不足: {len(selected)}")
    with (output_path / "qa.jsonl").open("w", encoding="utf-8") as out:
        for question_id in selected:
            row = questions[question_id]
            prompt = f"Question: {row['question']}\nAnswer:"
            aliases = row["answer"]["aliases"]
            if not aliases:
                raise ValueError(f"TriviaQA alias なし: {question_id}")
            record = {
                "question_id": question_id,
                "prompt": prompt,
                "aliases": aliases,
                "token_ids": tekken.encode(prompt),
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    return selected


def prepare() -> None:
    verify_sources()
    tekken = Tekken()
    tokenizer = Tokenizer.from_file(str(donor.source_path / "donor-tokenizer.json"))
    hasher = donor.DonorHasher(tokenizer)
    selected = select_articles(tekken)
    fixtures = verify_prefixes(
        tekken, tokenizer, hasher, [ids for _, _, ids in selected[:8]]
    )
    print(json.dumps(fixtures), flush=True)
    qa = write_qa(tekken)
    report = {
        "wikitext": {
            "revision": wikitext_revision,
            "config": "wikitext-103-raw-v1",
            "split": "train",
        },
        "triviaqa": {
            "revision": trivia_revision,
            "config": "rc.nocontext",
            "split": "validation",
            "questions": len(qa),
            "question_ids": qa,
        },
        "tekken_revision": tekken_revision,
        "donor_revision": donor.revision,
        "source_sha256": source_sha256,
        "donor_blobs": donor_blobs,
        "fixtures": fixtures,
        "splits": split_data(tekken, tokenizer, hasher, selected),
    }
    (output_path / "corpus-verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
