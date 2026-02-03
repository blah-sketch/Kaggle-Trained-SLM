#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

from datasets import get_dataset_config_names, load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm

TEXT_COLUMN_CANDIDATES = [
    "text",
    "content",
    "body",
    "article",
    "document",
    "raw",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stream UltraTextbooks, tokenize into fixed-length sequences, and write parquet shards."
        )
    )
    parser.add_argument(
        "--dataset",
        default="Locutusque/UltraTextbooks",
        help="Hugging Face dataset name.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Dataset config name (if the dataset has multiple configs).",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to process.",
    )
    parser.add_argument(
        "--text-column",
        default=None,
        help="Column name containing text. If omitted, an attempt is made to infer.",
    )
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Tokenizer name or path (must have an EOS token).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=1024,
        help="Sequence length for training examples.",
    )
    parser.add_argument(
        "--shard-examples",
        type=int,
        default=4096,
        help="Number of sequences per shard.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write parquet shards and metadata.",
    )
    parser.add_argument(
        "--shuffle-buffer",
        type=int,
        default=10_000,
        help="Streaming shuffle buffer size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for deterministic streaming shuffle.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional cap on total sequences to generate.",
    )
    return parser.parse_args()


def resolve_text_column(dataset, user_column: str | None) -> str:
    if user_column:
        return user_column

    if dataset.features:
        columns = set(dataset.features.keys())
        for candidate in TEXT_COLUMN_CANDIDATES:
            if candidate in columns:
                return candidate

    raise ValueError(
        "Could not infer text column. Pass --text-column explicitly after inspecting the dataset."
    )


def tokenizer_fingerprint(tokenizer) -> str:
    payload = {
        "name_or_path": getattr(tokenizer, "name_or_path", None),
        "vocab_size": tokenizer.vocab_size,
        "eos_token_id": tokenizer.eos_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return digest


def write_shard(examples: list[list[int]], output_dir: Path, shard_index: int) -> Path:
    from datasets import Dataset

    shard_path = output_dir / f"shard_{shard_index:05d}.parquet"
    dataset = Dataset.from_list([{"input_ids": seq} for seq in examples])
    dataset.to_parquet(shard_path)
    return shard_path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    configs = get_dataset_config_names(args.dataset)
    if len(configs) > 1 and args.config is None:
        raise ValueError(
            f"Dataset has multiple configs {configs}. Please pass --config to select one."
        )

    dataset = load_dataset(
        args.dataset,
        name=args.config,
        split=args.split,
        streaming=True,
    )
    dataset = dataset.shuffle(buffer_size=args.shuffle_buffer, seed=args.seed)

    text_column = resolve_text_column(dataset, args.text_column)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define an EOS token (eos_token_id is None).")

    seq_len = args.seq_len
    shard_examples = args.shard_examples

    token_buffer: list[int] = []
    examples: list[list[int]] = []

    shard_index = 0
    total_sequences = 0
    total_tokens = 0

    progress = tqdm(desc="Sequences", unit="seq")

    for record in dataset:
        text = record.get(text_column)
        if not text:
            continue

        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not tokens:
            continue

        token_buffer.extend(tokens)
        token_buffer.append(tokenizer.eos_token_id)

        while len(token_buffer) >= seq_len:
            seq = token_buffer[:seq_len]
            token_buffer = token_buffer[seq_len:]
            examples.append(seq)
            total_sequences += 1
            total_tokens += len(seq)
            progress.update(1)

            if len(examples) >= shard_examples:
                write_shard(examples, output_dir, shard_index)
                shard_index += 1
                examples = []

            if args.max_examples and total_sequences >= args.max_examples:
                break

        if args.max_examples and total_sequences >= args.max_examples:
            break

    if examples:
        write_shard(examples, output_dir, shard_index)
        shard_index += 1

    progress.close()

    metadata = {
        "dataset": args.dataset,
        "config": args.config,
        "split": args.split,
        "text_column": text_column,
        "tokenizer": args.tokenizer,
        "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        "sequence_length": seq_len,
        "shard_examples": shard_examples,
        "num_shards": shard_index,
        "num_sequences": total_sequences,
        "num_tokens": total_tokens,
        "created_at": datetime.utcnow().isoformat() + "Z",
    }

    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
