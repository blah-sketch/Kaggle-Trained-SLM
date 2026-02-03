#!/usr/bin/env python3
import argparse
from pathlib import Path

from datasets import get_dataset_config_names, load_dataset
from tokenizers import ByteLevelBPETokenizer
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
        description="Train a byte-level BPE tokenizer on UltraTextbooks (streaming)."
    )
    parser.add_argument(
        "--dataset",
        default="Locutusque/UltraTextbooks",
        help="Hugging Face dataset name.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Dataset config name (if applicable).",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to use.",
    )
    parser.add_argument(
        "--text-column",
        default=None,
        help="Text column to read.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=50_000,
        help="Vocabulary size for the tokenizer.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to save tokenizer files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of documents to consume.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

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

    text_column = args.text_column
    if text_column is None:
        if dataset.features:
            columns = set(dataset.features.keys())
            for candidate in TEXT_COLUMN_CANDIDATES:
                if candidate in columns:
                    text_column = candidate
                    break
        if text_column is None:
            raise ValueError(
                "Could not infer text column. Pass --text-column explicitly."
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = ByteLevelBPETokenizer()

    def iter_texts():
        count = 0
        for record in tqdm(dataset, desc="Streaming texts"):
            text = record.get(text_column)
            if not text:
                continue
            yield text
            count += 1
            if args.limit and count >= args.limit:
                break

    tokenizer.train_from_iterator(
        iter_texts(),
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"],
    )

    tokenizer.save_model(str(output_dir))
    print(f"Tokenizer saved to {output_dir}")


if __name__ == "__main__":
    main()
