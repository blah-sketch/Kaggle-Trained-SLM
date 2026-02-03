#!/usr/bin/env python3
import argparse
from pathlib import Path

from huggingface_hub import HfApi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload prepared dataset shards to the Hugging Face Hub."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing parquet shards and metadata.json.",
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Destination HF dataset repo, e.g., username/ultratextbooks-prepared.",
    )
    parser.add_argument(
        "--commit-message",
        default="Upload prepared dataset shards",
        help="Commit message for the upload.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the repo as private if it does not exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    api = HfApi()
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        exist_ok=True,
        private=args.private,
    )

    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="dataset",
        folder_path=str(input_dir),
        commit_message=args.commit_message,
    )

    print(f"Uploaded {input_dir} to hf://{args.repo_id}")


if __name__ == "__main__":
    main()
