# Kaggle-Trained-SLM
Kaggle made conversational SLM.

## Dataset preparation (UltraTextbooks)

This repository currently focuses on **dataset preparation** for pretraining on Kaggle (2x T4 GPUs, 30GB RAM, ~57GB disk). The scripts below stream the dataset, tokenize it, shard it into parquet files, and optionally upload to the Hugging Face Hub.

### 1) Train a tokenizer (byte-level BPE)

```bash
python scripts/train_tokenizer.py \
  --dataset Locutusque/UltraTextbooks \
  --split train \
  --text-column text \
  --output-dir artifacts/tokenizer \
  --vocab-size 50000 \
  --limit 200000
```

> Tip: Increase or remove `--limit` for a higher-quality tokenizer once you're ready to spend the time.

### 2) Prepare tokenized shards

```bash
python scripts/prepare_ultratextbooks.py \
  --dataset Locutusque/UltraTextbooks \
  --split train \
  --text-column text \
  --tokenizer artifacts/tokenizer \
  --seq-len 1024 \
  --shard-examples 4096 \
  --output-dir artifacts/ultratextbooks-prepared
```

This produces parquet shards plus a `metadata.json` file with the dataset/tokenizer fingerprints.

### 3) Upload prepared shards to HF Hub

```bash
python scripts/upload_prepared_dataset.py \
  --input-dir artifacts/ultratextbooks-prepared \
  --repo-id <your-username>/ultratextbooks-prepared
```

## Notes
- All scripts use streaming to avoid loading the full dataset into memory.
- Set `--text-column` to the correct field once you confirm the dataset schema on Hugging Face.
- Pretraining and resume logic will live in a separate branch once dataset prep is stable.
