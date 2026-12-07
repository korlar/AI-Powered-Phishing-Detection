from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer


def tokenize_data(
    prefix: str,
    text_col: str,
    data_dir: Path = Path("data/processed"),
    out_root: Path = Path("data/tokenized"),
) -> None:
    print(f"Preparing to tokenize {prefix.upper()} dataset from {data_dir}...")

    # Load the CSV splits
    train_path = data_dir / f"{prefix}_train.csv"
    val_path = data_dir / f"{prefix}_validation.csv"
    test_path = data_dir / f"{prefix}_test.csv"

    if not train_path.exists():
        print(f"Splits for {prefix} not found at {train_path}.")
        return

    # Create Hugging Face datasets directly from pandas DataFrames
    dataset = DatasetDict(
        {
            "train": Dataset.from_pandas(pd.read_csv(train_path).dropna()),
            "validation": Dataset.from_pandas(pd.read_csv(val_path).dropna()),
            "test": Dataset.from_pandas(pd.read_csv(test_path).dropna()),
        }
    )

    # Initialize the official RoBERTa tokenizer using the HF token if available
    hf_token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained("roberta-base", token=hf_token)

    # Set max length based on the task (512 for email, 128 for URL)
    max_len = 128 if prefix == "url" else 512

    # Define the tokenization function
    def tokenize_function(examples):
        return tokenizer(
            examples[text_col], padding="max_length", truncation=True, max_length=max_len
        )

    print(f"Applying RoBERTa tokenizer to {prefix} splits...")
    # Apply tokenization using batched=True for massive speed improvements
    tokenized_dataset = dataset.map(tokenize_function, batched=True)

    # Set the format to PyTorch tensors so the model can read it directly
    tokenized_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    # Save to disk
    out_dir = out_root / prefix
    tokenized_dataset.save_to_disk(out_dir)
    print(f"Successfully tokenized and saved {prefix} dataset to {out_dir}\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Tokenize email and URL splits with the RoBERTa tokenizer."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-root", type=Path, default=Path("data/tokenized"))
    parser.add_argument("--only", choices=["email", "url"], default=None)
    args = parser.parse_args()

    # Emails: text column 'text'; URLs: text column 'url'
    if args.only in (None, "email"):
        tokenize_data(
            prefix="email", text_col="text", data_dir=args.data_dir, out_root=args.out_root
        )
    if args.only in (None, "url"):
        tokenize_data(prefix="url", text_col="url", data_dir=args.data_dir, out_root=args.out_root)
