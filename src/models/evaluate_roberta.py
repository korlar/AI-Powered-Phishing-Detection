import argparse

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def evaluate(model_dir: str, csv_path: str, text_column: str, threshold: float = 0.5):
    print(f"Loading model from {model_dir}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    print(f"Loading test data from {csv_path}...")
    df = pd.read_csv(csv_path).dropna(subset=[text_column, "label"])
    texts = df[text_column].tolist()
    true_labels = df["label"].tolist()

    # 128 tokens for URL, 512 for Email
    max_len = 128 if text_column == "url" else 512
    target_names = (
        ["Legitimate", "Phishing"]
        if model.config.num_labels == 2
        else ["Legitimate", "Spam", "Phishing"]
    )

    # Explicitly define label indices so scikit-learn doesn't crash if a class is missing in the test set
    labels_idx = list(range(len(target_names)))

    print(f"Running evaluation with classification threshold = {threshold}...")
    preds: list[int] = []
    batch_size = 32

    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            if threshold == 0.5:
                batch_preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
                preds.extend(batch_preds)
            else:
                probabilities = torch.softmax(outputs.logits, dim=-1)
                if model.config.num_labels == 3:
                    for prob in probabilities:
                        phish_p = prob[2].item()
                        spam_p = prob[1].item()
                        if phish_p >= threshold:
                            preds.append(2)
                        elif spam_p >= threshold:
                            preds.append(1)
                        else:
                            preds.append(0)
                else:
                    for prob in probabilities:
                        phish_p = prob[1].item()
                        if phish_p >= threshold:
                            preds.append(1)
                        else:
                            preds.append(0)

    print("\n" + "=" * 50)
    print(f"CONFUSION MATRIX: {model_dir}")
    print("=" * 50)
    print(confusion_matrix(true_labels, preds, labels=labels_idx))

    print("\n" + "=" * 50)
    print("CLASSIFICATION REPORT")
    print("=" * 50)
    print(
        classification_report(
            true_labels, preds, target_names=target_names, labels=labels_idx, zero_division=0
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, type=str, help="Path to saved model")
    parser.add_argument("--csv", required=True, type=str, help="Path to test CSV")
    parser.add_argument(
        "--text-column",
        required=True,
        type=str,
        help="Column name containing text (e.g., 'url' or 'text')",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification probability threshold (default: 0.5)",
    )
    args = parser.parse_args()

    evaluate(args.model_dir, args.csv, args.text_column, args.threshold)
