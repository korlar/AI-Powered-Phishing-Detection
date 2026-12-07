import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def generate_report(model_dir: str, csv_path: str, text_column: str, output_dir: str, task: str):
    print(f"Loading model from {model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path).dropna(subset=[text_column, "label"])
    texts = df[text_column].tolist()
    true_labels = df["label"].tolist()

    print("Generating predictions...")
    preds: list[int] = []
    batch_size = 32
    max_len = 128 if task == "url" else 512

    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            batch_preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            preds.extend(batch_preds)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    target_names = (
        ["Legitimate", "Phishing"] if task == "url" else ["Legitimate", "Spam", "Phishing"]
    )
    labels_idx = list(range(len(target_names)))

    # 1. Confusion Matrix Plot
    print("Plotting Confusion Matrix...")
    cm = confusion_matrix(true_labels, preds, labels=labels_idx)
    plt.figure(figsize=(8, 6))

    if task == "url":
        group_names = [
            "True Negative (TN)",
            "False Positive (FP)",
            "False Negative (FN)",
            "True Positive (TP)",
        ]
        group_counts = [str(value) for value in cm.flatten()]
        labels = [f"{v1}\n{v2}" for v1, v2 in zip(group_names, group_counts)]
        labels_arr = np.asarray(labels).reshape(2, 2)
        sns.heatmap(
            cm,
            annot=labels_arr,
            fmt="",
            cmap="Blues",
            xticklabels=target_names,
            yticklabels=target_names,
        )
    else:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=target_names,
            yticklabels=target_names,
        )

    plt.title(f"Confusion Matrix - {task.upper()} Model")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_file = out_path / f"{task}_confusion_matrix.png"
    plt.savefig(cm_file)
    plt.close()

    # 2. Classification Report Plot
    print("Plotting Classification Report...")
    report = classification_report(
        true_labels,
        preds,
        target_names=target_names,
        labels=labels_idx,
        zero_division=0,
        output_dict=True,
    )
    metrics_df = (
        pd.DataFrame(report)
        .transpose()
        .drop(["accuracy", "macro avg", "weighted avg"], errors="ignore")
    )
    metrics_df = metrics_df[["precision", "recall", "f1-score"]]

    plt.figure(figsize=(10, 6))
    metrics_df.plot(kind="bar", colormap="viridis", ax=plt.gca())
    plt.title(f"Classification Metrics by Class - {task.upper()} Model")
    plt.ylabel("Score")
    plt.ylim(0, 1.1)
    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()
    cr_file = out_path / f"{task}_classification_report.png"
    plt.savefig(cr_file)
    plt.close()

    print(f"Reports successfully saved to: {out_path.absolute()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default="models/url-roberta")
    parser.add_argument("--csv-path", type=str, default="data/processed/url_test.csv")
    parser.add_argument("--text-column", type=str, default="url")
    parser.add_argument("--output-dir", type=str, default="reports")
    parser.add_argument("--task", type=str, choices=["url", "email"], default="url")
    args = parser.parse_args()

    generate_report(args.model_dir, args.csv_path, args.text_column, args.output_dir, args.task)
