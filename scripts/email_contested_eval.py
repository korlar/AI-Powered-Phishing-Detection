"""Email-RoBERTa performance on contested vs. uncontested labels, plus a binary
Legitimate-vs-unwanted view that is unaffected by the Spam/Phishing label conflict.

"Contested" test emails are those whose exact text is labelled Spam by one raw source
and Phishing by another (see scripts/email_label_conflicts.py). Phishing recall on
uncontested Phishing emails is the closest available estimate of detection of genuine
phishing in this corpus.

Usage:
    python3 scripts/email_contested_eval.py
Writes paper_workspace/email_contested_eval.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from email_label_conflicts import find_conflicts  # noqa: E402
from reproduce_benchmarks import get_full_test_probabilities  # noqa: E402

BENCH = ROOT / "paper_workspace" / "reviewer_benchmarks.json"
OUT = ROOT / "paper_workspace" / "email_contested_eval.json"


def summary(y: np.ndarray, p: np.ndarray) -> dict:
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    rec = {
        c: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None)
        for i, c in enumerate(["legitimate", "spam", "phishing"])
    }
    return {
        "n": int(len(y)),
        "accuracy": float(np.trace(cm) / cm.sum()),
        "recall": rec,
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    bench = json.loads(BENCH.read_text())
    probs, labels, _ = get_full_test_probabilities(
        ROOT / "models/email-roberta", ROOT / "data/tokenized/email/test"
    )
    pred = probs.argmax(1)
    expected = bench["email_prob_metrics"]["threshold_sweep"]["argmax"]["confusion_matrix"]
    assert confusion_matrix(labels, pred, labels=[0, 1, 2]).tolist() == expected, (
        "does not reproduce benchmark"
    )

    texts = load_from_disk(str(ROOT / "data/tokenized/email/test")).with_format(None)["text"]
    contested_texts = {
        t
        for t, srcs in find_conflicts().items()
        if {1, 2} <= {lab for labs in srcs.values() for lab in labs}
    }
    contested = np.array([t in contested_texts for t in texts])

    # Binary view: Legitimate (0) vs unwanted (Spam or Phishing).
    yb, pb = (labels > 0).astype(int), (pred > 0).astype(int)
    bcm = confusion_matrix(yb, pb, labels=[0, 1])
    tn, fp, fn, tp = bcm.ravel()

    result = {
        "reproduces_benchmark_confusion_matrix": True,
        "contested_test_emails": int(contested.sum()),
        "contested_by_label": {
            c: int((labels[contested] == i).sum())
            for i, c in enumerate(["legitimate", "spam", "phishing"])
        },
        "contested": summary(labels[contested], pred[contested]),
        "uncontested": summary(labels[~contested], pred[~contested]),
        "phishing_uncontested": {
            "n": int(((labels == 2) & ~contested).sum()),
            "recall": float((pred[(labels == 2) & ~contested] == 2).mean()),
            "missed": int((pred[(labels == 2) & ~contested] != 2).sum()),
        },
        "phishing_contested": {
            "n": int(((labels == 2) & contested).sum()),
            "recall": float((pred[(labels == 2) & contested] == 2).mean()),
        },
        "binary_legit_vs_unwanted": {
            "accuracy": float((tp + tn) / bcm.sum()),
            "legit_recall": float(tn / (tn + fp)),
            "unwanted_recall": float(tp / (tp + fn)),
            "unwanted_precision": float(tp / (tp + fp)),
            "confusion_matrix": bcm.tolist(),
        },
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
