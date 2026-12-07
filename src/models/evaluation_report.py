from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import confusion_matrix, f1_score

THRESHOLDS = {
    "phishing_precision": 0.92,
    "phishing_recall": 0.95,
    "macro_f1": 0.93,
    "false_negative_rate": 0.05,
    "false_positive_rate": 0.03,
}


@dataclass
class Verdict:
    passed: bool
    failures: list[str]
    phishing_definition_note: str = ""


def compute_metrics(y_true: list[int], y_pred: list[int], task: str) -> dict[str, float]:
    labels = [0, 1] if task == "url" else [0, 1, 2]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    if task == "url":
        tn, fp, fn, tp = cm.ravel()
    else:
        # 3-class logic (Legitimate=0, Spam=1, Phishing=2)
        tp = cm[2, 2]
        fn = cm[2, 0] + cm[2, 1]
        fp = cm[0, 2] + cm[1, 2]
        tn = cm[0, 0] + cm[0, 1] + cm[1, 0] + cm[1, 1]

    phishing_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    phishing_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    return {
        "phishing_precision": float(phishing_precision),
        "phishing_recall": float(phishing_recall),
        "macro_f1": float(macro_f1),
        "false_negative_rate": float(fnr),
        "false_positive_rate": float(fpr),
    }


def evaluate_thresholds(metrics: dict[str, float]) -> Verdict:
    failures = [
        k for k, v in THRESHOLDS.items() if (metrics[k] < v if "rate" not in k else metrics[k] >= v)
    ]

    return Verdict(
        passed=len(failures) == 0,
        failures=failures,
        phishing_definition_note="Uses specificity definition for FPR to ensure accurate 3-class penalties.",
    )
