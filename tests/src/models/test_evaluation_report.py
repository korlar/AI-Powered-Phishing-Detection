"""Unit tests for evaluation_report helpers. Pure-Python, no model load."""

from __future__ import annotations

from src.models.evaluation_report import (
    compute_metrics,
    evaluate_thresholds,
)


def _predict(perfect: bool, task: str) -> tuple[list[int], list[int]]:
    """Build a small ground-truth/prediction pair.

    URL: 4 legitimate, 4 phishing, all correct in `perfect=True` mode.
    """
    if task == "url":
        y_true = [0, 0, 0, 0, 1, 1, 1, 1]
        y_pred = list(y_true) if perfect else [0, 0, 0, 0, 1, 1, 1, 0]
        return y_true, y_pred
    raise ValueError(task)


def test_pass_when_all_thresholds_met():
    y_true, y_pred = _predict(perfect=True, task="url")
    metrics = compute_metrics(y_true, y_pred, task="url")
    verdict = evaluate_thresholds(metrics)
    assert verdict.passed is True
    assert verdict.failures == []
    assert metrics["phishing_precision"] == 1.0
    assert metrics["phishing_recall"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["false_negative_rate"] == 0.0
    assert metrics["false_positive_rate"] == 0.0


def test_fail_when_phishing_recall_below_threshold():
    # One phishing sample misclassified as legitimate -> recall drops to 3/4 = 0.75
    y_true, y_pred = _predict(perfect=False, task="url")
    metrics = compute_metrics(y_true, y_pred, task="url")
    verdict = evaluate_thresholds(metrics)
    assert verdict.passed is False
    joined = " | ".join(verdict.failures)
    assert "phishing_recall" in joined
    assert "false_negative_rate" in joined  # 1 - recall = 0.25 >= 0.05
    assert metrics["phishing_recall"] == 0.75


def test_email_fpr_uses_3class_specificity():
    # Hand-built 3x3:
    #                predicted
    #                Legit  Spam  Phish
    #   true Legit     3     0     1     -> 1 false positive for phish
    #        Spam      0     2     0
    #        Phish     0     0     4     -> 0 false positives, 0 false negatives
    #
    # For phishing class: TP=4, FP=1, FN=0, TN = sum of cm without row/col 2
    #                     = 3 + 0 + 0 + 2 = 5
    # FPR = FP / (FP + TN) = 1 / 6 ≈ 0.1667
    y_true = [0, 0, 0, 0, 1, 1, 2, 2, 2, 2]
    y_pred = [0, 0, 0, 2, 1, 1, 2, 2, 2, 2]
    metrics = compute_metrics(y_true, y_pred, task="email")
    assert abs(metrics["false_positive_rate"] - (1 / 6)) < 1e-6
    assert metrics["false_negative_rate"] == 0.0
    assert metrics["phishing_recall"] == 1.0

    verdict = evaluate_thresholds(metrics)
    assert verdict.passed is False
    assert any("false_positive_rate" in f for f in verdict.failures)
    # And the note in the verdict explains the 3-class definition
    assert "specificity" in verdict.phishing_definition_note
