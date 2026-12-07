"""Reproduce all five supplemental empirical benchmarks reported in the paper:
1. Benchmark 1: Classical Lexical Baselines (TF-IDF + LogisticRegression / LinearSVC)
2. Benchmark 2: GPU Inference Latency & Gradient Saliency Overhead (N=200 / Batch-32)
3. Benchmark 3: Threshold Sensitivity Sweep, ROC-AUC, PR-AUC, 15-Bin ECE, and Brier Score
4. Benchmark 4: End-to-End Hierarchical URL Precedence Override Ablation (N=16,650 & N=60,974)
5. Benchmark 5: URL Length & Path-Structure Confounding Diagnostic (N=217,419)
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Ensure workspace root is on sys.path
WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))

from backend.core.config import (  # noqa: E402
    EMAIL_THRESHOLD,
    KNOWN_SAFE_DOMAINS,
    URL_PHISHING_OVERRIDE_THRESHOLD,
    URL_THRESHOLD,
)
from backend.core.inference import PhishingDetector  # noqa: E402
from src.preprocess.email_parser import extract_urls  # noqa: E402
from src.preprocess.url_normalizer import normalize_url  # noqa: E402


def safe_normalize_url(u: str) -> str:
    """Safely normalize URL, catching ValueError on malformed IPv6 brackets."""
    try:
        return normalize_url(u)
    except ValueError:
        cleaned = u.strip().lower().replace("[", "").replace("]", "")
        try:
            return normalize_url(cleaned)
        except Exception:
            return cleaned


def safe_get_domain(u: str) -> str:
    """Safely extract netloc domain without raising ValueError on malformed brackets."""
    try:
        cand = u if "://" in u else f"http://{u}"
        return urllib.parse.urlsplit(cand).netloc.replace("www.", "")
    except ValueError:
        cleaned = u.replace("[", "").replace("]", "")
        cand = cleaned if "://" in cleaned else f"http://{cleaned}"
        try:
            return urllib.parse.urlsplit(cand).netloc.replace("www.", "")
        except Exception:
            return ""


def safe_has_deep_path(s: str) -> bool:
    """Safely check if URL string has a path beyond '/' or a query string."""
    cand = s if "://" in s else f"http://{s}"
    try:
        sp = urllib.parse.urlsplit(cand)
        return bool(sp.path.strip("/") or sp.query)
    except ValueError:
        cleaned = cand.replace("[", "").replace("]", "")
        try:
            sp = urllib.parse.urlsplit(cleaned)
            return bool(sp.path.strip("/") or sp.query)
        except Exception:
            without_scheme = s.split("://", 1)[-1]
            parts = without_scheme.split("/", 1)
            return len(parts) > 1 and bool(parts[1].strip("/"))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) from predicted probabilities."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return float(ece)


def compute_multiclass_brier(probs: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    """Compute mean squared error between one-hot labels and predicted probability vectors."""
    one_hot = np.eye(num_classes)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def run_benchmark_1_tfidf() -> dict:
    print("\n" + "=" * 70)
    print("BENCHMARK 1: TF-IDF + LINEAR CLASSIFIERS (EMAIL & URL)")
    print("=" * 70)
    results = {}

    print("[1A] Loading email_train.csv and email_test.csv...")
    df_email_train = pd.read_csv(WORKSPACE / "data/processed/email_train.csv").dropna(
        subset=["text", "label"]
    )
    df_email_test = pd.read_csv(WORKSPACE / "data/processed/email_test.csv").dropna(
        subset=["text", "label"]
    )
    y_email_train = df_email_train["label"].astype(int).to_numpy()
    y_email_test = df_email_test["label"].astype(int).to_numpy()

    t0 = time.perf_counter()
    vec_email = TfidfVectorizer(
        max_features=50000, ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode"
    )
    X_email_train = vec_email.fit_transform(df_email_train["text"].astype(str))  # noqa: N806
    X_email_test = vec_email.transform(df_email_test["text"].astype(str))  # noqa: N806
    tfidf_email_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    lr_email = LogisticRegression(max_iter=300, random_state=42, C=1.0)
    lr_email.fit(X_email_train, y_email_train)
    lr_email_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    lr_email_preds = lr_email.predict(X_email_test)
    lr_email_eval_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    svm_email = LinearSVC(random_state=42, C=1.0)
    svm_email.fit(X_email_train, y_email_train)
    svm_email_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    svm_email_preds = svm_email.predict(X_email_test)
    svm_email_eval_time = time.perf_counter() - t0

    def summarize_clf(y_true, y_pred, class_names, train_s, eval_s):
        acc = float(accuracy_score(y_true, y_pred))
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))).tolist()
        per_class = {}
        for idx, cname in enumerate(class_names):
            per_class[cname] = {
                "precision": float(per_p[idx]),
                "recall": float(per_r[idx]),
                "f1": float(per_f1[idx]),
                "support": int(per_sup[idx]),
            }
        return {
            "accuracy": acc,
            "macro_precision": float(macro_p),
            "macro_recall": float(macro_r),
            "macro_f1": float(macro_f1),
            "per_class": per_class,
            "confusion_matrix": cm,
            "fit_time_seconds": float(train_s),
            "eval_time_seconds": float(eval_s),
        }

    email_classes = ["Legitimate", "Spam", "Phishing"]
    results["email"] = {
        "train_samples": int(len(y_email_train)),
        "test_samples": int(len(y_email_test)),
        "tfidf_vectorization_seconds": float(tfidf_email_time),
        "logistic_regression": summarize_clf(
            y_email_test, lr_email_preds, email_classes, lr_email_train_time, lr_email_eval_time
        ),
        "linear_svc": summarize_clf(
            y_email_test, svm_email_preds, email_classes, svm_email_train_time, svm_email_eval_time
        ),
    }
    del df_email_train, df_email_test, X_email_train, X_email_test

    print("[1B] Loading url_train.csv and url_test.csv...")
    df_url_train = pd.read_csv(WORKSPACE / "data/processed/url_train.csv").dropna(
        subset=["url", "label"]
    )
    df_url_test = pd.read_csv(WORKSPACE / "data/processed/url_test.csv").dropna(
        subset=["url", "label"]
    )
    y_url_train = df_url_train["label"].astype(int).to_numpy()
    y_url_test = df_url_test["label"].astype(int).to_numpy()

    t0 = time.perf_counter()
    vec_url = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        token_pattern=r"[a-zA-Z0-9]+",
        sublinear_tf=True,
    )
    X_url_train = vec_url.fit_transform(df_url_train["url"].astype(str))  # noqa: N806
    X_url_test = vec_url.transform(df_url_test["url"].astype(str))  # noqa: N806
    tfidf_url_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    lr_url = LogisticRegression(max_iter=300, random_state=42, C=1.0)
    lr_url.fit(X_url_train, y_url_train)
    lr_url_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    lr_url_preds = lr_url.predict(X_url_test)
    lr_url_eval_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    svm_url = LinearSVC(random_state=42, C=1.0)
    svm_url.fit(X_url_train, y_url_train)
    svm_url_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    svm_url_preds = svm_url.predict(X_url_test)
    svm_url_eval_time = time.perf_counter() - t0

    url_classes = ["Legitimate", "Phishing"]
    results["url"] = {
        "train_samples": int(len(y_url_train)),
        "test_samples": int(len(y_url_test)),
        "tfidf_vectorization_seconds": float(tfidf_url_time),
        "logistic_regression": summarize_clf(
            y_url_test, lr_url_preds, url_classes, lr_url_train_time, lr_url_eval_time
        ),
        "linear_svc": summarize_clf(
            y_url_test, svm_url_preds, url_classes, svm_url_train_time, svm_url_eval_time
        ),
    }
    del df_url_train, df_url_test, X_url_train, X_url_test
    return results


def run_benchmark_2_latency() -> dict:
    print("\n" + "=" * 70)
    print("BENCHMARK 2: INFERENCE LATENCY & SALIENCY OVERHEAD MICRO-BENCHMARK")
    print("=" * 70)

    df_email_test = pd.read_csv(WORKSPACE / "data/processed/email_test.csv", nrows=300).dropna(
        subset=["text", "label"]
    )
    df_url_test = pd.read_csv(WORKSPACE / "data/processed/url_test.csv", nrows=300).dropna(
        subset=["url", "label"]
    )

    sample_emails = df_email_test["text"].astype(str).tolist()[:200]
    sample_urls = df_url_test["url"].astype(str).tolist()[:200]

    email_detector = PhishingDetector(str(WORKSPACE / "models/email-roberta"))
    url_detector = PhishingDetector(str(WORKSPACE / "models/url-roberta"))

    for i in range(10):
        email_detector.predict(sample_emails[i])
        email_detector.explain(sample_emails[i])
        url_detector.predict(sample_urls[i])
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    def stats_ms(times_sec: list[float]) -> dict:
        arr = np.array(times_sec) * 1000.0
        return {
            "n": int(len(arr)),
            "mean_ms": float(np.mean(arr)),
            "std_ms": float(np.std(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "throughput_items_per_sec": float(1000.0 / np.mean(arr)),
        }

    email_pred_times = []
    for text in sample_emails:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        email_detector.predict(text)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        email_pred_times.append(time.perf_counter() - t0)

    email_explain_total_times = []
    email_explain_only_times = []
    for text in sample_emails:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        email_detector.predict(text)
        t1 = time.perf_counter()
        email_detector.explain(text)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        email_explain_only_times.append(t2 - t1)
        email_explain_total_times.append(t2 - t0)

    url_pred_times = []
    for u in sample_urls:
        norm_u = normalize_url(u)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        url_detector.predict(norm_u)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        url_pred_times.append(time.perf_counter() - t0)

    email_batch32_times = []
    url_batch32_times = []
    for i in range(0, 192, 32):
        b_emails = sample_emails[i : i + 32]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        email_detector.predict_batch(b_emails)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        email_batch32_times.append((time.perf_counter() - t0) / 32.0)

        b_urls = [normalize_url(u) for u in sample_urls[i : i + 32]]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        url_detector.predict_batch(b_urls)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        url_batch32_times.append((time.perf_counter() - t0) / 32.0)

    return {
        "device": str(email_detector.device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "single_email_predict": stats_ms(email_pred_times),
        "single_email_saliency_only": stats_ms(email_explain_only_times),
        "single_email_predict_plus_saliency": stats_ms(email_explain_total_times),
        "single_url_predict": stats_ms(url_pred_times),
        "batch32_email_per_item": stats_ms(email_batch32_times),
        "batch32_url_per_item": stats_ms(url_batch32_times),
    }


def get_full_test_probabilities(model_dir: Path, tokenized_test_dir: Path, batch_size: int = 128):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    model.eval()

    ds = load_from_disk(str(tokenized_test_dir))
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    all_probs = []
    all_labels = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(outputs.logits.float(), dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(batch["label"].numpy())
    elapsed = time.perf_counter() - t0
    return np.vstack(all_probs), np.concatenate(all_labels), elapsed


def run_benchmark_3_4_5() -> dict:
    email_probs, email_labels, email_time = get_full_test_probabilities(
        WORKSPACE / "models/email-roberta",
        WORKSPACE / "data/tokenized/email/test",
        batch_size=128,
    )

    email_onehot = np.eye(3)[email_labels]
    email_roc_auc_macro = float(
        roc_auc_score(email_onehot, email_probs, average="macro", multi_class="ovr")
    )
    email_pr_auc_macro = float(average_precision_score(email_onehot, email_probs, average="macro"))
    email_per_class_auc = {}
    for idx, cname in enumerate(["Legitimate", "Spam", "Phishing"]):
        email_per_class_auc[cname] = {
            "roc_auc": float(roc_auc_score(email_onehot[:, idx], email_probs[:, idx])),
            "pr_auc": float(average_precision_score(email_onehot[:, idx], email_probs[:, idx])),
        }

    email_ece = compute_ece(email_probs, email_labels)
    email_brier = compute_multiclass_brier(email_probs, email_labels, 3)

    def eval_email_threshold(probs: np.ndarray, labels: np.ndarray, thresh: float | None):
        if thresh is None:
            preds = np.argmax(probs, axis=1)
        else:
            preds = np.zeros(len(probs), dtype=int)
            phish_mask = probs[:, 2] >= thresh
            spam_mask = (~phish_mask) & (probs[:, 1] >= thresh)
            preds[phish_mask] = 2
            preds[spam_mask] = 1

        acc = float(accuracy_score(labels, preds))
        mp, mr, mf1, _ = precision_recall_fscore_support(
            labels, preds, average="macro", zero_division=0
        )
        pp, pr, pf1, _ = precision_recall_fscore_support(
            labels, preds, labels=[0, 1, 2], zero_division=0
        )
        cm = confusion_matrix(labels, preds, labels=[0, 1, 2])
        legit_to_phish_fpr = float(cm[0, 2] / cm[0].sum())
        nonphish_to_phish_fpr = float((cm[0, 2] + cm[1, 2]) / (cm[0].sum() + cm[1].sum()))
        return {
            "accuracy": acc,
            "macro_precision": float(mp),
            "macro_recall": float(mr),
            "macro_f1": float(mf1),
            "phishing_precision": float(pp[2]),
            "phishing_recall": float(pr[2]),
            "phishing_f1": float(pf1[2]),
            "spam_precision": float(pp[1]),
            "spam_recall": float(pr[1]),
            "spam_f1": float(pf1[1]),
            "legitimate_precision": float(pp[0]),
            "legitimate_recall": float(pr[0]),
            "legitimate_f1": float(pf1[0]),
            "legit_as_phishing_fpr": legit_to_phish_fpr,
            "nonphish_as_phishing_fpr": nonphish_to_phish_fpr,
            "confusion_matrix": cm.tolist(),
        }

    email_threshold_sweep = {
        "argmax": eval_email_threshold(email_probs, email_labels, None),
        "threshold_0.50": eval_email_threshold(email_probs, email_labels, 0.50),
        "threshold_0.70_prod": eval_email_threshold(email_probs, email_labels, EMAIL_THRESHOLD),
        "threshold_0.80": eval_email_threshold(email_probs, email_labels, 0.80),
        "threshold_0.90": eval_email_threshold(email_probs, email_labels, 0.90),
    }

    url_probs, url_labels, url_time = get_full_test_probabilities(
        WORKSPACE / "models/url-roberta",
        WORKSPACE / "data/tokenized/url/test",
        batch_size=256,
    )

    url_roc_auc = float(roc_auc_score(url_labels, url_probs[:, 1]))
    url_pr_auc_phish = float(average_precision_score(url_labels, url_probs[:, 1]))
    url_pr_auc_legit = float(average_precision_score(1 - url_labels, url_probs[:, 0]))
    url_ece = compute_ece(url_probs, url_labels)
    url_brier = compute_multiclass_brier(url_probs, url_labels, 2)

    def eval_url_threshold(probs: np.ndarray, labels: np.ndarray, thresh: float):
        preds = (probs[:, 1] >= thresh).astype(int)
        acc = float(accuracy_score(labels, preds))
        mp, mr, mf1, _ = precision_recall_fscore_support(
            labels, preds, average="macro", zero_division=0
        )
        pp, pr, pf1, _ = precision_recall_fscore_support(
            labels, preds, labels=[0, 1], zero_division=0
        )
        cm = confusion_matrix(labels, preds, labels=[0, 1])
        fpr = float(cm[0, 1] / cm[0].sum())
        fnr = float(cm[1, 0] / cm[1].sum())
        return {
            "accuracy": acc,
            "macro_precision": float(mp),
            "macro_recall": float(mr),
            "macro_f1": float(mf1),
            "legitimate_precision": float(pp[0]),
            "legitimate_recall": float(pr[0]),
            "legitimate_f1": float(pf1[0]),
            "phishing_precision": float(pp[1]),
            "phishing_recall": float(pr[1]),
            "phishing_f1": float(pf1[1]),
            "fpr": fpr,
            "fnr": fnr,
            "confusion_matrix": cm.tolist(),
        }

    url_threshold_sweep = {
        "argmax_0.50": eval_url_threshold(url_probs, url_labels, 0.50),
        "threshold_0.70": eval_url_threshold(url_probs, url_labels, 0.70),
        "threshold_0.80_override": eval_url_threshold(
            url_probs, url_labels, URL_PHISHING_OVERRIDE_THRESHOLD
        ),
        "threshold_0.85_prod": eval_url_threshold(url_probs, url_labels, URL_THRESHOLD),
        "threshold_0.90": eval_url_threshold(url_probs, url_labels, 0.90),
    }

    df_url_test = pd.read_csv(WORKSPACE / "data/processed/url_test.csv").dropna(
        subset=["url", "label"]
    )
    url_strings = df_url_test["url"].astype(str).tolist()
    url_lengths = np.array([len(s) for s in url_strings])
    has_deep_path = np.array([safe_has_deep_path(s) for s in url_strings])
    url_preds_50 = (url_probs[:, 1] >= 0.50).astype(int)
    url_preds_85 = (url_probs[:, 1] >= URL_THRESHOLD).astype(int)

    length_bins = [
        ("<=20 chars", url_lengths <= 20),
        ("21-35 chars", (url_lengths >= 21) & (url_lengths <= 35)),
        ("36-60 chars", (url_lengths >= 36) & (url_lengths <= 60)),
        (">60 chars", url_lengths > 60),
    ]
    url_confounding = {"by_length": {}, "by_structure": {}}
    for bname, mask in length_bins:
        sub_y = url_labels[mask]
        sub_p50 = url_preds_50[mask]
        sub_p85 = url_preds_85[mask]
        cm50 = confusion_matrix(sub_y, sub_p50, labels=[0, 1])
        cm85 = confusion_matrix(sub_y, sub_p85, labels=[0, 1])
        url_confounding["by_length"][bname] = {
            "total": int(mask.sum()),
            "legit_count": int((sub_y == 0).sum()),
            "phish_count": int((sub_y == 1).sum()),
            "phish_prevalence": float(np.mean(sub_y == 1)),
            "accuracy_at_0.50": float(accuracy_score(sub_y, sub_p50)),
            "fpr_at_0.50": float(cm50[0, 1] / cm50[0].sum()) if cm50[0].sum() > 0 else 0.0,
            "fnr_at_0.50": float(cm50[1, 0] / cm50[1].sum()) if cm50[1].sum() > 0 else 0.0,
            "fpr_at_0.85": float(cm85[0, 1] / cm85[0].sum()) if cm85[0].sum() > 0 else 0.0,
            "fnr_at_0.85": float(cm85[1, 0] / cm85[1].sum()) if cm85[1].sum() > 0 else 0.0,
        }

    for sname, mask in [("root_domain_only", ~has_deep_path), ("has_path_or_query", has_deep_path)]:
        sub_y = url_labels[mask]
        sub_p50 = url_preds_50[mask]
        sub_p85 = url_preds_85[mask]
        cm50 = confusion_matrix(sub_y, sub_p50, labels=[0, 1])
        cm85 = confusion_matrix(sub_y, sub_p85, labels=[0, 1])
        url_confounding["by_structure"][sname] = {
            "total": int(mask.sum()),
            "legit_count": int((sub_y == 0).sum()),
            "phish_count": int((sub_y == 1).sum()),
            "phish_prevalence": float(np.mean(sub_y == 1)),
            "accuracy_at_0.50": float(accuracy_score(sub_y, sub_p50)),
            "fpr_at_0.50": float(cm50[0, 1] / cm50[0].sum()) if cm50[0].sum() > 0 else 0.0,
            "fnr_at_0.50": float(cm50[1, 0] / cm50[1].sum()) if cm50[1].sum() > 0 else 0.0,
            "fpr_at_0.85": float(cm85[0, 1] / cm85[0].sum()) if cm85[0].sum() > 0 else 0.0,
            "fnr_at_0.85": float(cm85[1, 0] / cm85[1].sum()) if cm85[1].sum() > 0 else 0.0,
        }

    df_email_test = pd.read_csv(WORKSPACE / "data/processed/email_test.csv").dropna(
        subset=["text", "label"]
    )
    email_texts = df_email_test["text"].astype(str).tolist()

    extracted_per_email: list[list[str]] = []
    unique_urls_to_score: set[str] = set()
    emails_with_urls_indices = []

    for idx, text in enumerate(email_texts):
        urls = extract_urls(text)
        norm_urls = [safe_normalize_url(u) for u in urls if u.strip()]
        extracted_per_email.append(norm_urls)
        if norm_urls:
            emails_with_urls_indices.append(idx)
            for nu in norm_urls:
                domain = safe_get_domain(nu)
                if domain not in KNOWN_SAFE_DOMAINS:
                    unique_urls_to_score.add(nu)

    unique_url_list = sorted(unique_urls_to_score)
    url_score_map: dict[str, float] = {}
    if unique_url_list:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        url_tok = AutoTokenizer.from_pretrained(str(WORKSPACE / "models/url-roberta"))
        url_mod = AutoModelForSequenceClassification.from_pretrained(
            str(WORKSPACE / "models/url-roberta")
        ).to(device)
        url_mod.eval()
        bsize = 256
        with torch.no_grad():
            for i in range(0, len(unique_url_list), bsize):
                batch_u = unique_url_list[i : i + bsize]
                enc = url_tok(
                    batch_u,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                ).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = url_mod(**enc)
                    p_phish = torch.softmax(out.logits.float(), dim=-1)[:, 1].cpu().numpy()
                for u_str, p_val in zip(batch_u, p_phish):
                    url_score_map[u_str] = float(p_val)

    url_subset_mask = np.zeros(len(email_labels), dtype=bool)
    url_subset_mask[emails_with_urls_indices] = True

    max_url_phish_prob = np.zeros(len(email_labels), dtype=float)
    allowlist_hit_count = 0
    for idx, norm_urls in enumerate(extracted_per_email):
        if not norm_urls:
            continue
        probs_here = []
        for nu in norm_urls:
            domain = safe_get_domain(nu)
            if domain in KNOWN_SAFE_DOMAINS:
                allowlist_hit_count += 1
                probs_here.append(0.01)
            else:
                probs_here.append(url_score_map.get(nu, 0.0))
        max_url_phish_prob[idx] = max(probs_here) if probs_here else 0.0

    email_base_preds = np.argmax(email_probs, axis=1)

    def eval_ablation(preds_arr: np.ndarray, labels_arr: np.ndarray) -> dict:
        acc = float(accuracy_score(labels_arr, preds_arr))
        mp, mr, mf1, _ = precision_recall_fscore_support(
            labels_arr, preds_arr, average="macro", zero_division=0
        )
        pp, pr, pf1, psup = precision_recall_fscore_support(
            labels_arr, preds_arr, labels=[0, 1, 2], zero_division=0
        )
        cm = confusion_matrix(labels_arr, preds_arr, labels=[0, 1, 2])
        return {
            "accuracy": acc,
            "macro_precision": float(mp),
            "macro_recall": float(mr),
            "macro_f1": float(mf1),
            "legitimate": {
                "p": float(pp[0]),
                "r": float(pr[0]),
                "f1": float(pf1[0]),
                "support": int(psup[0]),
            },
            "spam": {
                "p": float(pp[1]),
                "r": float(pr[1]),
                "f1": float(pf1[1]),
                "support": int(psup[1]),
            },
            "phishing": {
                "p": float(pp[2]),
                "r": float(pr[2]),
                "f1": float(pf1[2]),
                "support": int(psup[2]),
            },
            "confusion_matrix": cm.tolist(),
        }

    ablation_results = {
        "total_test_emails": int(len(email_labels)),
        "emails_with_urls_count": int(url_subset_mask.sum()),
        "emails_with_urls_pct": float(100.0 * url_subset_mask.mean()),
        "emails_with_urls_by_class": {
            "Legitimate": int((email_labels[url_subset_mask] == 0).sum()),
            "Spam": int((email_labels[url_subset_mask] == 1).sum()),
            "Phishing": int((email_labels[url_subset_mask] == 2).sum()),
        },
        "unique_extracted_urls": int(len(unique_url_list)),
        "allowlist_hits": int(allowlist_hit_count),
        "subset_with_urls": {
            "email_only": eval_ablation(
                email_base_preds[url_subset_mask], email_labels[url_subset_mask]
            ),
        },
        "full_test_set": {
            "email_only": eval_ablation(email_base_preds, email_labels),
        },
    }

    for ov_thresh in [0.50, 0.70, 0.80, 0.85, 0.90, 0.95]:
        combined_preds = email_base_preds.copy()
        override_mask = url_subset_mask & (max_url_phish_prob >= ov_thresh)
        combined_preds[override_mask] = 2
        key = f"override_{ov_thresh:.2f}"
        ablation_results["subset_with_urls"][key] = eval_ablation(
            combined_preds[url_subset_mask], email_labels[url_subset_mask]
        )
        ablation_results["subset_with_urls"][key]["num_overridden_from_non_phish"] = int(
            (override_mask & (email_base_preds != 2)).sum()
        )
        ablation_results["full_test_set"][key] = eval_ablation(combined_preds, email_labels)

    return {
        "email_prob_metrics": {
            "test_samples": int(len(email_labels)),
            "eval_seconds": float(email_time),
            "roc_auc_macro_ovr": email_roc_auc_macro,
            "pr_auc_macro": email_pr_auc_macro,
            "per_class_auc": email_per_class_auc,
            "ece_15_bins": email_ece,
            "multiclass_brier": email_brier,
            "threshold_sweep": email_threshold_sweep,
        },
        "url_prob_metrics": {
            "test_samples": int(len(url_labels)),
            "eval_seconds": float(url_time),
            "roc_auc": url_roc_auc,
            "pr_auc_phishing": url_pr_auc_phish,
            "pr_auc_legitimate": url_pr_auc_legit,
            "ece_15_bins": url_ece,
            "brier_score": url_brier,
            "threshold_sweep": url_threshold_sweep,
        },
        "url_confounding_diagnostic": url_confounding,
        "aggregator_ablation": ablation_results,
    }


def main():
    out_json = WORKSPACE / "paper_workspace/reviewer_benchmarks.json"
    all_out = {}
    if out_json.exists():
        try:
            with open(out_json, encoding="utf-8") as f:
                all_out = json.load(f)
        except Exception:
            all_out = {}

    if "benchmark_1_tfidf" not in all_out:
        all_out["benchmark_1_tfidf"] = run_benchmark_1_tfidf()
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2)

    if "benchmark_2_latency" not in all_out:
        all_out["benchmark_2_latency"] = run_benchmark_2_latency()
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2)

    b345 = run_benchmark_3_4_5()
    all_out.update(b345)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSaved complete benchmark results to {out_json}")


if __name__ == "__main__":
    main()
