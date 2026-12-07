"""Supplementary validity analyses requested during manuscript review.

1. URL-RoBERTa on test URLs whose hostname never appears in the training split
   ("unseen hosts") versus test URLs whose hostname does ("seen hosts").
2. Email-RoBERTa per-source breakdown: every test email is traced back to the raw
   dataset that contributed it (the first file in ingestion order, because
   clean_and_map.py keeps the first copy of a duplicated text).
3. Cross-source label conflicts: identical email texts that different raw datasets
   label differently (preprocessing silently keeps the first label).

Inference reuses the FP16 loop from scripts/reproduce_benchmarks.py on the same
pre-tokenized test splits, and checks that the resulting confusion matrices
reproduce reviewer_benchmarks.json before reporting anything.

Usage:
    python3 scripts/supplementary_eval.py
Writes paper_workspace/supplementary_eval.json.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from reproduce_benchmarks import get_full_test_probabilities  # noqa: E402
from url_host_overlap import host  # noqa: E402

from src.preprocess.clean_and_map import _get_columns, is_url_file, load_csv_safely  # noqa: E402

BENCH = ROOT / "paper_workspace" / "reviewer_benchmarks.json"
OUT = ROOT / "paper_workspace" / "supplementary_eval.json"

EMAIL_LABEL_MAP = {
    "legitimate": 0,
    "safe": 0,
    "ham": 0,
    "benign": 0,
    "0": 0,
    "0.0": 0,
    "spam": 1,
    "1": 1,
    "1.0": 1,
    "phishing": 2,
    "malware": 2,
    "2": 2,
    "2.0": 2,
}


def binary_metrics(y: np.ndarray, p_phish: np.ndarray, thr: float) -> dict:
    pred = (p_phish >= thr).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    _, _, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {
        "n": int(len(y)),
        "accuracy": float((tp + tn) / len(y)),
        "macro_f1": float(f1.mean()),
        "phishing_precision": float(tp / (tp + fp)) if tp + fp else None,
        "phishing_recall": float(tp / (tp + fn)) if tp + fn else None,
        "fpr": float(fp / (fp + tn)) if fp + tn else None,
        "confusion_matrix": cm.tolist(),
    }


def url_unseen_host_eval(bench: dict) -> dict:
    probs, labels, _ = get_full_test_probabilities(
        ROOT / "models/url-roberta", ROOT / "data/tokenized/url/test"
    )
    expected = bench["url_prob_metrics"]["threshold_sweep"]["argmax_0.50"]["confusion_matrix"]
    got = confusion_matrix(labels, (probs[:, 1] >= 0.5).astype(int)).tolist()
    assert got == expected, f"URL predictions do not reproduce the benchmark: {got} vs {expected}"

    train_hosts = set(pd.read_csv(ROOT / "data/processed/url_train.csv")["url"].map(host))
    test_urls = load_from_disk(str(ROOT / "data/tokenized/url/test")).with_format(None)["url"]
    seen = np.array([host(u) in train_hosts for u in test_urls])

    out = {"reproduces_benchmark_confusion_matrix": True}
    for name, mask in (("all", np.ones_like(seen)), ("seen_host", seen), ("unseen_host", ~seen)):
        out[name] = {
            f"threshold_{t}": binary_metrics(labels[mask], probs[mask, 1], t) for t in (0.5, 0.85)
        }
        out[name]["class_counts"] = {
            "legitimate": int((labels[mask] == 0).sum()),
            "malicious": int((labels[mask] == 1).sum()),
        }
    return out


def build_source_index() -> tuple[dict[str, str], dict]:
    """Replicate prepare_email_data() ingestion order and record, for each cleaned text,
    the first contributing source plus any label disagreement across sources."""
    all_csvs = list(Path("data/raw").rglob("*.csv"))
    all_csvs = [
        f
        for f in all_csvs
        if "iscx-url-2016" not in str(f).lower()
        and "it4lia_phishingemailcurateddatasets_cleaned.csv" not in f.name.lower()
    ]
    email_files = [f for f in all_csvs if not is_url_file(f)]

    first_source: dict[str, str] = {}
    labels_seen: dict[str, set] = defaultdict(set)
    sources_seen: dict[str, set] = defaultdict(set)
    for path in email_files:
        df = load_csv_safely(path)
        if len(df.columns) == 1:
            text, label = df.iloc[:, 0], pd.Series(2, index=df.index)
        else:
            tcol, lcol = _get_columns(df)
            if not tcol:
                continue
            text, label = df[tcol], df[lcol]
            text = text.iloc[:, 0] if isinstance(text, pd.DataFrame) else text
            label = label.iloc[:, 0] if isinstance(label, pd.DataFrame) else label
        d = pd.DataFrame(
            {
                "text": text.astype(str).str.lower(),
                "label": label.astype(str).str.lower().str.strip().map(EMAIL_LABEL_MAP),
            }
        )
        if any(k in path.name.lower() for k in ["nazario", "phishing", "fraud", "nigerian"]):
            d["label"] = d["label"].replace({1: 2})
        d = d.dropna().drop_duplicates()
        name = path.stem
        for t, lab in zip(d["text"], d["label"].astype(int)):
            first_source.setdefault(t, name)
            labels_seen[t].add(int(lab))
            sources_seen[t].add(name)

    conflicts = [t for t, s in labels_seen.items() if len(s) > 1]
    multi_source = sum(1 for s in sources_seen.values() if len(s) > 1)
    stats = {
        "unique_texts": len(labels_seen),
        "texts_in_multiple_sources": multi_source,
        "texts_with_conflicting_labels": len(conflicts),
        "conflict_label_pairs": {
            str(sorted(k)): v
            for k, v in pd.Series([tuple(sorted(labels_seen[t])) for t in conflicts])
            .value_counts()
            .items()
        },
    }
    return first_source, stats, set(conflicts)


def email_per_source(bench: dict) -> dict:
    probs, labels, _ = get_full_test_probabilities(
        ROOT / "models/email-roberta", ROOT / "data/tokenized/email/test"
    )
    pred = probs.argmax(1)
    expected = bench["email_prob_metrics"]["threshold_sweep"]["argmax"]["confusion_matrix"]
    got = confusion_matrix(labels, pred, labels=[0, 1, 2]).tolist()
    assert got == expected, f"Email predictions do not reproduce the benchmark: {got} vs {expected}"

    texts = load_from_disk(str(ROOT / "data/tokenized/email/test")).with_format(None)["text"]
    first_source, conflict_stats, conflict_texts = build_source_index()
    src = np.array([first_source.get(t, "UNMATCHED") for t in texts])
    in_conflict = np.array([t in conflict_texts for t in texts])

    per_source = {}
    for s in sorted(set(src)):
        m = src == s
        y, p = labels[m], pred[m]
        per_source[s] = {
            "n": int(m.sum()),
            "class_counts": {
                c: int((y == i).sum()) for i, c in enumerate(["legitimate", "spam", "phishing"])
            },
            "accuracy": float((y == p).mean()),
            "confusion_matrix": confusion_matrix(y, p, labels=[0, 1, 2]).tolist(),
        }
    conflict_acc = (
        float((labels[in_conflict] == pred[in_conflict]).mean()) if in_conflict.any() else None
    )
    return {
        "reproduces_benchmark_confusion_matrix": True,
        "unmatched_test_emails": int((src == "UNMATCHED").sum()),
        "per_source": per_source,
        "corpus_label_conflicts": conflict_stats,
        "test_emails_with_conflicting_source_labels": int(in_conflict.sum()),
        "accuracy_on_conflicting_test_emails": conflict_acc,
    }


def main() -> None:
    bench = json.loads(BENCH.read_text())
    result = {
        "url_unseen_host": url_unseen_host_eval(bench),
        "email_per_source": email_per_source(bench),
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {k: {kk: vv for kk, vv in v.items() if kk != "per_source"} for k, v in result.items()},
            indent=1,
        )[:4000]
    )


if __name__ == "__main__":
    main()
