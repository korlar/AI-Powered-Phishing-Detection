"""Quantify cross-source label conflicts in the merged email corpus.

clean_and_map.py maps each raw file's labels independently (including the filename
rule that remaps class 1 to Phishing for files whose name contains "phishing",
"nazario", "fraud" or "nigerian") and then keeps the first copy of any duplicated
text. When two sources contain the same email with different labels, the surviving
label depends only on file order. This script reports how often that happens, which
source pairs disagree, and what the surviving labels in email_cleaned.csv are.

It also aggregates the Email-RoBERTa test errors per source group from
paper_workspace/supplementary_eval.json (run scripts/supplementary_eval.py first).

Usage:
    python3 scripts/email_label_conflicts.py
Writes paper_workspace/email_label_conflicts.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocess.clean_and_map import _get_columns, is_url_file, load_csv_safely  # noqa: E402

LABEL_MAP = {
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
LEGACY_SPAM = ["TREC_05", "TREC_06", "TREC_07", "CEAS_08", "SpamAssasin", "Enron", "Ling"]
HF_SPAM = [
    "pleasenotagain_sanct-classify-emailspam-dataset",
    "Gunjand07_email-spam-dataset",
    "SetFit_enron_spam",
    "SchoolP_Email_Spam_Dataset",
]


def find_conflicts() -> dict[str, dict[str, set]]:
    """Return {text: {source: {labels}}} for texts whose labels disagree across sources."""
    files = [
        f
        for f in Path("data/raw").rglob("*.csv")
        if "iscx-url-2016" not in str(f).lower()
        and "it4lia_phishingemailcurateddatasets_cleaned.csv" not in f.name.lower()
        and not is_url_file(f)
    ]
    labels_by_source: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for path in files:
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
                "label": label.astype(str).str.lower().str.strip().map(LABEL_MAP),
            }
        )
        if any(k in path.name.lower() for k in ["nazario", "phishing", "fraud", "nigerian"]):
            d["label"] = d["label"].replace({1: 2})
        d = d.dropna().drop_duplicates()
        for t, lab in zip(d["text"], d["label"].astype(int)):
            labels_by_source[t][path.stem].add(int(lab))

    return {
        t: srcs
        for t, srcs in labels_by_source.items()
        if len({lab for labs in srcs.values() for lab in labs}) > 1
    }


def main() -> None:
    conflict = find_conflicts()
    pair_counts: Counter = Counter()
    for srcs in conflict.values():
        said_spam = sorted(s for s, labs in srcs.items() if 1 in labs)
        said_phish = sorted(s for s, labs in srcs.items() if 2 in labs)
        for a in said_spam:
            for b in said_phish:
                pair_counts[f"{a} says Spam / {b} says Phishing"] += 1

    cleaned = pd.read_csv(ROOT / "data/processed/email_cleaned.csv")
    in_conflict = cleaned["text"].astype(str).isin(conflict.keys())
    surviving = cleaned[in_conflict]["label"].value_counts().sort_index()

    result = {
        "texts_with_conflicting_labels": len(conflict),
        "conflicting_texts_in_cleaned_corpus": int(in_conflict.sum()),
        "surviving_label_of_conflicting_texts": {str(k): int(v) for k, v in surviving.items()},
        "cleaned_class_counts": {
            str(k): int(v) for k, v in cleaned["label"].value_counts().sort_index().items()
        },
        "share_of_phishing_class_that_another_source_labels_spam": float(
            ((cleaned["label"] == 2) & in_conflict).sum() / (cleaned["label"] == 2).sum()
        ),
        "top_disagreeing_source_pairs": dict(pair_counts.most_common(15)),
    }

    supp = ROOT / "paper_workspace" / "supplementary_eval.json"
    if supp.exists():
        per = json.loads(supp.read_text())["email_per_source"]["per_source"]
        total_spam_to_phish = sum(v["confusion_matrix"][1][2] for v in per.values())

        def group(names: list[str]) -> dict:
            cms = [per[n]["confusion_matrix"] for n in names if n in per]
            spam_n = sum(sum(cm[1]) for cm in cms)
            return {
                "sources": names,
                "test_spam": spam_n,
                "spam_correct": sum(cm[1][1] for cm in cms),
                "spam_to_phishing": sum(cm[1][2] for cm in cms),
                "spam_recall": sum(cm[1][1] for cm in cms) / spam_n if spam_n else None,
                "legit_n": sum(sum(cm[0]) for cm in cms),
                "legit_correct": sum(cm[0][0] for cm in cms),
            }

        legacy, hf = group(LEGACY_SPAM), group(HF_SPAM)
        result["test_error_attribution"] = {
            "total_spam_to_phishing_errors": total_spam_to_phish,
            "legacy_spam_corpora": legacy,
            "huggingface_spam_corpora": hf,
            "share_of_spam_to_phishing_errors_from_legacy_corpora": legacy["spam_to_phishing"]
            / total_spam_to_phish,
        }
    out = ROOT / "paper_workspace" / "email_label_conflicts.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
