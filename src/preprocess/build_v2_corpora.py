"""Build the corrected (v2) email and URL corpora and their train/validation/test splits.

v1 (clean_and_map.py + dataset_builder.py) is left untouched so the published v1 results stay
reproducible. v2 fixes the data problems found in the manuscript audit:

Email
  * Explicit per-source label rules replace the filename heuristic that remapped class 1 to
    Phishing for any file whose name contained "phishing":
      - JinqiangDing_seven-phishing-email-datasets: its dataset_name column lists only spam
        corpora (SpamAssassin, CEAS-08, Enron, Ling, TREC-05/06/07), so 1 -> Spam.
      - deevyanshu_phishing_detection: labels are inverted (0 = spam, 1 = ham), so 1 -> Legitimate,
        0 -> Spam.
      - Nazario, Nazario_5, Nigerian_Fraud, Nigerian_5: curated phishing / fraud archives, 1 -> Phishing.
  * Excluded sources: NatalieBob (its "Phishing Email" class is generic spam), luongnv89 (text is a
    chatbot prompt wrapper), shivahoody007 (URLs, not emails), Teddyha (no usable label column).
  * Texts that still receive different labels from different sources are dropped entirely.
URL
  * URLhaus rows are labelled malicious (v1 read its url_status column as the label and dropped them).
  * Every URL is converted with canonical_model_input() (no scheme, no leading www., no trailing
    slash) before deduplication; the inference service applies the same function.
  * URLs with conflicting labels across sources are dropped.
  * Splits are host-disjoint: every hostname is assigned to exactly one split.

Outputs: data/processed_v2/{email,url}_{cleaned,train,validation,test}.csv (columns text|url, label,
source) and data/processed_v2/provenance.json.

Usage:
    python3 -m src.preprocess.build_v2_corpora
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocess.clean_and_map import _get_columns, is_url_file, load_csv_safely
from src.preprocess.url_normalizer import canonical_model_input

RAW = Path("data/raw")
OUT = Path("data/processed_v2")
SEED = 42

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
# Per-source overrides applied to the *raw* label string (after lower/strip).
EMAIL_SOURCE_RULES: dict[str, dict[str, int]] = {
    "JinqiangDing_seven-phishing-email-datasets": {"0": 0, "0.0": 0, "1": 1, "1.0": 1},
    "deevyanshu_phishing_detection": {"1": 0, "1.0": 0, "0": 1, "0.0": 1},
}
PHISHING_ARCHIVES = {"Nazario", "Nazario_5", "Nigerian_Fraud", "Nigerian_5"}
EMAIL_EXCLUDED = {
    "NatalieBob_phishing-email-dataset": "'Phishing Email' class is generic spam",
    "luongnv89_phishing-email": "text is a chatbot prompt wrapper, not an email",
    "shivahoody007_Phishing_Link_Pattern_Dataset": "contains URLs, not emails",
    "Teddyha_phishing_benign_email_dataset": "no usable label column",
}

URL_LABEL_MAP = {
    "legitimate": 0,
    "benign": 0,
    "0": 0,
    "0.0": 0,
    "phishing": 1,
    "malware": 1,
    "defacement": 1,
    "spam": 1,
    "1": 1,
    "1.0": 1,
    "2": 1,
    "3": 1,
    "4": 1,
    "yes": 1,
    "valid": 1,
}


def _raw_csvs() -> list[Path]:
    return sorted(
        f
        for f in RAW.rglob("*.csv")
        if "iscx-url-2016" not in str(f).lower()
        and "it4lia_phishingemailcurateddatasets_cleaned.csv" not in f.name.lower()
    )


def _text_and_label(df: pd.DataFrame) -> tuple[pd.Series, pd.Series] | None:
    text_col, label_col = _get_columns(df)
    if not text_col or label_col is None:
        return None
    text, label = df[text_col], df[label_col]
    text = text.iloc[:, 0] if isinstance(text, pd.DataFrame) else text
    label = label.iloc[:, 0] if isinstance(label, pd.DataFrame) else label
    return text, label


def _resolve_conflicts(df: pd.DataFrame, key: str) -> tuple[pd.DataFrame, int]:
    """Drop every row whose key carries more than one distinct label; keep one row per key."""
    n_labels = df.groupby(key)["label"].nunique()
    conflicted = set(n_labels[n_labels > 1].index)
    clean = df[~df[key].isin(conflicted)].drop_duplicates(subset=[key])
    return clean, len(conflicted)


def build_email(prov: dict) -> None:
    frames: list[pd.DataFrame] = []
    per_source: dict[str, dict[str, Any]] = {}
    for path in _raw_csvs():
        if is_url_file(path):
            continue
        name = path.stem
        if name in EMAIL_EXCLUDED:
            per_source[name] = {"excluded": EMAIL_EXCLUDED[name]}
            continue
        df = load_csv_safely(path)
        if len(df.columns) == 1:
            text, raw = df.iloc[:, 0], pd.Series("phishing", index=df.index)
        else:
            pair = _text_and_label(df)
            if pair is None:
                per_source[name] = {"excluded": "no text/label column"}
                continue
            text, raw = pair
        raw = raw.astype(str).str.lower().str.strip()
        rules = EMAIL_SOURCE_RULES.get(name, EMAIL_LABEL_MAP)
        label = raw.map(rules)
        if name in PHISHING_ARCHIVES:
            label = label.replace({1: 2})
        d = pd.DataFrame({"text": text.astype(str).str.lower(), "label": label, "source": name})
        d = d.dropna(subset=["label"])
        d = d[d["text"].str.strip().ne("") & d["text"].ne("nan")]
        d["label"] = d["label"].astype(int)
        d = d.drop_duplicates(subset=["text", "label"])
        per_source[name] = {
            str(k): int(v) for k, v in d["label"].value_counts().sort_index().items()
        }
        frames.append(d)

    allrows = pd.concat(frames, ignore_index=True)
    clean, n_conflicts = _resolve_conflicts(allrows, "text")
    clean = clean.sample(frac=1, random_state=SEED).reset_index(drop=True)

    train, temp = train_test_split(
        clean, test_size=0.30, stratify=clean["label"], random_state=SEED
    )
    val, test = train_test_split(temp, test_size=0.50, stratify=temp["label"], random_state=SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUT / "email_cleaned.csv", index=False)
    for split, frame in (("train", train), ("validation", val), ("test", test)):
        frame.to_csv(OUT / f"email_{split}.csv", index=False)

    prov["email"] = {
        "per_source_label_counts_after_mapping": per_source,
        "rows_before_dedup": int(len(allrows)),
        "texts_dropped_for_conflicting_labels": n_conflicts,
        "cleaned_rows": int(len(clean)),
        "cleaned_class_counts": {
            str(k): int(v) for k, v in clean["label"].value_counts().sort_index().items()
        },
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
        "split_class_counts": {
            s: {str(k): int(v) for k, v in f["label"].value_counts().sort_index().items()}
            for s, f in (("train", train), ("validation", val), ("test", test))
        },
    }


def _host(canonical: str) -> str:
    return canonical.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0].split(":", 1)[0]


def _host_bucket(host: str) -> str:
    h = int(hashlib.md5(host.encode("utf-8")).hexdigest(), 16) % 100
    return "train" if h < 70 else ("validation" if h < 85 else "test")


def build_url(prov: dict) -> None:
    frames: list[pd.DataFrame] = []
    per_source: dict[str, dict[str, Any]] = {}
    for path in _raw_csvs():
        if not is_url_file(path):
            continue
        name = path.stem
        df = load_csv_safely(path)
        lname = path.name.lower()
        if "majestic" in lname:
            urls, label = df["Domain"], pd.Series(0, index=df.index)
        elif "tranco" in lname or "top-1m" in lname:
            urls, label = df.iloc[:, 1], pd.Series(0, index=df.index)
        elif "urlhaus" in lname:
            urls, label = (
                df["url"],
                pd.Series(1, index=df.index),
            )  # every URLhaus entry is a malware URL
        elif len(df.columns) == 1:
            urls, label = df.iloc[:, 0], pd.Series(1, index=df.index)
        else:
            pair = _text_and_label(df)
            if pair is None:
                per_source[name] = {"excluded": "no url/label column"}
                continue
            urls, raw = pair
            label = raw.astype(str).str.lower().str.strip().map(URL_LABEL_MAP)
        d = pd.DataFrame(
            {"url": urls.astype(str).map(canonical_model_input), "label": label, "source": name}
        )
        d = d.dropna(subset=["label"])
        d = d[d["url"].str.len().gt(0) & d["url"].ne("nan")]
        d["label"] = d["label"].astype(int)
        d = d.drop_duplicates(subset=["url", "label"])
        per_source[name] = {
            str(k): int(v) for k, v in d["label"].value_counts().sort_index().items()
        }
        frames.append(d)

    allrows = pd.concat(frames, ignore_index=True)
    clean, n_conflicts = _resolve_conflicts(allrows, "url")
    counts = clean["label"].value_counts()
    minority = int(counts.min())
    balanced = (
        pd.concat([g.sample(n=minority, random_state=SEED) for _, g in clean.groupby("label")])
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )

    balanced["split"] = balanced["url"].map(lambda u: _host_bucket(_host(u)))
    OUT.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUT / "url_cleaned_unbalanced.csv", index=False)
    balanced.drop(columns="split").to_csv(OUT / "url_cleaned.csv", index=False)
    sizes, class_counts = {}, {}
    for split in ("train", "validation", "test"):
        frame = balanced[balanced["split"] == split].drop(columns="split")
        frame.to_csv(OUT / f"url_{split}.csv", index=False)
        sizes[split] = len(frame)
        class_counts[split] = {
            str(k): int(v) for k, v in frame["label"].value_counts().sort_index().items()
        }

    hosts = {
        s: set(balanced.loc[balanced["split"] == s, "url"].map(_host))
        for s in ("train", "validation", "test")
    }
    prov["url"] = {
        "per_source_label_counts_after_mapping": per_source,
        "rows_before_dedup": int(len(allrows)),
        "urls_dropped_for_conflicting_labels": n_conflicts,
        "unbalanced_rows": int(len(clean)),
        "unbalanced_class_counts": {str(k): int(v) for k, v in counts.sort_index().items()},
        "balanced_rows": int(len(balanced)),
        "split_sizes": sizes,
        "split_class_counts": class_counts,
        "host_overlap_train_test": len(hosts["train"] & hosts["test"]),
        "host_overlap_train_validation": len(hosts["train"] & hosts["validation"]),
    }


def main() -> None:
    prov: dict = {}
    build_email(prov)
    build_url(prov)
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
