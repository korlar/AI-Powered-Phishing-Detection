"""Training data for the retrained v3 email model: v3 plus modern legitimate email.

Why: in tests through the app, v3 called many modern legitimate emails phishing, because its
recent emails were nearly all phishing. No email here is AI-generated.

Added Legitimate sources (data/modern_email_sources/):
  system_templates  real system messages from open-source software, blanks filled with invented
                    details (build_system_emails.py): NOT emails that people received
  markup_gmail      newsletters in The Markup's test inbox, 2019-2020, not marked spam by Gmail
  apache_lists      Apache public mailing lists, 2019-2026

Rules: phishing and spam training rows are those of v3. Legitimate stays at 24,500: up to
MODERN_CAP of the new emails replace old ones, removed at the same rate from every old source.
Whole systems, senders and mailing lists are held out for validation and test. The v3
validation and test rows are unchanged, with the held-out modern emails kept in separate files
("modern") and appended to validation only. PhishPLENS is never read here.

Output: data/processed_v3r/{email_train,email_validation,email_test,modern_test}.csv, provenance.json
"""

from __future__ import annotations

import json
import re
from email.header import decode_header, make_header
from pathlib import Path

import pandas as pd

from src.preprocess.build_v3_email import clean, is_english, message_body, near_key, read_mbox

SRC = Path("data/modern_email_sources")
V3 = Path("data/processed_v3")
OUT = Path("data/processed_v3r")
SEED = 42
LEGIT = 24_500
MODERN_CAP = {"system_templates": 3_500, "markup_gmail": 2_000, "apache_lists": 4_000}
HELD_OUT = {
    "validation": {"magento", "mastodon", "users_camel", "users_maven", "user_cassandra"},
    "test": {"saleor", "edx", "keycloak", "users_tomcat", "dev_superset", "dev_community"},
}
COLS = ["text", "label", "source", "origin"]


def decode_subject(s: str) -> str:
    try:
        return str(make_header(decode_header(re.sub(r"\s+", " ", s))))
    except (LookupError, ValueError):
        return re.sub(r"=\?.*?\?=", " ", s)


def load_modern() -> pd.DataFrame:
    s = pd.read_csv(SRC / "system_emails.csv", keep_default_na=False)
    sysm = pd.DataFrame(
        {"text": s["text"].map(clean), "group": s["system"], "source": "system_templates"}
    )
    m = pd.read_csv(SRC / "markup_2019_2020.csv.gz", low_memory=False)
    m = m[m["Spam"].fillna(0).astype(int) == 0]
    body = (
        m["Subject"].fillna("").astype(str).map(decode_subject)
        + " "
        + m["text"].fillna("").astype(str)
    )
    mark = pd.DataFrame(
        {"text": body.map(clean), "group": m["From_Domain"].fillna("?"), "source": "markup_gmail"}
    )
    rows = []
    for f in sorted((SRC / "apache").glob("*.mbox")):
        name = "_".join(f.stem.split("_")[:2])
        rows += [(clean(message_body(r)), name, "apache_lists") for r in read_mbox(f)]
    d = pd.concat([sysm, mark, pd.DataFrame(rows, columns=["text", "group", "source"])])
    is_sys = d["source"] == "system_templates"
    d = d[is_sys | d["text"].map(is_english)].copy()
    d["key"] = d["text"].map(near_key)
    d["label"], d["origin"] = 0, "modern"
    return d.drop_duplicates("key")


def split_of(group: str, source: str, markup: dict[str, str]) -> str:
    if source == "markup_gmail":
        return markup[group]
    return next((s for s, g in HELD_OUT.items() if group in g), "train")


def main() -> None:
    d = load_modern()
    pool = pd.read_csv(V3 / "email_pool.csv", keep_default_na=False, dtype={"text": "object"})
    in_pool = d["key"].isin(set(pool["text"].map(near_key)))
    d = d[~in_pool]
    senders = sorted(d.loc[d["source"] == "markup_gmail", "group"].unique())
    order = pd.Series(senders).sample(frac=1, random_state=SEED).tolist()
    a, b = int(0.7 * len(order)), int(0.85 * len(order))
    markup = {
        g: "train" if i < a else "validation" if i < b else "test" for i, g in enumerate(order)
    }
    d["split"] = [split_of(g, s, markup) for g, s in zip(d["group"], d["source"], strict=True)]

    parts = []
    for source, cap in MODERN_CAP.items():
        g = d[(d["split"] == "train") & (d["source"] == source)]
        parts.append(g.sample(min(cap, len(g)), random_state=SEED))
    new = pd.concat(parts)

    train = pd.read_csv(V3 / "email_train.csv", keep_default_na=False, dtype={"text": "object"})
    old = train[train["label"] == 0]
    keep = (LEGIT - len(new)) / len(old)
    old = old.groupby("source", group_keys=False).sample(frac=keep, random_state=SEED)
    tr = pd.concat([train[train["label"] != 0], old, new[COLS]]).sample(frac=1, random_state=SEED)

    val = pd.read_csv(V3 / "email_validation.csv", keep_default_na=False, dtype={"text": "object"})
    test = pd.read_csv(V3 / "email_test.csv", keep_default_na=False, dtype={"text": "object"})
    mval, mtest = d[d["split"] == "validation"], d[d["split"] == "test"]
    OUT.mkdir(parents=True, exist_ok=True)
    tr[COLS].to_csv(OUT / "email_train.csv", index=False)
    pd.concat([val, mval[COLS]]).sample(frac=1, random_state=SEED)[COLS].to_csv(
        OUT / "email_validation.csv", index=False
    )
    test[COLS].to_csv(OUT / "email_test.csv", index=False)
    mtest[[*COLS, "group"]].to_csv(OUT / "modern_test.csv", index=False)

    n = tr["label"].value_counts().sort_index()
    ktr = set(tr["text"].map(near_key))
    prov = {
        "modern_already_in_v3_pool_dropped": int(in_pool.sum()),
        "modern_by_split_and_source": {
            k: g["source"].value_counts().to_dict() for k, g in d.groupby("split")
        },
        "modern_used_in_training": new["source"].value_counts().to_dict(),
        "old_legitimate_kept": len(old),
        "held_out_groups": {k: sorted(v) for k, v in HELD_OUT.items()},
        "train_class_counts": {str(k): int(v) for k, v in n.items()},
        "train_class_weights_inverse_frequency": [round(len(tr) / (3 * int(v)), 4) for v in n],
        "validation_rows": len(val) + len(mval),
        "split_class_counts": {
            name: {str(k): int(v) for k, v in f["label"].value_counts().sort_index().items()}
            for name, f in (("train", tr), ("validation", pd.concat([val, mval])), ("test", test))
        },
        "train_legitimate_by_origin": {
            "older": len(old),
            **{k: int(v) for k, v in new["source"].value_counts().items()},
        },
        "near_dup_keys_shared_train_modern_test": len(ktr & set(mtest["key"])),
        "near_dup_keys_shared_train_v3_test": len(ktr & set(test["text"].map(near_key))),
    }
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
