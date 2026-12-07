"""Split the v3 email pool and cap the Legitimate and Spam classes in the training split.

Input: data/processed_v3/email_pool.csv (src/preprocess/build_v3_email.py).

  * Split 70/15/15 (seed 42) over near-duplicate groups (first 300 alphanumeric characters),
    so near-identical emails never sit in two splits. Groups are stratified by label + source.
  * Balancing (author decision 2026-12-06, real data only, no synthetic): a budget of 35,000
    emails per majority class over the whole pool (--pool-cap; 50,000 was tried first and
    replaced), i.e. 70% of it (24,500) for Legitimate and for Spam in the training split. Every source is sampled at the same rate, so no source is
    lost. All phishing is kept. Validation and test keep the natural class mix.
  * Inverse-frequency class weights for the capped training split are recorded for training.

Outputs: data/processed_v3/email_{train,validation,test}.csv and the "splits" key of
data/processed_v3/provenance_v3.json.

Usage:
    python3 -m src.preprocess.split_v3_email [--pool-cap 35000]
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

OUT = Path("data/processed_v3")
SEED = 42
TRAIN_SHARE = 0.70


def near_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text))[:300]


def counts(d: pd.DataFrame) -> dict[str, int]:
    return {str(k): int(v) for k, v in d["label"].value_counts().sort_index().items()}


def cap_proportionally(train: pd.DataFrame, train_cap: int) -> pd.DataFrame:
    parts = []
    for label, g in train.groupby("label"):
        if label == 2 or len(g) <= train_cap:
            parts.append(g)
            continue
        frac = train_cap / len(g)
        sampled = g.groupby("source", group_keys=False).sample(frac=frac, random_state=SEED)
        parts.append(sampled)
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def main(pool_cap: int) -> None:
    train_cap = int(pool_cap * TRAIN_SHARE)
    pool = pd.read_csv(OUT / "email_pool.csv", keep_default_na=False, dtype={"text": "object"})
    pool["key"] = pool["text"].map(near_key)
    groups = pool.groupby("key").agg(label=("label", "first"), source=("source", "first"))
    strat = groups["label"].astype(str) + "|" + groups["source"]
    keys = groups.index.to_series()
    k_train, k_temp = train_test_split(keys, test_size=0.30, stratify=strat, random_state=SEED)
    k_val, k_test = train_test_split(
        k_temp, test_size=0.50, stratify=strat.loc[k_temp.index], random_state=SEED
    )
    where = {**dict.fromkeys(k_train, "train"), **dict.fromkeys(k_val, "validation")}
    where.update(dict.fromkeys(k_test, "test"))
    pool["split"] = pool["key"].map(where)

    full_train = pool[pool["split"] == "train"]
    splits = {
        "train": cap_proportionally(full_train, train_cap),
        "validation": pool[pool["split"] == "validation"],
        "test": pool[pool["split"] == "test"],
    }
    cols = ["text", "label", "source", "origin"]
    for name, frame in splits.items():
        frame = frame.sample(frac=1, random_state=SEED) if name != "train" else frame
        frame[cols].to_csv(OUT / f"email_{name}.csv", index=False)

    tr = splits["train"]
    n_cls = tr["label"].value_counts().sort_index()
    weights = {str(k): round(len(tr) / (len(n_cls) * int(v)), 4) for k, v in n_cls.items()}
    keysets = {s: set(f["text"].map(near_key)) for s, f in splits.items()}
    info: dict[str, Any] = {
        "method": "near-duplicate-group split 70/15/15 stratified by label+source, seed 42",
        "pool_cap_per_class": pool_cap,
        "train_cap_per_majority_class": train_cap,
        "train_before_cap": counts(full_train),
        "split_sizes": {s: len(f) for s, f in splits.items()},
        "split_class_counts": {s: counts(f) for s, f in splits.items()},
        "train_phishing_share_pct": round(100 * int(n_cls.get(2, 0)) / len(tr), 2),
        "test_phishing_by_source": {
            str(k): int(v)
            for k, v in splits["test"][splits["test"]["label"] == 2]["source"]
            .value_counts()
            .items()
        },
        "train_class_weights_inverse_frequency": weights,
        "near_dup_keys_shared_train_test": len(keysets["train"] & keysets["test"]),
        "near_dup_keys_shared_train_validation": len(keysets["train"] & keysets["validation"]),
    }
    prov_path = OUT / "provenance_v3.json"
    prov = json.loads(prov_path.read_text())
    prov["splits"] = info
    prov_path.write_text(json.dumps(prov, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-cap", type=int, default=35_000, help="per-class budget over the pool")
    main(ap.parse_args().pool_cap)
