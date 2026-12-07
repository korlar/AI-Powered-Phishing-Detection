"""Measure hostname-level overlap between the URL training and test splits.

Exact-string deduplication removes identical URLs across splits but not different URLs
on the same host. This reports, per class, how many test URLs share a hostname
(leading "www." ignored) with at least one training URL.

Usage:
    python3 scripts/url_host_overlap.py
Writes paper_workspace/url_host_overlap.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "paper_workspace" / "url_host_overlap.json"


def host(url: str) -> str:
    url = str(url)
    if "://" not in url:
        url = "http://" + url
    try:
        h = urlsplit(url).hostname or ""
    except ValueError:
        h = ""
    return h[4:] if h.startswith("www.") else h


def main() -> None:
    train = pd.read_csv(PROCESSED / "url_train.csv")
    test = pd.read_csv(PROCESSED / "url_test.csv")
    train_hosts = set(train["url"].map(host))
    test["seen"] = test["url"].map(host).isin(train_hosts)

    result = {
        "train_rows": len(train),
        "test_rows": len(test),
        "unique_train_hosts": len(train_hosts),
    }
    for label, name in ((0, "legitimate"), (1, "malicious")):
        sub = test[test["label"] == label]
        result[name] = {
            "test_urls": len(sub),
            "host_seen_in_train": int(sub["seen"].sum()),
            "fraction": round(float(sub["seen"].mean()), 6),
        }
    result["overall_fraction"] = round(float(test["seen"].mean()), 6)
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
