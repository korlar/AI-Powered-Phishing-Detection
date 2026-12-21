"""Is the balanced v3 URL data better than v2? Data-level checks on CPU, BEFORE any RoBERTa training.

1. Shortcut test: logistic regression on URL shape + length features only (what v2's model leaned on).
   ROC-AUC on each dataset's own test split. 0.5 = shape/length carry no label signal; higher = shortcut left.
2. Quick baseline preview: character 3-5-gram (hashed) + logistic regression, trained once on a 300,000-row
   sample of v2 train and once on v3 train (same size, same settings), evaluated on:
     - both test splits, restricted to hosts unseen by BOTH training sets
     - links from real emails (paper_workspace/url_real_email_links.csv): legitimate links flagged,
       phishing-email links flagged
   This is a cheap proxy, not the paper's model; nothing is saved except the numbers.
Output: paper_workspace/url_v3_data_check.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocess.build_v3_url import host, length_bucket, shape  # noqa: E402

SEED = 42
N_TRAIN = 300_000
OUT = ROOT / "paper_workspace/url_v3_data_check.json"
DATA = {"v2": ROOT / "data/processed_v2", "v3": ROOT / "data/processed_v3_url"}


def load(ver: str, split: str) -> pd.DataFrame:
    df = pd.read_csv(DATA[ver] / f"url_{split}.csv", usecols=["url", "label"]).dropna()
    df["url"] = df.url.astype(str)
    return df


def shape_feats(urls: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "shape": urls.map(shape),
            "len_b": urls.map(length_bucket),
            "depth": urls.map(lambda u: str(min(u.count("/"), 6))),
            "dots": urls.map(
                lambda u: str(min(re.split(r"[/?#]", u, maxsplit=1)[0].count("."), 5))
            ),
        }
    )


def rates(p: np.ndarray, y: np.ndarray) -> dict:
    r = {"n": int(len(y))}
    if len(set(y)) == 2:
        r["roc_auc"] = round(float(roc_auc_score(y, p)), 4)
    for t in (0.5, 0.85):
        pr = p >= t
        if (y == 1).any():
            r[f"malicious_flagged_pct@{t}"] = round(float(pr[y == 1].mean() * 100), 2)
        if (y == 0).any():
            r[f"legit_flagged_pct@{t}"] = round(float(pr[y == 0].mean() * 100), 2)
    return r


def main() -> None:
    res: dict = {"n_train_sample": N_TRAIN, "seed": SEED}
    tr = {v: load(v, "train").sample(N_TRAIN, random_state=SEED) for v in DATA}
    te = {v: load(v, "test") for v in DATA}

    # 1. Shortcut test
    res["shortcut_test_roc_auc"] = {}
    for v in DATA:
        enc = OneHotEncoder(handle_unknown="ignore")
        feats = enc.fit_transform(shape_feats(tr[v].url))
        clf = LogisticRegression(max_iter=1000).fit(feats, tr[v].label)
        p = clf.predict_proba(enc.transform(shape_feats(te[v].url)))[:, 1]
        res["shortcut_test_roc_auc"][v] = round(float(roc_auc_score(te[v].label, p)), 4)
        print("shortcut AUC", v, res["shortcut_test_roc_auc"][v], flush=True)

    # 2. Char n-gram baseline trained on each dataset
    vec = HashingVectorizer(
        analyzer="char", ngram_range=(3, 5), n_features=2**20, alternate_sign=False, norm="l2"
    )
    models = {}
    for v in DATA:
        models[v] = LogisticRegression(max_iter=2000, C=4.0, solver="liblinear").fit(
            vec.transform(tr[v].url), tr[v].label
        )
        print("trained baseline on", v, flush=True)

    train_hosts = set(load("v2", "train").url.map(host)) | set(load("v3", "train").url.map(host))
    res["baseline"] = {}
    for tv in DATA:
        t = te[tv][~te[tv].url.map(host).isin(train_hosts)]
        feats = vec.transform(t.url)
        res["baseline"][f"{tv}_test_unseen_by_both"] = {
            f"trained_on_{m}": rates(models[m].predict_proba(feats)[:, 1], t.label.to_numpy())
            for m in DATA
        }

    links = pd.read_csv(ROOT / "paper_workspace/url_real_email_links.csv")
    h = links.url.map(
        lambda u: re.split(r"[/?#]", str(u), maxsplit=1)[0].split("@")[-1].split(":")[0]
    )
    noise = (
        (~h.str.contains(r"\."))
        | h.str.match(r"^(10|127|172\.(1[6-9]|2\d|3[01])|192\.168|100)\.")
        | h.str.contains(r"example|yyy|xxx|domain\.|localhost")
    )
    links = links[~noise]
    res["baseline"]["real_email_links"] = {}
    for (src, lab), g in links.groupby(["source", "label"]):
        feats = vec.transform(g.url.astype(str))
        y = np.full(len(g), 0 if lab == "legit" else 1)
        res["baseline"]["real_email_links"][f"{src}|{lab}"] = {
            f"trained_on_{m}": rates(models[m].predict_proba(feats)[:, 1], y) for m in DATA
        }
    for lab in ("legit", "phishing"):
        g = links[links.label == lab]
        feats = vec.transform(g.url.astype(str))
        y = np.full(len(g), 0 if lab == "legit" else 1)
        res["baseline"]["real_email_links"][f"ALL|{lab}"] = {
            f"trained_on_{m}": rates(models[m].predict_proba(feats)[:, 1], y) for m in DATA
        }
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["baseline"], indent=1))


if __name__ == "__main__":
    main()
