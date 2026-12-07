"""Scheme-prefix sensitivity of URL-RoBERTa and its effect on the email override rule.

Background: in the URL training split, 48.95% of malicious URLs start with a scheme
("http://", "https://", ...) versus 3.42% of benign URLs, because benign data comes
mostly from bare-domain popularity lists. At inference, normalize_url() prepends
"https://" to every URL, so every link extracted from an email carries a feature the
model associates with the malicious class.

Experiments:
  A. URL test split: score benign URLs that lack a scheme with and without "https://"
     prepended, and malicious URLs that have a scheme with and without it stripped.
  B. Email override ablation (replicates scripts/reproduce_benchmarks.py, benchmark 4):
     score each extracted URL (i) as normalised (baseline; must reproduce
     reviewer_benchmarks.json) and (ii) with the scheme removed, then compare.

Usage:
    python3 scripts/scheme_ablation.py
Writes paper_workspace/scheme_ablation.json.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from reproduce_benchmarks import (  # noqa: E402
    KNOWN_SAFE_DOMAINS,
    get_full_test_probabilities,
    safe_get_domain,
    safe_normalize_url,
)

from src.preprocess.email_parser import extract_urls  # noqa: E402

BENCH = ROOT / "paper_workspace" / "reviewer_benchmarks.json"
OUT = ROOT / "paper_workspace" / "scheme_ablation.json"
SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*://")
THRESHOLDS = (0.80, 0.85, 0.90, 0.95)


def strip_scheme(u: str) -> str:
    return SCHEME_RE.sub("", u)


class UrlScorer:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(str(ROOT / "models/url-roberta"))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(ROOT / "models/url-roberta")
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def __call__(self, urls: list[str], bsize: int = 256) -> np.ndarray:
        out = []
        for i in range(0, len(urls), bsize):
            enc = self.tok(
                urls[i : i + bsize],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = self.model(**enc).logits
            out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


def url_test_experiment(score: UrlScorer) -> dict:
    df = pd.read_csv(ROOT / "data/processed/url_test.csv")
    has_scheme = df["url"].str.match(SCHEME_RE.pattern)
    res = {}
    benign = df[(df["label"] == 0) & ~has_scheme]["url"].tolist()
    p_orig, p_https = score(benign), score(["https://" + u for u in benign])
    res["benign_without_scheme"] = {
        "n": len(benign),
        **{f"fpr_at_{t}_original": float((p_orig >= t).mean()) for t in (0.5, 0.85)},
        **{f"fpr_at_{t}_with_https_prefix": float((p_https >= t).mean()) for t in (0.5, 0.85)},
        "median_p_malicious_original": float(np.median(p_orig)),
        "median_p_malicious_with_https_prefix": float(np.median(p_https)),
    }
    mal = df[(df["label"] == 1) & has_scheme]["url"].tolist()
    m_orig, m_strip = score(mal), score([strip_scheme(u) for u in mal])
    res["malicious_with_scheme"] = {
        "n": len(mal),
        **{f"recall_at_{t}_original": float((m_orig >= t).mean()) for t in (0.5, 0.85)},
        **{f"recall_at_{t}_scheme_stripped": float((m_strip >= t).mean()) for t in (0.5, 0.85)},
    }
    res["share_with_scheme"] = {
        "benign": float(has_scheme[df["label"] == 0].mean()),
        "malicious": float(has_scheme[df["label"] == 1].mean()),
    }
    return res


def subset_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    return {
        "accuracy": float(np.trace(cm) / cm.sum()),
        "phishing_recall": float(cm[2, 2] / cm[2].sum()),
        "missed_phishing": int(cm[2].sum() - cm[2, 2]),
        "legit_to_phish_fp": int(cm[0, 2]),
        "legitimate_recall": float(cm[0, 0] / cm[0].sum()),
        "confusion_matrix": cm.tolist(),
    }


def override_experiment(score: UrlScorer, bench: dict) -> dict:
    email_probs, email_labels, _ = get_full_test_probabilities(
        ROOT / "models/email-roberta", ROOT / "data/tokenized/email/test"
    )
    base = email_probs.argmax(1)
    texts = (
        pd.read_csv(ROOT / "data/processed/email_test.csv")
        .dropna(subset=["text", "label"])["text"]
        .astype(str)
    )

    per_email = [[safe_normalize_url(u) for u in extract_urls(t) if u.strip()] for t in texts]
    mask = np.array([bool(u) for u in per_email])
    to_score = sorted(
        {u for us in per_email for u in us if safe_get_domain(u) not in KNOWN_SAFE_DOMAINS}
    )

    variants = {
        "normalised_baseline": to_score,
        "scheme_stripped": [strip_scheme(u) for u in to_score],
    }
    results = {
        "emails_with_urls": int(mask.sum()),
        "unique_urls_scored": len(to_score),
        "email_only": subset_metrics(base[mask], email_labels[mask]),
    }
    for name, inputs in variants.items():
        smap = dict(zip(to_score, score(inputs)))
        max_p = np.array(
            [
                max([0.01 if safe_get_domain(u) in KNOWN_SAFE_DOMAINS else smap[u] for u in us])
                if us
                else 0.0
                for us in per_email
            ]
        )
        results[name] = {}
        for t in THRESHOLDS:
            pred = base.copy()
            pred[mask & (max_p >= t)] = 2
            results[name][f"override_{t:.2f}"] = subset_metrics(pred[mask], email_labels[mask])

    expected = bench["aggregator_ablation"]["subset_with_urls"]["override_0.85"]["confusion_matrix"]
    got = results["normalised_baseline"]["override_0.85"]["confusion_matrix"]
    assert got == expected, f"Baseline override does not reproduce benchmark: {got} vs {expected}"
    results["reproduces_benchmark_confusion_matrix"] = True
    return results


def main() -> None:
    bench = json.loads(BENCH.read_text())
    score = UrlScorer()
    result = {
        "url_test_scheme_sensitivity": url_test_experiment(score),
        "email_override_scheme_ablation": override_experiment(score, bench),
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1)[:6000])


if __name__ == "__main__":
    main()
