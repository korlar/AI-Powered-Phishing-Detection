"""Sample check of v3 test emails labelled Spam that the v3 email model predicts as Phishing.

Question: are these model errors, or phishing that the legacy spam corpora label Spam?

  --sample     draw a random sample (seed 42) of the Spam -> Phishing errors of the v3 model on the
               full v3 test split and write it for reading: data/processed_v3/spam_phish_sample.json
               (index, source, p_phishing, text).
  --summarise  read the per-email judgements in data/processed_v3/spam_phish_labels.json
               ({index: "P" | "S" | "U"}) and write paper_workspace/v3_spam_phish_check.json.

Labelling rules (same as for phishing_pot): P = impersonates an organisation or account, asks for
credentials, payment or personal data, or is advance-fee / crypto-airdrop / fake-reward fraud;
S = generic advertising or bulk mail without such a request; U = unclear (too short, garbled).
The 2026-12-06 judgements were AI-assigned from the first 550-650 characters of each email.

Usage:
    python3 scripts/spam_phishing_check.py --sample [--n 100]
    python3 scripts/spam_phishing_check.py --summarise
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parent.parent
PROBS = ROOT / "data/processed_v3/eval_probs/v3_on_v3_test.npy"
TOK = ROOT / "data/tokenized_v3/email/test"
SAMPLE = ROOT / "data/processed_v3/spam_phish_sample.json"
LABELS = ROOT / "data/processed_v3/spam_phish_labels.json"
OUT = ROOT / "paper_workspace/v3_spam_phish_check.json"


def errors() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    ds = load_from_disk(str(TOK)).select_columns(["text", "label", "source"]).to_pandas()
    probs = np.load(PROBS)
    y = ds["label"].to_numpy()
    idx = np.where((y == 1) & (probs.argmax(1) == 2))[0]
    return idx, probs, ds["text"].tolist(), ds["source"].astype(str).tolist()


def sample(n: int) -> None:
    idx, probs, texts, sources = errors()
    rng = np.random.default_rng(42)
    pick = np.sort(rng.choice(idx, size=min(n, len(idx)), replace=False))
    rows = [
        {
            "index": int(i),
            "source": sources[i],
            "p_phishing": round(float(probs[i, 2]), 4),
            "text": texts[i],
        }
        for i in pick
    ]
    SAMPLE.write_text(json.dumps(rows, indent=1))
    print(f"{len(idx)} Spam -> Phishing errors; sampled {len(rows)} -> {SAMPLE}")


def summarise() -> None:
    idx, _, _, sources = errors()
    rows = json.loads(SAMPLE.read_text())
    labels = json.loads(LABELS.read_text())
    assert set(labels) == {str(r["index"]) for r in rows}, "every sampled email needs a label"
    cnt = {c: sum(v == c for v in labels.values()) for c in ("P", "S", "U")}
    judged = cnt["P"] + cnt["S"]
    by_src: dict[str, dict[str, int]] = {}
    for r in rows:
        d = by_src.setdefault(r["source"], {"P": 0, "S": 0, "U": 0})
        d[labels[str(r["index"])]] += 1
    k, m = cnt["P"], judged
    # Wilson 95% interval for the share of judged emails that are phishing
    z = 1.96
    p = k / m
    centre = (p + z * z / (2 * m)) / (1 + z * z / m)
    half = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / (1 + z * z / m)
    res = {
        "population": "v3 test split, true label Spam, v3 model argmax = Phishing",
        "errors_total": int(len(idx)),
        "errors_by_source": {
            s: int(sum(sources[i] == s for i in idx)) for s in sorted({sources[i] for i in idx})
        },
        "sample_size": len(rows),
        "sample_seed": 42,
        "judgements": cnt,
        "phishing_share_of_judged": round(p, 4),
        "phishing_share_wilson_95ci": [round(centre - half, 4), round(centre + half, 4)],
        "sample_by_source": by_src,
        "rules": "P = impersonation of an organisation/account, request for credentials, payment or "
        "personal data, advance-fee/crypto-airdrop/fake-reward fraud; S = generic advertising or bulk "
        "mail; U = unclear",
    }
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    if a.sample:
        sample(a.n)
    if a.summarise:
        summarise()
