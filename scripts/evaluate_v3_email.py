"""Evaluate the v1, v2 and v3 email models on the v3 and v2 email test splits.

Parts (run all, or one with --part):
  probs     GPU: softmax probabilities of each model on each test split, cached in
            data/processed_v3/eval_probs/{model}_on_{split}.npy (labels/sources come from the
            tokenized datasets, so order is guaranteed).
  report    CPU: metrics from the cached probabilities -> paper_workspace/v3_results.json.
  shortcut  GPU: does a model use the Nazario collector address (jose@monkey.org) as a phishing cue?
            (a) v2 test phishing emails containing it, scored as-is and with it scrubbed;
            (b) 1,000 Legitimate + 1,000 Spam v2 test emails with "jose@monkey.org " prepended.
            Merged into v3_results.json["collector_address_shortcut"].

Why subsets: v3 re-split the pool, so v3 test items can be in v1/v2 training data, and v2 test
items can be in v3 training data. Every item is matched against each model's training split by
near-duplicate key (first 300 alphanumeric characters after the v3 cleaning/scrub), and the
headline comparison uses items seen by NONE of the three models ("unseen_by_all").

Reported per (split, model, subset): argmax metrics, serving rule (tau = 0.70), binary
Legitimate-vs-unwanted, phishing ROC/PR-AUC, legit->phishing false-positive rate, per source;
plus paired 1,000-resample bootstrap 95% CIs for v3 - v2 and v3 - v1 on unseen_by_all.

Usage:
    python3 scripts/evaluate_v3_email.py            # probs + report
    python3 scripts/evaluate_v3_email.py --part report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_v2 import (  # noqa: E402
    _f1s,
    binary_from_multiclass,
    email_threshold_pred,
    multiclass_report,
)
from reproduce_benchmarks import get_full_test_probabilities  # noqa: E402

from src.preprocess.build_v3_email import clean, near_key  # noqa: E402

MODELS = {
    "v1": ROOT / "models/email-roberta",
    "v2": ROOT / "models/email-roberta-v2",
    "v3": ROOT / "models/email-roberta-v3",
}
SPLITS = {
    "v3_test": ROOT / "data/tokenized_v3/email/test",
    "v2_test": ROOT / "data/tokenized_v2/email/test",
}
TRAIN_CSV = {
    "v1": ROOT / "data/processed/email_train.csv",
    "v2": ROOT / "data/processed_v2/email_train.csv",
    "v3": ROOT / "data/processed_v3/email_train.csv",
}
NEW_SOURCES = ["Nazario_full", "phishing_pot", "PhishFuzzer_seed"]
CACHE = ROOT / "data/processed_v3/eval_probs"
OUT = ROOT / "paper_workspace/v3_results.json"


def key(text: str) -> str:
    # same cleaning/scrub on both sides so v1/v2 (unscrubbed) and v3 (scrubbed) texts match
    return near_key(clean(str(text), nazario=True))


def part_probs() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for split, tok in SPLITS.items():
        for m, path in MODELS.items():
            f = CACHE / f"{m}_on_{split}.npy"
            if f.exists():
                print("cached", f.name, flush=True)
                continue
            probs, y, secs = get_full_test_probabilities(path, tok)
            np.save(f, probs)
            np.save(CACHE / f"labels_{split}.npy", y)
            print(f"{m} on {split}: {len(y)} items, {secs:.0f} s", flush=True)
            torch.cuda.empty_cache()


def legit_to_phish_fpr(y: np.ndarray, pred: np.ndarray) -> float:
    legit = y == 0
    return float((pred[legit] == 2).mean()) if legit.any() else float("nan")


def summary(y: np.ndarray, probs: np.ndarray, sources: np.ndarray) -> dict:
    pred = probs.argmax(1)
    out = {
        "argmax": multiclass_report(y, pred, 3),
        "threshold_0.70": multiclass_report(y, email_threshold_pred(probs), 3),
        "binary_legit_vs_unwanted": binary_from_multiclass(y, pred),
        "legit_to_phishing_fpr": legit_to_phish_fpr(y, pred),
        "legit_to_phishing_fpr_threshold_0.70": legit_to_phish_fpr(y, email_threshold_pred(probs)),
    }
    is_p = (y == 2).astype(int)
    if 0 < is_p.sum() < len(y):
        out["phishing_roc_auc"] = float(roc_auc_score(is_p, probs[:, 2]))
        out["phishing_pr_auc"] = float(average_precision_score(is_p, probs[:, 2]))
    out["per_source"] = {
        s: {
            "n": int(m.sum()),
            "class_counts": {str(c): int((y[m] == c).sum()) for c in range(3)},
            "recall_per_class": {
                str(c): float((pred[m & (y == c)] == c).mean())
                for c in range(3)
                if (m & (y == c)).any()
            },
            "predicted_phishing": int((pred[m] == 2).sum()),
        }
        for s in sorted(set(sources))
        for m in [sources == s]
    }
    return out


METRICS = {
    "accuracy": lambda cm: np.trace(cm) / cm.sum(),
    "macro_f1": lambda cm: _f1s(cm).mean(),
    "phishing_recall": lambda cm: cm[2, 2] / max(cm[2].sum(), 1),
    "phishing_precision": lambda cm: cm[2, 2] / max(cm[:, 2].sum(), 1),
    "phishing_f1": lambda cm: _f1s(cm)[2],
    "spam_recall": lambda cm: cm[1, 1] / max(cm[1].sum(), 1),
    "legit_to_phishing_fpr": lambda cm: cm[0, 2] / max(cm[0].sum(), 1),
}


def bootstrap(y: np.ndarray, preds: dict[str, np.ndarray], n_boot: int = 1000) -> dict:
    rng = np.random.default_rng(42)
    draws: dict = {m: {k: [] for k in METRICS} for m in preds}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        for m, p in preds.items():
            cm = np.bincount(yb * 3 + p[idx], minlength=9).reshape(3, 3)
            for k, fn in METRICS.items():
                draws[m][k].append(fn(cm))

    def ci(a: np.ndarray) -> list[float]:
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

    out: dict = {m: {k: ci(np.array(v)) for k, v in d.items()} for m, d in draws.items()}
    for a, b in (("v3", "v2"), ("v3", "v1")):
        out[f"{a}_minus_{b}"] = {
            k: ci(np.array(draws[a][k]) - np.array(draws[b][k])) for k in METRICS
        }
    return out


def part_report() -> dict:
    train_keys = {}
    for m, f in TRAIN_CSV.items():
        t = pd.read_csv(f, usecols=["text"], keep_default_na=False, dtype={"text": "object"})
        train_keys[m] = set(t["text"].map(key))
        print(f"{m} train keys: {len(train_keys[m]):,}", flush=True)

    res: dict = {
        "models": {m: str(p.relative_to(ROOT)) for m, p in MODELS.items()},
        "overlap_method": "near-duplicate key (first 300 alphanumerics after v3 clean/scrub) "
        "matched against each model's training split",
    }
    for split, tok in SPLITS.items():
        ds = load_from_disk(str(tok)).select_columns(["text", "label", "source"]).to_pandas()
        y = ds["label"].to_numpy()
        sources = ds["source"].astype(str).to_numpy()
        keys = np.array([key(t) for t in ds["text"]])
        seen = {m: np.array([x in k for x in keys]) for m, k in train_keys.items()}
        unseen_all = ~(seen["v1"] | seen["v2"] | seen["v3"])
        subsets = {
            "full": np.ones(len(y), bool),
            "unseen_by_all": unseen_all,
            "new_sources_only": np.isin(sources, NEW_SOURCES),
            "unseen_by_all_new_sources": unseen_all & np.isin(sources, NEW_SOURCES),
        }
        probs = {m: np.load(CACHE / f"{m}_on_{split}.npy") for m in MODELS}
        assert (np.load(CACHE / f"labels_{split}.npy") == y).all(), "label order mismatch"
        r: dict = {
            "n": int(len(y)),
            "class_counts": {str(c): int((y == c).sum()) for c in range(3)},
            "seen_in_training": {
                m: {"n": int(s.sum()), "phishing": int((s & (y == 2)).sum())}
                for m, s in seen.items()
            },
            "subset_sizes": {
                k: {
                    "n": int(v.sum()),
                    "phishing": int((v & (y == 2)).sum()),
                    "legitimate": int((v & (y == 0)).sum()),
                }
                for k, v in subsets.items()
            },
            "results": {
                sub: {m: summary(y[mask], probs[m][mask], sources[mask]) for m in MODELS}
                for sub, mask in subsets.items()
                if mask.any()
            },
            "bootstrap_95ci_unseen_by_all": bootstrap(
                y[unseen_all], {m: probs[m][unseen_all].argmax(1) for m in MODELS}
            ),
        }
        res[split] = r
        print(f"{split}: done", flush=True)
    OUT.write_text(json.dumps(res, indent=2))
    print("wrote", OUT)
    return res


def score_texts(model_dir: Path, texts: list[str], bs: int = 32) -> np.ndarray:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(
                texts[i : i + bs],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits.float()
            out.append(torch.softmax(logits, -1).cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.vstack(out)


def part_shortcut() -> dict:
    addr = "jose@monkey.org"
    d = pd.read_csv(
        ROOT / "data/processed_v2/email_test.csv", keep_default_na=False, dtype={"text": "object"}
    )
    phish = d[(d["label"] == 2) & d["text"].str.contains(addr, regex=False)]
    rng = np.random.default_rng(42)
    inject = {}
    for c, name in ((0, "legitimate"), (1, "spam")):
        g = d[d["label"] == c]
        inject[name] = g.iloc[rng.choice(len(g), 1000, replace=False)]["text"].tolist()
    res: dict = {
        "address": addr,
        "v2_train_texts_with_address": int(
            pd.read_csv(
                ROOT / "data/processed_v2/email_train.csv",
                usecols=["text", "label"],
                keep_default_na=False,
                dtype={"text": "object"},
            )
            .pipe(lambda t: t[t["text"].str.contains(addr, regex=False)]["label"])
            .value_counts()
            .to_dict()
            .get(2, 0)
        ),
        "v2_test_phishing_with_address": len(phish),
        "models": {},
    }
    orig = phish["text"].tolist()
    scrubbed = [clean(t, nazario=True) for t in orig]
    for m, path in MODELS.items():
        r: dict = {}
        po, ps = score_texts(path, orig), score_texts(path, scrubbed)
        r["phishing_with_address"] = {
            "recall_as_is": float((po.argmax(1) == 2).mean()),
            "recall_scrubbed": float((ps.argmax(1) == 2).mean()),
            "mean_p_phishing_as_is": float(po[:, 2].mean()),
            "mean_p_phishing_scrubbed": float(ps[:, 2].mean()),
        }
        for name, texts in inject.items():
            pb = score_texts(path, texts)
            pa = score_texts(path, [f"{addr} {t}" for t in texts])
            r[f"{name}_with_address_prepended"] = {
                "n": len(texts),
                "predicted_phishing_before": int((pb.argmax(1) == 2).sum()),
                "predicted_phishing_after": int((pa.argmax(1) == 2).sum()),
                "mean_p_phishing_before": float(pb[:, 2].mean()),
                "mean_p_phishing_after": float(pa[:, 2].mean()),
            }
        res["models"][m] = r
        print(m, json.dumps(r), flush=True)
    cur = json.loads(OUT.read_text())
    cur["collector_address_shortcut"] = res
    OUT.write_text(json.dumps(cur, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["probs", "report", "shortcut"], default=None)
    part = ap.parse_args().part
    if part in (None, "probs"):
        part_probs()
    if part in (None, "report"):
        part_report()
    if part in (None, "shortcut"):
        part_shortcut()


if __name__ == "__main__":
    main()
