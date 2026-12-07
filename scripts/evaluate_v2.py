"""Evaluate the v2 (corrected-data) models and compare them with v1 on the v2 test sets.

Parts (run all, or one with --part):
  baselines  TF-IDF + LogisticRegression / LinearSVC on the v2 splits (CPU; same settings as v1)
  models     v2 and v1 RoBERTa models on the v2 test sets: thresholds, ROC/PR-AUC, ECE, Brier,
             per-source email results, binary Legitimate-vs-unwanted view, URL length/path strata
  fair       v1 vs v2 restricted to v2 test items v1 never trained on (email: exact text not in v1
             train; URL: host not in v1 train), with 1,000-resample bootstrap 95% CIs (paired v2-v1)
  override   end-to-end URL override ablation on v2 test emails with the v2 URL model, using the
             serving-time URL path (normalize_url -> canonical_model_input)

v2 test sets: data/processed_v2/{email,url}_test.csv and data/tokenized_v2/{email,url}/test.
Results are merged into paper_workspace/v2_results.json.

Usage:
    python3 scripts/evaluate_v2.py               # everything
    python3 scripts/evaluate_v2.py --part baselines
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.svm import LinearSVC
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from reproduce_benchmarks import (  # noqa: E402
    KNOWN_SAFE_DOMAINS,
    compute_ece,
    compute_multiclass_brier,
    get_full_test_probabilities,
    safe_get_domain,
    safe_normalize_url,
)
from url_host_overlap import host as v1_host  # noqa: E402

from src.preprocess.email_parser import extract_urls  # noqa: E402
from src.preprocess.url_normalizer import canonical_model_input  # noqa: E402

DATA = ROOT / "data/processed_v2"
TOK = ROOT / "data/tokenized_v2"
OUT = ROOT / "paper_workspace" / "v2_results.json"
EMAIL_CLASSES = ["legitimate", "spam", "phishing"]
MODELS = {
    "v2": {"email": ROOT / "models/email-roberta-v2", "url": ROOT / "models/url-roberta-v2"},
    "v1": {"email": ROOT / "models/email-roberta", "url": ROOT / "models/url-roberta"},
}


# ---------------------------------------------------------------- metric helpers
def multiclass_report(y: np.ndarray, pred: np.ndarray, k: int) -> dict:
    labels = list(range(k))
    cm = confusion_matrix(y, pred, labels=labels)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    names = EMAIL_CLASSES if k == 3 else ["legitimate", "malicious"]
    return {
        "n": int(len(y)),
        "accuracy": float(np.trace(cm) / cm.sum()),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": {
            names[i]: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i in labels
        },
        "confusion_matrix": cm.tolist(),
    }


def email_threshold_pred(probs: np.ndarray, tau: float = 0.70) -> np.ndarray:
    """The serving rule in backend/core/inference.py: Phishing if p2>=tau, else Spam if p1>=tau, else Legit."""
    pred = np.zeros(len(probs), dtype=int)
    pred[probs[:, 1] >= tau] = 1
    pred[probs[:, 2] >= tau] = 2
    return pred


def binary_from_multiclass(y: np.ndarray, pred: np.ndarray) -> dict:
    yb, pb = (y > 0).astype(int), (pred > 0).astype(int)
    cm = confusion_matrix(yb, pb, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float((tp + tn) / cm.sum()),
        "legit_recall": float(tn / (tn + fp)),
        "unwanted_recall": float(tp / (tp + fn)),
        "unwanted_precision": float(tp / (tp + fp)),
        "confusion_matrix": cm.tolist(),
    }


def url_report(y: np.ndarray, p1: np.ndarray, thr: float) -> dict:
    rep = multiclass_report(y, (p1 >= thr).astype(int), 2)
    cm = np.array(rep["confusion_matrix"])
    rep["fpr"] = float(cm[0, 1] / cm[0].sum())
    rep["fnr"] = float(cm[1, 0] / cm[1].sum())
    return rep


def merge_results(part: str, payload: dict) -> None:
    current = json.loads(OUT.read_text()) if OUT.exists() else {}
    current[part] = payload
    OUT.write_text(json.dumps(current, indent=2))


# ---------------------------------------------------------------- parts
def part_baselines() -> dict:
    res = {}
    for task, col, k in (("email", "text", 3), ("url", "url", 2)):
        tr = pd.read_csv(DATA / f"{task}_train.csv").dropna(subset=[col, "label"])
        te = pd.read_csv(DATA / f"{task}_test.csv").dropna(subset=[col, "label"])
        vec = TfidfVectorizer(
            max_features=50000, ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode"
        )
        xtr, xte = vec.fit_transform(tr[col].astype(str)), vec.transform(te[col].astype(str))
        ytr, yte = tr["label"].astype(int).to_numpy(), te["label"].astype(int).to_numpy()
        res[task] = {"train_samples": int(len(tr)), "test_samples": int(len(te))}
        for name, clf in (
            ("logistic_regression", LogisticRegression(C=1.0, max_iter=300)),
            ("linear_svc", LinearSVC(C=1.0)),
        ):
            t0 = time.perf_counter()
            clf.fit(xtr, ytr)
            res[task][name] = multiclass_report(yte, clf.predict(xte), k)
            res[task][name]["fit_time_seconds"] = time.perf_counter() - t0
    return res


def part_models() -> dict:
    res = {}
    e_test = pd.read_csv(DATA / "email_test.csv").dropna()
    u_test = pd.read_csv(DATA / "url_test.csv").dropna()
    for version, paths in MODELS.items():
        if not (paths["email"] / "model.safetensors").exists():
            res[version] = {"skipped": "model not found"}
            continue
        r: dict = {}
        probs, y, secs = get_full_test_probabilities(paths["email"], TOK / "email/test")
        assert len(y) == len(e_test) and (y == e_test["label"].to_numpy()).all(), (
            "email test order mismatch"
        )
        argmax = probs.argmax(1)
        onehot = np.eye(3)[y]
        r["email"] = {
            "eval_seconds": secs,
            "argmax": multiclass_report(y, argmax, 3),
            "threshold_0.70": multiclass_report(y, email_threshold_pred(probs), 3),
            "binary_legit_vs_unwanted": binary_from_multiclass(y, argmax),
            "roc_auc_macro_ovr": float(
                roc_auc_score(onehot, probs, average="macro", multi_class="ovr")
            ),
            "pr_auc_per_class": {
                c: float(average_precision_score(onehot[:, i], probs[:, i]))
                for i, c in enumerate(EMAIL_CLASSES)
            },
            "ece_15_bins": float(compute_ece(probs, y)),
            "multiclass_brier": float(compute_multiclass_brier(probs, y, 3)),
            "per_source": {
                s: multiclass_report(y[m], argmax[m], 3)
                for s in sorted(e_test["source"].unique())
                for m in [(e_test["source"] == s).to_numpy()]
            },
        }
        p, yu, secs = get_full_test_probabilities(paths["url"], TOK / "url/test")
        assert len(yu) == len(u_test), "url test length mismatch"
        p1 = p[:, 1]
        urls = u_test["url"].astype(str)
        lengths = urls.str.len().to_numpy()
        has_path = urls.str.contains(r"[/?]", regex=True).to_numpy()
        strata = {
            "len<=20": lengths <= 20,
            "len21-35": (lengths > 20) & (lengths <= 35),
            "len36-60": (lengths > 35) & (lengths <= 60),
            "len>60": lengths > 60,
            "bare_domain": ~has_path,
            "has_path_or_query": has_path,
        }
        r["url"] = {
            "eval_seconds": secs,
            **{f"threshold_{t}": url_report(yu, p1, t) for t in (0.5, 0.7, 0.85)},
            "roc_auc": float(roc_auc_score(yu, p1)),
            "pr_auc_malicious": float(average_precision_score(yu, p1)),
            "ece_15_bins": float(compute_ece(p, yu)),
            "brier": float(np.mean((p1 - yu) ** 2)),
            "strata": {
                name: {
                    "n": int(m.sum()),
                    "malicious_prevalence": float(yu[m].mean()),
                    "threshold_0.5": url_report(yu[m], p1[m], 0.5),
                    "threshold_0.85": url_report(yu[m], p1[m], 0.85),
                }
                for name, m in strata.items()
            },
            "per_source": {
                s: {"n": int(m.sum()), "accuracy_0.5": float(((p1[m] >= 0.5) == yu[m]).mean())}
                for s in sorted(u_test["source"].unique())
                for m in [(u_test["source"] == s).to_numpy()]
            },
        }
        res[version] = r
        torch.cuda.empty_cache()
    return res


def _bootstrap(
    y: np.ndarray, preds: dict[str, np.ndarray], k: int, metrics: dict, n_boot: int = 1000
) -> dict:
    """Percentile 95% CIs for each metric per model and for the paired v2 - v1 difference."""
    rng = np.random.default_rng(42)
    n = len(y)
    draws = {m: {name: [] for name in metrics} for m in preds}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        for m, p in preds.items():
            cm = np.bincount(yb * k + p[idx], minlength=k * k).reshape(k, k)
            for name, fn in metrics.items():
                draws[m][name].append(fn(cm))
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    out = {m: {name: ci(v) for name, v in d.items()} for m, d in draws.items()}
    out["v2_minus_v1"] = {
        name: ci(np.array(draws["v2"][name]) - np.array(draws["v1"][name])) for name in metrics
    }
    return out


def _f1s(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    return np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)


def part_fair() -> dict:
    res: dict = {}
    # ---- email: exact-text overlap with v1 training data
    e_test = pd.read_csv(DATA / "email_test.csv").dropna()
    v1_train_text = set(
        pd.read_csv(ROOT / "data/processed/email_train.csv", usecols=["text"])["text"]
        .astype(str)
        .str.lower()
    )
    unseen = ~e_test["text"].astype(str).isin(v1_train_text).to_numpy()
    preds, y = {}, None
    for v in ("v2", "v1"):
        probs, y, _ = get_full_test_probabilities(MODELS[v]["email"], TOK / "email/test")
        preds[v] = probs.argmax(1)
        torch.cuda.empty_cache()
    k3 = {
        "accuracy": lambda cm: np.trace(cm) / cm.sum(),
        "macro_f1": lambda cm: _f1s(cm).mean(),
        "phishing_recall": lambda cm: cm[2, 2] / cm[2].sum(),
        "spam_recall": lambda cm: cm[1, 1] / cm[1].sum(),
        "phishing_precision": lambda cm: cm[2, 2] / max(cm[:, 2].sum(), 1),
    }
    res["email"] = {
        "n_test": int(len(y)),
        "n_unseen_by_v1": int(unseen.sum()),
        "unseen_class_counts": {
            c: int((y[unseen] == i).sum()) for i, c in enumerate(EMAIL_CLASSES)
        },
        **{v: multiclass_report(y[unseen], preds[v][unseen], 3) for v in preds},
        "bootstrap_95ci_unseen": _bootstrap(
            y[unseen], {v: p[unseen] for v, p in preds.items()}, 3, k3
        ),
        "bootstrap_95ci_full_test": _bootstrap(y, preds, 3, k3),
    }
    # ---- URL: host overlap with v1 training data
    u_test = pd.read_csv(DATA / "url_test.csv").dropna()
    v1_hosts = {
        v1_host(u)
        for u in pd.read_csv(ROOT / "data/processed/url_train.csv", usecols=["url"])["url"].astype(
            str
        )
    }
    unseen = ~u_test["url"].astype(str).map(lambda u: v1_host(u) in v1_hosts).to_numpy()
    upreds, yu = {}, None
    for v in ("v2", "v1"):
        p, yu, _ = get_full_test_probabilities(MODELS[v]["url"], TOK / "url/test")
        upreds[v] = (p[:, 1] >= 0.85).astype(int)
        torch.cuda.empty_cache()
    k2 = {
        "accuracy": lambda cm: np.trace(cm) / cm.sum(),
        "macro_f1": lambda cm: _f1s(cm).mean(),
        "malicious_recall": lambda cm: cm[1, 1] / cm[1].sum(),
        "fpr": lambda cm: cm[0, 1] / cm[0].sum(),
    }
    res["url_threshold_0.85"] = {
        "n_test": int(len(yu)),
        "n_host_unseen_by_v1": int(unseen.sum()),
        "unseen_malicious_prevalence": float(yu[unseen].mean()),
        **{v: url_report(yu[unseen], upreds[v][unseen].astype(float), 0.5) for v in upreds},
        "bootstrap_95ci_unseen": _bootstrap(
            yu[unseen], {v: p[unseen] for v, p in upreds.items()}, 2, k2
        ),
        "bootstrap_95ci_full_test": _bootstrap(yu, upreds, 2, k2),
    }
    return res


def part_override() -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probs, y, _ = get_full_test_probabilities(MODELS["v2"]["email"], TOK / "email/test")
    base = probs.argmax(1)
    texts = pd.read_csv(DATA / "email_test.csv").dropna()["text"].astype(str).tolist()

    per_email = [
        [canonical_model_input(safe_normalize_url(u)) for u in extract_urls(t) if u.strip()]
        for t in texts
    ]
    mask = np.array([bool(us) for us in per_email])
    allow = lambda u: safe_get_domain("https://" + u) in KNOWN_SAFE_DOMAINS  # noqa: E731
    uniq = sorted({u for us in per_email for u in us if not allow(u)})

    tok = AutoTokenizer.from_pretrained(str(MODELS["v2"]["url"]))
    model = (
        AutoModelForSequenceClassification.from_pretrained(str(MODELS["v2"]["url"]))
        .to(device)
        .eval()
    )
    scores: dict[str, float] = {}
    with torch.no_grad():
        for i in range(0, len(uniq), 256):
            batch = uniq[i : i + 256]
            enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(
                device
            )
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pr = torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].cpu().numpy()
            scores.update(zip(batch, pr.tolist()))
    max_p = np.array(
        [max([0.01 if allow(u) else scores[u] for u in us]) if us else 0.0 for us in per_email]
    )

    res = {
        "emails_with_urls": int(mask.sum()),
        "emails_with_urls_by_class": {
            c: int((y[mask] == i).sum()) for i, c in enumerate(EMAIL_CLASSES)
        },
        "unique_urls_scored": len(uniq),
        "subset": {"email_only": multiclass_report(y[mask], base[mask], 3)},
        "full": {"email_only": multiclass_report(y, base, 3)},
    }
    for t in (0.80, 0.85, 0.90, 0.95):
        pred = base.copy()
        pred[mask & (max_p >= t)] = 2
        res["subset"][f"override_{t:.2f}"] = multiclass_report(y[mask], pred[mask], 3)
        res["full"][f"override_{t:.2f}"] = multiclass_report(y, pred, 3)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["baselines", "models", "fair", "override"], default=None)
    args = parser.parse_args()
    parts = {
        "baselines": part_baselines,
        "models": part_models,
        "fair": part_fair,
        "override": part_override,
    }
    for name, fn in parts.items():
        if args.part in (None, name):
            print(f"== {name}", flush=True)
            merge_results(name, fn())
    print(f"Results written to {OUT}")


if __name__ == "__main__":
    main()
