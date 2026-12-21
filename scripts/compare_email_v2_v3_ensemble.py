"""Compare v2, v3 and the mean of their probabilities as the app's email model.

Thresholds are tuned on v3-validation emails that are in neither the v2 nor the v3 training
split (near-duplicate key), then applied once to the v3-test emails that meet the same condition.

Tuning rules, fixed before looking at results (phishing threshold only):
  budget  (primary)   highest phishing recall with <= 0.5% of non-phishing flagged as phishing
  f1      (secondary) highest phishing F1
Below the phishing threshold a tuned system picks the larger of P(legitimate), P(spam).
"app_0.70" is the rule the backend uses now (email_threshold_pred).

GPU for the validation probabilities (cached), CPU for the rest.
Output: paper_workspace/email_ensemble_comparison.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_v2 import _f1s, email_threshold_pred  # noqa: E402
from evaluate_v3_email import CACHE, MODELS, NEW_SOURCES, TRAIN_CSV, key  # noqa: E402
from reproduce_benchmarks import get_full_test_probabilities  # noqa: E402

TOK = ROOT / "data/tokenized_v3/email"
OUT = ROOT / "paper_workspace/email_ensemble_comparison.json"
BUDGET = 0.005
GRID = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), 1 - np.logspace(-2, -5, 61)]))


def val_probs(m: str) -> np.ndarray:
    f = CACHE / f"{m}_on_v3_validation.npy"
    if not f.exists():
        probs, y, secs = get_full_test_probabilities(MODELS[m], TOK / "validation", batch_size=64)
        np.save(f, probs)
        np.save(CACHE / "labels_v3_validation.npy", y)
        print(f"{m} validation scored in {secs:.0f} s", flush=True)
    return np.load(f)


def tuned_pred(p: np.ndarray, t: float) -> np.ndarray:
    return np.where(p[:, 2] >= t, 2, p[:, :2].argmax(1))


def conf(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.bincount(y * 3 + pred, minlength=9).reshape(3, 3)


def metrics(cm: np.ndarray) -> dict:
    n = np.maximum(cm.sum(1), 1)
    return {
        "phishing_recall": cm[2, 2] / n[2],
        "phishing_precision": cm[2, 2] / max(cm[:, 2].sum(), 1),
        "phishing_f1": _f1s(cm)[2],
        "non_phishing_flagged": cm[:2, 2].sum() / max(cm[:2].sum(), 1),
        "legit_recall": cm[0, 0] / n[0],
        "legit_to_phishing": cm[0, 2] / n[0],
        "spam_recall": cm[1, 1] / n[1],
        "phishing_called_legit": cm[2, 0] / n[2],
        "macro_f1": _f1s(cm).mean(),
        "accuracy": np.trace(cm) / cm.sum(),
    }


def tune(y: np.ndarray, p: np.ndarray) -> dict:
    ms = [metrics(conf(y, tuned_pred(p, t))) for t in GRID]
    ok = [i for i, m in enumerate(ms) if m["non_phishing_flagged"] <= BUDGET]
    b = max(ok, key=lambda i: (ms[i]["phishing_recall"], GRID[i]))
    f = max(range(len(GRID)), key=lambda i: ms[i]["phishing_f1"])
    return {"budget": float(GRID[b]), "f1": float(GRID[f])}


def main() -> None:
    train = {}
    for m in ("v2", "v3"):
        t = pd.read_csv(TRAIN_CSV[m], usecols=["text"], keep_default_na=False, dtype=str)
        train[m] = set(t["text"].map(key))
    data = {}
    for split in ("validation", "test"):
        ds = load_from_disk(str(TOK / split)).select_columns(["text", "label", "source"])
        d = ds.to_pandas()
        y = d["label"].to_numpy()
        if split == "validation":
            p = {m: val_probs(m) for m in ("v2", "v3")}
        else:
            p = {m: np.load(CACHE / f"{m}_on_v3_test.npy") for m in ("v2", "v3")}
        assert (np.load(CACHE / f"labels_v3_{split}.npy") == y).all(), "label order mismatch"
        p["average"] = (p["v2"] + p["v3"]) / 2
        k = d["text"].map(key)
        keep = ~(k.isin(train["v2"]) | k.isin(train["v3"])).to_numpy()
        data[split] = (
            y[keep],
            {m: v[keep] for m, v in p.items()},
            d["source"].astype(str).to_numpy()[keep],
        )
    yv, pv, _ = data["validation"]
    yt, pt, st = data["test"]

    thr = {m: tune(yv, pv[m]) for m in pv}
    preds = {}
    for m in pt:
        preds[f"{m}|app_0.70"] = email_threshold_pred(pt[m])
        preds[f"{m}|argmax"] = pt[m].argmax(1)
        for r, t in thr[m].items():
            preds[f"{m}|{r}"] = tuned_pred(pt[m], t)
    a2, a3 = pt["v2"].argmax(1), pt["v3"].argmax(1)
    nonp = tuned_pred(pt["average"], 2.0)
    preds["either|argmax"] = np.where((a2 == 2) | (a3 == 2), 2, nonp)
    preds["both|argmax"] = np.where((a2 == 2) & (a3 == 2), 2, nonp)

    new = np.isin(st, NEW_SOURCES)
    res = {
        "sizes": {
            s: {"n": len(d[0]), "legit_spam_phishing": np.bincount(d[0], minlength=3).tolist()}
            for s, d in data.items()
        },
        "budget": BUDGET,
        "thresholds_from_validation": thr,
        "phishing_pr_auc_test": {
            m: float(average_precision_score(yt == 2, p[:, 2])) for m, p in pt.items()
        },
        "test": {},
    }
    for name, pr in preds.items():
        cm = conf(yt, pr)
        res["test"][name] = {
            **{k: float(v) for k, v in metrics(cm).items()},
            "confusion_matrix": cm.tolist(),
            "phishing_recall_new_sources": float((pr[new & (yt == 2)] == 2).mean()),
            "phishing_recall_old_sources": float((pr[~new & (yt == 2)] == 2).mean()),
        }
    res["test_phishing_new_old"] = [int((new & (yt == 2)).sum()), int((~new & (yt == 2)).sum())]

    pairs = [
        ("average|budget", "v3|budget"),
        ("average|f1", "v3|f1"),
        ("v3|budget", "v3|app_0.70"),
        ("average|budget", "v3|app_0.70"),
    ]
    rng = np.random.default_rng(42)
    draws = {p: {} for p in pairs}
    for _ in range(1000):
        i = rng.integers(0, len(yt), len(yt))
        for a, b in pairs:
            ma, mb = metrics(conf(yt[i], preds[a][i])), metrics(conf(yt[i], preds[b][i]))
            for q in ma:
                draws[a, b].setdefault(q, []).append(ma[q] - mb[q])
    res["paired_bootstrap_95ci"] = {
        f"{a} minus {b}": {q: np.percentile(v, [2.5, 97.5]).tolist() for q, v in d.items()}
        for (a, b), d in draws.items()
    }
    OUT.write_text(json.dumps(res, indent=2))

    print(json.dumps({k: v for k, v in res.items() if k not in ("test", "paired_bootstrap_95ci")}))
    t = pd.DataFrame(res["test"]).T
    print((t.drop(columns="confusion_matrix").astype(float) * 100).round(2).to_string())
    print(t["confusion_matrix"].to_string())
    for k, v in res["paired_bootstrap_95ci"].items():
        print(k, {q: [round(100 * x, 2) for x in c] for q, c in v.items()})


if __name__ == "__main__":
    main()
