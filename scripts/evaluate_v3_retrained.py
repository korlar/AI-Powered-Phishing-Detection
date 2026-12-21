"""Compare the first v3 email model with the retrained one (modern legitimate email added).

Test sets (none used in training):
  v3_test        data/tokenized_v3r/email/test, identical rows to the first v3 test split
  modern_test    held-out systems, senders and mailing lists (all Legitimate; build_v3_retrain.py)
  phishplens_en  PhishPLENS English emails (real, 2022-2026; Zenodo 23579138)
  written        40 legitimate + 20 phishing emails written before any model was run
                 (paper_workspace/app_email_check/emails.py)
  phishfuzzer    1,000 per class of the AI-rephrased PhishFuzzer emails (seed 42, as the app test)
The app's label is the highest-scoring class (argmax), so that is what is reported.
Output: paper_workspace/v3_retrained_results.json
"""

import email
import json
import sys
import zipfile
from email import policy
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "paper_workspace/app_email_check")]

from evaluate_v3_email import score_texts  # noqa: E402
from reproduce_benchmarks import get_full_test_probabilities  # noqa: E402

from src.preprocess.build_v3_email import clean  # noqa: E402
from src.preprocess.email_parser import html_to_text  # noqa: E402

MODELS = {"v3": ROOT / "models/email-roberta-v3", "v3_retrained": ROOT / "models/email-roberta-v3-retrained"}  # fmt: skip
CACHE = ROOT / "data/processed_v3/eval_probs"
OUT = ROOT / "paper_workspace/v3_retrained_results.json"
NAMES = ["Legitimate", "Spam", "Phishing"]


def cm(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.bincount(y * 3 + p, minlength=9).reshape(3, 3)


def metrics(c: np.ndarray) -> dict:
    f1 = []
    for k in range(3):
        pr, rc = c[k, k] / max(c[:, k].sum(), 1), c[k, k] / max(c[k].sum(), 1)
        f1.append(2 * pr * rc / max(pr + rc, 1e-12))
    return {
        "accuracy": float(np.trace(c) / c.sum()),
        "macro_f1": float(np.mean(f1)),
        "phishing_recall": float(c[2, 2] / max(c[2].sum(), 1)),
        "phishing_precision": float(c[2, 2] / max(c[:, 2].sum(), 1)),
        "legit_recall": float(c[0, 0] / max(c[0].sum(), 1)),
        "legit_to_phishing": float(c[0, 2] / max(c[0].sum(), 1)),
        "spam_to_phishing": float(c[1, 2] / max(c[1].sum(), 1)),
        "confusion_matrix": c.tolist(),
    }


def phishplens() -> tuple[list[str], np.ndarray]:
    z = zipfile.ZipFile(ROOT / "data/modern_email_sources/PhishPLENS.zip")
    lab = {"ham": 0, "spam": 1, "phishing": 2}
    texts, ys = [], []
    for part in ("university", "private"):
        rows = pd.read_csv(z.open(f"{part}/labels_{part}.csv"), keep_default_na=False)
        for r in rows[rows["language"].str.strip().str.lower() == "en"].itertuples():
            m = email.message_from_bytes(z.read(f"{part}/EN/{r.file}"), policy=policy.default)
            b = m.get_body(("plain", "html"))
            try:
                t = b.get_content() if b is not None else ""
            except Exception:
                t = (b.get_payload(decode=True) or b"").decode("utf8", "replace")
            if b is not None and b.get_content_type() == "text/html":
                t = html_to_text(t)
            if len(t.strip()) > 20:
                texts.append(clean(f"{m['subject'] or ''} {t}"))
                ys.append(lab[r.classification.strip().lower()])
    return texts, np.array(ys)


def bootstrap(y: np.ndarray, a: np.ndarray, b: np.ndarray, n: int = 1000) -> dict:
    rng = np.random.default_rng(42)
    keys = ["phishing_recall", "phishing_precision", "legit_to_phishing", "spam_to_phishing", "macro_f1"]  # fmt: skip
    d: dict = {k: [] for k in keys}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        ma, mb = metrics(cm(y[i], a[i])), metrics(cm(y[i], b[i]))
        for k in keys:
            d[k].append(mb[k] - ma[k])
    return {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in d.items()}


def main() -> None:
    import emails as written  # paper_workspace/app_email_check/emails.py

    res: dict = {"models": {k: str(v.relative_to(ROOT)) for k, v in MODELS.items()}}
    probs, y = get_full_test_probabilities(MODELS["v3_retrained"], ROOT / "data/tokenized_v3r/email/test")[:2]  # fmt: skip
    old = np.load(CACHE / "v3_on_v3_test.npy")
    assert (np.load(CACHE / "labels_v3_test.npy") == y).all(), "test rows differ"
    pa, pb = old.argmax(1), probs.argmax(1)
    res["v3_test"] = {"n": len(y), "v3": metrics(cm(y, pa)), "v3_retrained": metrics(cm(y, pb)),
                      "difference_95ci_retrained_minus_v3": bootstrap(y, pa, pb)}  # fmt: skip

    mt = pd.read_csv(ROOT / "data/processed_v3r/modern_test.csv", keep_default_na=False)
    pl_t, pl_y = phishplens()
    syn = pd.read_csv(ROOT / "data/processed_v3/email_synthetic.csv", keep_default_na=False)
    syn = pd.concat([g.sample(1000, random_state=42) for _, g in syn.groupby("label")])
    wr = list(written.LEGIT.values()) + list(written.PHISH.values())
    sets = {
        "modern_test": (mt["text"].tolist(), np.zeros(len(mt), int)),
        "phishplens_en": (pl_t, pl_y),
        "written": (
            [t.lower() for t in wr],
            np.array([0] * len(written.LEGIT) + [2] * len(written.PHISH)),
        ),  # fmt: skip
        "phishfuzzer_synthetic": (syn["text"].tolist(), syn["label"].to_numpy()),
    }
    for name, (texts, yy) in sets.items():
        r: dict = {"n": len(yy), "class_counts": np.bincount(yy, minlength=3).tolist()}
        for m, path in MODELS.items():
            p = score_texts(path, texts).argmax(1)
            r[m] = metrics(cm(yy, p))
            if name == "modern_test":
                r[m]["called_phishing_by_source"] = {s: int((p[(mt["source"] == s).to_numpy()] == 2).sum()) for s in mt["source"].unique()}  # fmt: skip
            if name == "written":
                r[m]["wrong"] = [n for n, t, p_ in zip(list(written.LEGIT) + list(written.PHISH), yy, p) if p_ != t]  # fmt: skip
        res[name] = r
        print(name, "done", flush=True)
    OUT.write_text(json.dumps(res, indent=2))
    rows = []
    for name in ["v3_test", *sets]:
        for m in MODELS:
            x = res[name][m]
            rows.append({"set": name, "model": m, **{k: round(100 * v, 2) for k, v in x.items() if isinstance(v, float)}})  # fmt: skip
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(res["v3_test"]["difference_95ci_retrained_minus_v3"]))
    print(json.dumps({m: res["modern_test"][m]["called_phishing_by_source"] for m in MODELS}))
    print(json.dumps({m: res["written"][m]["wrong"] for m in MODELS}))


def add_v2() -> None:
    """Score the v2 model (the app default) on the same sets and add it to the existing JSON."""
    import emails as written

    res = json.loads(OUT.read_text())
    v2 = ROOT / "models/email-roberta-v2"
    res["models"]["v2"] = str(v2.relative_to(ROOT))
    y = np.load(CACHE / "labels_v3_test.npy")
    res["v3_test"]["v2"] = metrics(cm(y, np.load(CACHE / "v2_on_v3_test.npy").argmax(1)))
    res["v3_test"]["v2_note"] = (
        "v2 was trained on much of the v3 test set (leak), so its v3_test numbers are optimistic"
    )
    mt = pd.read_csv(ROOT / "data/processed_v3r/modern_test.csv", keep_default_na=False)
    pl_t, pl_y = phishplens()
    syn = pd.read_csv(ROOT / "data/processed_v3/email_synthetic.csv", keep_default_na=False)
    syn = pd.concat([g.sample(1000, random_state=42) for _, g in syn.groupby("label")])
    names = list(written.LEGIT) + list(written.PHISH)
    wr = [t.lower() for t in list(written.LEGIT.values()) + list(written.PHISH.values())]
    sets = {
        "modern_test": (mt["text"].tolist(), np.zeros(len(mt), int)),
        "phishplens_en": (pl_t, pl_y),
        "written": (wr, np.array([0] * len(written.LEGIT) + [2] * len(written.PHISH))),
        "phishfuzzer_synthetic": (syn["text"].tolist(), syn["label"].to_numpy()),
    }
    for name, (texts, yy) in sets.items():
        p = score_texts(v2, texts).argmax(1)
        res[name]["v2"] = metrics(cm(yy, p))
        if name == "modern_test":
            res[name]["v2"]["called_phishing_by_source"] = {s: int((p[(mt["source"] == s).to_numpy()] == 2).sum()) for s in mt["source"].unique()}  # fmt: skip
        if name == "written":
            res[name]["v2"]["wrong"] = [n for n, t, p_ in zip(names, yy, p) if p_ != t]
        print(name, "done", flush=True)
    OUT.write_text(json.dumps(res, indent=2))
    rows = []
    for name in ["v3_test", *sets]:
        for m in ["v2", "v3", "v3_retrained"]:
            x = res[name][m]
            rows.append({"set": name, "model": m, **{k: round(100 * v, 2) for k, v in x.items() if isinstance(v, float)}})  # fmt: skip
    print(pd.DataFrame(rows).to_string(index=False))
    print(
        json.dumps(
            {
                m: res["modern_test"][m]["called_phishing_by_source"]
                for m in ["v2", "v3", "v3_retrained"]
            }
        )
    )
    print(json.dumps({m: res["written"][m]["wrong"] for m in ["v2", "v3", "v3_retrained"]}))


if __name__ == "__main__":
    import sys

    add_v2() if "--add-v2" in sys.argv else main()
