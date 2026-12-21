"""Step 9: compare v2, first v3, retrained v3 and v3 + the author's own emails (v3_own) on the same tests.

Test sets (none used in training of any of the four models, except where noted):
  v3_test        62,185 emails, identical rows for all v3 models (v2 saw much of it in training: leak)
  modern_test    2,604 held-out modern legitimate emails (systems, senders, lists not in training)
  phishplens_en  PhishPLENS English emails (real, 2022-2026)
  written        40 legitimate + 20 phishing emails written before any model was run
  phishfuzzer    1,000 per class of the AI-rephrased PhishFuzzer emails (seed 42)
  own_test       319 of the author's own emails from 69 senders that are in no training or validation set
The label is the highest-scoring class (argmax), as in the app.

Two parts:
  --public   (Claude may run this: public data only) scores v2 / v3 / v3_retrained on the public sets
             and caches probabilities in data/processed_v3r/eval_probs/.
  (default)  (THE AUTHOR runs this: reads private_email/) scores v3_own on the public sets and all four
             models on own_test, then writes paper_workspace/v3_own_results.json.

PRIVACY: own_test text is read in memory only. Nothing is written or printed except counts and scores:
no text, no subjects, no sender domains. Probabilities for own_test are not saved. Errors print their type only.

Usage:
    python3 scripts/evaluate_v3_own.py --public      # once (Claude)
    python3 scripts/evaluate_v3_own.py               # author, after training
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "paper_workspace/app_email_check")]

from evaluate_v3_retrained import cm, metrics, phishplens  # noqa: E402

PUBLIC = {
    "v2": ROOT / "models/email-roberta-v2",
    "v3": ROOT / "models/email-roberta-v3",
    "v3_retrained": ROOT / "models/email-roberta-v3-retrained",
}
OWN_MODEL = ROOT / "private_email/models/email-roberta-v3-own"
OWN_TEST = ROOT / "private_email/data_v3o/own_test.csv"
CACHE = ROOT / "data/processed_v3r/eval_probs"
OLD_CACHE = ROOT / "data/processed_v3/eval_probs"
OUT = ROOT / "paper_workspace/v3_own_results.json"
ORDER = ["v2", "v3", "v3_retrained", "v3_own"]
SETS = ["v3_test", "modern_test", "phishplens_en", "written", "phishfuzzer_synthetic"]


def public_sets() -> dict[str, tuple[list[str], np.ndarray]]:
    """Text sets other than v3_test (which is scored from its tokenized split)."""
    import emails as written  # paper_workspace/app_email_check/emails.py

    mt = pd.read_csv(ROOT / "data/processed_v3r/modern_test.csv", keep_default_na=False)
    pl_t, pl_y = phishplens()
    syn = pd.read_csv(ROOT / "data/processed_v3/email_synthetic.csv", keep_default_na=False)
    syn = pd.concat([g.sample(1000, random_state=42) for _, g in syn.groupby("label")])
    wr = [t.lower() for t in list(written.LEGIT.values()) + list(written.PHISH.values())]
    return {
        "modern_test": (mt["text"].tolist(), np.zeros(len(mt), int)),
        "phishplens_en": (pl_t, pl_y),
        "written": (wr, np.array([0] * len(written.LEGIT) + [2] * len(written.PHISH))),
        "phishfuzzer_synthetic": (syn["text"].tolist(), syn["label"].to_numpy()),
    }


def v3_test_probs(model: Path) -> np.ndarray:
    from reproduce_benchmarks import get_full_test_probabilities

    probs, y = get_full_test_probabilities(model, ROOT / "data/tokenized_v3r/email/test")[:2]
    assert (np.asarray(y) == np.load(OLD_CACHE / "labels_v3_test.npy")).all(), "test rows differ"
    return np.asarray(probs)


def part_public() -> None:
    from evaluate_v3_email import score_texts

    CACHE.mkdir(parents=True, exist_ok=True)
    sets = public_sets()
    for name, (_, y) in sets.items():
        np.save(CACHE / f"labels_{name}.npy", y)
    np.save(CACHE / "labels_v3_test.npy", np.load(OLD_CACHE / "labels_v3_test.npy"))
    for m, path in PUBLIC.items():
        f = CACHE / f"{m}_on_v3_test.npy"
        if not f.exists():
            old = OLD_CACHE / f"{m}_on_v3_test.npy"
            np.save(f, np.load(old) if old.exists() else v3_test_probs(path))
        for name, (texts, _) in sets.items():
            f = CACHE / f"{m}_on_{name}.npy"
            if not f.exists():
                np.save(f, score_texts(path, texts))
        print(m, "cached", flush=True)


def bootstrap(y: np.ndarray, a: np.ndarray, b: np.ndarray, keys: list[str], n: int = 1000) -> dict:
    """95% CI of (b - a) for each metric, paired resampling of emails."""
    rng = np.random.default_rng(42)
    d: dict = {k: [] for k in keys}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        ma, mb = all_metrics(y[i], a[i]), all_metrics(y[i], b[i])
        for k in keys:
            d[k].append(mb[k] - ma[k])
    return {k: [round(float(x), 6) for x in np.percentile(v, [2.5, 97.5])] for k, v in d.items()}


def all_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    c = cm(y, p)
    r: dict = metrics(c)
    r["legit_to_spam"] = float(c[0, 1] / max(c[0].sum(), 1))
    return r


def part_author() -> None:
    from evaluate_v3_email import score_texts

    for need in (
        OWN_MODEL / "model.safetensors",
        OWN_TEST,
        CACHE / "v3_retrained_on_modern_test.npy",
    ):
        if not need.exists():
            sys.exit(f"Missing: {need.relative_to(ROOT)}")
    res: dict = {
        "models": {
            **{k: str(v.relative_to(ROOT)) for k, v in PUBLIC.items()},
            "v3_own": "private (not released)",
        },  # fmt: skip
        "note": "argmax labels; v2 trained on much of v3_test (leak); own_test = author's held-out senders",
    }
    probs: dict = {}
    texts_by_set = public_sets()
    for name in SETS:
        y = np.load(CACHE / f"labels_{name}.npy")
        probs[name] = {m: np.load(CACHE / f"{m}_on_{name}.npy") for m in PUBLIC}
        print(name, "scoring v3_own...", flush=True)
        if name == "v3_test":
            probs[name]["v3_own"] = v3_test_probs(OWN_MODEL)
        else:
            texts, y2 = texts_by_set[name]
            assert (y2 == y).all(), f"{name}: rows differ from the cache"
            probs[name]["v3_own"] = score_texts(OWN_MODEL, texts)
        pred = {m: p.argmax(1) for m, p in probs[name].items()}
        res[name] = {"n": len(y), "class_counts": np.bincount(y, minlength=3).tolist()}
        res[name].update({m: all_metrics(y, pred[m]) for m in ORDER})
        keys = ["phishing_recall", "phishing_precision", "legit_to_phishing", "spam_to_phishing", "macro_f1"]  # fmt: skip
        if name == "modern_test":
            keys = ["legit_to_phishing", "legit_to_spam", "legit_recall"]
        res[name]["ci95_v3_own_minus_v3_retrained"] = bootstrap(y, pred["v3_retrained"], pred["v3_own"], keys)  # fmt: skip

    # own_test: read in memory only; never saved or printed except counts.
    ot = pd.read_csv(OWN_TEST, keep_default_na=False)
    texts, cats = ot["text"].tolist(), ot["category"].to_numpy()
    y = np.zeros(len(ot), int)
    del ot
    r: dict = {"n": len(y), "by_category_n": {c: int((cats == c).sum()) for c in sorted(set(cats))}}
    pred = {}
    for m in ORDER:
        print("own_test scoring", m, flush=True)
        pred[m] = score_texts(OWN_MODEL if m == "v3_own" else PUBLIC[m], texts).argmax(1)
        r[m] = all_metrics(y, pred[m])
        r[m]["by_category"] = {
            c: {
                "called_phishing": int((pred[m][cats == c] == 2).sum()),
                "called_spam": int((pred[m][cats == c] == 1).sum()),
            }  # fmt: skip
            for c in sorted(set(cats))
        }
    del texts
    keys = ["legit_to_phishing", "legit_to_spam", "legit_recall"]
    r["ci95_v3_own_minus_v3_retrained"] = bootstrap(y, pred["v3_retrained"], pred["v3_own"], keys)
    r["ci95_v3_own_minus_v2"] = bootstrap(y, pred["v2"], pred["v3_own"], keys)
    r["ci_note"] = (
        "email-level bootstrap; emails from one sender are related, so true intervals are wider"
    )
    res["own_test"] = r

    OUT.write_text(json.dumps(res, indent=2))
    show = ["phishing_recall", "phishing_precision", "legit_to_phishing", "legit_to_spam", "spam_to_phishing", "macro_f1"]  # fmt: skip
    rows = [
        {"set": s, "model": m, **{k: round(100 * res[s][m][k], 2) for k in show}}
        for s in [*SETS, "own_test"]
        for m in ORDER
    ]
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nown_test by category (called phishing / called spam):")
    for m in ORDER:
        print(
            " ",
            m,
            {c: (v["called_phishing"], v["called_spam"]) for c, v in r[m]["by_category"].items()},
        )
    print("\n95% CI, v3_own minus v3_retrained (percentage points):")
    for s in [*SETS, "own_test"]:
        print(" ", s, {k: [round(100 * x, 2) for x in v] for k, v in res[s]["ci95_v3_own_minus_v3_retrained"].items()})  # fmt: skip
    print(f"\nSaved scores only to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    if "--public" in sys.argv:
        part_public()
    else:
        try:
            part_author()
        except SystemExit:
            raise
        except Exception as e:  # never show a traceback: it could quote email text
            sys.exit(
                f"Stopped with {type(e).__name__} (details hidden for privacy). Tell Claude the error type."
            )
