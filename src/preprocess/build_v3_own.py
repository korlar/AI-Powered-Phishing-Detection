"""Steps 4-5: add the author's own (scrubbed) emails to the retrained-v3 training data, privately.

Reads  data/processed_v3r/email_{train,validation,test}.csv  (retrained v3 splits)
       private_email/cleaned/own_emails.csv                  (from import_own_emails.py)
Writes private_email/data_v3o/email_{train,validation,test}.csv, own_test.csv, provenance.json
       (inside private_email/, because the files contain the author's email; never in data/).

What it does, step by step (each step prints its counts):
  1. Drops own emails that are already in the v3 data (same near-duplicate key).
  2. Splits own emails BY SENDER DOMAIN: about 20% of emails go to test, 10% to validation, 70% to
     training, and no sender is in more than one part. The test then asks: does the model cope with
     senders it has never seen?
  3. Caps each sender's emails in training (default 50), so one bank or shop cannot dominate.
  4. Swaps the own training emails in for the same number of OLDER legitimate emails (origin v2),
     so the Legitimate class stays at 24,500: class sizes and class weights are unchanged.
  5. Validation = retrained-v3 validation + own validation senders.
     Test = retrained-v3 test (unchanged) and, separately, own_test.csv (held-out senders).

PRIVACY: prints counts only (no text, no names, no sender domains).

Usage (run it yourself):
    python3 -m src.preprocess.build_v3_own [--test-share 0.2] [--val-share 0.1] [--per-sender-cap 50] [--max-own 3000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.preprocess.build_v3_email import near_key

ROOT = Path(__file__).resolve().parents[2]
V3R = ROOT / "data/processed_v3r"
OWN = ROOT / "private_email/cleaned/own_emails.csv"
OUT = ROOT / "private_email/data_v3o"
COLS = ["text", "label", "source", "origin"]
SEED = 42


def split_senders(d: pd.DataFrame, test_share: float, val_share: float) -> pd.Series:
    """Shuffle sender domains, then fill test, validation, train by email count."""
    sizes = d["sender_domain"].value_counts().sample(frac=1, random_state=SEED)
    cum = sizes.cumsum() / sizes.sum()
    part = pd.Series("train", index=sizes.index)
    part[cum <= test_share] = "test"
    part[(cum > test_share) & (cum <= test_share + val_share)] = "validation"
    return d["sender_domain"].map(part)


def rows(x: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"text": x["text"], "label": 0, "source": "own_email", "origin": "own"})


def build(own: pd.DataFrame, tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, a: argparse.Namespace, out: Path) -> dict:  # fmt: skip
    info: dict = {"settings": {k: getattr(a, k) for k in ("test_share", "val_share", "per_sender_cap", "max_own")}}  # fmt: skip
    vc = own["sender_domain"].value_counts()
    info["1_own_emails_after_cleaning"] = {
        "emails": len(own),
        "sender_domains": int(own["sender_domain"].nunique()),
        "by_category": own["category"].value_counts().to_dict(),
        "biggest_sender_share_pct": round(100 * vc.iloc[0] / len(own), 1) if len(own) else 0,
    }

    known = set(pd.concat([tr, va, te])["text"].map(near_key))
    own = own.assign(key=own["text"].map(near_key))
    dup = own["key"].isin(known) | own["key"].duplicated()
    own = own[~dup].copy()
    info["1_dropped_already_in_v3_or_repeated"] = int(dup.sum())

    own["part"] = split_senders(own, a.test_share, a.val_share)
    info["2_split_by_sender"] = {
        p: {
            "emails": int((own["part"] == p).sum()),
            "senders": int(own.loc[own["part"] == p, "sender_domain"].nunique()),
        }  # fmt: skip
        for p in ("train", "validation", "test")
    }

    otr = own[own["part"] == "train"]
    capped = pd.concat([g.sample(min(len(g), a.per_sender_cap), random_state=SEED) for _, g in otr.groupby("sender_domain")]) if len(otr) else otr  # fmt: skip
    capped = capped.sample(min(len(capped), a.max_own), random_state=SEED)
    info["3_train_after_per_sender_cap"] = {"before": len(otr), "after": len(capped)}

    old_legit = tr[(tr["label"] == 0) & (tr["origin"] == "v2")]
    n = len(capped)
    if n > len(old_legit):
        sys.exit("More own emails than older legitimate emails to swap: lower --max-own.")
    drop = old_legit.sample(n, random_state=SEED).index
    new_tr = pd.concat([tr.drop(index=drop)[COLS], rows(capped)]).sample(frac=1, random_state=SEED)
    new_va = pd.concat([va[COLS], rows(own[own["part"] == "validation"])]).sample(frac=1, random_state=SEED)  # fmt: skip
    ot = own[own["part"] == "test"]
    own_test = rows(ot).assign(category=ot["category"])

    k_tr, k_te = set(new_tr["text"].map(near_key)), set(own_test["text"].map(near_key))
    k_va = set(rows(own[own["part"] == "validation"])["text"].map(near_key))
    assert not (k_tr & k_te or k_tr & k_va or k_va & k_te), (
        "overlap between own train/validation/test"
    )
    assert not (set(otr["sender_domain"]) & set(ot["sender_domain"])), (
        "a sender is in both train and test"
    )

    out.mkdir(parents=True, exist_ok=True)
    new_tr.to_csv(out / "email_train.csv", index=False)
    new_va.to_csv(out / "email_validation.csv", index=False)
    te[COLS].to_csv(out / "email_test.csv", index=False)
    own_test.to_csv(out / "own_test.csv", index=False)

    info["4_training_set"] = {
        "old_legitimate_swapped_out": n,
        "class_counts": {
            int(k): int(v) for k, v in new_tr["label"].value_counts().sort_index().items()
        },
        "legitimate_by_origin": new_tr.loc[new_tr["label"] == 0, "origin"].value_counts().to_dict(),
    }
    info["5_validation_class_counts"] = {int(k): int(v) for k, v in new_va["label"].value_counts().sort_index().items()}  # fmt: skip
    info["5_test_rows_unchanged"] = len(te)
    info["5_own_test_held_out_senders"] = {"emails": len(own_test), "by_category": own_test["category"].value_counts().to_dict()}  # fmt: skip
    (out / "provenance.json").write_text(json.dumps(info, indent=2))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Add the author's own emails to the v3 training data")
    ap.add_argument("--test-share", type=float, default=0.2)
    ap.add_argument("--val-share", type=float, default=0.1)
    ap.add_argument("--per-sender-cap", type=int, default=50)
    ap.add_argument("--max-own", type=int, default=3000, help="most own emails used in training")
    ap.add_argument("--own", type=Path, default=OWN, help=argparse.SUPPRESS)  # for tests
    ap.add_argument("--v3r", type=Path, default=V3R, help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, default=OUT, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if not a.own.exists():
        sys.exit("private_email/cleaned/own_emails.csv not found: run import_own_emails first.")
    own = pd.read_csv(a.own, keep_default_na=False)
    tr, va, te = (pd.read_csv(a.v3r / f"email_{s}.csv", keep_default_na=False) for s in ("train", "validation", "test"))  # fmt: skip
    try:
        info = build(own, tr, va, te, a, a.out)
    except AssertionError as e:
        sys.exit(f"Check failed: {e}")
    except Exception as e:  # no traceback: it could quote email content
        sys.exit(f"Stopped with {type(e).__name__} (details hidden for privacy).")
    print("COUNTS (safe to share):")
    print(json.dumps(info, indent=2))
    print(f"\nPrivate files written to {a.out}/")


if __name__ == "__main__":
    main()
