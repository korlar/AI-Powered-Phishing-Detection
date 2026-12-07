"""Age and origin of the real emails that v3 adds to the v2 corpus.

Nazario: archive file of each added email (yearly files 2015-2025; undated older mbox files, whose
message Date headers are summarised). PhishFuzzer: upstream Source and Year fields.
phishing_pot: year of the Date header of each added phishing email.
Added emails are matched to the raw records with the same cleaning and near-duplicate key as
src/preprocess/build_v3_email.py. Output: paper_workspace/v3_source_years.json.

Usage:
    python3 scripts/v3_source_years.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from email import message_from_bytes
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.preprocess import build_v3_email as b  # noqa: E402

RAW = ROOT / "data/raw/v3_phishing"
PROC = ROOT / "data/processed_v3"
OUT = ROOT / "paper_workspace/v3_source_years.json"


def header_year(raw: bytes) -> str:
    """Year of the Date header, or 'unknown' when missing or implausible."""
    m = re.search(r"\b(19|20)\d\d\b", str(message_from_bytes(raw).get("Date", "")))
    return m.group(0) if m and 1998 <= int(m.group(0)) <= 2026 else "unknown"


def tally(values: list[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def main() -> None:
    pool = pd.read_csv(PROC / "email_pool.csv")
    test = pd.read_csv(PROC / "email_test.csv")

    naz: dict[str, tuple[str, str]] = {}
    for path in sorted((RAW / "nazario").iterdir()):
        if path.suffix == ".txt" or path.is_dir():
            continue
        for raw in b.read_mbox(path):
            key = b.near_key(b.clean(b.message_body(raw), nazario=True))
            naz.setdefault(key, (path.name, header_year(raw)))
    added = pool[pool["source"] == "Nazario_full"]["text"].map(b.near_key)
    hits = [naz.get(k, ("unmatched", "unknown")) for k in added]
    # yearly archive files state the year; older files are dated by header
    years = [f.split("-")[1] if re.fullmatch(r"phishing-\d{4}", f) else y for f, y in hits]

    pot: dict[str, str] = {}
    for r in json.loads((PROC / "phishing_pot_english.json").read_text()):
        path = next(
            (
                p
                for p in (
                    RAW / "phishing_pot" / r["file"],
                    RAW / "phishing_pot/email" / Path(r["file"]).name,
                )
                if p.exists()
            ),
            None,
        )
        pot.setdefault(
            b.near_key(b.clean(r["body"])), header_year(path.read_bytes()) if path else "unknown"
        )
    sel = pool[(pool["source"] == "phishing_pot") & (pool["label"] == 2)]["text"]
    pot_years = [pot.get(b.near_key(t), "unknown") for t in sel]

    pf: dict[str, tuple[str, str]] = {}
    recs = json.loads((RAW / "phishfuzzer/PhishFuzzer_emails_original_seed_v1.json").read_text())
    for r in recs:
        src = "private" if r["Source"] == "Manual" else "public corpus"
        pf.setdefault(b.near_key(b.clean(b.html_to_text(str(r["Body"])))), (src, str(r["Year"])))

    def pf_tally(d: pd.DataFrame, label: int) -> dict[str, int]:
        t = d[(d["source"] == "PhishFuzzer_seed") & (d["label"] == label)]["text"]
        return tally([" ".join(pf.get(b.near_key(x), ("unmatched", ""))) for x in t])

    pf_ph = pf_tally(pool, 2)
    all_years = years + pot_years
    for k, v in pf_ph.items():
        all_years += [k.split()[-1]] * v
    n = len(all_years)
    recent = sum(y.isdigit() and int(y) >= 2023 for y in all_years)
    old = sum(y.isdigit() and int(y) <= 2008 for y in all_years)
    res = {
        "nazario_added_by_file": tally([f for f, _ in hits]),
        "nazario_added_by_year": tally(years),
        "phishing_pot_added_phishing_by_year": tally(pot_years),
        "phishfuzzer_seed_records": len(recs),
        "phishfuzzer_seed_private": sum(r["Source"] == "Manual" for r in recs),
        "phishfuzzer_pool_phishing": pf_ph,
        "phishfuzzer_pool_legitimate": pf_tally(pool, 0),
        "phishfuzzer_test_legitimate": pf_tally(test, 0),
        "new_phishing": {
            "n": n,
            "years_2023_2026": recent,
            "pct_2023_2026": round(100 * recent / n, 2),
            "up_to_2008": old,
            "pct_up_to_2008": round(100 * old / n, 2),
            "unknown": sum(not y.isdigit() for y in all_years),
        },
    }
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
