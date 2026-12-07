"""Build the v3 email pool: the v2 email corpus plus newly collected real phishing.

v2 (build_v2_corpora.py) is left untouched. v3 adds, on top of data/processed_v2/email_cleaned.csv:

  * Nazario phishing corpus (full archive, 1999-2025, CC BY 4.0), label 2.
  * PhishFuzzer human-written seed emails (Toth et al., CC BY-NC 4.0): Valid -> 0, Spam -> 1,
    Phishing -> 2. Only English records.
  * phishing_pot (CC BY-NC 4.0) English emails (extract_phishing_pot.py), labelled P/S/U
    by file name (data/processed_v3/phishing_pot_labels.json): P -> 2, S -> 1, U excluded.
  * PhishFuzzer LLM-rephrased emails are written to a separate file (email_synthetic.csv)
    and are NOT part of the pool.

Cleaning applied to the new sources (same text form as v2: lowercased body only):
  * HTML stripped; forward headers ("De: ... Assunto:") removed; collector / honeypot addresses
    and names removed so they cannot act as label cues.
  * English filter: >= 20 words and English stop-word share > 0.08.
  * The same address scrub is applied to the v2 rows in the pool: 597 v2 Nazario phishing
    texts contain the collector address (jose@monkey.org), a label shortcut.
  * Near-duplicate key (first 300 alphanumeric characters) removes repeats within the new
    sources and anything already in v2.
  * Texts that end up with more than one label are dropped (as in v2).

No balancing and no split are done here; that is decided after looking at the distribution.

Outputs: data/processed_v3/email_pool.csv (text, label, source, origin),
data/processed_v3/email_synthetic.csv, data/processed_v3/provenance_v3.json.

Usage:
    python3 -m src.preprocess.build_v3_email
"""

from __future__ import annotations

import html
import json
import re
from email import message_from_bytes, policy
from pathlib import Path
from typing import Any

import pandas as pd

V2 = Path("data/processed_v2/email_cleaned.csv")
RAW = Path("data/raw/v3_phishing")
OUT = Path("data/processed_v3")

STOP = set(
    "the and to of you your a in is for that this with on are be it we have will our from or as "
    "by at not can if this an all please has was been us any my me i do".split()
)
SCRUB = [
    r"jose@monkey\.org",
    r"monkey\.org",
    r"phishing@pot",
    r"honey@pot",
    r"rodrigo-?f-?p@hotmail\.com",
    r"merciayanmact(?:@hotmail\.com)?",
    r"wpx@protonmail\.com",
    r"rodrigo-?f-?p",
    r"\brf-peixoto\b",
]
SCRUB_RE = re.compile("|".join(SCRUB), re.I)
NAZARIO_NAME_RE = re.compile(r"\bjose\b", re.I)
FWD_RE = re.compile(r"_{10,}\s*De\s?:.*?(?:Assunto|Objet|Asunto|Subject)\s?:", re.S)
TAG_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>|<[^>]+>", re.S | re.I)


def html_to_text(s: str) -> str:
    return html.unescape(TAG_RE.sub(" ", s))


def message_body(raw: bytes) -> str:
    try:
        msg = message_from_bytes(raw, policy=policy.default)
        part = msg.get_body(preferencelist=("plain", "html"))
        if part is None:
            return ""
        text = part.get_content()
        if part.get_content_type() == "text/html":
            text = html_to_text(text)
        return str(text)
    except Exception:
        return ""


def read_mbox(path: Path) -> list[bytes]:
    """Split an mbox on 'From ' separator lines without decoding (some files are not ASCII)."""
    msgs: list[bytes] = []
    cur: list[bytes] = []
    with open(path, "rb") as fh:
        for line in fh:
            if line.startswith(b"From ") and cur:
                msgs.append(b"".join(cur[1:]))
                cur = []
            cur.append(line)
    if cur:
        msgs.append(b"".join(cur[1:]))
    return msgs


def clean(text: str, nazario: bool = False) -> str:
    text = FWD_RE.sub(" ", text)
    text = SCRUB_RE.sub(" ", text)
    if nazario:
        text = NAZARIO_NAME_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def is_english(text: str) -> bool:
    words = re.findall(r"[a-z']+", text)
    return len(words) >= 20 and sum(w in STOP for w in words) / len(words) > 0.08


def near_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text))[:300]


def load_nazario() -> pd.DataFrame:
    rows = []
    for path in sorted((RAW / "nazario").iterdir()):
        if path.suffix in {".txt"} or path.is_dir():
            continue
        for raw in read_mbox(path):
            rows.append({"text": clean(message_body(raw), nazario=True), "file": path.name})
    d = pd.DataFrame(rows)
    d["label"], d["source"], d["origin"] = 2, "Nazario_full", "real"
    return d


def load_phishfuzzer(name: str, origin: str) -> pd.DataFrame:
    recs = json.loads((RAW / "phishfuzzer" / name).read_text())
    m = {"valid": 0, "spam": 1, "phishing": 2}
    rows = [
        {
            "text": clean(html_to_text(str(r.get("Body", "")))),
            "label": m.get(str(r.get("Type", "")).lower()),
            "pf_source": str(r.get("Source", "")),
            "language": r.get("Language"),
        }
        for r in recs
    ]
    d = pd.DataFrame(rows)
    d = d[d["language"].eq("en") & d["label"].notna()].copy()
    d["label"] = d["label"].astype(int)
    d["source"] = "PhishFuzzer_seed" if origin == "real" else "PhishFuzzer_rephrased"
    d["origin"] = origin
    return d


def load_phishing_pot() -> pd.DataFrame:
    rows = json.loads((OUT / "phishing_pot_english.json").read_text())
    labels = json.loads((OUT / "phishing_pot_labels.json").read_text())
    m = {"P": 2, "S": 1}
    d = pd.DataFrame(
        [
            {"text": clean(r["body"]), "label": m[labels[r["file"]]]}
            for r in rows
            if labels[r["file"]] in m
        ]
    )
    d["source"], d["origin"] = "phishing_pot", "real"
    return d


def counts(d: pd.DataFrame) -> dict[str, int]:
    return {str(k): int(v) for k, v in d["label"].value_counts().sort_index().items()}


def main() -> None:
    v2 = pd.read_csv(V2, keep_default_na=False, dtype={"text": "object"})
    v2["origin"] = "v2"
    naz = v2["source"].isin(["Nazario", "Nazario_5"])
    prov_scrub = int(v2["text"].str.contains(SCRUB_RE).sum())
    v2.loc[naz, "text"] = v2.loc[naz, "text"].map(lambda t: clean(t, nazario=True))
    v2.loc[~naz, "text"] = v2.loc[~naz, "text"].map(clean)
    prov: dict[str, Any] = {"v2": {"rows": len(v2), "class_counts": counts(v2)}, "added": {}}
    prov["v2"]["rows_with_collector_address_scrubbed"] = prov_scrub

    seen = set(v2["text"].astype(str).map(near_key))
    pool = [v2]
    for name, d in (
        ("Nazario_full", load_nazario()),
        ("PhishFuzzer_seed", load_phishfuzzer("PhishFuzzer_emails_original_seed_v1.json", "real")),
        ("phishing_pot", load_phishing_pot()),
    ):
        step: dict[str, Any] = {"raw": len(d), "raw_class_counts": counts(d)}
        d = d[d["text"].map(is_english)]
        step["after_english_filter"] = len(d)
        d = d.assign(key=d["text"].map(near_key))
        d = d.drop_duplicates(subset=["key", "label"])
        step["after_internal_dedup"] = len(d)
        dup_v2 = d["key"].isin(seen)
        step["already_in_pool"] = int(dup_v2.sum())
        d = d[~dup_v2]
        seen |= set(d["key"])
        step["new_rows"] = len(d)
        step["new_class_counts"] = counts(d)
        prov["added"][name] = step
        pool.append(d[["text", "label", "source", "origin"]])

    allrows = pd.concat(pool, ignore_index=True)
    allrows["key"] = allrows["text"].astype(str).map(near_key)
    n_labels = allrows.groupby("key")["label"].nunique()
    conflicted = set(n_labels[n_labels > 1].index)
    final = allrows[~allrows["key"].isin(conflicted)].drop(columns="key")
    prov["texts_dropped_for_conflicting_labels"] = len(conflicted)
    prov["pool_rows"] = len(final)
    prov["pool_class_counts"] = counts(final)
    prov["pool_class_share_pct"] = {
        k: round(100 * v / len(final), 2) for k, v in counts(final).items()
    }
    prov["pool_class_counts_by_origin"] = {o: counts(g) for o, g in final.groupby("origin")}
    prov["phishing_by_source"] = {
        str(k): int(v) for k, v in final[final["label"] == 2]["source"].value_counts().items()
    }

    syn = load_phishfuzzer("PhishFuzzer_emails_entity_rephrased_v1.json", "synthetic")
    syn = syn[syn["text"].map(is_english)]
    syn = syn.assign(key=syn["text"].map(near_key)).drop_duplicates(subset=["key", "label"])
    syn = syn[~syn["key"].isin(set(final["text"].astype(str).map(near_key)))]
    prov["synthetic_separate"] = {"rows": len(syn), "class_counts": counts(syn)}

    OUT.mkdir(parents=True, exist_ok=True)
    final.to_csv(OUT / "email_pool.csv", index=False)
    syn[["text", "label", "source", "origin"]].to_csv(OUT / "email_synthetic.csv", index=False)
    (OUT / "provenance_v3.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
