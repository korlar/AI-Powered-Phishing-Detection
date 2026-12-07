"""Extract the unique English emails of phishing_pot (the messages that were labelled for v3).

Reads the .eml files of https://github.com/rf-peixoto/phishing_pot (commit 78be141) from
data/raw/v3_phishing/phishing_pot/email/ and writes data/processed_v3/phishing_pot_english.json
(id, file, subject, body). That file contains email text and is not redistributed. The labels are
in data/processed_v3/phishing_pot_labels.json ({file name: "P" | "S" | "U"}), so cloning the
upstream repository and running this script rebuilds the labelled set.

Usage:
    python3 -m src.preprocess.extract_phishing_pot
"""

from __future__ import annotations

import html
import json
import re
from email import message_from_bytes, policy
from email.message import EmailMessage
from pathlib import Path
from typing import cast

RAW = Path("data/raw/v3_phishing/phishing_pot/email")
OUT = Path("data/processed_v3/phishing_pot_english.json")
LABELS = Path("data/processed_v3/phishing_pot_labels.json")
STOP = set("the and your you to of is for this account please our we in on with".split())


def body_text(msg: EmailMessage) -> str:
    try:
        part = msg.get_body(preferencelist=("plain", "html"))
        if part is None:
            return ""
        text = str(part.get_content())
        if part.get_content_type() == "text/html":
            text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
            text = html.unescape(re.sub(r"<[^>]+>", " ", text))
        return re.sub(r"\s+", " ", text).strip()
    except Exception:
        return ""


def extract() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for path in sorted(RAW.glob("*.eml")):
        try:
            msg = cast(EmailMessage, message_from_bytes(path.read_bytes(), policy=policy.default))
            subject = re.sub(r"\s+", " ", str(msg.get("Subject") or "")).strip()
        except Exception:
            continue
        body = body_text(msg)
        words = re.findall(r"[a-z]+", f"{subject} {body}".lower())
        if len(words) < 20 or sum(w in STOP for w in words) / len(words) <= 0.08:
            continue
        key = re.sub(r"[^a-z0-9]", "", body.lower())[:300]
        if key in seen:
            continue
        seen.add(key)
        rows.append({"id": len(rows), "file": path.name, "subject": subject, "body": body})
    return rows


def main() -> None:
    rows = extract()
    missing = set(json.loads(LABELS.read_text())) ^ {str(r["file"]) for r in rows}
    if missing:
        print(f"warning: {len(missing)} files differ from the label file (other upstream commit?)")
    OUT.write_text(json.dumps(rows))
    print(f"{len(rows)} unique English emails -> {OUT}")


if __name__ == "__main__":
    main()
