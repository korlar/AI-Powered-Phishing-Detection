"""Import the author's own Gmail (Google Takeout) as modern legitimate email, privately.

PRIVACY RULES (the author's personal mailbox):
  * Reads only private_email/takeout/ (Takeout .zip files or .mbox files) and writes only to
    private_email/cleaned/. Both are ignored by git and Docker.
  * Prints COUNTS ONLY: no subject, body, name, address or sender domain is ever printed. Errors
    are reported by type and count, never with the message that caused them.
  * Keeps only automated mail sent TO the owner (bank alerts, receipts, notices, newsletters):
    sent mail, drafts, chats, spam, trash and person-to-person mail are dropped.
  * Scrubs before saving: the owner's addresses and names, every email address, every number of
    4+ digits (accounts, cards, phones, codes; years 1990-2035 kept), and URL paths and queries
    (they often carry personal tokens). Replacements are random realistic values, not a fixed
    placeholder, so the scrub cannot become a "legitimate" cue for the model.
  * Text form matches the other training data: body only, HTML stripped, lowercased, English only.

Outputs (all in private_email/cleaned/):
  own_emails.csv        text, sender_domain, category, year, msg_hash (SHA-256 of Message-ID)
  sender_domains.csv    kept emails per sender domain (open it yourself; it is not printed)
  review_sample.txt     30 random scrubbed emails for the author to check in their own editor
  summary.json          counts only (safe to share)

Usage (run it yourself in the terminal):
    python3 -m src.preprocess.import_own_emails
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
import tarfile
import zipfile
from collections.abc import Iterator
from email import message_from_bytes, policy
from email.parser import BytesHeaderParser
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.preprocess.build_system_emails import FIRST, LAST
from src.preprocess.build_v3_email import clean, html_to_text, is_english

PRIVATE = Path(__file__).resolve().parents[2] / "private_email"  # works from any folder
DROP_LABELS = {"spam", "trash", "draft", "drafts", "chat", "chats", "sent"}
CATEGORY_LABELS = ["category updates", "category promotions", "category social", "category forums"]
AUTO_LOCAL = re.compile(
    r"no-?reply|do-?not-?reply|donotreply|notif|alert|info|news|update|support|service|billing|"
    r"receipt|account|team|hello|mailer|bounce|security|statement|order|admin|contact|digest|"
    r"system|automated|bank|care|feedback|marketing|promo|welcome|verify|auth",
    re.I,
)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(r"(https?://[^\s/\"'<>]+)(/[^\s\"'<>]*)?", re.I)
DATE_RE = re.compile(r"(19|20)\d\d-[01]\d-[0-3]\d|[0-3]?\d-[01]?\d-(19|20)\d\d")
DIGITS_RE = re.compile(r"\d(?:[\d\s-]{2,}\d)?")
WORDS = "abcdefghijkmnpqrstuvwxyz23456789"
FAKE_DOMAINS = ["mailbox.com", "example.org", "inbox.net", "post.ng", "webmail.co", "mail.io"]


def messages(path: Path) -> Iterator[bytes]:
    """Stream raw messages from an mbox file, or from every .mbox inside a Takeout .zip."""

    def split(lines: Iterator[bytes]) -> Iterator[bytes]:
        cur: list[bytes] = []
        for line in lines:
            if line.startswith(b"From ") and cur:
                yield b"".join(cur[1:])
                cur = []
            cur.append(line)
        if cur:
            yield b"".join(cur[1:])

    if path.name.lower().endswith((".tgz", ".tar.gz")):
        with tarfile.open(path, "r:gz") as t:
            for member in t:
                if member.isfile() and member.name.lower().endswith(".mbox"):
                    fh = t.extractfile(member)
                    if fh is not None:
                        yield from split(iter(fh))
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.lower().endswith(".mbox"):
                    with z.open(name) as fh:
                        yield from split(iter(fh))
    else:
        with open(path, "rb") as fh:
            yield from split(iter(fh))


def inputs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.name.lower().endswith((".zip", ".mbox", ".tgz", ".tar.gz")))  # fmt: skip


def addrs(value: object) -> list[tuple[str, str]]:
    return [(n.strip(), a.strip().lower()) for n, a in getaddresses([str(value or "")]) if "@" in a]


def labels_of(h: Any) -> set[str]:
    return {
        x.strip().lower() for x in str(h.get("X-Gmail-Labels", "") or "").split(",") if x.strip()
    }


def find_owner(files: list[Path], stats: collections.Counter) -> tuple[set[str], set[str]]:
    """Pass 1 (headers only): the owner's addresses and name words. Nothing is printed."""
    hp = BytesHeaderParser(policy=policy.compat32)
    delivered: collections.Counter = collections.Counter()
    sent_from: collections.Counter = collections.Counter()
    for f in files:
        for raw in messages(f):
            stats["pass1_messages"] += 1
            try:
                h = hp.parsebytes(raw)
                for _, a in addrs(h.get_all("Delivered-To", [])):
                    delivered[a] += 1
                if "sent" in labels_of(h):
                    for _, a in addrs(h.get("From")):
                        sent_from[a] += 1
            except Exception:
                stats["pass1_header_errors"] += 1
    owner = {a for a, _ in delivered.most_common(1)} | {a for a, _ in sent_from.most_common(3)}
    # Name words: display names used with the owner's addresses, plus parts of the local part.
    names: set[str] = set()
    for f in files:
        for raw in messages(f):
            try:
                h = hp.parsebytes(raw)
                for field in ("From", "To", "Cc"):
                    for n, a in addrs(h.get(field)):
                        if a in owner and n:
                            names.update(w.lower() for w in re.findall(r"[^\W\d_]{3,}", n))
            except Exception:
                pass
    for a in owner:
        names.update(w for w in re.split(r"[^a-z]+", a.split("@")[0]) if len(w) >= 3)
    names -= {"mail", "info", "the", "and", "admin", "contact", "user", "email", "gmail"}
    return owner, names


class Scrubber:
    """Replace personal details with random realistic values (a new random set per email)."""

    def __init__(self, owner: set[str], names: set[str], seed: int) -> None:
        self.r = random.Random(seed)
        self.name_re = re.compile(r"\b(" + "|".join(map(re.escape, sorted(names, key=len, reverse=True))) + r")\b", re.I) if names else None  # fmt: skip
        self.owner = owner

    def fake_email(self) -> str:
        r = self.r
        return f"{r.choice(FIRST).lower()}.{r.choice(LAST).lower()}{r.randint(1, 99)}@{r.choice(FAKE_DOMAINS)}"

    def digits(self, m: re.Match[str]) -> str:
        s = m.group(0)
        if (
            len(re.sub(r"\D", "", s)) < 4
            or (len(s) == 4 and 1990 <= int(s) <= 2035)
            or DATE_RE.fullmatch(s)
        ):
            return s  # short numbers, years and dates are not personal
        out = re.sub(r"\d", lambda _: str(self.r.randint(0, 9)), s)
        return s[0] + out[1:] if s[0] == "0" else out  # keep the leading 0 of local phone numbers

    def url(self, m: re.Match[str]) -> str:
        host = re.sub(r"(?<=//)[^@/]*@", "", m.group(1))  # drop any user:password@ part
        if m.group(2) and len(m.group(2)) > 1:
            return f"{host}/{''.join(self.r.choices(WORDS, k=self.r.randint(6, 18)))}"
        return host

    def __call__(self, text: str) -> str:
        text = URL_RE.sub(self.url, text)
        text = EMAIL_RE.sub(lambda _: self.fake_email(), text)
        if self.name_re:
            text = self.name_re.sub(lambda _: self.r.choice(FIRST), text)
        return DIGITS_RE.sub(self.digits, text)


def body_of(msg: object) -> str:
    part = msg.get_body(preferencelist=("plain", "html"))  # type: ignore[attr-defined]
    if part is None:
        return ""
    text = str(part.get_content())
    return html_to_text(text) if part.get_content_type() == "text/html" else text


def is_automated(h: object, local: str, labels: set[str]) -> bool:
    get = h.get  # type: ignore[attr-defined]
    auto = str(get("Auto-Submitted", "") or "").lower()
    return bool(
        get("List-Unsubscribe")
        or get("List-Id")
        or (auto and auto != "no")
        or str(get("Precedence", "") or "").lower() in {"bulk", "list", "junk"}
        or AUTO_LOCAL.search(local)
        or labels & set(CATEGORY_LABELS)
    )


def category(labels: set[str]) -> str:
    for c in CATEGORY_LABELS:
        if c in labels:
            return c.split()[1]
    return "primary_automated"


def run(src: Path, out: Path) -> dict:
    stats: collections.Counter = collections.Counter()
    files = inputs(src)
    stats["input_files"] = len(files)
    if not files:
        kinds = collections.Counter(p.suffix.lower() or "(no extension)" for p in src.rglob("*") if p.is_file()) if src.exists() else {}  # fmt: skip
        raise SystemExit(
            f"No .zip, .tgz or .mbox files found in {src}/ (folder exists: {src.exists()}). "
            f"File types there (names hidden): {dict(kinds) or 'none'}"
        )
    print(f"Reading {len(files)} file(s). Pass 1 of 2: finding the owner's addresses (nothing is printed)...", flush=True)  # fmt: skip
    owner, names = find_owner(files, stats)
    stats["owner_addresses_found"], stats["owner_name_words_found"] = len(owner), len(names)
    print(f"  {stats['pass1_messages']:,} messages scanned. Pass 2 of 2: filtering and scrubbing...", flush=True)  # fmt: skip

    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    rows: list[dict] = []
    for f in files:
        for raw in messages(f):
            stats["messages_read"] += 1
            if stats["messages_read"] % 10000 == 0:
                print(f"  {stats['messages_read']:,} read, {len(rows):,} kept", flush=True)
            try:
                msg = message_from_bytes(raw, policy=policy.default)
                mid = str(msg.get("Message-ID", "") or "").strip()
                key = mid or hashlib.sha256(raw[:4096]).hexdigest()
                if key in seen_ids:
                    stats["dropped_duplicate_message_id"] += 1
                    continue
                seen_ids.add(key)
                labels = labels_of(msg)
                frm = addrs(msg.get("From"))
                sender = frm[0][1] if frm else ""
                if labels & DROP_LABELS or sender in owner:
                    stats["dropped_sent_spam_trash_draft_chat"] += 1
                    continue
                if not sender:
                    stats["dropped_no_sender"] += 1
                    continue
                local, domain = sender.split("@", 1)
                if not is_automated(msg, local, labels):
                    stats["dropped_personal_person_to_person"] += 1
                    continue
                body = body_of(msg)
                # Same text apart from numbers (e.g. repeated alerts with new amounts) = duplicate.
                nk = hashlib.sha256(re.sub(r"[^a-z]", "", clean(body)).encode()).hexdigest()
                scrub = Scrubber(
                    owner, names, seed=int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
                )
                text = clean(scrub(body))
                if not is_english(text):
                    stats["dropped_empty_or_not_english"] += 1
                    continue
                if nk in seen_text:
                    stats["dropped_duplicate_text_ignoring_numbers"] += 1
                    continue
                seen_text.add(nk)
                try:
                    year = parsedate_to_datetime(str(msg.get("Date"))).year
                except Exception:
                    year = None
                rows.append(
                    {
                        "text": text,
                        "sender_domain": domain,
                        "category": category(labels),
                        "year": year,
                        "msg_hash": hashlib.sha256(key.encode()).hexdigest()[:16],
                    }
                )
            except Exception as e:  # never print the message itself
                stats[f"error_{type(e).__name__}"] += 1

    d = pd.DataFrame(rows, columns=["text", "sender_domain", "category", "year", "msg_hash"])
    # Leak check: owner addresses or name words still present after scrubbing (should be 0).
    leak_re = re.compile("|".join([re.escape(a) for a in owner] + [rf"\b{re.escape(n)}\b" for n in names]) or r"$^", re.I)  # fmt: skip
    leaks = int(d["text"].map(lambda t: bool(leak_re.search(t))).sum()) if len(d) else 0

    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "own_emails.csv", index=False)
    d["sender_domain"].value_counts().rename_axis("sender_domain").reset_index(name="emails").to_csv(out / "sender_domains.csv", index=False)  # fmt: skip
    sample = d.sample(min(30, len(d)), random_state=1) if len(d) else d
    (out / "review_sample.txt").write_text(
        "\n\n".join(
            f"===== {r.category} | {r.sender_domain} | {r.year} =====\n{r.text[:1500]}"
            for r in sample.itertuples()
        )  # fmt: skip
    )
    summary = {
        "counts": dict(sorted(stats.items())),
        "kept": len(d),
        "kept_by_category": d["category"].value_counts().to_dict(),
        "kept_by_year": {
            str(int(k)): int(v) for k, v in d["year"].dropna().value_counts().sort_index().items()
        },  # fmt: skip
        "distinct_sender_domains": int(d["sender_domain"].nunique()),
        "emails_from_top_10_domains": int(d["sender_domain"].value_counts().head(10).sum()),
        "median_words": int(d["text"].str.split().str.len().median()) if len(d) else 0,
        "kept_texts_still_containing_owner_address_or_name": leaks,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=PRIVATE / "takeout")
    ap.add_argument("--out", type=Path, default=PRIVATE / "cleaned")
    a = ap.parse_args()
    try:
        summary = run(a.src, a.out)
    except SystemExit:
        raise
    except Exception as e:  # no traceback: it could quote email content
        sys.exit(f"Stopped with {type(e).__name__} (details hidden for privacy).")
    print("\nSUMMARY (counts only; safe to share):")
    print(json.dumps(summary, indent=2))
    print(
        f"\nPrivate files written to {a.out}/: own_emails.csv, sender_domains.csv, review_sample.txt"
    )
    print("Please open review_sample.txt yourself and check that no personal details are left.")


if __name__ == "__main__":
    main()
