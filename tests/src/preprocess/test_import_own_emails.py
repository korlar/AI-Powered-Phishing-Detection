"""Privacy tests for import_own_emails (made-up mailbox only)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from src.preprocess.import_own_emails import run

OWNER = '"Testy Ownerson" <testy.ownerson@gmail.com>'
FILLER = (
    " Thank you for banking with us. If you did not make this transaction please contact our "
    "support team. This is an automated message, please do not reply to this email. We are here "
    "for you and your family all the time."
)


def msg(i: int, frm: str, labels: str, body: str, extra: str = "") -> str:
    return (
        f"From 1{i}@xxx Mon Oct 14 10:00:00 +0000 2025\nX-Gmail-Labels: {labels}\n"
        f"Delivered-To: testy.ownerson@gmail.com\nMessage-ID: <msg{i}@example>\n"
        f"Date: Tue, 14 Oct 2025 10:00:00 +0100\nFrom: {frm}\nTo: {OWNER}\nSubject: s{i}\n{extra}"
        f"Content-Type: text/plain; charset=utf-8\n\n{body}\n\n"
    )


def alert(code: str) -> str:
    return (
        f"Dear Testy Ownerson, account 0123456789 was debited on 2024-10-14. Code {code}. "
        f"Call 0803 123 4567, see https://bank.example/view?token=SECRET{code} or write to "
        f"testy.ownerson@gmail.com.{FILLER}"
    )


def test_import_keeps_only_automated_mail_and_scrubs(tmp_path: Path) -> None:
    bank = '"Alerts" <alerts@bank.example>'
    a = [
        msg(1, OWNER, "Sent", "see you tomorrow" + FILLER),
        msg(2, '"Friend" <friend.person@yahoo.com>', "Inbox", "Hey Testy, how are you?" + FILLER),
        msg(3, bank, "Inbox,Category Updates", alert("482913")),
        msg(4, bank, "Inbox,Category Updates", alert("771002")),  # same text, other numbers
        msg(5, '"Win" <win@lottery.example>', "Spam", "You won." + FILLER),
    ]
    (tmp_path / "in").mkdir()
    for name, msgs in (("t1.zip", a), ("t2.zip", [a[2]])):  # second export repeats message 3
        with zipfile.ZipFile(tmp_path / "in" / name, "w") as z:
            z.writestr("Takeout/Mail/All mail.mbox", "".join(msgs))

    s = run(tmp_path / "in", tmp_path / "out")
    c = s["counts"]
    assert s["kept"] == 1
    assert c["dropped_sent_spam_trash_draft_chat"] == 2
    assert c["dropped_personal_person_to_person"] == 1
    assert c["dropped_duplicate_message_id"] == 1
    assert c["dropped_duplicate_text_ignoring_numbers"] == 1
    assert s["kept_texts_still_containing_owner_address_or_name"] == 0

    text = pd.read_csv(tmp_path / "out" / "own_emails.csv")["text"][0]
    for secret in ("testy", "ownerson", "0123456789", "482913", "123 4567", "secret", "token"):
        assert secret not in text
    assert "2024-10-14" in text  # dates are kept
    assert "https://bank.example/" in text  # the sender's own host is kept
