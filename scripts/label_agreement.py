"""Human check of the v3 labels: make a blind spreadsheet, then score agreement.

  --make   mix the 100 Spam -> Phishing sample emails (spam_phishing_check.py) with a simple random
           sample (seed 42) of the labelled phishing_pot emails, shuffle them, and write
             paper_workspace/label_check/label_check.xlsx   (to fill in; existing labels not shown)
             data/processed_v3/label_check_key.json         (row -> item and existing label)
           Both contain or point to third-party email and are git-ignored.
  --score  compare the filled-in sheet with the existing labels, per set: agreement with a Wilson 95%
           interval, Cohen's kappa, confusion counts -> paper_workspace/v3_label_check.json.
  --score-ai  same comparison for a second AI pass over the sheet (label_check_ai_pass2.json) ->
           paper_workspace/v3_label_recheck_ai.json. AI self-consistency, never a human check.

Needs openpyxl. Usage:
    python3 scripts/label_agreement.py --make [--n-pot 200] [--force]
    python3 scripts/label_agreement.py --score
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data/processed_v3"
XLSX = ROOT / "paper_workspace/label_check/label_check.xlsx"
KEY = PROC / "label_check_key.json"
OUT = ROOT / "paper_workspace/v3_label_check.json"
AI = PROC / "label_check_ai_pass2.json"
AI_OUT = ROOT / "paper_workspace/v3_label_recheck_ai.json"
NAMES = {"P": "Phishing", "S": "Spam", "U": "Unclear"}
MAX_CHARS = 2500
FIRST_ROW = 2

GUIDE = [
    ("How to fill in this workbook", "h"),
    ("Open the sheet 'Emails'. Read each email and choose a label in the yellow column B.", ""),
    ("Edit only column B (label) and, if you want, column D (notes).", ""),
    ("Decide from the text alone. Please do not look up the existing labels first.", ""),
    ("You can stop and continue later. Save the file under the same name and place.", ""),
    ("", ""),
    ("Which label to choose", "h"),
    (
        "Phishing: pretends to be an organisation or an account; or asks for passwords, payment or "
        "personal data; or is fraud such as an inheritance or lottery payout, a crypto giveaway or a "
        "fake reward.",
        "",
    ),
    (
        "Spam: ordinary unwanted advertising or bulk mail (for example casino, health, dating, "
        "software or loan offers) without any of the above.",
        "",
    ),
    ("Unclear: too short or garbled to decide, or not in English.", ""),
    ("", ""),
    ("Example", "h"),
    (
        "'Your mailbox password expires today. Click here to keep your password.'  ->  Phishing  "
        "(note: pretends to be the email provider)",
        "",
    ),
    ("", ""),
    ("Safety", "h"),
    (
        "These are real malicious emails. Links are disabled (http is written hxxp). Do not visit any "
        "address, call any number or reply to anyone named in them.",
        "",
    ),
    (f"Emails longer than {MAX_CHARS:,} characters are cut; the cut is marked [...].", ""),
    ("", ""),
    ("Progress", "h"),
]


def tidy(text: str) -> str:
    """Make email text safe and readable in a cell: no control or invisible characters, no live links."""
    text = "".join(
        c for c in text if c in "\n" or unicodedata.category(c) not in {"Cc", "Cf", "Co", "Cs"}
    )
    text = re.sub(r"[  ͏ - 　]+", " ", text).strip()
    text = re.sub(r"(?i)http(s?)://", r"hxxp\1://", text)
    text = re.sub(r"(?i)\bwww\.", "www[.]", text)
    return text[:MAX_CHARS].rstrip() + " [...]" if len(text) > MAX_CHARS else text


def make(n_pot: int, force: bool) -> None:
    if XLSX.exists() and not force:
        raise SystemExit(f"{XLSX} exists and may hold your labels; use --force to replace it")
    rng = np.random.default_rng(42)
    items: list[dict[str, Any]] = []
    spam = json.loads((PROC / "spam_phish_labels.json").read_text())
    for r in json.loads((PROC / "spam_phish_sample.json").read_text()):
        items.append({"set": "spam_check", "item": r["index"], "label": spam[str(r["index"])],
                      "text": r["text"]})  # fmt: skip
    pot = json.loads((PROC / "phishing_pot_labels.json").read_text())
    rows = json.loads((PROC / "phishing_pot_english.json").read_text())
    for i in np.sort(rng.choice(len(rows), size=n_pot, replace=False)):
        r = rows[int(i)]
        items.append({"set": "phishing_pot", "item": r["file"], "label": pot[r["file"]],
                      "text": f"Subject: {r['subject']}\n{r['body']}"})  # fmt: skip
    items = [items[int(i)] for i in rng.permutation(len(items))]
    last = FIRST_ROW + len(items) - 1

    wb = Workbook()
    guide = wb.active
    assert guide is not None
    guide.title = "Instructions"
    guide.column_dimensions["A"].width = 110
    for n, (line, kind) in enumerate(GUIDE, 1):
        c = guide.cell(n, 1, line)
        c.font = Font(name="Arial", size=13 if kind else 11, bold=bool(kind))
        c.alignment = Alignment(wrap_text=True, vertical="top")
        guide.row_dimensions[n].height = 15 * max(1, math.ceil(len(line) / 100)) + 3
    c = guide.cell(
        len(GUIDE) + 1,
        1,
        f'=COUNTA(Emails!B{FIRST_ROW}:B{last})&" of {len(items)} emails labelled"',
    )
    c.font = Font(name="Arial", size=11)

    ws = wb.create_sheet("Emails")
    thin = Border(bottom=Side(style="thin", color="BFBFBF"))
    for col, (name, width) in enumerate(
        [("No.", 7), ("Your label", 14), ("Email text", 120), ("Notes (optional)", 30)], 1
    ):
        c = ws.cell(1, col, name)
        c.font = Font(name="Arial", size=11, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F3864")
        c.alignment = Alignment(vertical="center")
        ws.column_dimensions["ABCD"[col - 1]].width = width
    for n, it in enumerate(items, 1):
        row, text = n + FIRST_ROW - 1, tidy(it["text"])
        ws.cell(row, 1, n)
        ws.cell(row, 2).fill = PatternFill("solid", fgColor="FFFF99")
        c = ws.cell(row, 3)
        c.value = text
        c.data_type = "s"  # never a formula, even if the email starts with "="
        for col in range(1, 5):
            ws.cell(row, col).font = Font(name="Arial", size=10, bold=col == 2)
            ws.cell(row, col).alignment = Alignment(wrap_text=True, vertical="top")
            ws.cell(row, col).border = thin
        lines = sum(max(1, math.ceil(len(p) / 115)) for p in text.split("\n"))
        ws.row_dimensions[row].height = min(409, 13.5 * lines + 8)
    dv = DataValidation(type="list", formula1='"Phishing,Spam,Unclear"', allow_blank=True)
    dv.error, dv.errorTitle, dv.showErrorMessage = "Choose Phishing, Spam or Unclear", "Label", True
    ws.add_data_validation(dv)
    dv.add(f"B{FIRST_ROW}:B{last}")
    ws.freeze_panes = "C2"
    XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(XLSX)
    KEY.write_text(
        json.dumps(
            [
                {"no": n, **{k: it[k] for k in ("set", "item", "label")}}
                for n, it in enumerate(items, 1)
            ]
        )
    )
    print(f"{len(items)} emails -> {XLSX}")


def wilson(k: int, n: int) -> list[float]:
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((mid - half) / (1 + z * z / n), 4), round((mid + half) / (1 + z * z / n), 4)]


def stats(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Agreement between existing (first) and new (second) labels."""
    n, agree = len(pairs), sum(a == b for a, b in pairs)
    po = agree / n
    new = {c: sum(b == c for _, b in pairs) for c in NAMES}
    pe = sum(sum(a == c for a, _ in pairs) * sum(b == c for _, b in pairs) for c in NAMES) / n**2
    return {
        "n": n,
        "agree": agree,
        "agreement": round(po, 4),
        "agreement_wilson_95ci": wilson(agree, n),
        "cohen_kappa": round((po - pe) / (1 - pe), 4) if pe < 1 else None,
        "new_counts": new,
        "new_phishing_share_of_judged": round(new["P"] / (new["P"] + new["S"]), 4),
        "new_phishing_share_wilson_95ci": wilson(new["P"], new["P"] + new["S"]),
        "existing_to_new": {a: {b: pairs.count((a, b)) for b in NAMES} for a in NAMES},
    }


def compare(new: dict[int, str], annotator: str, out: Path) -> None:
    key = json.loads(KEY.read_text())
    res: dict[str, Any] = {
        "annotator": annotator,
        "labelled": len(new),
        "total": len(key),
        "sets": {},
    }
    for name in ("phishing_pot", "spam_check"):
        pairs = [(k["label"], new[k["no"]]) for k in key if k["set"] == name and k["no"] in new]
        if not pairs:
            continue
        res["sets"][name] = {"all": stats(pairs)}
        judged = [p for p in pairs if "U" not in p]
        if judged:
            res["sets"][name]["both_phishing_or_spam"] = stats(judged)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def score(annotator: str) -> None:
    """Score the labels entered in the workbook; say truthfully who or what entered them."""
    ws = load_workbook(XLSX, data_only=True)["Emails"]
    codes = {v.lower(): k for k, v in NAMES.items()}
    human: dict[int, str] = {}
    for no, label in ws.iter_rows(min_row=FIRST_ROW, max_col=2, values_only=True):
        if no is not None and label is not None and str(label).strip():
            human[int(str(no))] = codes[str(label).strip().lower()]
    if not human:
        raise SystemExit("no labels in the workbook yet")
    compare(human, annotator, OUT)


def score_ai() -> None:
    """Score the second AI pass. This measures AI self-consistency, not human agreement."""
    d = json.loads(AI.read_text())
    compare({int(k): v for k, v in d["labels"].items()}, d["annotator"], AI_OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--annotator", default="workbook labels; annotator not confirmed")
    ap.add_argument("--score-ai", action="store_true")
    ap.add_argument("--n-pot", type=int, default=200)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.make:
        make(a.n_pot, a.force)
    if a.score:
        score(a.annotator)
    if a.score_ai:
        score_ai()
