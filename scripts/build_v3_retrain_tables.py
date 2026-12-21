"""Tables and key numbers for the retrained v3 email model and the private v3 + own-email model.

Inputs : paper_workspace/v3_own_results.json   (scripts/evaluate_v3_own.py; scores only)
         paper_workspace/own_email_counts.json (counts printed by the author's private runs)
         data/processed_v3r/provenance.json, data/processed_v3/provenance_v3.json
         data/processed_v3r/eval_probs/*.npy   (public sets only; for v3-R minus v3 intervals)
         models/email-roberta-v3-retrained/{train_metrics.json, checkpoint-*/trainer_state.json}
Output : paper_workspace/v3_retrain_tables.md       (full paper Tables 36-39, short paper Table 14)
         paper_workspace/v3_retrain_key_numbers.json (every number quoted in the new prose)

Usage: python3 scripts/build_v3_retrain_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts")]

from evaluate_v3_own import all_metrics, bootstrap  # noqa: E402

PW = ROOT / "paper_workspace"
RES = json.loads((PW / "v3_own_results.json").read_text())
OWN = json.loads((PW / "own_email_counts.json").read_text())
PROV_R = json.loads((ROOT / "data/processed_v3r/provenance.json").read_text())
PROV_3 = json.loads((ROOT / "data/processed_v3/provenance_v3.json").read_text())["splits"]
CACHE = ROOT / "data/processed_v3r/eval_probs"
MODELS = ["v2", "v3", "v3_retrained", "v3_own"]
HEAD = ["v2", "v3", "v3-R", "v3-R+O"]
SETS = {
    "v3_test": "v3 test split",
    "modern_test": "Modern Legitimate email, held-out systems, senders, and lists",
    "own_test": "Author's own email, held-out senders",
    "phishplens_en": "PhishPLENS, English (real, 2022-2026)",
    "phishfuzzer_synthetic": "PhishFuzzer, LLM-rephrased (synthetic; test only)",
}


def n(x: float) -> str:
    return f"{int(x):,}"


def p2(x: float) -> str:
    return f"{100 * x:.2f}%"


def pp(v: list[float]) -> str:
    return f"[{100 * v[0]:.2f}, {100 * v[1]:.2f}] pp"


def cm(s: str, m: str) -> np.ndarray:
    return np.array(RES[s][m]["confusion_matrix"])


def main() -> None:
    k: dict = {}
    md: list[str] = []

    # ---------------- training data (Table 36)
    leg_r = PROV_R["train_legitimate_by_origin"]
    b = OWN["build_v3_own"]
    own_train = b["3_train_after_per_sender_cap"]["after"]
    older_o = leg_r["older"] - b["4_training_set"]["old_legitimate_swapped_out"]
    first = PROV_3["split_class_counts"]["train"]
    from fetch_modern_legit import APACHE

    sys.path.insert(0, str(ROOT))
    from src.preprocess.build_system_emails import SYSTEMS

    held = set(PROV_R["held_out_groups"]["validation"]) | set(PROV_R["held_out_groups"]["test"])
    lists = [f"{a}_{b}" if b else a for a, b in APACHE]
    n_lists = (sum(x not in held for x in lists), len(lists))
    n_sys = (sum(x not in held for x in SYSTEMS), len(SYSTEMS))
    rows = [
        (
            "Older Legitimate email (v2 corpus and v3 sources)",
            int(first["0"]),
            leg_r["older"],
            older_o,
        ),
        ("Apache public mailing lists, 2019-2025", 0, leg_r["apache_lists"], leg_r["apache_lists"]),
        (
            "System email templates of 11 open-source systems, details filled in",
            0,
            leg_r["system_templates"],
            leg_r["system_templates"],
        ),  # fmt: skip
        ("The Markup newsletter inbox, 2019-2020", 0, leg_r["markup_gmail"], leg_r["markup_gmail"]),
        ("Author's own automated email, scrubbed (private)", 0, 0, own_train),
    ]
    tot = [sum(r[i] for r in rows) for i in (1, 2, 3)]
    rows[1] = (
        f"Apache public mailing lists ({n_lists[0]} of {n_lists[1]} lists), 2019-2025",
        *rows[1][1:],
    )
    rows[2] = (
        f"System email templates ({n_sys[0]} of {n_sys[1]} open-source systems), details filled in",
        *rows[2][1:],
    )
    assert tot[1] == tot[2] == PROV_R["train_class_counts"]["0"]
    md += [
        "**Table 36: Legitimate Training Emails of the Three v3 Trainings by Origin. Spam (24,498) and Phishing (8,176) Training Emails, Class Weights, Hyperparameters, and the v3 Test Split Are Identical in All Three.**",  # fmt: skip
        "",
        "| Origin of Legitimate training email | v3 (initial) | v3-R (retrained) | v3-R+O (retrained + own email) |",
        "| :--- | :---: | :---: | :---: |",
        *[f"| {r[0]} | {n(r[1])} | {n(r[2])} | {n(r[3])} |" for r in rows],
        f"| **Total Legitimate** | **{n(tot[0])}** | **{n(tot[1])}** | **{n(tot[2])}** |",
        "",
    ]
    assert int(first["1"]) == PROV_R["train_class_counts"]["1"] and int(first["2"]) == PROV_R["train_class_counts"]["2"]  # fmt: skip
    modern_train = leg_r["apache_lists"] + leg_r["system_templates"] + leg_r["markup_gmail"]
    mt_src = PROV_R["modern_by_split_and_source"]["test"]
    imp = OWN["import_summary"]
    k["data"] = {
        "first_v3_train_legit": int(first["0"]),
        "modern_in_training_v3R": modern_train,
        "modern_share_of_legit_v3R_pct": round(100 * modern_train / tot[1], 2),
        "older_kept_v3R": leg_r["older"],
        "older_kept_v3RO": older_o,
        "own_in_training": own_train,
        "own_swapped_older": b["4_training_set"]["old_legitimate_swapped_out"],
        "modern_test_by_source": mt_src,
        "modern_test_n": RES["modern_test"]["n"],
        "held_out_groups": PROV_R["held_out_groups"],
        "modern_validation_n": sum(PROV_R["modern_by_split_and_source"]["validation"].values()),
        "own_messages_read": imp["counts"]["messages_read"],
        "own_dropped": {k2: v for k2, v in imp["counts"].items() if k2.startswith("dropped")},
        "own_kept": imp["kept"],
        "own_kept_by_category": imp["kept_by_category"],
        "own_kept_2024_2026": sum(v for y, v in imp["kept_by_year"].items() if int(y) >= 2024),
        "own_kept_years": [min(imp["kept_by_year"]), max(imp["kept_by_year"])],
        "own_sender_domains": imp["distinct_sender_domains"],
        "own_biggest_sender_pct": b["1_own_emails_after_cleaning"]["biggest_sender_share_pct"],
        "own_already_in_v3": b["1_dropped_already_in_v3_or_repeated"],
        "own_split": b["2_split_by_sender"],
        "own_per_sender_cap": b["settings"]["per_sender_cap"],
        "own_test_by_category": b["5_own_test_held_out_senders"]["by_category"],
        "apache_lists_train_total": n_lists,
        "template_systems_train_total": n_sys,
        "template_systems": list(SYSTEMS),
        "own_leak_check_remaining": imp["kept_texts_still_containing_owner_address_or_name"],
    }

    # ---------------- training of v3-R (prose only)
    ck = sorted((ROOT / "models/email-roberta-v3-retrained").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))  # fmt: skip
    st = json.loads((ck[-1] / "trainer_state.json").read_text())
    ev = [h for h in st["log_history"] if "eval_f1" in h]
    best = max(ev, key=lambda h: h["eval_f1"])
    tm = json.loads((ROOT / "models/email-roberta-v3-retrained/train_metrics.json").read_text())
    k["training_v3R"] = {
        "val_macro_f1_by_epoch": [round(h["eval_f1"], 4) for h in ev],
        "best_epoch": int(best["epoch"]),
        "hours": round(tm["train_runtime"] / 3600, 2),
        "validation_n": PROV_R["validation_rows"],
    }

    # ---------------- Table 37: Legitimate emails labelled Phishing / Spam
    md += [
        "**Table 37: Legitimate Emails Labelled Phishing / Spam (argmax), in Percent of the Legitimate Emails of Each Test Set. Lower Is Better.**",  # fmt: skip
        "",
        "| Test set (Legitimate emails) | " + " | ".join(HEAD) + " |",
        "| :--- | " + " | ".join([":---:"] * 4) + " |",
    ]
    k["legit"] = {}
    for s in ["v3_test", "modern_test", "own_test", "phishplens_en", "phishfuzzer_synthetic"]:
        nl = int(cm(s, "v2")[0].sum())
        cells = []
        k["legit"][s] = {"n_legit": nl}
        for m in MODELS:
            c = cm(s, m)
            cells.append(f"{p2(c[0, 2] / nl)} / {p2(c[0, 1] / nl)}")
            k["legit"][s][m] = {"to_phishing": int(c[0, 2]), "to_spam": int(c[0, 1]),
                                "to_phishing_pct": round(100 * c[0, 2] / nl, 2), "to_spam_pct": round(100 * c[0, 1] / nl, 2)}  # fmt: skip
        md.append(f"| {SETS[s]} (N = {n(nl)}) | " + " | ".join(cells) + " |")
    k["own_test_by_category"] = {m: RES["own_test"][m]["by_category"] for m in MODELS}
    md.append("")

    # ---------------- Table 38: phishing and spam emails
    md += [
        "**Table 38: Phishing Recall, Phishing Precision, and Spam Labelled Phishing (argmax) on the Test Sets That Contain Phishing.**",  # fmt: skip
        "",
        "| Test set | Metric | " + " | ".join(HEAD) + " |",
        "| :--- | :--- | " + " | ".join([":---:"] * 4) + " |",
    ]
    k["phish"] = {}
    for s in ["v3_test", "phishplens_en", "phishfuzzer_synthetic"]:
        cc = RES[s]["class_counts"]
        lab = f"{SETS[s]} ({n(cc[2])} phishing, {n(cc[1])} spam)"
        k["phish"][s] = {"class_counts": cc}
        for met, name in [("phishing_recall", "Phishing recall"), ("phishing_precision", "Phishing precision"),
                          ("spam_to_phishing", "Spam labelled Phishing"), ("macro_f1", "Macro F1")]:  # fmt: skip
            vals = [RES[s][m][met] for m in MODELS]
            fmt = (lambda v: f"{v:.4f}") if met == "macro_f1" else p2
            md.append(f"| {lab} | {name} | " + " | ".join(fmt(v) for v in vals) + " |")
            lab = ""
            k["phish"][s][met] = dict(zip(MODELS, [round(v, 4) for v in vals]))
        k["phish"][s]["phishing_caught"] = {m: int(cm(s, m)[2, 2]) for m in MODELS}
    seen = json.loads((PW / "v3_results.json").read_text())["v3_test"]["seen_in_training"]["v2"][
        "n"
    ]
    md += ["", f"v2 was trained on {n(seen)} of the {n(RES['v3_test']['n'])} v3 test emails (Section 9.4), so its v3 test results are optimistic.", ""]  # fmt: skip

    # ---------------- Table 39: confidence intervals
    keys = {"legit_to_phishing": "Legitimate -> Phishing", "legit_to_spam": "Legitimate -> Spam",
            "phishing_recall": "Phishing recall", "phishing_precision": "Phishing precision"}  # fmt: skip
    ci_r: dict = {}
    for s in ["v3_test", "modern_test", "phishplens_en", "phishfuzzer_synthetic"]:
        y = np.load(CACHE / f"labels_{s}.npy")
        a, bb = (np.load(CACHE / f"{m}_on_{s}.npy").argmax(1) for m in ("v3", "v3_retrained"))
        assert all_metrics(y, bb)["confusion_matrix"] == RES[s]["v3_retrained"]["confusion_matrix"]
        kk = [x for x in keys if s not in ("modern_test",) or x.startswith("legit")]
        ci_r[s] = bootstrap(y, a, bb, kk)
    md += [
        "**Table 39: Paired Bootstrap 95% Confidence Intervals (1,000 Resamples of Emails), in Percentage Points. An Interval That Excludes Zero Indicates a Clear Difference.**",  # fmt: skip
        "",
        "| Test set | Metric | v3-R - v3 | v3-R+O - v3-R |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for s in ["v3_test", "modern_test", "own_test", "phishplens_en", "phishfuzzer_synthetic"]:
        own_ci = RES[s]["ci95_v3_own_minus_v3_retrained"]
        lab = SETS[s].split(" (")[0]
        for met, name in keys.items():
            if met not in own_ci:
                continue
            left = pp(ci_r[s][met]) if s in ci_r and met in ci_r[s] else "-"
            md.append(f"| {lab} | {name} | {left} | {pp(own_ci[met])} |")
            lab = ""
    md += ["", "The own-email test intervals treat emails as independent; emails from one sender are related, so the true intervals are wider. v3-R - v3 cannot be computed on own email in the public part of the evaluation and is omitted.", ""]  # fmt: skip
    k["ci_v3R_minus_v3"] = ci_r
    k["recall_drop_v3RO_vs_v3R_pp"] = {
        x: round(
            100 * (RES[x]["v3_retrained"]["phishing_recall"] - RES[x]["v3_own"]["phishing_recall"]),
            2,
        )
        for x in ("v3_test", "phishfuzzer_synthetic", "phishplens_en")
    }
    k["ci_v3RO_minus_v3R"] = {s: RES[s]["ci95_v3_own_minus_v3_retrained"] for s in SETS}
    k["ci_v3RO_minus_v2_own_test"] = RES["own_test"]["ci95_v3_own_minus_v2"]

    # ---------------- short paper Table 14 (compact)
    md += [
        "---",
        "SHORT PAPER",
        "",
        "**Table 14: The Four Email Models on Additional Test Sets (argmax). Legitimate -> Phishing: Share of Legitimate Emails Labelled Phishing (Lower Is Better).**",  # fmt: skip
        "",
        "| Test set | Measure | v2 | v3 | v3-R | v3-R+O |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    short = [
        ("Modern legitimate email, held out (2,604)", "modern_test", "legit_to_phishing"),
        ("Author's own email, held-out senders (319)", "own_test", "legit_to_phishing"),
        ("PhishPLENS legitimate (69)", "phishplens_en", "legit_to_phishing"),
        ("PhishPLENS phishing (121)", "phishplens_en", "phishing_recall"),
        ("v3 test phishing (1,756)", "v3_test", "phishing_recall"),
        ("v3 test", "v3_test", "phishing_precision"),
    ]
    names = {"legit_to_phishing": "Legitimate -> Phishing", "phishing_recall": "Phishing recall", "phishing_precision": "Phishing precision"}  # fmt: skip
    for lab, s, met in short:
        md.append(
            f"| {lab} | {names[met]} | " + " | ".join(p2(RES[s][m][met]) for m in MODELS) + " |"
        )
    md.append("")

    (PW / "v3_retrain_tables.md").write_text("\n".join(md))
    (PW / "v3_retrain_key_numbers.json").write_text(json.dumps(k, indent=1))
    print("\n".join(md))
    print(json.dumps({x: k[x] for x in ("data", "training_v3R", "own_test_by_category")}, indent=1))
    print(json.dumps({"v3R-v3": ci_r}, indent=0))


if __name__ == "__main__":
    main()
