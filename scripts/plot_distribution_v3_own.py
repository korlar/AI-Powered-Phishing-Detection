"""Class distribution of the private own-email training data (counts only, no email text).

Run:    python3 scripts/plot_distribution_v3_own.py
Output: paper_workspace/private_figures/v3_email_distribution_own.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plot_distributions_v2_v3 import _draw_pie, n, series  # noqa: E402
from src.preprocess.visualize_distribution import EMAIL_COLORS, EMAIL_NAMES  # noqa: E402

V3R = json.loads(Path("data/processed_v3r/provenance.json").read_text())
OWN = json.loads(Path("paper_workspace/own_email_counts.json").read_text())["build_v3_own"]

ORIGIN_COLORS = {0: "#B3E5FC", 1: "#4FC3F7", 2: "#0288D1", 3: "#01579B", 4: "#66BB6A"}
ORIGIN_NAMES = {0: "Older emails", 1: "Apache lists", 2: "System templates", 3: "Markup newsletters", 4: "Author's own email"}  # fmt: skip
MIX_COLORS = {0: "#B3E5FC", 3: "#0288D1", 4: "#66BB6A", 1: "#FFB74D", 2: "#EF5350"}
MIX_NAMES = {0: "Legitimate, older", 3: "Legitimate, modern", 4: "Legitimate, author's own", 1: "Spam", 2: "Phishing"}  # fmt: skip
USE_COLORS = {0: "#66BB6A", 1: "#C8E6C9", 2: "#FFD54F", 3: "#7E57C2", 4: "#BDBDBD"}
USE_NAMES = {0: "Training", 1: "Cut by 50-per-sender cap", 2: "Validation", 3: "Test (unseen senders)", 4: "Already in v3"}  # fmt: skip


def main() -> None:
    by = V3R["train_legitimate_by_origin"]
    swapped = OWN["4_training_set"]["old_legitimate_swapped_out"]
    leg = OWN["4_training_set"]["legitimate_by_origin"]
    older = by["older"] - swapped
    assert older == leg["v2"] + leg.get("real", 0), "older-legitimate counts do not agree"
    own_train = leg["own"]
    legit = pd.Series([older, by["apache_lists"], by["system_templates"], by["markup_gmail"], own_train], index=range(5))  # fmt: skip
    cc = OWN["4_training_set"]["class_counts"]
    tr = series(cc)
    mix = pd.Series({0: older, 3: leg["modern"], 4: own_train, 1: tr[1], 2: tr[2]})
    sp = OWN["2_split_by_sender"]
    cap = OWN["3_train_after_per_sender_cap"]
    use = pd.Series({
        0: cap["after"], 1: cap["before"] - cap["after"], 2: sp["validation"]["emails"],
        3: sp["test"]["emails"], 4: OWN["1_dropped_already_in_v3_or_repeated"],
    })  # fmt: skip
    assert use.sum() == OWN["1_own_emails_after_cleaning"]["emails"], (
        "own-email counts do not add up"
    )
    va = series(OWN["5_validation_class_counts"])
    te = series(V3R["split_class_counts"]["test"])

    fig, axes = plt.subplots(2, 3, figsize=(21, 14))
    fig.suptitle(
        "v3 Email Dataset Distribution (retrained + own email, private)",
        fontsize=18,
        fontweight="bold",
        y=1.01,
    )
    _draw_pie(axes[0, 0], legit, ORIGIN_COLORS, ORIGIN_NAMES, f"Training Legitimate by origin ({n(legit)})")  # fmt: skip
    _draw_pie(axes[0, 1], mix, MIX_COLORS, MIX_NAMES, f"Training mix ({n(mix)})")
    _draw_pie(axes[0, 2], use, USE_COLORS, USE_NAMES, f"Author's own emails, how used ({n(use)})")
    _draw_pie(axes[1, 0], tr, EMAIL_COLORS, EMAIL_NAMES, f"Train, capped at 24,500 ({n(tr)})")
    _draw_pie(axes[1, 1], va, EMAIL_COLORS, EMAIL_NAMES, f"Validation, natural ({n(va)})")
    _draw_pie(axes[1, 2], te, EMAIL_COLORS, EMAIL_NAMES, f"Test, natural, unchanged ({n(te)})")
    out_dir = Path("paper_workspace/private_figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        out_dir / "v3_email_distribution_own.png", dpi=200, bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)

    p = Path("paper_workspace/distribution_counts.json")
    out = json.loads(p.read_text())
    out["v3_email_own"] = {
        "train_legitimate_by_origin": {ORIGIN_NAMES[k]: int(v) for k, v in legit.items()},
        "train": {int(k): int(v) for k, v in tr.items()},
        "validation": {int(k): int(v) for k, v in va.items()},
        "test": {int(k): int(v) for k, v in te.items()},
        "own_emails_how_used": {USE_NAMES[k]: int(v) for k, v in use.items()},
        "own_test_held_out": OWN["5_own_test_held_out_senders"],
    }
    p.write_text(json.dumps(out, indent=2, default=int))
    print(json.dumps(out["v3_email_own"], indent=2))


if __name__ == "__main__":
    main()
