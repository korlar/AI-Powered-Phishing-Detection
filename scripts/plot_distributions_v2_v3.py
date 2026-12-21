"""Distribution figures for the v2 email and URL data and the v3 email data.

Run:    python3 scripts/plot_distributions_v2_v3.py
Output: reports/v2_*_distribution.png, reports/v3_email_distribution*.png, distribution_counts.json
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
from src.preprocess.visualize_distribution import (  # noqa: E402
    EMAIL_COLORS,
    EMAIL_NAMES,
    URL_COLORS,
    URL_NAMES,
)
from src.preprocess.visualize_distribution import (
    _draw_pie as _base_pie,
)

REPORTS = Path("reports")
V2 = json.loads(Path("data/processed_v2/provenance.json").read_text())
V3 = json.loads(Path("data/processed_v3/provenance_v3.json").read_text())
V3R = json.loads(Path("data/processed_v3r/provenance.json").read_text())
MODERN_COLORS = {0: "#B3E5FC", 1: "#4FC3F7", 2: "#0288D1", 3: "#01579B"}
MODERN_NAMES = {
    0: "Older emails",
    1: "Apache lists",
    2: "System templates",
    3: "Markup newsletters",
}
MIX_COLORS = {0: "#B3E5FC", 3: "#0288D1", 1: "#FFB74D", 2: "#EF5350"}
MIX_NAMES = {0: "Legitimate, older", 3: "Legitimate, modern", 1: "Spam", 2: "Phishing"}


def _draw_pie(ax, counts, colors, names, title) -> None:  # type: ignore[no-untyped-def]
    """v1 pie style; slices under 5% get their percentage in the outside label (readable)."""
    _base_pie(ax, counts, colors, names, title)
    total = counts.sum()
    pct_texts = [t for t in ax.texts if t.get_text().endswith("%")]
    name_texts = [t for t in ax.texts if not t.get_text().endswith("%")]
    for k, pt, nt in zip(counts.index, pct_texts, name_texts):
        if counts[k] / total < 0.05:
            pt.set_visible(False)
            nt.set_text(f"{nt.get_text()}  {100 * counts[k] / total:.1f}%")


def series(d: dict[str, int]) -> pd.Series:
    return pd.Series({int(k): int(v) for k, v in d.items()}).sort_index()


def summed_sources(per_source: dict[str, dict]) -> pd.Series:
    tot: dict[str, int] = {}
    for c in per_source.values():
        if "excluded" in c:
            continue
        for k, v in c.items():
            tot[k] = tot.get(k, 0) + int(v)
    return series(tot)


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(REPORTS / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", REPORTS / name)


def n(s: pd.Series) -> str:
    return f"N = {int(s.sum()):,}"


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    out: dict[str, dict] = {}

    # v2 email
    e_src = summed_sources(V2["email"]["per_source_label_counts_after_mapping"])
    e_clean = series(V2["email"]["cleaned_class_counts"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("v2 Email Dataset Distribution", fontsize=18, fontweight="bold", y=1.02)
    _draw_pie(a, e_src, EMAIL_COLORS, EMAIL_NAMES, f"Mapped Sources, Before Dedup ({n(e_src)})")
    _draw_pie(b, e_clean, EMAIL_COLORS, EMAIL_NAMES, f"Cleaned (After Dedup) ({n(e_clean)})")
    save(fig, "v2_email_distribution.png")
    out["v2_email"] = {"mapped_sources": e_src.to_dict(), "cleaned": e_clean.to_dict()}

    # v2 URL
    u_src = summed_sources(V2["url"]["per_source_label_counts_after_mapping"])
    u_clean = series(V2["url"]["unbalanced_class_counts"])
    u_bal = pd.Series(
        {
            k: sum(
                int(V2["url"]["split_class_counts"][s][str(k)])
                for s in V2["url"]["split_class_counts"]
            )
            for k in (0, 1)
        }
    )
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(21, 7))
    fig.suptitle("v2 URL Dataset Distribution", fontsize=18, fontweight="bold", y=1.02)
    _draw_pie(a, u_src, URL_COLORS, URL_NAMES, f"Mapped Sources ({n(u_src)})")
    _draw_pie(b, u_clean, URL_COLORS, URL_NAMES, f"Cleaned (After Dedup) ({n(u_clean)})")
    _draw_pie(c, u_bal, URL_COLORS, URL_NAMES, f"Balanced (Undersampled) ({n(u_bal)})")
    save(fig, "v2_url_distribution.png")
    out["v2_url"] = {
        "mapped_sources": u_src.to_dict(),
        "cleaned_unbalanced": u_clean.to_dict(),
        "balanced": u_bal.to_dict(),
    }

    # v3 email
    v3_pool = series(V3["pool_class_counts"])
    v3_new = series(V3["pool_class_counts_by_origin"]["real"])
    v3_syn = series(V3["synthetic_separate"]["class_counts"])
    sp = V3["splits"]["split_class_counts"]
    v3_tr, v3_va, v3_te = (series(sp[s]) for s in ("train", "validation", "test"))
    fig, axes = plt.subplots(2, 3, figsize=(21, 14))
    fig.suptitle("v3 Email Dataset Distribution", fontsize=18, fontweight="bold", y=1.01)
    _draw_pie(axes[0, 0], e_clean, EMAIL_COLORS, EMAIL_NAMES, f"v2 Cleaned ({n(e_clean)})")
    _draw_pie(axes[0, 1], v3_new, EMAIL_COLORS, EMAIL_NAMES, f"New Real Emails ({n(v3_new)})")
    _draw_pie(axes[0, 2], v3_pool, EMAIL_COLORS, EMAIL_NAMES, f"v3 Cleaned Pool ({n(v3_pool)})")
    cap = V3["splits"]["train_cap_per_majority_class"]
    _draw_pie(
        axes[1, 0], v3_tr, EMAIL_COLORS, EMAIL_NAMES, f"Train, capped at {cap:,} ({n(v3_tr)})"
    )
    _draw_pie(axes[1, 1], v3_va, EMAIL_COLORS, EMAIL_NAMES, f"Validation, natural ({n(v3_va)})")
    _draw_pie(axes[1, 2], v3_te, EMAIL_COLORS, EMAIL_NAMES, f"Test, natural ({n(v3_te)})")
    save(fig, "v3_email_distribution.png")

    sp_r = V3R["split_class_counts"]
    r_tr, r_va, r_te = (series(sp_r[s]) for s in ("train", "validation", "test"))
    by = V3R["train_legitimate_by_origin"]
    legit = pd.Series(
        [by["older"], by["apache_lists"], by["system_templates"], by["markup_gmail"]],
        index=[0, 1, 2, 3],
    )
    mix = pd.Series({0: by["older"], 3: r_tr[0] - by["older"], 1: r_tr[1], 2: r_tr[2]}).loc[
        [0, 3, 1, 2]
    ]
    fig, axes = plt.subplots(2, 3, figsize=(21, 14))
    fig.suptitle(
        "v3 Email Dataset Distribution (retrained)",
        fontsize=18,
        fontweight="bold",
        y=1.01,
    )
    _draw_pie(axes[0, 0], v3_pool, EMAIL_COLORS, EMAIL_NAMES, f"v3 Cleaned Pool ({n(v3_pool)})")
    _draw_pie(
        axes[0, 1],
        legit,
        MODERN_COLORS,
        MODERN_NAMES,
        f"Training Legitimate by origin ({n(legit)})",
    )
    _draw_pie(axes[0, 2], mix, MIX_COLORS, MIX_NAMES, f"Training mix ({n(mix)})")
    cap = V3["splits"]["train_cap_per_majority_class"]
    _draw_pie(axes[1, 0], r_tr, EMAIL_COLORS, EMAIL_NAMES, f"Train, capped at {cap:,} ({n(r_tr)})")
    _draw_pie(axes[1, 1], r_va, EMAIL_COLORS, EMAIL_NAMES, f"Validation, natural ({n(r_va)})")
    _draw_pie(axes[1, 2], r_te, EMAIL_COLORS, EMAIL_NAMES, f"Test, natural ({n(r_te)})")
    save(fig, "v3_email_distribution_retrained.png")
    out["v3_email_retrained"] = {
        "train": r_tr.to_dict(),
        "validation": r_va.to_dict(),
        "test": r_te.to_dict(),
        "train_legitimate_by_origin": by,
        "modern_by_split_and_source": V3R["modern_by_split_and_source"],
    }
    out["v3_email"] = {
        "v2_cleaned": e_clean.to_dict(),
        "new_real_added": v3_new.to_dict(),
        "pool": v3_pool.to_dict(),
        "train_capped": v3_tr.to_dict(),
        "validation": v3_va.to_dict(),
        "test": v3_te.to_dict(),
        "synthetic_separate_not_used": v3_syn.to_dict(),
        "phishing_by_source": V3["phishing_by_source"],
    }

    Path("paper_workspace/distribution_counts.json").write_text(
        json.dumps(out, indent=2, default=int)
    )
    print(json.dumps(out, indent=2, default=int))


if __name__ == "__main__":
    main()
