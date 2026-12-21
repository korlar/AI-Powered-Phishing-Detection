"""Phase 3 (v3 URL): distribution figures and the v2-vs-v3 table, in the v1/v2 pie style.

Reads:
  data/processed_v3_url/provenance_v3_url.json   (src/preprocess/build_v3_url.py: loaded / pool / balanced counts)
  data/processed_v2/provenance.json               (v2 URL counts)
  data/processed_v{2,3_url}/url_{train,validation,test}.csv  (only to count URL shapes per class)

Writes:
  reports/v3_url_distribution_pie.png   loaded sources -> cleaned pool -> balanced (as reports/v2_url_distribution_pie.png)
  reports/v3_url_sources_pie.png        balanced v3: legitimate by source, malicious by source
  reports/url_shape_v2_vs_v3.png        URL shape per class: v2 balanced vs v3 balanced
  paper_workspace/url_v2_vs_v3_table.md v2-vs-v3 comparison table (generated, not typed)
  paper_workspace/distribution_counts.json  key "v3_url": every number shown (other keys kept)

Usage:
    python3 scripts/plot_distribution_v3_url.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plot_distributions_v2_v3 import _draw_pie, n, save, series  # noqa: E402
from src.preprocess.build_v3_url import shape  # noqa: E402
from src.preprocess.visualize_distribution import URL_COLORS, URL_NAMES  # noqa: E402

P3 = json.loads(Path("data/processed_v3_url/provenance_v3_url.json").read_text())
V2 = json.loads(Path("data/processed_v2/provenance.json").read_text())["url"]
COUNTS = Path("paper_workspace/distribution_counts.json")
TABLE = Path("paper_workspace/url_v2_vs_v3_table.md")

SOURCE_NAMES = {
    "commoncrawl": "Common Crawl pages (2026)",
    "tranco": "Tranco domains (2026)",
    "malicious_phish": "Kaggle 651k",
    "flwrlabs_fed-phishing-urls": "flwrlabs",
    "mahmoud0333_PhishingURLsANDBenignURLs": "mahmoud0333",
    "legit_email_links": "Links in legitimate emails",
    "pirocheto_phishing-url": "pirocheto",
    "phishing_database_2026": "Phishing.Database (2026)",
    "PhishTank": "PhishTank (v2 copy)",
    "phishtank_2026": "PhishTank (2026, new)",
    "urlhaus_recent": "URLhaus",
    "openphish_2026": "OpenPhish (2026)",
    "top-1m": "top-1m list",
    "majestic_million": "Majestic Million",
}
LEGIT_SHADES = [
    "#1B5E20",
    "#2E7D32",
    "#43A047",
    "#66BB6A",
    "#81C784",
    "#A5D6A7",
    "#C8E6C9",
    "#E8F5E9",
]
MAL_SHADES = [
    "#B71C1C",
    "#C62828",
    "#D32F2F",
    "#E53935",
    "#EF5350",
    "#E57373",
    "#EF9A9A",
    "#FFCDD2",
    "#FFEBEE",
]
SHAPES = ["bare", "path", "query", "ip"]
SHAPE_NAMES = {0: "Bare domain", 1: "With path", 2: "With query", 3: "IP address"}
SHAPE_COLORS = {0: "#90A4AE", 1: "#5C6BC0", 2: "#26A69A", 3: "#FFA726"}


def per_class(d: dict[str, int]) -> pd.Series:
    tot = {0: 0, 1: 0}
    for k, v in d.items():
        tot[int(k.rsplit("|", 1)[1])] += int(v)
    return series({str(k): v for k, v in tot.items()})


def by_source(
    d: dict[str, int], label: int, min_share: float = 0.02
) -> tuple[pd.Series, dict, dict, str]:
    s = {k.rsplit("|", 1)[0]: int(v) for k, v in d.items() if k.endswith(f"|{label}")}
    s = dict(sorted(s.items(), key=lambda kv: -kv[1]))
    total = sum(s.values())
    main = {k: v for k, v in s.items() if v / total >= min_share}
    other = {k: v for k, v in s.items() if v / total < min_share}
    if len(other) == 1:  # a single small source keeps its own name
        main.update(other)
        other = {}
    names = [SOURCE_NAMES.get(k, k) for k in main]
    vals = list(main.values())
    note = ""
    if other:
        names.append(f"Other ({len(other)} sources)")
        vals.append(sum(other.values()))
        note = "Other: " + ", ".join(f"{SOURCE_NAMES.get(k, k)} {v:,}" for k, v in other.items())
    shades = LEGIT_SHADES if label == 0 else MAL_SHADES
    idx = range(len(vals))
    return pd.Series(vals, index=idx), dict(zip(idx, shades)), dict(zip(idx, names)), note


def shape_counts(folder: str) -> dict[int, dict[str, int]]:
    df = pd.concat(
        pd.read_csv(f"{folder}/url_{s}.csv", usecols=["url", "label"])
        for s in ("train", "validation", "test")
    )
    df = df.dropna()
    df["shape"] = df.url.astype(str).map(shape)
    return {
        int(lab): {sh: int((g["shape"] == sh).sum()) for sh in SHAPES}
        for lab, g in df.groupby("label")
    }


def shape_series(c: dict[str, int]) -> pd.Series:
    s = pd.Series({i: c[sh] for i, sh in enumerate(SHAPES)})
    return s[s > 0]


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}%"


def main() -> None:
    loaded = per_class(P3["rows_per_source_loaded"])
    pool = series(P3["pool"]["class_counts"])
    bal = series(P3["balanced_class_counts"])

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(21, 7))
    fig.suptitle("v3 URL Dataset Distribution", fontsize=18, fontweight="bold", y=1.02)
    _draw_pie(a, loaded, URL_COLORS, URL_NAMES, f"Loaded Sources, v2 Cleaned + New ({n(loaded)})")
    _draw_pie(b, pool, URL_COLORS, URL_NAMES, f"Cleaned Pool ({n(pool)})")
    _draw_pie(c, bal, URL_COLORS, URL_NAMES, f"Balanced, Shape x Length Matched ({n(bal)})")
    save(fig, "v3_url_distribution_pie.png")

    ls, lc, ln, lnote = by_source(P3["balanced_per_source"], 0)
    ms, mc, mn, mnote = by_source(P3["balanced_per_source"], 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(22, 8))
    fig.suptitle(
        "v3 URL Dataset: Sources of the Balanced Set", fontsize=18, fontweight="bold", y=1.02
    )
    for ax, ser, col, nam, note, ttl in (
        (a, ls, lc, ln, lnote, "Legitimate"),
        (b, ms, mc, mn, mnote, "Malicious"),
    ):
        tot = ser.sum()
        wedges, _ = ax.pie(
            ser.values,
            colors=[col[k] for k in ser.index],
            startangle=140,
            wedgeprops={"edgecolor": "white", "linewidth": 2},
        )
        for w, k in zip(wedges, ser.index):
            if ser[k] / tot >= 0.05:
                ang = (w.theta2 + w.theta1) / 2
                x, y = 0.6 * math.cos(math.radians(ang)), 0.6 * math.sin(math.radians(ang))
                ax.text(
                    x,
                    y,
                    f"{100 * ser[k] / tot:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=11,
                    fontweight="bold",
                )
        ax.legend(
            wedges,
            [f"{nam[k]}  {ser[k]:,}  ({100 * ser[k] / tot:.1f}%)" for k in ser.index],
            loc="center left",
            bbox_to_anchor=(0.95, 0.5),
            fontsize=11,
            frameon=False,
        )
        ax.set_title(f"{ttl} by Source ({n(ser)})", fontsize=14, fontweight="bold")
        if note:
            ax.text(0.5, -0.06, note, transform=ax.transAxes, ha="center", fontsize=10)
    save(fig, "v3_url_sources_pie.png")

    v2s, v3s = shape_counts("data/processed_v2"), shape_counts("data/processed_v3_url")
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle(
        "URL Shape per Class: v2 vs v3 (balanced sets)", fontsize=18, fontweight="bold", y=1.0
    )
    for row, (ver, sc) in enumerate((("v2", v2s), ("v3", v3s))):
        for col, lab in enumerate((0, 1)):
            s = shape_series(sc[lab])
            _draw_pie(
                axes[row, col], s, SHAPE_COLORS, SHAPE_NAMES, f"{ver} {URL_NAMES[lab]} ({n(s)})"
            )
    save(fig, "url_shape_v2_vs_v3.png")

    v2_bal = {
        k: sum(int(V2["split_class_counts"][s][str(k)]) for s in V2["split_class_counts"])
        for k in (0, 1)
    }
    v2_src = sum(len(c) for c in V2["per_source_label_counts_after_mapping"].values())
    v3_src = len(P3["balanced_per_source"])
    sp3, sp2 = P3["splits"], V2["split_sizes"]
    pool_c = P3["pool"]["class_counts"]
    v3_2026 = {
        lab: sum(
            v
            for k, v in P3["balanced_per_source"].items()
            if k.endswith(f"|{lab}")
            and k.rsplit("|", 1)[0]
            in (
                "commoncrawl",
                "tranco",
                "phishing_database_2026",
                "phishtank_2026",
                "openphish_2026",
                "urlhaus_recent",
            )
        )
        for lab in (0, 1)
    }
    rows = [
        ("Balanced rows", f"{sum(v2_bal.values()):,}", f"{int(P3['balanced_rows']):,}"),
        (
            "Legitimate / malicious",
            f"{v2_bal[0]:,} / {v2_bal[1]:,}",
            f"{int(bal[0]):,} / {int(bal[1]):,}",
        ),
        (
            "Train / validation / test",
            f"{sp2['train']:,} / {sp2['validation']:,} / {sp2['test']:,}",
            f"{sp3['train']['rows']:,} / {sp3['validation']['rows']:,} / {sp3['test']['rows']:,}",
        ),
        ("Split unit", "host (hash)", "registrable domain (hash)"),
        (
            "Hosts / domains shared train-test",
            str(V2["host_overlap_train_test"]),
            str(P3["registrable_domain_overlap_train_test"]),
        ),
        ("Source-label groups in balanced set", str(v2_src), str(v3_src)),
        (
            "Cleaned pool before balancing",
            f"{int(V2['unbalanced_rows']):,}",
            f"{int(P3['pool']['rows']):,}",
        ),
        (
            "Pool legitimate / malicious",
            f"{int(V2['unbalanced_class_counts']['0']):,} / {int(V2['unbalanced_class_counts']['1']):,}",
            f"{int(pool_c['0']):,} / {int(pool_c['1']):,}",
        ),
        (
            "Domain-popularity-list rows in the cleaned pool",
            f"{P3['v2_popularity_list_rows_replaced_by_tranco']:,} (top-1m, Majestic)",
            f"{P3['pool']['per_source']['tranco|0']:,} (Tranco)",
        ),
        (
            "Balancing",
            "random undersampling per class",
            "shape x length matching; malicious IP capped at 2%",
        ),
    ]
    for lab, name in ((0, "Legitimate"), (1, "Malicious")):
        t2, t3 = sum(v2s[lab].values()), sum(v3s[lab].values())
        rows.append(
            (
                f"{name}: bare / path / query / IP",
                " / ".join(pct(v2s[lab][s], t2) for s in SHAPES),
                " / ".join(pct(v3s[lab][s], t3) for s in SHAPES),
            )
        )
    rows += [
        (
            "Legitimate rows from 2026 sources",
            "none known (list dates not recorded)",
            f"{v3_2026[0]:,} ({pct(v3_2026[0], int(bal[0]))})",
        ),
        (
            "Malicious rows from 2026 sources",
            f"{V2['per_source_label_counts_after_mapping']['urlhaus_recent']['1']:,} before balancing (URLhaus)",
            f"{v3_2026[1]:,} ({pct(v3_2026[1], int(bal[1]))})",
        ),
    ]
    md = ["| | v2 URL | v3 URL |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
    TABLE.write_text(
        "<!-- generated by scripts/plot_distribution_v3_url.py; do not edit by hand -->\n"
        + "\n".join(md)
        + "\n"
    )
    print("\n".join(md))

    out = json.loads(COUNTS.read_text()) if COUNTS.exists() else {}
    out["v3_url"] = {
        "loaded_by_class": loaded.to_dict(),
        "pool_by_class": pool.to_dict(),
        "balanced_by_class": bal.to_dict(),
        "balanced_per_source": P3["balanced_per_source"],
        "shape_counts_balanced": {"v2": v2s, "v3": v3s},
        "rows_from_2026_sources": v3_2026,
        "splits": P3["splits"],
    }
    COUNTS.write_text(json.dumps(out, indent=2, default=int))
    print("updated", COUNTS)


if __name__ == "__main__":
    main()
