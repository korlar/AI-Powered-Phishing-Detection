"""Draw the two architecture figures (offline pipeline, runtime architecture).

Dataset counts are read from JSON, never typed here:
  paper_workspace/v1_corpus_counts.json   (written by --count-v1 from the v1 raw and processed CSVs)
  data/processed_v2/provenance.json       (src/preprocess/build_v2_corpora.py)
  data/processed_v3/provenance_v3.json    (src/preprocess/build_v3_email.py, split_v3_email.py)
  data/processed_v3_url/provenance_v3_url.json (src/preprocess/build_v3_url.py)
Training settings are read from configs/training*.yaml.

Writes docs/Architectural_Framework/Part1_Offline_Pipeline.png and Part2_Runtime_Architecture.png.

Usage:
    python3 scripts/draw_architecture.py --count-v1   # once, or when the v1 data changes (slow)
    python3 scripts/draw_architecture.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "docs/Architectural_Framework"
V1_COUNTS = ROOT / "paper_workspace/v1_corpus_counts.json"

INK = "#1f2933"
GREY = ("#f3f4f6", "#6b7280")
BLUE = ("#e8f0fa", "#2f6db3")
GREEN = ("#e7f4ec", "#2e8555")
ORANGE = ("#fdf0e3", "#c26a1b")
PURPLE = ("#f0ebf8", "#6f4fa8")
TEAL = ("#e6f4f5", "#1f7a85")


def count_v1() -> None:
    from src.preprocess import visualize_distribution as vd

    def counts(name: str) -> dict[str, int]:
        s = pd.read_csv(ROOT / "data/processed" / name, usecols=["label"])["label"]
        return {str(k): int(v) for k, v in s.value_counts().sort_index().items()}

    def as_dict(s: pd.Series) -> dict[str, int]:
        return {str(int(k)): int(v) for k, v in s.sort_index().items()}

    raw_email, raw_url = vd._count_original_emails(), vd._count_original_urls()
    result = {
        "email": {
            "raw_rows": int(raw_email.sum()),
            "raw": as_dict(raw_email),
            "cleaned": counts("email_cleaned.csv"),
            "splits": {
                s: sum(counts(f"email_{s}.csv").values()) for s in ("train", "validation", "test")
            },
        },
        "url": {
            "raw_rows": int(raw_url.sum()),
            "raw": as_dict(raw_url),
            "unbalanced": counts("url_cleaned_unbalanced.csv"),
            "balanced": counts("url_cleaned.csv"),
            "splits": {
                s: sum(counts(f"url_{s}.csv").values()) for s in ("train", "validation", "test")
            },
        },
    }
    V1_COUNTS.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def canvas(width: float, height: float) -> tuple[plt.Figure, Axes]:
    """Axes whose data units are inches, so box sizes and font sizes are easy to relate."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    color: tuple[str, str] = GREY,
    size: float = 7.2,
    dashed: bool = False,
) -> None:
    """Box with its lower-left corner at (x, y): bold title line, then body text."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.05",
            facecolor=color[0],
            edgecolor=color[1],
            linewidth=1.0,
            linestyle="--" if dashed else "-",
        )
    )
    line = size * 1.28 / 72
    n_title = title.count("\n") + 1 if title else 0
    n_body = body.count("\n") + 1 if body else 0
    top = y + h / 2 + (n_title + n_body) * line / 2
    common = {"ha": "center", "color": INK, "fontsize": size, "linespacing": 1.1}
    if title:
        ax.text(x + w / 2, top - n_title * line / 2, title, va="center", weight="bold", **common)
    if body:
        ax.text(x + w / 2, top - (n_title + n_body / 2) * line, body, va="center", **common)


def arrow(
    ax: Axes, points: list[tuple[float, float]], dashed: bool = False, both: bool = False
) -> None:
    """Polyline through points with an arrow head on the last segment."""
    style = "--" if dashed else "-"
    if len(points) > 2:
        xs, ys = zip(*points[:-1])
        ax.plot(xs, ys, color="#4b5563", lw=1.0, ls=style, solid_capstyle="butt")
    ax.annotate(
        "",
        xy=points[-1],
        xytext=points[-2],
        arrowprops={
            "arrowstyle": "<|-|>" if both else "-|>",
            "color": "#4b5563",
            "lw": 1.0,
            "ls": style,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 8,
        },
    )


def label(ax: Axes, x: float, y: float, text: str, size: float = 6.6, **kw: object) -> None:
    style = {"ha": "center", "va": "center", "color": "#374151", "style": "italic", **kw}
    ax.text(x, y, text, fontsize=size, **style)


def offline() -> None:
    v1 = json.loads(V1_COUNTS.read_text())
    v2 = json.loads((ROOT / "data/processed_v2/provenance.json").read_text())
    v3 = json.loads((ROOT / "data/processed_v3/provenance_v3.json").read_text())
    v3u = json.loads((ROOT / "data/processed_v3_url/provenance_v3_url.json").read_text())
    cfg = yaml.safe_load((ROOT / "configs/training.yaml").read_text())
    cfg3 = yaml.safe_load((ROOT / "configs/training_v3.yaml").read_text())
    n_email = len(v2["email"]["per_source_label_counts_after_mapping"])
    n_url = len(v2["url"]["per_source_label_counts_after_mapping"])

    def mix(c: dict[str, int]) -> str:
        return f"{c['0']:,} legitimate\n{c['1']:,} spam, {c['2']:,} phishing"

    def split(s: dict[str, int]) -> str:
        return f"{s['train']:,} / {s['validation']:,} / {s['test']:,}"

    e1, u1, e2, u2, s3 = v1["email"], v1["url"], v2["email"], v2["url"], v3["splits"]
    weights = " / ".join(f"{w:.2f}" for w in cfg3["email"]["class_weights"])

    rows = [
        "Sources",
        "Cleaning and\nlabelling",
        "Corpus",
        "Train / val. /\ntest split",
        "Fine-tuned\nmodels",
    ]
    heights = [0.62, 0.62, 0.64, 0.64, 0.52]
    cells = [
        [
            (
                "",
                f"{n_email} email datasets\n{e1['raw_rows']:,} records\n"
                f"{n_url} URL sources\n{u1['raw_rows']:,} labelled rows",
            ),
            ("", "Same raw files as v1\n4 email datasets excluded\nURLhaus feed recovered"),
            (
                "",
                "v2 emails, plus real email from:\nfull Nazario archive,\nphishing_pot, PhishFuzzer seed",
            ),
            (
                "",
                "v2 URL sources, plus Common Crawl\npages, Tranco 2026, links in legit.\nemail, Phishing.Database,\nPhishTank, OpenPhish (2026)",
            ),
        ],
        [
            (
                "",
                "Labels inferred from file names\nand label columns\nExact deduplication\nBenign URLs undersampled",
            ),
            (
                "",
                "Explicit label rule per source\nConflicting labels dropped\nURLs in one canonical form\nBenign URLs undersampled",
            ),
            (
                "",
                "English filter, written label rules\nCollector addresses removed\nNear-duplicates removed\nConflicting labels dropped",
            ),
            (
                "",
                "Defacement, shortener URLs removed\nURLs on malicious hosts removed\nAt most 20 URLs per host and class\nClasses matched on shape, length",
            ),
        ],
        [
            (
                f"{sum(e1['cleaned'].values()):,} emails",
                mix(e1["cleaned"])
                + f"\n$\\bf{{{sum(u1['balanced'].values()):,}}}$ balanced URLs".replace(",", "{,}"),
            ),
            (
                f"{e2['cleaned_rows']:,} emails",
                mix(e2["cleaned_class_counts"])
                + f"\n$\\bf{{{u2['balanced_rows']:,}}}$ balanced URLs".replace(",", "{,}"),
            ),
            (
                f"{v3['pool_rows']:,} emails",
                mix(v3["pool_class_counts"]) + "\n(URL corpus: see v3 URL)",
            ),
            (
                f"{v3u['balanced_rows']:,} URLs",
                f"{v3u['balanced_class_counts']['0']:,} legitimate\n{v3u['balanced_class_counts']['1']:,} malicious\n"
                "same bare / path / query mix",
            ),
        ],
        [
            ("Stratified random", f"Email {split(e1['splits'])}\nURL {split(u1['splits'])}"),
            (
                "Email stratified, URL by hostname",
                f"Email {split(e2['split_sizes'])}\nURL {split(u2['split_sizes'])}",
            ),
            (
                "By near-duplicate group",
                f"Email {split(s3['split_sizes'])}\nLegitimate and spam capped at\n"
                f"{s3['train_cap_per_majority_class']:,} each in training only",
            ),
            (
                "URL by registrable domain",
                "URL "
                + " / ".join(
                    f"{v3u['splits'][k]['rows']:,}" for k in ("train", "validation", "test")
                ),
            ),
        ],
        [
            ("Email-RoBERTa v1\nURL-RoBERTa v1", "audited, superseded"),
            ("Email-RoBERTa v2\nURL-RoBERTa v2", "email model served by default"),
            ("Email-RoBERTa v3", f"class weights {weights}\noptional at runtime"),
            ("URL-RoBERTa v3", "served by default"),
        ],
    ]
    heads = [
        "v1: original benchmark",
        "v2: corrected benchmark",
        "v3: expanded email",
        "v3 URL: rebuilt URL",
    ]
    colors = [GREY, BLUE, GREEN, TEAL]

    fig_w, fig_h = 9.55, 5.66
    fig, ax = canvas(fig_w, fig_h)
    left, gap, cw, vgap = 1.0, 0.2, 1.95, 0.15
    xs = [left + i * (cw + gap) for i in range(4)]
    right = xs[3] + cw
    y = fig_h - 0.3 - 0.3
    for x, head, c in zip(xs, heads, colors):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                cw,
                0.3,
                boxstyle="round,pad=0,rounding_size=0.05",
                facecolor=c[1],
                edgecolor=c[1],
            )
        )
        ax.text(
            x + cw / 2,
            y + 0.15,
            head,
            color="white",
            weight="bold",
            fontsize=8,
            ha="center",
            va="center",
        )

    for x in xs[:2]:
        arrow(ax, [(x + cw, y + 0.15), (x + cw + gap, y + 0.15)])
    # v3 URL is rebuilt from the v2 URL sources: branch arrow from the v2 header
    top = y + 0.3
    arrow(
        ax,
        [
            (xs[1] + cw / 2, top),
            (xs[1] + cw / 2, top + 0.16),
            (xs[3] + cw / 2, top + 0.16),
            (xs[3] + cw / 2, top),
        ],
    )

    def shared(y: float, h: float, name: str, title: str, body: str) -> None:
        box(ax, left, y, right - left, h, title, body, ORANGE)
        ax.text(
            left - 0.1,
            y + h / 2,
            name,
            fontsize=7.4,
            weight="bold",
            ha="right",
            va="center",
            color=INK,
        )

    ec, uc = cfg["email"], cfg["url"]
    y -= 0.1
    for r, (name, h) in enumerate(zip(rows, heights)):
        if r == 4:
            th = 0.42
            y -= th
            shared(
                y,
                th,
                "Tokenising,\nfine-tuning",
                f"RoBERTa tokenizer (email {ec['max_length']} tokens, URL {uc['max_length']} tokens), "
                f"then {ec['model_name_or_path']} fine-tuning",
                f"{ec['num_train_epochs']} epochs, learning rate {float(ec['learning_rate']):.0e}".replace(
                    "e-0", "e-"
                )
                + ", best epoch chosen by validation macro F1; same hyperparameters for every version",
            )
            for x in xs:
                arrow(ax, [(x + cw / 2, y), (x + cw / 2, y - vgap)])
            y -= vgap
        y -= h
        ax.text(
            left - 0.1,
            y + h / 2,
            name,
            fontsize=7.4,
            weight="bold",
            ha="right",
            va="center",
            color=INK,
        )
        for x, (t, b), c in zip(xs, cells[r], colors):
            box(ax, x, y, cw, h, t, b, c, size=6.9)
            arrow(ax, [(x + cw / 2, y), (x + cw / 2, y - vgap)])
        y -= vgap
    h = 0.52
    y -= h
    shared(
        y,
        h,
        "Evaluation",
        "Test splits, and test items unseen by the models being compared",
        "TF-IDF baselines, calibration, label-conflict and shared-host audit, URL-override ablation,\n"
        "links from real email, paired bootstrap confidence intervals",
    )
    fig.savefig(OUT / "Part1_Offline_Pipeline.png", dpi=400, facecolor="white")
    plt.close(fig)
    print("bottom margin", round(y, 3))


def runtime() -> None:
    fig_w, fig_h = 7.6, 6.3
    fig, ax = canvas(fig_w, fig_h)
    s = 7.2

    def tier(y: float, h: float, name: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (0.08, y),
                fig_w - 0.16,
                h,
                boxstyle="round,pad=0,rounding_size=0.06",
                facecolor="#fbfbfc",
                edgecolor="#c5cad1",
                linewidth=0.8,
            )
        )
        ax.text(
            0.22,
            y + h / 2,
            name,
            rotation=90,
            fontsize=7.4,
            weight="bold",
            ha="center",
            va="center",
            color="#4b5563",
        )

    # Clients
    tier(5.46, 0.76, "Clients")
    box(ax, 0.5, 5.58, 1.4, 0.52, "Analyst", "web browser", GREY, s)
    box(
        ax,
        2.5,
        5.58,
        2.3,
        0.52,
        "Streamlit console (port 8501)",
        "single, batch, file upload, history",
        BLUE,
        s,
    )
    box(ax, 5.5, 5.58, 1.9, 0.52, "API client", "scripts, other tools", GREY, s)
    arrow(ax, [(1.9, 5.84), (2.5, 5.84)], both=True)

    # Gateway
    tier(4.02, 1.2, "FastAPI\n(port 8000)")
    mw = [
        ("JSON logging", "request timing"),
        ("Size guard", "over 5 MB: 413"),
        ("GZip", "replies over 1 kB"),
        ("Rate limiter", "100 per 60 s: 429"),
        ("CORS", "allowed origins"),
    ]
    bw, g = 1.22, 0.2
    for i, (t, b) in enumerate(mw):
        x = 0.5 + i * (bw + g)
        box(ax, x, 4.68, bw, 0.42, t, b, ORANGE, 6.9)
        if i:
            arrow(ax, [(x - g, 4.89), (x, 4.89)])
    box(
        ax,
        0.5,
        4.12,
        6.9,
        0.36,
        "",
        "JWT authentication (401) and Pydantic validation (422)  |  "
        "routes: /predict, /predict/batch, /history",
        ORANGE,
        s,
    )
    arrow(ax, [(6.79, 4.68), (6.79, 4.48)])
    arrow(ax, [(3.65, 5.58), (3.65, 5.32), (1.11, 5.32), (1.11, 5.10)])
    ax.plot([6.45, 6.45, 3.65], [5.58, 5.32, 5.32], color="#4b5563", lw=1.0)
    label(ax, 5.05, 5.39, "HTTP/JSON with JWT")

    # Inference
    tier(1.2, 2.62, "Inference")
    box(ax, 0.5, 3.2, 1.75, 0.42, "Email input", "text in lower case", GREY, s)
    box(ax, 2.85, 3.2, 1.75, 0.42, "Link extraction", "URLs found in the email", GREY, s)
    box(ax, 5.2, 3.2, 2.2, 0.42, "URL input", "standalone URL", GREY, s)
    arrow(ax, [(1.375, 4.12), (1.375, 3.62)])
    arrow(ax, [(6.3, 4.12), (6.3, 3.62)])
    arrow(ax, [(2.25, 3.41), (2.85, 3.41)])
    box(
        ax,
        2.85,
        2.56,
        4.55,
        0.42,
        "URL normalisation, allowlist check, canonical form",
        "allowlisted domains skip the model",
        GREY,
        s,
    )
    arrow(ax, [(3.725, 3.2), (3.725, 2.98)])
    arrow(ax, [(6.3, 3.2), (6.3, 2.98)])
    box(ax, 0.5, 1.92, 1.75, 0.42, "Email-RoBERTa v2", "v3 optional", GREEN, s)
    box(
        ax,
        2.85,
        1.92,
        4.55,
        0.42,
        "URL-RoBERTa v3",
        "malicious if score is at least 0.85",
        GREEN,
        s,
    )
    arrow(ax, [(1.375, 3.2), (1.375, 2.34)])
    arrow(ax, [(5.125, 2.56), (5.125, 2.34)])
    box(
        ax,
        0.5,
        1.3,
        1.75,
        0.4,
        "Gradient saliency",
        "on request, email only",
        PURPLE,
        s,
        dashed=True,
    )
    box(
        ax,
        2.85,
        1.3,
        4.55,
        0.4,
        "Verdict aggregation",
        "email label decides; flagged links are advisory (override off by default)",
        PURPLE,
        s,
    )
    arrow(ax, [(5.125, 1.92), (5.125, 1.70)])
    arrow(ax, [(1.375, 1.92), (1.375, 1.81), (2.55, 1.81), (2.55, 1.59), (2.85, 1.59)])
    arrow(ax, [(2.85, 1.41), (2.25, 1.41)], dashed=True)

    # Output
    tier(0.1, 0.86, "Output")
    box(
        ax,
        0.5,
        0.24,
        3.6,
        0.54,
        "JSON response to the client",
        "label, confidence, message with flagged links, token scores",
        BLUE,
        s,
    )
    box(
        ax,
        4.7,
        0.24,
        2.7,
        0.54,
        "SQLite audit store",
        "every prediction; read by /history",
        BLUE,
        s,
    )
    arrow(ax, [(1.375, 1.3), (1.375, 0.78)], dashed=True)
    arrow(ax, [(3.475, 1.3), (3.475, 0.78)])
    arrow(ax, [(6.05, 1.3), (6.05, 0.78)])
    fig.savefig(OUT / "Part2_Runtime_Architecture.png", dpi=400, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count-v1", action="store_true", help="recount the v1 corpora first")
    if parser.parse_args().count_v1:
        count_v1()
    offline()
    runtime()
