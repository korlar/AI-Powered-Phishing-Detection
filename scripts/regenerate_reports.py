"""Regenerate the evaluation figures in reports/ from the single
source of truth used by the manuscript tables: paper_workspace/reviewer_benchmarks.json.

Why: the original PNGs were produced by src/models/generate_report.py in an FP32 run,
while the manuscript tables come from the FP16 benchmark run (scripts/reproduce_benchmarks.py).
The two differ by one borderline sample, so figures and tables disagreed. Plotting from the
same JSON guarantees they match exactly. No model inference is needed.

Outputs (reports/):
    email_confusion_matrix.png         Email-RoBERTa, argmax, N = 60,974
    email_classification_report.png    per-class P/R/F1 for the same matrix
    url_confusion_matrix.png           URL-RoBERTa, threshold 0.50, N = 217,419
    url_classification_report.png      per-class P/R/F1 for the same matrix
    v2_email_v1_vs_v2.png              v1 vs v2 Email-RoBERTa on the v2 test split (from v2_results.json)
    v3_email_v2_vs_v3.png              v2 vs v3 Email-RoBERTa on unseen v3 test items (from v3_results.json)
    v2_email_model_report.png          v2 email model on the v2 test split: confusion matrix + P/R/F1
    v3_email_model_report.png          v3 email model on the v3 test split: confusion matrix + P/R/F1
    v2_url_v1_vs_v2.png                v1 vs v2 URL-RoBERTa at 0.85 on the host-disjoint v2 test split

Usage:
    python3 scripts/regenerate_reports.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "paper_workspace" / "reviewer_benchmarks.json"
V2 = ROOT / "paper_workspace" / "v2_results.json"
OUT = ROOT / "reports"

EMAIL_CLASSES = ["Legitimate", "Spam", "Phishing"]
URL_CLASSES = ["Legitimate", "Phishing"]


def per_class(cm: np.ndarray) -> dict[str, np.ndarray]:
    tp = np.diag(cm).astype(float)
    precision = tp / cm.sum(axis=0)
    recall = tp / cm.sum(axis=1)
    f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def plot_cm(ax, cm: np.ndarray, classes: list[str], title: str) -> None:
    row_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    annot = np.array(
        [
            [f"{cm[i, j]:,}\n({row_pct[i, j]:.2f}%)" for j in range(cm.shape[1])]
            for i in range(cm.shape[0])
        ]
    )
    sns.heatmap(
        row_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=100,
        cbar=False,
        xticklabels=classes,
        yticklabels=classes,
        linewidths=0.5,
        linecolor="white",
        annot_kws={"fontsize": 11},
        ax=ax,
    )
    ax.set_title(title, fontsize=12)
    ax.set_ylabel("Actual label")
    ax.set_xlabel("Predicted label")


def save_cm(cm: np.ndarray, classes: list[str], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5) if len(classes) == 3 else (6, 5))
    plot_cm(ax, cm, classes, title)
    fig.text(
        0.5,
        0.005,
        "Cells: count (row-normalised % of actual class)",
        ha="center",
        fontsize=9,
        color="#555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_class_report(ax, cm: np.ndarray, classes: list[str], title: str) -> None:
    m = per_class(cm)
    x = np.arange(len(classes))
    width = 0.26
    for k, (name, color) in enumerate(
        zip(("precision", "recall", "f1"), ("#2b6cb0", "#68a0d8", "#1a365d"))
    ):
        bars = ax.bar(
            x + (k - 1) * width,
            m[name],
            width,
            label=name.capitalize() if name != "f1" else "F1-score",
            color=color,
        )
        ax.bar_label(bars, labels=[f"{v:.4f}" for v in m[name]], fontsize=8, padding=2, rotation=90)
    ax.set_xticks(x, classes)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title(title, fontsize=12)
    # below the axis, so the legend never covers a bar or its value
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=3, fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)


def save_class_report(cm: np.ndarray, classes: list[str], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_class_report(ax, cm, classes, title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def save_model_report(cm: np.ndarray, classes: list[str], title: str, path: Path) -> None:
    """One model on one test split: confusion matrix (left) and per-class scores (right)."""
    f1 = per_class(cm)["f1"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"{title} (N = {int(cm.sum()):,}; accuracy {100 * np.trace(cm) / cm.sum():.2f}%, "
        f"macro F1 {f1:.4f})",
        fontsize=14,
    )
    plot_cm(axes[0], cm, classes, "Confusion matrix: count (% of actual class)")
    support = cm.sum(axis=1)
    labels = [f"{c}\n(n = {int(k):,})" for c, k in zip(classes, support)]
    plot_class_report(axes[1], cm, labels, "Precision, recall and F1 by class")
    axes[1].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3, fontsize=9, frameon=False
    )
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    bench = json.loads(BENCH.read_text())
    email_cm = np.array(
        bench["email_prob_metrics"]["threshold_sweep"]["argmax"]["confusion_matrix"]
    )
    url_cm = np.array(
        bench["url_prob_metrics"]["threshold_sweep"]["argmax_0.50"]["confusion_matrix"]
    )
    svc_cm = np.array(bench["benchmark_1_tfidf"]["email"]["linear_svc"]["confusion_matrix"])

    n_e, n_u = int(email_cm.sum()), int(url_cm.sum())
    save_cm(
        email_cm,
        EMAIL_CLASSES,
        f"v1 Email-RoBERTa confusion matrix (argmax, N = {n_e:,})",
        OUT / "email_confusion_matrix.png",
    )
    save_class_report(
        email_cm,
        EMAIL_CLASSES,
        f"v1 Email-RoBERTa per-class metrics (N = {n_e:,})",
        OUT / "email_classification_report.png",
    )
    save_cm(
        url_cm,
        URL_CLASSES,
        f"v1 URL-RoBERTa confusion matrix (threshold 0.50, N = {n_u:,})",
        OUT / "url_confusion_matrix.png",
    )
    save_class_report(
        url_cm,
        URL_CLASSES,
        f"v1 URL-RoBERTa per-class metrics (threshold 0.50, N = {n_u:,})",
        OUT / "url_classification_report.png",
    )

    for label, cm, classes in (
        ("Email-RoBERTa", email_cm, EMAIL_CLASSES),
        ("URL-RoBERTa", url_cm, URL_CLASSES),
        ("TF-IDF LinearSVC (email)", svc_cm, EMAIL_CLASSES),
    ):
        m = per_class(cm)
        print(
            f"{label}: acc={np.trace(cm) / cm.sum():.4f} macroF1={m['f1'].mean():.4f} cm={cm.tolist()}"
        )
    if V2.exists():
        v2 = json.loads(V2.read_text())["models"]
        for fname, task, key, classes in (
            ("v2_email_v1_vs_v2.png", "email", "argmax", EMAIL_CLASSES),
            ("v2_url_v1_vs_v2.png", "url", "threshold_0.85", ["Legitimate", "Malicious"]),
        ):
            fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
            for ax, ver in zip(axes, ("v1", "v2")):
                cm = np.array(v2[ver][task][key]["confusion_matrix"])
                rule = "argmax" if key == "argmax" else "threshold 0.85"
                plot_cm(
                    ax,
                    cm,
                    classes,
                    f"{ver} {'Email' if task == 'email' else 'URL'}-RoBERTa, {rule} (N = {int(cm.sum()):,})",
                )
            fig.text(
                0.5,
                0.005,
                "v2 test split. Cells: count (row-normalised % of actual class)",
                ha="center",
                fontsize=9,
                color="#555",
            )
            fig.tight_layout(rect=(0, 0.03, 1, 1))
            fig.savefig(OUT / fname, dpi=300)
            plt.close(fig)
    v3_path = ROOT / "paper_workspace" / "v3_results.json"
    if v3_path.exists():
        v3 = json.loads(v3_path.read_text())["v3_test"]
        sub = v3["results"]["unseen_by_all"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        for ax, ver in zip(axes, ("v2", "v3")):
            cm = np.array(sub[ver]["argmax"]["confusion_matrix"])
            plot_cm(ax, cm, EMAIL_CLASSES, f"{ver} Email-RoBERTa, argmax (N = {int(cm.sum()):,})")
        fig.text(
            0.5,
            0.005,
            "v3 test items seen in training by none of v1, v2, v3. "
            "Cells: count (row-normalised % of actual class)",
            ha="center",
            fontsize=9,
            color="#555",
        )
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(OUT / "v3_email_v2_vs_v3.png", dpi=300)
        plt.close(fig)
        allres = json.loads(v3_path.read_text())
        for ver in ("v2", "v3"):
            cm = np.array(
                allres[f"{ver}_test"]["results"]["full"][ver]["argmax"]["confusion_matrix"]
            )
            save_model_report(
                cm,
                EMAIL_CLASSES,
                f"{ver} email model on the {ver} test split",
                OUT / f"{ver}_email_model_report.png",
            )
    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    main()
