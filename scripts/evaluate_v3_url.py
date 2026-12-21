"""v2 vs v3 URL models on both test splits, with fair (unseen-by-both) subsets and bootstrap CIs.

  v3 test        : registrable domains unseen by v3 train; headline subset = hosts also unseen by v2 train
  v2 test        : subset whose hosts AND registrable domains are unseen by v3 train (v2 test is host-disjoint
                   from v2 train already)
Metrics at 0.50 and 0.85: accuracy, macro F1, malicious recall, FPR, ROC-AUC; per URL shape and per source.
Bootstrap (1,000 resamples) 95% CIs for v3 - v2 differences in recall, FPR and macro F1 on the fair subsets.
Probabilities cached in data/processed_v3_url/eval_probs/. Output: paper_workspace/v3_url_results.json.
Real-email links: run scripts/url_real_email_check.py --model v3 (separate JSON).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocess.build_v3_url import host, reg_domain, shape  # noqa: E402

CACHE = ROOT / "data/processed_v3_url/eval_probs"
OUT = ROOT / "paper_workspace/v3_url_results.json"
THR = (0.5, 0.85)
SEED = 42


def probs(model: str, split: str, urls: list[str], device: str) -> np.ndarray:
    f = CACHE / f"{model}_on_{split}.npy"
    if f.exists():
        return np.load(f)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = str(ROOT / f"models/url-roberta-{model}")
    tok = AutoTokenizer.from_pretrained(path)
    net = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(urls), 512):
            enc = tok(
                urls[i : i + 512],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                out.append(torch.softmax(net(**enc).logits.float(), -1)[:, 1].cpu().numpy())
            if (i // 512) % 50 == 0:
                print(f"  {model} on {split}: {i}/{len(urls)}", flush=True)
    p = np.concatenate(out)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, p)
    return p


def report(y: np.ndarray, p: np.ndarray) -> dict:
    r: dict = {"n": int(len(y)), "n_malicious": int(y.sum()), "n_benign": int((1 - y).sum())}
    if len(set(y)) == 2:
        r["roc_auc"] = round(float(roc_auc_score(y, p)), 4)
    for t in THR:
        pr = (p >= t).astype(int)
        tp, fn = int(((pr == 1) & (y == 1)).sum()), int(((pr == 0) & (y == 1)).sum())
        fp, tn = int(((pr == 1) & (y == 0)).sum()), int(((pr == 0) & (y == 0)).sum())
        r[f"@{t}"] = {
            "accuracy": round((tp + tn) / len(y) * 100, 2),
            "macro_f1": round(float(f1_score(y, pr, average="macro")), 4)
            if len(set(y)) == 2
            else None,
            "recall": round(tp / (tp + fn) * 100, 2) if tp + fn else None,
            "fpr": round(fp / (fp + tn) * 100, 2) if fp + tn else None,
            "cm": [[tn, fp], [fn, tp]],
        }
    return r


def boot(y: np.ndarray, a: np.ndarray, b: np.ndarray, t: float) -> dict:
    """95% CI for (b - a): b = v3 probs, a = v2 probs."""
    rng = np.random.default_rng(SEED)
    pa, pb = (a >= t).astype(int), (b >= t).astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = {"recall_pp": [], "fpr_pp": [], "macro_f1": []}
    for _ in range(1000):
        ip, ineg = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
        d["recall_pp"].append((pb[ip].mean() - pa[ip].mean()) * 100)
        d["fpr_pp"].append((pb[ineg].mean() - pa[ineg].mean()) * 100)
        idx = np.concatenate([ip, ineg])
        d["macro_f1"].append(
            f1_score(y[idx], pb[idx], average="macro") - f1_score(y[idx], pa[idx], average="macro")
        )
    return {
        k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
        for k, v in d.items()
    }


def block(df: pd.DataFrame, pv2: np.ndarray, pv3: np.ndarray, with_ci: bool) -> dict:
    y = df.label.to_numpy()
    r = {"v2": report(y, pv2), "v3": report(y, pv3)}
    r["by_shape"] = {
        sh: {"v2": report(y[m], pv2[m]), "v3": report(y[m], pv3[m])}
        for sh in ("bare", "path", "query", "ip")
        if (m := (df["shape"] == sh).to_numpy()).sum()
    }
    r["by_source"] = {
        s: {"v2": report(y[m], pv2[m]), "v3": report(y[m], pv3[m])}
        for s in sorted(df.source.unique())
        if (m := (df.source == s).to_numpy()).sum()
    }
    if with_ci:
        r["ci_v3_minus_v2"] = {f"@{t}": boot(y, pv2, pv3, t) for t in THR}
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    v2_train = pd.read_csv(ROOT / "data/processed_v2/url_train.csv", usecols=["url"])
    v3_train = pd.read_csv(ROOT / "data/processed_v3_url/url_train.csv", usecols=["url"])
    v2_hosts = set(v2_train.url.map(host))
    v3_hosts = set(v3_train.url.map(host))
    v3_regs = {reg_domain(h) for h in v3_hosts}

    res: dict = {"thresholds": list(THR)}
    for split, path in (
        ("v3_test", "data/processed_v3_url/url_test.csv"),
        ("v2_test", "data/processed_v2/url_test.csv"),
    ):
        df = pd.read_csv(ROOT / path).dropna()
        df["url"] = df.url.astype(str)
        df["shape"] = df.url.map(shape)
        h = df.url.map(host)
        pv2 = probs("v2", split, df.url.tolist(), a.device)
        pv3 = probs("v3", split, df.url.tolist(), a.device)
        if split == "v3_test":
            fair = (~h.isin(v2_hosts)).to_numpy()
            fair_note = "v3 test rows whose host is also unseen by v2 train"
        else:
            fair = (~h.isin(v3_hosts) & ~h.map(reg_domain).isin(v3_regs)).to_numpy()
            fair_note = "v2 test rows whose host and registrable domain are unseen by v3 train"
        res[split] = {
            "all": block(df, pv2, pv3, False),
            "unseen_by_both": {
                "definition": fair_note,
                **block(df[fair].reset_index(drop=True), pv2[fair], pv3[fair], True),
            },
        }
        print(split, "all", {m: res[split]["all"][m]["@0.85"] for m in ("v2", "v3")}, flush=True)
        print(
            split,
            "fair",
            {m: res[split]["unseen_by_both"][m]["@0.85"] for m in ("v2", "v3")},
            flush=True,
        )
    OUT.write_text(json.dumps(res, indent=1))
    print("written", OUT)


if __name__ == "__main__":
    main()
