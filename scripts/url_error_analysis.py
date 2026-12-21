"""Where does the v2 URL model go wrong? Uses v2 VALIDATION only; the test split is not touched.

Scores data/tokenized_v2/url/validation with models/url-roberta-v2 (cached), then breaks down
missed malicious URLs and false alarms at the serving threshold (0.85).
Output: paper_workspace/url_error_analysis.json; misclassified rows with scores go to
data/processed_v2/url_validation_errors.csv (git-ignored).
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from reproduce_benchmarks import get_full_test_probabilities  # noqa: E402

from src.preprocess.url_normalizer import canonical_model_input  # noqa: E402

TAU = 0.85
TOK = ROOT / "data/tokenized_v2/url/validation"
CACHE = ROOT / "data/processed_v2/url_v2_on_validation.npy"
OUT = ROOT / "paper_workspace/url_error_analysis.json"


def rates(d: pd.DataFrame, t: float = TAU) -> dict:
    m, b = d[d.label == 1], d[d.label == 0]
    return {
        "n_malicious": len(m),
        "missed": int((m.p < t).sum()),
        "recall": float((m.p >= t).mean()) if len(m) else None,
        "n_benign": len(b),
        "false_alarms": int((b.p >= t).sum()),
        "fpr": float((b.p >= t).mean()) if len(b) else None,
        "roc_auc": float(roc_auc_score(d.label, d.p)) if len(m) and len(b) else None,
    }


def main() -> None:
    if CACHE.exists():
        p = np.load(CACHE)
    else:
        probs, _, secs = get_full_test_probabilities(
            ROOT / "models/url-roberta-v2", TOK, batch_size=256
        )
        p = probs[:, 1]
        np.save(CACHE, p)
        print(f"scored in {secs:.0f} s", flush=True)
    d = load_from_disk(str(TOK)).select_columns(["url", "label", "source"]).to_pandas()
    d["p"] = p
    host = d.url.str.split(r"[/?#]", n=1, regex=True).str[0].str.lower()
    d["host"] = host.str.replace(r":\d+$", "", regex=True)
    has_path = d.url.str.contains(r"[/?]", regex=True)
    is_ip = d.host.str.fullmatch(r"\d{1,3}(\.\d{1,3}){3}")
    d["shape"] = np.select(
        [is_ip, has_path & d.url.str.contains("?", regex=False), has_path],
        ["ip_address", "path_with_query", "path"],
        "bare_domain",
    )
    d["length"] = pd.cut(
        d.url.str.len(),
        [0, 15, 25, 40, 80, 10**6],
        labels=["<=15", "16-25", "26-40", "41-80", ">80"],
    ).astype(str)

    raw = next((ROOT / "data/raw").rglob("*malicious_phish*.csv"))
    r = pd.read_csv(raw, usecols=["url", "type"], dtype=str, keep_default_na=False)
    r["k"] = r.url.map(lambda u: canonical_model_input(u) if u.strip() else "")
    types = r.drop_duplicates("k").set_index("k")["type"]
    mp = d.source == "malicious_phish"
    d["kaggle_type"] = d.url.where(mp).map(types)

    mal, ben = d[d.label == 1], d[d.label == 0]
    miss = mal[mal.p < TAU]
    hosts_m = miss.host.value_counts()
    res = {
        "threshold": TAU,
        "overall": rates(d),
        "by_source": {s: rates(g) for s, g in d.groupby("source")},
        "by_shape": {s: rates(g) for s, g in d.groupby("shape")},
        "bare_domain_vs_rest": {
            k: rates(g) for k, g in d.groupby(np.where(d["shape"] == "bare_domain", "bare", "rest"))
        },
        "bare_domain_share": {
            "of_missed": float((miss["shape"] == "bare_domain").mean()),
            "of_benign": float((ben["shape"] == "bare_domain").mean()),
            "of_malicious": float((mal["shape"] == "bare_domain").mean()),
        },
        "missed_below_0.5_share": float((miss.p < 0.5).mean()),
        "by_length": {s: rates(g) for s, g in d.groupby("length")},
        "kaggle_by_type": {s: rates(g) for s, g in d[mp].groupby("kaggle_type")},
        "malicious_by_source_and_shape": {
            f"{s}|{h}": rates(g) for (s, h), g in mal.groupby(["source", "shape"])
        },
        "benign_by_source_and_shape": {
            f"{s}|{h}": rates(g) for (s, h), g in ben.groupby(["source", "shape"])
        },
        "missed_score_bands": {
            f"{a}-{b}": int(((miss.p >= a) & (miss.p < b)).sum())
            for a, b in [(0, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, 0.7), (0.7, 0.85)]
        },
        "thresholds": {
            str(t): rates(d, t) for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)
        },
        "missed_unique_hosts": int(miss.host.nunique()),
        "missed_top_hosts": hosts_m.head(25).to_dict(),
        "missed_share_top_25_hosts": float(hosts_m.head(25).sum() / len(miss)),
    }
    OUT.write_text(json.dumps(res, indent=2))
    err = d[((d.label == 1) & (d.p < TAU)) | ((d.label == 0) & (d.p >= TAU))]
    err.to_csv(ROOT / "data/processed_v2/url_validation_errors.csv", index=False)

    for k in res:
        v = res[k]
        if isinstance(v, dict) and v and isinstance(next(iter(v.values())), dict):
            print(f"\n== {k}\n{pd.DataFrame(v).T.to_string()}")
        else:
            print(f"\n== {k}: {v}")

    def show(g: pd.DataFrame, n: int) -> list[str]:
        return [re.sub(r"\s", " ", u)[:110] for u in g.url.sample(min(n, len(g)), random_state=42)]

    for s, g in miss.groupby("source"):
        print(f"\nMISSED {s}", *show(g, 14), sep="\n  ")
    for s, g in ben[ben.p >= TAU].groupby("source"):
        print(f"\nFALSE ALARM {s}", *show(g, 8), sep="\n  ")


if __name__ == "__main__":
    main()
