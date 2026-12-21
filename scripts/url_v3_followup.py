"""Two follow-up checks on the v3 URL model (CPU only, uses cached probabilities; no model is run).

1. Defacement check: v2 test split with / without the Kaggle 'defacement' rows (removed from v3 data as
   label noise). Shows how much of v3's drop on the v2 test comes from those rows.
2. Missed phishing-email links: links from real phishing emails (url_real_email_links{,_v3}.csv) that v2 flags
   at 0.85 and v3 does not ("lost"), and the reverse ("gained"). Broken down by source, shape, link shortener,
   popular domain (registrable domain in Tranco top-10k / top-1M), domain seen in v3 train (legit / malicious),
   v3 score band, top domains and TLDs.

Output: paper_workspace/url_v3_followup.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_v3_url import CACHE, boot, report  # noqa: E402

from src.preprocess.build_v3_url import SHORTENERS, host, reg_domain  # noqa: E402
from src.preprocess.url_normalizer import canonical_model_input  # noqa: E402

OUT = ROOT / "paper_workspace/url_v3_followup.json"
T = 0.85


def pct(a: int, b: int) -> float | None:
    return round(100 * a / b, 2) if b else None


def defacement_check() -> dict:
    df = pd.read_csv(ROOT / "data/processed_v2/url_test.csv").dropna().reset_index(drop=True)
    df["url"] = df.url.astype(str)
    pv2, pv3 = np.load(CACHE / "v2_on_v2_test.npy"), np.load(CACHE / "v3_on_v2_test.npy")
    assert len(pv2) == len(df) == len(pv3)
    kag = pd.read_csv(
        ROOT / "data/raw/URL Datasets/Kaggle Malicious URLs (651k)/malicious_phish.csv"
    )
    deface = set(kag.loc[kag.type == "defacement", "url"].astype(str).map(canonical_model_input))
    d = ((df.label == 1) & (df.source == "malicious_phish") & df.url.isin(deface)).to_numpy()

    v3_train = pd.read_csv(ROOT / "data/processed_v3_url/url_train.csv", usecols=["url"])
    v3_hosts = set(v3_train.url.astype(str).map(host))
    v3_regs = {reg_domain(h) for h in v3_hosts}
    h = df.url.map(host)
    fair = (~h.isin(v3_hosts) & ~h.map(reg_domain).isin(v3_regs)).to_numpy()
    y = df.label.to_numpy()

    res: dict = {
        "note": "v2 test split; defacement = Kaggle malicious_phish rows typed 'defacement' "
        "(removed from v3 data as label noise)",
        "n_malicious": int(y.sum()),
        "n_defacement": int(d.sum()),
        "defacement_share_of_malicious_pct": pct(int(d.sum()), int(y.sum())),
    }
    for name, base in (("all", np.ones(len(df), bool)), ("unseen_by_both", fair)):
        blk: dict = {}
        for sub, m in (("defacement_only", base & d), ("without_defacement", base & ~d)):
            blk[sub] = {"v2": report(y[m], pv2[m]), "v3": report(y[m], pv3[m])}
            if sub == "without_defacement":
                blk[sub]["ci_v3_minus_v2"] = {
                    f"@{t}": boot(y[m], pv2[m], pv3[m], t) for t in (0.5, T)
                }
        res[name] = blk
    return res


def link_features(
    df: pd.DataFrame, top10k: set, top1m: set, v3_legit: set, v3_mal: set
) -> pd.DataFrame:
    df = df.copy()
    df["host"] = df.url.astype(str).map(host)
    df["reg"] = df.host.map(reg_domain)
    df["shortener"] = df.host.isin(SHORTENERS) | df.reg.isin(SHORTENERS)
    df["tranco_top10k"] = df.reg.isin(top10k)
    df["tranco_top1m"] = df.reg.isin(top1m)
    df["reg_in_v3_train_legit"] = df.reg.isin(v3_legit)
    df["reg_in_v3_train_malicious"] = df.reg.isin(v3_mal)
    df["tld"] = df.reg.str.rsplit(".", n=1).str[-1]
    return df


def profile(g: pd.DataFrame, n_ref: int) -> dict:
    n = len(g)
    r: dict = {"n": n, "share_of_phishing_links_pct": pct(n, n_ref)}
    for col in ("source", "shape"):
        r[f"by_{col}"] = {k: int(v) for k, v in g[col].value_counts().items()}
    for col in (
        "shortener",
        "tranco_top10k",
        "tranco_top1m",
        "reg_in_v3_train_legit",
        "reg_in_v3_train_malicious",
    ):
        r[col] = {"n": int(g[col].sum()), "pct": pct(int(g[col].sum()), n)}
    r["top_domains"] = dict(Counter(g.reg).most_common(20))
    r["top_tlds"] = dict(Counter(g.tld).most_common(10))
    r["distinct_domains"] = int(g.reg.nunique())
    return r


def missed_links() -> dict:
    a = pd.read_csv(ROOT / "paper_workspace/url_real_email_links.csv")
    b = pd.read_csv(ROOT / "paper_workspace/url_real_email_links_v3.csv")
    k = ["source", "label", "url"]
    df = a.rename(columns={"p": "p_v2"}).merge(
        b[k + ["p"]].rename(columns={"p": "p_v3"}), on=k, how="inner", validate="one_to_one"
    )
    assert len(df) == len(a) == len(b)
    df = df[df.label == "phishing"].reset_index(drop=True)

    tr = pd.read_csv(
        ROOT / "data/url_v3_sources/tranco/top-1m.csv", header=None, names=["rank", "d"]
    )
    top10k, top1m = set(tr.d[tr["rank"] <= 10_000]), set(tr.d)
    v3t = pd.read_csv(ROOT / "data/processed_v3_url/url_train.csv", usecols=["url", "label"])
    v3t["reg"] = v3t.url.astype(str).map(host).map(reg_domain)
    v3_legit, v3_mal = set(v3t.reg[v3t.label == 0]), set(v3t.reg[v3t.label == 1])
    df = link_features(df, top10k, top1m, v3_legit, v3_mal)

    f2, f3 = df.p_v2 >= T, df.p_v3 >= T
    n = len(df)
    lost, gained = df[f2 & ~f3], df[~f2 & f3]
    res: dict = {
        "note": "links from real phishing emails (phishing_pot P, PhishPLENS phishing); threshold 0.85; "
        "lost = v2 flags, v3 does not; gained = v3 flags, v2 does not",
        "n_phishing_links": n,
        "flagged": {
            "v2": int(f2.sum()),
            "v3": int(f3.sum()),
            "both": int((f2 & f3).sum()),
            "neither": int((~f2 & ~f3).sum()),
        },
        "all_phishing_links": profile(df, n),
        "lost": profile(lost, n),
        "gained": profile(gained, n),
        "missed_by_both": profile(df[~f2 & ~f3], n),
    }
    bands = [0, 0.1, 0.5, 0.7, T]
    res["lost"]["v3_score_band"] = {
        f"{lo}-{hi}": int(((lost.p_v3 >= lo) & (lost.p_v3 < hi)).sum())
        for lo, hi in zip(bands, bands[1:])
    }
    # how much of the gap would each pattern explain
    gap = len(lost) - len(gained)
    res["net_gap_links"] = gap
    for col in ("shortener", "tranco_top10k", "tranco_top1m", "reg_in_v3_train_legit"):
        res[f"net_gap_from_{col}"] = int(lost[col].sum() - gained[col].sum())
    # recall per group, both models
    res["recall_by_group"] = {}
    for col in (
        "shortener",
        "tranco_top10k",
        "tranco_top1m",
        "reg_in_v3_train_legit",
        "reg_in_v3_train_malicious",
    ):
        for val in (True, False):
            g = df[df[col] == val]
            res["recall_by_group"][f"{col}={val}"] = {
                "n": len(g),
                "v2": pct(int((g.p_v2 >= T).sum()), len(g)),
                "v3": pct(int((g.p_v3 >= T).sum()), len(g)),
            }
    for s, g in df.groupby("source"):
        res["recall_by_group"][f"source={s}"] = {
            "n": len(g),
            "v2": pct(int((g.p_v2 >= T).sum()), len(g)),
            "v3": pct(int((g.p_v3 >= T).sum()), len(g)),
        }
    # concentration: emails vs links (one campaign can repeat a domain)
    res["lost"]["top10_domains_share_pct"] = pct(
        sum(Counter(lost.reg).most_common(10)[i][1] for i in range(min(10, lost.reg.nunique()))),
        len(lost),
    )
    return res


def main() -> None:
    out = {"defacement_check": defacement_check()}
    print("defacement done", flush=True)
    out["missed_phishing_links"] = missed_links()
    OUT.write_text(json.dumps(out, indent=1))
    print("written", OUT)


if __name__ == "__main__":
    main()
