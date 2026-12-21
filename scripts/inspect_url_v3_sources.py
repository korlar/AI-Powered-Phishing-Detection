"""Phase 1 (v3 URL): counts and random samples of every NEW URL source, before any cleaning decision.

Per source: raw rows, rows that parse to a usable URL, exact duplicates (after canonical_model_input),
URL-shape mix, distinct hosts, overlap with the v2 URL corpus (same URL with the same / the opposite
label), and overlap with the other new sources. Read-only: changes no data.
Output: paper_workspace/url_v3_source_inspection.json and printed samples (seed 42).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocess.build_v3_url import host, shape  # noqa: E402
from src.preprocess.email_parser import extract_urls  # noqa: E402
from src.preprocess.url_normalizer import canonical_model_input  # noqa: E402

SRC = ROOT / "data/url_v3_sources"
OUT = ROOT / "paper_workspace/url_v3_source_inspection.json"
N_SAMPLE = 12


def canon(urls) -> pd.Series:
    s = pd.Series(list(urls), dtype=str).str.strip()
    c = s.map(canonical_model_input)
    ok = (c.str.len() > 3) & c.str.contains(r"\.") & ~c.str.contains(r"\s")
    return c[ok]


def describe(
    name: str, raw_rows: int, c: pd.Series, label: int, v2: dict, extra: dict | None = None
) -> dict:
    u = c.drop_duplicates()
    hosts = u.map(host)
    shp = u.map(shape).value_counts(normalize=True).round(4).to_dict()
    r = {
        "label": "malicious" if label else "legitimate",
        "raw_rows": raw_rows,
        "usable_urls": int(len(c)),
        "exact_duplicates": int(len(c) - len(u)),
        "unique_urls": int(len(u)),
        "distinct_hosts": int(hosts.nunique()),
        "median_urls_per_host": float(hosts.value_counts().median()),
        "largest_host_share": round(float(hosts.value_counts().iloc[0] / len(u)), 4),
        "shape_mix": shp,
        "in_v2_same_label": int(u.isin(v2[label]).sum()),
        "in_v2_opposite_label": int(u.isin(v2[1 - label]).sum()),
        **(extra or {}),
    }
    rng = random.Random(42)
    print(f"\n=== {name} ({r['label']}) ===")
    print(json.dumps({k: v for k, v in r.items() if k != "shape_mix"}), "\nshape:", shp)
    print("top hosts:", hosts.value_counts().head(8).to_dict())
    for x in rng.sample(list(u), min(N_SAMPLE, len(u))):
        print("   ", x[:110])
    return r


def main() -> None:
    v2 = pd.read_csv(
        ROOT / "data/processed_v2/url_cleaned_unbalanced.csv", usecols=["url", "label"]
    )
    v2sets = {0: set(v2.url[v2.label == 0]), 1: set(v2.url[v2.label == 1])}
    res: dict = {}
    uniq: dict[str, set] = {}

    t = pd.read_csv(SRC / "tranco/top-1m.csv", header=None, names=["rank", "domain"])
    c = canon(t.domain)
    res["tranco"] = describe(
        "tranco",
        len(t),
        c,
        0,
        v2sets,
        {"list_id": json.loads((SRC / "tranco/SNAPSHOT.json").read_text()).get("tranco_list_id")},
    )
    uniq["tranco"] = set(c)

    cc = pd.read_csv(
        SRC / "commoncrawl/cc_sample.tsv",
        sep="\t",
        names=["url", "status", "mime"],
        dtype=str,
        quoting=3,
        on_bad_lines="skip",
    )
    status = cc.status.value_counts().head(6).to_dict()
    mime = cc.mime.fillna("").str.split(";").str[0].value_counts().head(6).to_dict()
    ok = (cc.status == "200") & cc.mime.fillna("").str.contains("html")
    c = canon(cc.url[ok])
    res["commoncrawl"] = describe(
        "commoncrawl (HTTP 200 + HTML only)",
        len(cc),
        c,
        0,
        v2sets,
        {"status_top": status, "mime_top": mime, "http200_html_rows": int(ok.sum())},
    )
    uniq["commoncrawl"] = set(c)

    em = pd.read_csv(
        ROOT / "data/processed_v2/email_cleaned.csv", usecols=["text", "label", "source"]
    )
    leg = em[em.label == 0]
    excl = leg.source.str.contains("nazario|nigerian", case=False)
    links = [u for tx in leg[~excl].text.astype(str) for u in extract_urls(tx)]
    by_src = (
        leg.assign(n=leg.text.astype(str).map(lambda x: len(extract_urls(x))))
        .groupby("source")
        .n.sum()
    )
    c = canon(links)
    res["legit_email_links"] = describe(
        "links in v2 legitimate emails",
        len(links),
        c,
        0,
        v2sets,
        {
            "emails_used": int((~excl).sum()),
            "excluded_nazario_nigerian_named_emails": int(excl.sum()),
            "links_per_email_source": {k: int(v) for k, v in by_src[by_src > 0].items()},
        },
    )
    uniq["legit_email_links"] = set(c)

    pt = pd.read_csv(SRC / "phishtank/verified_online.csv")
    c = canon(pt.url)
    res["phishtank_2026"] = describe(
        "phishtank verified online",
        len(pt),
        c,
        1,
        v2sets,
        {
            "verified_yes": int((pt.verified == "yes").sum()),
            "online_yes": int((pt.online == "yes").sum()),
            "submission_years": pt.submission_time.str[:4].value_counts().sort_index().to_dict(),
            "top_targets": pt.target.value_counts().head(10).to_dict(),
        },
    )
    uniq["phishtank_2026"] = set(c)

    op = (SRC / "openphish/feed.txt").read_text().split()
    c = canon(op)
    res["openphish_2026"] = describe("openphish community feed", len(op), c, 1, v2sets)
    uniq["openphish_2026"] = set(c)

    pdb_raw = (
        (SRC / "phishing_database/phishing-links-ACTIVE.txt").read_text(errors="replace").split()
    )
    schemes = (
        pd.Series([x.split("://")[0].lower() if "://" in x else "(none)" for x in pdb_raw])
        .value_counts()
        .to_dict()
    )
    pdb = [x for x in pdb_raw if x.lower().startswith(("http://", "https://"))]
    c = canon(pdb)
    res["phishing_database_2026"] = describe(
        "phishing.database ACTIVE (http/https only)",
        len(pdb_raw),
        c,
        1,
        v2sets,
        {"schemes": schemes},
    )
    uniq["phishing_database_2026"] = set(c)

    names = list(uniq)
    res["cross_source_url_overlap"] = {
        f"{a}&{b}": len(uniq[a] & uniq[b])
        for i, a in enumerate(names)
        for b in names[i + 1 :]
        if uniq[a] & uniq[b]
    }
    hosts = {k: {host(u) for u in v} for k, v in uniq.items()}
    mal_h = hosts["phishtank_2026"] | hosts["openphish_2026"] | hosts["phishing_database_2026"]
    res["host_overlap_new_benign_vs_new_malicious"] = {
        k: len(hosts[k] & mal_h) for k in ("tranco", "commoncrawl", "legit_email_links")
    }
    print("\ncross-source URL overlap:", res["cross_source_url_overlap"])
    print(
        "new benign hosts also in new malicious feeds:",
        res["host_overlap_new_benign_vs_new_malicious"],
    )
    top_shared = pd.Series([h for h in hosts["commoncrawl"] & mal_h]).head(15).tolist()
    print("examples (Common Crawl hosts also in malicious feeds):", top_shared)
    OUT.write_text(json.dumps(res, indent=1))
    print("\nwritten", OUT)


if __name__ == "__main__":
    main()
