"""Build the v3 URL corpus: v2 corpus + legitimate URLs WITH paths + current phishing, shape-matched.

Why: the v2 URL model learned URL *shape* (82% of benign training URLs were bare homepages from
domain-popularity lists, 0 benign IP URLs), so on links in real emails it flagged 28% of legitimate
links (paper_workspace/url_real_email_check.json). v3 fixes the data, not the model:

  Legitimate  v2 benign (minus old top-1m / Majestic lists) + Tranco top-1M domains (bare)
              + Common Crawl page URLs (HTTP 200, HTML; CC-MAIN-2026-47), dropped if their host or
                registrable domain is on any malicious list (real 2026 pages with paths)
              + links found in legitimate emails of the v2 email corpus (Nazario/Nigerian-named
                sources excluded)
  Malicious   v2 malicious minus Kaggle 'defacement' rows (ordinary CMS pages, label noise)
              + PhishTank verified-online, OpenPhish, Phishing.Database ACTIVE (downloaded 2026-12-20)
  Cleaning    canonical_model_input; drop URLs in both classes; drop malicious BARE domains whose
              registrable domain is in Tranco top-10k (a bare popular domain labelled phishing is a
              label error; phishing PAGES on popular hosts such as docs.google.com/forms are kept);
              cap 20 URLs per host per class; drop every URL/host used in the real-email link test
              (Apache lists, PhishPLENS, phishing_pot) so that test stays unseen.
  Balancing   per (shape x length) bucket, sample min(benign, malicious) from each class, so URL
              shape and length alone carry no label signal. IP URLs: no benign source exists; the
              malicious IP share is capped at 2% of the malicious class. Total cut to v2's size
              (1,140,272) evenly within every label x shape x length group.
  Split       70/15/15 by registrable-domain hash (stricter than v2's host hash: a.foo.com and
              b.foo.com land in the same split).

Output: data/processed_v3_url/{url_train,url_validation,url_test}.csv (url,label,source) and
provenance_v3_url.json. v1/v2 files are not touched.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import tldextract

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocess.email_parser import extract_urls  # noqa: E402
from src.preprocess.url_normalizer import canonical_model_input  # noqa: E402

SEED = 42
SRC = ROOT / "data/url_v3_sources"
OUT = ROOT / "data/processed_v3_url"
HOST_CAP = 20
IP_SHARE = 0.02
V2_BALANCED_ROWS = 1_140_272
EXTRACT = tldextract.TLDExtract(cache_dir=str(ROOT / "data/url_v3_sources/.tldextract_cache"))
LEN_EDGES = [
    (0, 15, "<=15"),
    (16, 25, "16-25"),
    (26, 40, "26-40"),
    (41, 80, "41-80"),
    (81, 10**9, ">80"),
]


def host(c: str) -> str:
    h = re.split(r"[/?#]", c, maxsplit=1)[0].split("@")[-1].split(":")[0]
    return h[4:] if h.startswith("www.") else h


_REG_CACHE: dict[str, str] = {}


def reg_domain(h: str) -> str:
    if h not in _REG_CACHE:
        e = EXTRACT(h)
        _REG_CACHE[h] = e.top_domain_under_public_suffix or h
    return _REG_CACHE[h]


def is_ip(h: str) -> bool:
    return bool(re.fullmatch(r"[\d.]+", h)) or h.startswith("[")


def shape(c: str) -> str:
    h = re.split(r"[/?#]", c, maxsplit=1)[0]
    if is_ip(h.split(":")[0].split("@")[-1]):
        return "ip"
    rest = c[len(h) :]
    if not rest.strip("/"):
        return "bare"
    return "query" if "?" in rest else "path"


def length_bucket(c: str) -> str:
    n = len(c)
    return next(lab for lo, hi, lab in LEN_EDGES if lo <= n <= hi)


def split_of(reg: str) -> str:
    h = int(hashlib.md5(reg.encode("utf-8")).hexdigest(), 16) % 100
    return "train" if h < 70 else ("validation" if h < 85 else "test")


def frame(urls, label: int, source: str) -> pd.DataFrame:
    s = pd.Series(list(urls), dtype=str).map(lambda u: canonical_model_input(u.strip()))
    s = s[(s.str.len() > 3) & s.str.contains(r"\.") & ~s.str.contains(r"\s")]
    return pd.DataFrame({"url": s, "label": label, "source": source})


# Link shorteners / QR redirectors: the URL does not show where it leads (author decision 1, 2026-12-20).
SHORTENERS = {
    "qrco.de",
    "q-r.to",
    "l.ead.me",
    "bit.ly",
    "bitly.com",
    "tinyurl.com",
    "t.co",
    "rebrand.ly",
    "cutt.ly",
    "is.gd",
    "ow.ly",
    "shorturl.at",
    "rb.gy",
    "s.id",
    "t.ly",
    "goo.gl",
    "buff.ly",
    "tiny.cc",
    "u.to",
    "me-qr.com",
    "qr.codes",
    "linktr.ee",
    "qrfy.com",
    "qr-codes.io",
    "v.gd",
    "shorte.st",
    "adf.ly",
}
JUNK = re.compile(r"(\\[ntr]|\\|<|>|\{|\}|\[|\]).*$")  # leftover text glued to a link (decision 5)


def _step(log: list, name: str, df: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    dropped = df[mask]
    log.append(
        {
            "step": name,
            "dropped": int(mask.sum()),
            "by_source": {
                f"{s}|{lab}": int(n)
                for (s, lab), n in dropped.groupby(["source", "label"]).size().items()
            },
        }
    )
    return df[~mask]


def load(prov: dict, log: list) -> pd.DataFrame:
    tranco = pd.read_csv(SRC / "tranco/top-1m.csv", header=None, names=["rank", "domain"])
    top10k = set(tranco.domain.head(10_000))
    parts = []

    # v2 corpus (already canonical, deduplicated, v2 conflicts removed); old popularity lists replaced by Tranco.
    v2 = pd.read_csv(ROOT / "data/processed_v2/url_cleaned_unbalanced.csv")
    prov["v2_popularity_list_rows_replaced_by_tranco"] = int(
        v2.source.isin(["top-1m", "majestic_million"]).sum()
    )
    parts.append(v2[~v2.source.isin(["top-1m", "majestic_million"])])
    parts.append(frame(tranco.domain, 0, "tranco"))

    cc = pd.read_csv(
        SRC / "commoncrawl/cc_sample.tsv",
        sep="\t",
        names=["url", "status", "mime"],
        dtype=str,
        quoting=3,
        on_bad_lines="skip",
    )
    prov["commoncrawl_index_lines"] = len(cc)
    cc = cc[(cc.status == "200") & cc.mime.fillna("").str.contains("html")]
    prov["commoncrawl_http200_html"] = len(cc)
    parts.append(frame(cc.url, 0, "commoncrawl"))

    em = pd.read_csv(
        ROOT / "data/processed_v2/email_cleaned.csv", usecols=["text", "label", "source"]
    )
    em = em[(em.label == 0) & ~em.source.str.contains("nazario|nigerian", case=False)]
    raw_links = [u for t in em.text.astype(str) for u in extract_urls(t)]
    fixed = [JUNK.sub("", u).rstrip(".,;:'\"") for u in raw_links]
    prov["email_links_raw"] = len(raw_links)
    prov["email_links_with_trailing_junk_cut"] = sum(a != b for a, b in zip(raw_links, fixed))
    parts.append(frame(set(fixed), 0, "legit_email_links"))

    pt = pd.read_csv(SRC / "phishtank/verified_online.csv", usecols=["url"])
    parts.append(frame(pt.url, 1, "phishtank_2026"))
    parts.append(frame((SRC / "openphish/feed.txt").read_text().split(), 1, "openphish_2026"))
    pdb = (SRC / "phishing_database/phishing-links-ACTIVE.txt").read_text(errors="replace").split()
    parts.append(
        frame(
            [u for u in pdb if u.lower().startswith(("http://", "https://"))],
            1,
            "phishing_database_2026",
        )
    )

    df = pd.concat(parts, ignore_index=True)
    prov["rows_per_source_loaded"] = {
        f"{s}|{lab}": int(n) for (s, lab), n in df.groupby(["source", "label"]).size().items()
    }
    df["host"] = df.url.map(host)
    df = _step(
        log,
        "malformed host (no dot or too short)",
        df,
        ~(df.host.str.contains(r"\.") & (df.host.str.len() > 3)),
    )
    df["reg"] = df.host.map(reg_domain)
    df["shape"] = df.url.map(shape)

    kag = pd.read_csv(
        ROOT / "data/raw/URL Datasets/Kaggle Malicious URLs (651k)/malicious_phish.csv"
    )
    deface = set(kag.loc[kag.type == "defacement", "url"].astype(str).map(canonical_model_input))
    df = _step(
        log,
        "9: Kaggle 'defacement' rows",
        df,
        (df.source == "malicious_phish") & (df.label == 1) & df.url.isin(deface),
    )
    df = _step(
        log,
        "1: link shortener / QR redirect labelled malicious",
        df,
        (df.label == 1) & df.host.isin(SHORTENERS),
    )
    df = _step(
        log,
        "popular bare domain (Tranco top-10k) labelled malicious",
        df,
        (df.label == 1) & (df["shape"] == "bare") & df.reg.isin(top10k) & (df.host == df.reg),
    )

    mal_hosts = set(df.host[df.label == 1])
    mal_regs = {reg_domain(h) for h in mal_hosts} - top10k
    df = _step(
        log,
        "3: Tranco domain that appears in a malicious source",
        df,
        (df.source == "tranco") & (df.host.isin(mal_hosts) | df.reg.isin(mal_hosts)),
    )
    df = _step(
        log,
        "Common Crawl page whose host or registrable domain is in a malicious source",
        df,
        (df.source == "commoncrawl") & (df.host.isin(mal_hosts) | df.reg.isin(mal_regs)),
    )
    return df


def real_email_test_exclusions() -> tuple[set[str], set[str]]:
    p = ROOT / "paper_workspace/url_real_email_links.csv"
    if not p.exists():
        return set(), set()
    t = pd.read_csv(p, usecols=["url"])
    urls = set(t.url.astype(str))
    return urls, {host(u) for u in urls}


SOURCE_INFO = {  # author decision 6: era recorded per source
    "commoncrawl": "Common Crawl CC-MAIN-2026-47 page URLs (2026)",
    "tranco": "Tranco top-1M list (2026-12), bare domains",
    "legit_email_links": "links in legitimate emails of the v2 email corpus (mostly 2002-2008)",
    "phishtank_2026": "PhishTank verified-online dump 2026-12-20 (submitted 2013-2026, 98% 2023-2026)",
    "openphish_2026": "OpenPhish community feed 2026-12-20",
    "phishing_database_2026": "Phishing.Database phishing-links-ACTIVE 2026-12-20",
}


def clean() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prov: dict = {"seed": SEED, "host_cap": HOST_CAP, "source_info": SOURCE_INFO}
    log: list = []
    df = load(prov, log)

    df = df.drop_duplicates(["url", "label"])
    df = _step(log, "7: URL labelled both ways", df, df.url.duplicated(keep=False))
    ex_urls, ex_hosts = real_email_test_exclusions()
    df = _step(
        log,
        "URL or host used in the real-email link test",
        df,
        df.url.isin(ex_urls) | df.host.isin(ex_hosts),
    )

    df = df.sample(frac=1, random_state=SEED)
    capped = df.groupby(["label", "host"], sort=False).cumcount() >= HOST_CAP
    df = _step(log, f"2/4: more than {HOST_CAP} URLs per host per class", df, capped)

    df["len_b"] = df.url.map(length_bucket)
    df.to_csv(OUT / "url_pool.csv", index=False)
    pool = {
        "rows": len(df),
        "class_counts": {str(k): int(v) for k, v in df.label.value_counts().sort_index().items()},
        "per_source": {
            f"{s}|{lab}": int(n) for (s, lab), n in df.groupby(["source", "label"]).size().items()
        },
        "hosts_per_class": {str(k): int(g.host.nunique()) for k, g in df.groupby("label")},
        "shape_by_class": {
            str(k): g["shape"].value_counts().to_dict() for k, g in df.groupby("label")
        },
        "length_by_class": {
            str(k): g["len_b"].value_counts().to_dict() for k, g in df.groupby("label")
        },
        "shape_by_source": {
            f"{s}|{lab}": g["shape"].value_counts().to_dict()
            for (s, lab), g in df.groupby(["source", "label"])
        },
    }
    prov["cleaning_steps"] = log
    prov["pool"] = pool
    (OUT / "provenance_v3_url.json").write_text(json.dumps(prov, indent=1))
    print(json.dumps({k: prov[k] for k in prov if k not in ("cleaning_steps", "pool")}, indent=1))
    for st in log:
        print(f"{st['dropped']:>9,}  {st['step']}")
    print(json.dumps(pool, indent=1))


def balance() -> None:
    """Phase 2 (run only after the author chooses the balancing rules)."""
    prov = json.loads((OUT / "provenance_v3_url.json").read_text())
    df = pd.read_csv(OUT / "url_pool.csv", dtype={"url": str})
    # Same row order as scripts/balance_options_v3_url.py (option B shown to the author).
    df = df.sample(frac=1, random_state=SEED).sample(frac=1, random_state=SEED)
    prov["ip_share_cap"] = IP_SHARE
    prov["balancing_decision"] = (
        "author 2026-12-20: option B (shape x length matching), cut to v2 size, "
        "malicious IP capped at 2%, 70/15/15 split by registrable domain"
    )
    # Shape x length matching.
    df["len_b"] = df.url.map(length_bucket)
    keep = []
    match_table = {}
    for (sh, lb), g in df[df["shape"] != "ip"].groupby(["shape", "len_b"]):
        b, m = g[g.label == 0], g[g.label == 1]
        n = min(len(b), len(m))
        match_table[f"{sh}|{lb}"] = {"benign": len(b), "malicious": len(m), "kept_each": n}
        keep += [b.head(n), m.head(n)]
    bal = pd.concat(keep)
    n_mal = int((bal.label == 1).sum())
    ip = df[(df["shape"] == "ip") & (df.label == 1)].head(int(IP_SHARE * n_mal))
    bal = pd.concat([bal, ip]).sample(frac=1, random_state=SEED)
    # Same total size as v2 (1,140,272), sampled evenly inside every label x shape x length group,
    # so v2 and v3 differ in what the data contains, not in how much there is.
    prov["matched_rows_before_size_cap"] = len(bal)
    if len(bal) > V2_BALANCED_ROWS:
        frac = V2_BALANCED_ROWS / len(bal)
        grp = bal.groupby(["label", "shape", "len_b"])
        rank, size = grp.cumcount(), grp["url"].transform("size")
        bal = bal[rank < (size * frac).round()]
    prov["shape_length_match"] = match_table
    prov["ip_malicious_kept"] = len(ip)

    bal["split"] = bal.reg.map(split_of)
    prov["balanced_rows"] = len(bal)
    prov["balanced_class_counts"] = {
        str(k): int(v) for k, v in bal.label.value_counts().sort_index().items()
    }
    prov["balanced_per_source"] = {
        f"{s}|{lab}": int(n) for (s, lab), n in bal.groupby(["source", "label"]).size().items()
    }
    prov["balanced_shape_by_class"] = {
        str(lab): {
            k: round(float(v), 4) for k, v in g["shape"].value_counts(normalize=True).items()
        }
        for lab, g in bal.groupby("label")
    }
    prov["splits"] = {}
    for sp in ("train", "validation", "test"):
        f = bal[bal.split == sp]
        f[["url", "label", "source"]].to_csv(OUT / f"url_{sp}.csv", index=False)
        prov["splits"][sp] = {
            "rows": len(f),
            **{str(k): int(v) for k, v in f.label.value_counts().sort_index().items()},
        }
    regs = {sp: set(bal.loc[bal.split == sp, "reg"]) for sp in ("train", "validation", "test")}
    prov["registrable_domain_overlap_train_test"] = len(regs["train"] & regs["test"])
    prov["registrable_domain_overlap_train_validation"] = len(regs["train"] & regs["validation"])
    v2_train_hosts = set(
        pd.read_csv(ROOT / "data/processed_v2/url_train.csv", usecols=["url"]).url.map(host)
    )
    te = bal[bal.split == "test"]
    prov["test_rows_host_unseen_by_v2_train"] = int((~te.host.isin(v2_train_hosts)).sum())
    (OUT / "provenance_v3_url.json").write_text(json.dumps(prov, indent=1))
    print(
        json.dumps(
            {k: prov[k] for k in prov if k not in ("shape_length_match", "cleaning_steps", "pool")},
            indent=1,
        )
    )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["clean", "balance"], required=True)
    stage = ap.parse_args().stage
    clean() if stage == "clean" else balance()


if __name__ == "__main__":
    main()
