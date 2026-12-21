"""How the v2 URL model scores links found in REAL emails (not URL-list datasets).

Links come from the original .eml/.mbox files (visible URLs + HTML href targets) and go through
the same path as the app: extract -> normalize_url -> canonical_model_input; allowlisted domains
are skipped, as the app does.

Legitimate links : Apache mailing lists (2019-2025), PhishPLENS ham (university + private mail).
Phishing emails  : PhishPLENS phishing, phishing_pot emails labelled P (2023-2026).

A phishing email may also carry harmless links (logos, real brand pages), so phishing is scored
per EMAIL (caught if any link >= threshold); legitimate links are scored per link AND per email.

Output: paper_workspace/url_real_email_check.json (v2) / url_real_email_check_v3.json (--model v3).
Runs on CPU by default so it does not compete with a GPU training job (--device cuda to change).
"""

from __future__ import annotations

import argparse
import email
import glob
import io
import json
import mailbox
import random
import re
import sys
import zipfile
from email import policy
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.core.config import KNOWN_SAFE_DOMAINS  # noqa: E402
from src.preprocess.email_parser import URL_PATTERN, extract_urls  # noqa: E402
from src.preprocess.url_normalizer import canonical_model_input, normalize_url  # noqa: E402

SEED = 42
HREF = re.compile(r"""href\s*=\s*["']?(https?://[^"'\s>]+|www\.[^"'\s>]+)""", re.IGNORECASE)
SRC = ROOT / "data/modern_email_sources"
OUT = ROOT / "paper_workspace/url_real_email_check.json"
THRESHOLDS = (0.5, 0.85)


def links(msg: email.message.Message) -> set[str]:
    found: set[str] = set()
    for part in msg.walk():
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue
        try:
            text = part.get_content()
        except Exception:
            text = (part.get_payload(decode=True) or b"").decode("utf8", "replace")
        if not isinstance(text, str):
            continue
        found.update(extract_urls(text))
        if ctype == "text/html":
            found.update(m.group(1) for m in HREF.finditer(text))
    out = set()
    for u in found:
        u = u.rstrip(").,;]'\"")
        if not URL_PATTERN.match(u):
            continue
        try:
            canon = canonical_model_input(normalize_url(u))
        except Exception:
            continue
        if host(canon) and host(canon) not in KNOWN_SAFE_DOMAINS:
            out.add(canon)
    return out


def host(canon: str) -> str:
    h = re.split(r"[/?#]", canon, maxsplit=1)[0].split("@")[-1].split(":")[0]
    return h[4:] if h.startswith("www.") else h


def reg_domain(h: str) -> str:
    """Rough registrable domain (last two labels; three for xx.co.uk-style)."""
    p = h.split(".")
    if len(p) >= 3 and len(p[-1]) == 2 and p[-2] in {"co", "com", "ac", "org", "gov", "edu", "net"}:
        return ".".join(p[-3:])
    return ".".join(p[-2:])


def shape(canon: str) -> str:
    h = re.split(r"[/?#]", canon, maxsplit=1)[0]
    if re.fullmatch(r"[\d.:]+", h):
        return "ip"
    rest = canon[len(h) :]
    if not rest.strip("/"):
        return "bare"
    return "query" if "?" in rest else "path"


def parse(raw: bytes) -> email.message.Message:
    return email.message_from_bytes(raw, policy=policy.default)


def load_apache(n: int) -> list[tuple[str, str, set[str]]]:
    msgs = []
    for f in sorted(glob.glob(str(SRC / "apache/*.mbox"))):
        for m in mailbox.mbox(f, factory=None):
            msgs.append(m.as_bytes())
    random.Random(SEED).shuffle(msgs)
    rows = []
    for raw in msgs[:n]:
        try:
            rows.append(("apache_lists", "legit", links(parse(raw))))
        except Exception:
            continue
    return rows


def load_plens() -> list[tuple[str, str, set[str]]]:
    z = zipfile.ZipFile(SRC / "PhishPLENS.zip")
    names = set(z.namelist())
    rows = []
    for part in ("university", "private", "crafted"):
        lab = pd.read_csv(io.BytesIO(z.read(f"{part}/labels_{part}.csv")), keep_default_na=False)
        by_file = {
            Path(n).name: n for n in names if n.startswith(part + "/") and n.endswith(".eml")
        }
        for r in lab.itertuples():
            if r.file not in by_file:
                continue
            cls = str(r.classification).strip().lower()
            label = "legit" if cls == "ham" else "phishing" if cls == "phishing" else None
            if label is None:
                continue
            rows.append((f"plens_{part}", label, links(parse(z.read(by_file[r.file])))))
    return rows


def load_phishing_pot() -> list[tuple[str, str, set[str]]]:
    labels = json.loads((ROOT / "data/processed_v3/phishing_pot_labels.json").read_text())
    d = ROOT / "data/raw/v3_phishing/phishing_pot/email"
    rows = []
    for fname, lab in labels.items():
        if lab != "P" or not (d / fname).exists():
            continue
        rows.append(("phishing_pot_P", "phishing", links(parse((d / fname).read_bytes()))))
    return rows


def score(urls: list[str], device: str, version: str = "v2") -> dict[str, float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = str(ROOT / f"models/url-roberta-{version}")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    out: dict[str, float] = {}
    with torch.no_grad():
        for i in range(0, len(urls), 128):
            b = urls[i : i + 128]
            enc = tok(b, padding=True, truncation=True, max_length=128, return_tensors="pt").to(
                device
            )
            p = torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].cpu().numpy()
            out.update(zip(b, p.tolist()))
            if (i // 128) % 50 == 0:
                print(f"  scored {i + len(b)}/{len(urls)}", flush=True)
    return out


def rate(k: int, n: int) -> dict:
    return {"n": n, "flagged": k, "rate": round(k / n, 4) if n else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apache", type=int, default=3000, help="random Apache messages to use")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default="v2", choices=["v2", "v3"])
    a = ap.parse_args()

    rows = load_apache(a.apache) + load_plens() + load_phishing_pot()
    df = pd.DataFrame(rows, columns=["source", "label", "urls"])
    print(df.groupby(["source", "label"]).size().to_string(), flush=True)

    train = pd.read_csv(ROOT / "data/processed_v2/url_train.csv", usecols=["url", "label"])
    train_hosts = set(train.url.map(host))
    train_regs = set(map(reg_domain, train_hosts))

    uniq = sorted({u for us in df.urls for u in us})
    print("unique links", len(uniq), flush=True)
    s = score(uniq, a.device, a.model)

    link_rows = []
    for src, lab, us in df.itertuples(index=False):
        for u in us:
            h = host(u)
            link_rows.append(
                {
                    "source": src,
                    "label": lab,
                    "url": u,
                    "p": s[u],
                    "shape": shape(u),
                    "host_in_train": h in train_hosts,
                    "domain_in_train": reg_domain(h) in train_regs,
                }
            )
    link_df = pd.DataFrame(link_rows).drop_duplicates(["source", "url"])

    res: dict = {
        "note": __doc__.strip().splitlines()[0],
        "thresholds": list(THRESHOLDS),
        "emails": {},
        "legit_links": {},
        "phishing_links_all": {},
    }
    for (src, lab), g in df.groupby(["source", "label"]):
        has = g[g.urls.map(len) > 0]
        mx = np.array([max(s[u] for u in us) for us in has.urls])
        res["emails"][f"{src}|{lab}"] = {
            "emails": len(g),
            "emails_with_links": len(has),
            **{f"any_link_ge_{t}": rate(int((mx >= t).sum()), len(has)) for t in THRESHOLDS},
        }

    def link_block(g: pd.DataFrame) -> dict:
        return {f"ge_{t}": rate(int((g.p >= t).sum()), len(g)) for t in THRESHOLDS}

    leg = link_df[link_df.label == "legit"]
    res["legit_links"]["all"] = link_block(leg)
    for col in ("source", "shape", "host_in_train", "domain_in_train"):
        res["legit_links"][f"by_{col}"] = {str(k): link_block(g) for k, g in leg.groupby(col)}
    ph = link_df[link_df.label == "phishing"]
    res["phishing_links_all"]["all"] = link_block(ph)
    res["phishing_links_all"]["by_shape"] = {k: link_block(g) for k, g in ph.groupby("shape")}
    res["phishing_links_all"]["by_host_in_train"] = {
        str(k): link_block(g) for k, g in ph.groupby("host_in_train")
    }
    # Most-flagged legitimate registrable domains (domains only, no paths).
    top = leg[leg.p >= 0.85].assign(d=leg.url.map(lambda u: reg_domain(host(u))))
    res["legit_flagged_top_domains"] = top.d.value_counts().head(25).to_dict()

    tag = "" if a.model == "v2" else f"_{a.model}"
    res["model"] = f"url-roberta-{a.model}"
    OUT.with_name(f"url_real_email_check{tag}.json").write_text(json.dumps(res, indent=1))
    link_df.to_csv(ROOT / f"paper_workspace/url_real_email_links{tag}.csv", index=False)
    print(json.dumps({k: res[k] for k in ("emails", "legit_links")}, indent=1)[:6000])
    print("top flagged legit domains", res["legit_flagged_top_domains"])


if __name__ == "__main__":
    main()
