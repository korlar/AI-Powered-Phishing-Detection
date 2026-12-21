"""Download the extra sources for the v3 URL corpus (resumable; each source in its own folder).

Output: data/url_v3_sources/<source>/  (NOT under data/raw: older scripts glob data/raw for *.csv)
  tranco/        top-1m.csv (+ list id)              legitimate domains (Le Pochat et al., NDSS 2019)
  commoncrawl/   cc_sample.tsv (url, status, mime)   real page URLs WITH paths, random index blocks
  phishtank/     verified_online.csv                  current verified phishing
  openphish/     feed.txt                             current phishing (community feed)
  phishing_database/ phishing-links-ACTIVE.txt        Phishing.Database active phishing links (MIT)
Each folder gets SNAPSHOT.json (date, url, sha256, size, rows).
URLhaus anonymous downloads return HTTP 410 since 2025 (API key needed): v2's urlhaus_recent.csv is reused.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/url_v3_sources"
UA = {"User-Agent": "Mozilla/5.0 (research data collection)"}
CC_CRAWL = "CC-MAIN-2026-47"
CC_BASE = f"https://data.commoncrawl.org/cc-index/collections/{CC_CRAWL}/indexes/"


def snapshot(folder: Path, url: str, f: Path, rows: int, extra: dict | None = None) -> None:
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    meta = {
        "downloaded": dt.datetime.now().isoformat(timespec="seconds"),
        "url": url,
        "file": f.name,
        "sha256": h,
        "bytes": f.stat().st_size,
        "rows": rows,
        **(extra or {}),
    }
    (folder / "SNAPSHOT.json").write_text(json.dumps(meta, indent=1))
    print(folder.name, json.dumps({k: meta[k] for k in ("rows", "bytes")}), flush=True)


def get(url: str, **kw) -> requests.Response:
    for attempt in range(5):
        try:
            r = requests.get(url, headers={**UA, **kw.pop("headers", {})}, timeout=120, **kw)
            if r.status_code in (200, 206):
                return r
            print("  HTTP", r.status_code, url[:80])
        except requests.RequestException as e:
            print("  retry", attempt, e)
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def fetch_simple(name: str, url: str, fname: str) -> None:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    f = d / fname
    if (d / "SNAPSHOT.json").exists():
        print(name, "already downloaded")
        return
    f.write_bytes(get(url).content)
    snapshot(d, url, f, sum(1 for _ in f.open("rb")) - (1 if fname.endswith(".csv") else 0))


def fetch_tranco() -> None:
    d = OUT / "tranco"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "SNAPSHOT.json").exists():
        print("tranco already downloaded")
        return
    url = "https://tranco-list.eu/top-1m.csv.zip"
    z = zipfile.ZipFile(io.BytesIO(get(url).content))
    f = d / "top-1m.csv"
    f.write_bytes(z.read(z.namelist()[0]))
    list_id = get("https://tranco-list.eu/top-1m-id").text.strip()
    snapshot(d, url, f, sum(1 for _ in f.open("rb")), {"tranco_list_id": list_id})


def fetch_commoncrawl(blocks: int, workers: int) -> None:
    """Random blocks of the CDX index -> url, status, mime (page URLs from a real crawl)."""
    d = OUT / "commoncrawl"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "SNAPSHOT.json").exists():
        print("commoncrawl already downloaded")
        return
    idx = get(CC_BASE + "cluster.idx").text.splitlines()
    rng = random.Random(42)
    chosen = sorted(rng.sample(range(len(idx)), blocks))
    part = d / "cc_sample.partial.tsv"
    done_file = d / "done_blocks.txt"
    done = set(map(int, done_file.read_text().split())) if done_file.exists() else set()

    def one(i: int) -> tuple[int, list[str]]:
        _, shard, off, length, _ = idx[i].split("\t")
        off, length = int(off), int(length)
        r = get(CC_BASE + shard, headers={"Range": f"bytes={off}-{off + length - 1}"})
        rows = []
        for line in gzip.decompress(r.content).decode("utf8", "replace").splitlines():
            try:
                j = json.loads(line.split(" ", 2)[2])
            except Exception:
                continue
            rows.append(
                f"{j.get('url', '')}\t{j.get('status', '')}\t{j.get('mime-detected', j.get('mime', ''))}"
            )
        return i, rows

    todo = [i for i in chosen if i not in done]
    print(
        f"commoncrawl: {len(idx)} index blocks, {len(chosen)} chosen, {len(todo)} to fetch",
        flush=True,
    )
    with ThreadPoolExecutor(workers) as ex, part.open("a") as out, done_file.open("a") as dn:
        for k, (i, rows) in enumerate(ex.map(one, todo), 1):
            out.write("\n".join(rows) + "\n")
            dn.write(f"{i}\n")
            if k % 100 == 0:
                out.flush()
                dn.flush()
                print(f"  {k}/{len(todo)} blocks", flush=True)
    f = d / "cc_sample.tsv"
    part.rename(f)
    snapshot(
        d,
        CC_BASE + "cluster.idx",
        f,
        sum(1 for _ in f.open("rb")),
        {"crawl": CC_CRAWL, "blocks": blocks, "index_blocks_total": len(idx), "seed": 42},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc-blocks", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    fetch_tranco()
    fetch_simple(
        "phishtank", "http://data.phishtank.com/data/online-valid.csv", "verified_online.csv"
    )
    fetch_simple("openphish", "https://openphish.com/feed.txt", "feed.txt")
    fetch_simple(
        "phishing_database",
        "https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE.txt",
        "phishing-links-ACTIVE.txt",
    )
    fetch_commoncrawl(a.cc_blocks, a.workers)


if __name__ == "__main__":
    main()
