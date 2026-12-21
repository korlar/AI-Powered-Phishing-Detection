"""Phase 2 (v3 URL): what each balancing option would keep. Read-only: writes no splits.

Options (all from data/processed_v3_url/url_pool.csv, seed 42):
  A  plain 50/50: downsample the larger class at random (shape/length left as they are)
  B  shape x length matching: in every (shape, length) bucket keep min(legit, malicious) of each class;
     malicious IP URLs capped at 2% of the malicious class (only 95 legitimate IP URLs exist)
  C  B + source cap: no single source above 35% of its class (sources over the cap are downsampled
     inside every bucket, then buckets are re-matched)
Each option is shown at full size and cut to v2's size (1,140,272), the cut sampled evenly inside every
label x shape x length group. Reports per-class sources, shape and length mix, share of 2026 rows,
distinct hosts, and the train size after a 70/15/15 split (training time scales with it; v2: 799,541 train
rows took 7 h 27 min).
Output: paper_workspace/url_v3_balance_options.json
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "data/processed_v3_url/url_pool.csv"
OUT = ROOT / "paper_workspace/url_v3_balance_options.json"
SEED = 42
IP_SHARE = 0.02
SOURCE_CAP = 0.35
V2_ROWS = 1_140_272
V2_TRAIN_SECONDS_PER_ROW = 26_795 / 799_541
NEW_2026 = {
    "tranco",
    "commoncrawl",
    "phishtank_2026",
    "openphish_2026",
    "phishing_database_2026",
    "urlhaus_recent",
}


def match(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sample(frac=1, random_state=SEED)  # row order must not depend on source order
    keep = []
    for (sh, _), g in df[df["shape"] != "ip"].groupby(["shape", "len_b"]):
        b, m = g[g.label == 0], g[g.label == 1]
        n = min(len(b), len(m))
        keep += [b.head(n), m.head(n)]
    bal = pd.concat(keep)
    n_mal = int((bal.label == 1).sum())
    ip = df[(df["shape"] == "ip") & (df.label == 1)].head(int(IP_SHARE * n_mal))
    return pd.concat([bal, ip])


def cap_sources(pool: pd.DataFrame) -> pd.DataFrame:
    """Downsample (at random) any source above SOURCE_CAP of its class after matching; re-match; repeat."""
    cur = pool
    for _ in range(10):
        bal = match(cur)
        over = {}
        for lab, g in bal.groupby("label"):
            for src, sh in g.source.value_counts(normalize=True).items():
                if sh > SOURCE_CAP + 0.005:
                    over[(lab, src)] = SOURCE_CAP / sh
        if not over:
            return bal
        parts = []
        for (lab, src), g in cur.groupby(["label", "source"]):
            f = over.get((lab, src))
            parts.append(g.sample(frac=f, random_state=SEED) if f else g)
        cur = pd.concat(parts).sample(frac=1, random_state=SEED)
    return match(cur)


def size_cut(bal: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(bal) <= n:
        return bal
    frac = n / len(bal)
    grp = bal.groupby(["label", "shape", "len_b"])
    return bal[grp.cumcount() < (grp["url"].transform("size") * frac).round()]


def summary(bal: pd.DataFrame) -> dict:
    r: dict = {
        "rows": len(bal),
        "class_counts": {str(k): int(v) for k, v in bal.label.value_counts().sort_index().items()},
    }
    for lab, g in bal.groupby("label"):
        k = "legitimate" if lab == 0 else "malicious"
        r[k] = {
            "sources": g.source.value_counts().to_dict(),
            "source_share_max": round(float(g.source.value_counts(normalize=True).iloc[0]), 4),
            "shape_pct": (g["shape"].value_counts(normalize=True) * 100).round(1).to_dict(),
            "length_pct": (g["len_b"].value_counts(normalize=True) * 100).round(1).to_dict(),
            "share_2026_pct": round(float(g.source.isin(NEW_2026).mean() * 100), 1),
            "distinct_hosts": int(g.host.nunique()),
        }
    train = round(len(bal) * 0.70)
    r["approx_train_rows"] = train
    r["approx_train_hours"] = round(train * V2_TRAIN_SECONDS_PER_ROW / 3600, 1)
    return r


def main() -> None:
    pool = pd.read_csv(POOL, dtype={"url": str}).sample(frac=1, random_state=SEED)
    n_min = int(pool.label.value_counts().min())
    a = pd.concat([g.head(n_min) for _, g in pool.groupby("label")])
    b = match(pool)
    c = cap_sources(pool)
    res = {
        "pool_rows": len(pool),
        "settings": {"ip_share_cap": IP_SHARE, "source_cap": SOURCE_CAP, "v2_rows": V2_ROWS},
    }
    for name, bal in (
        ("A_plain_50_50", a),
        ("B_shape_length_match", b),
        ("C_match_plus_source_cap", c),
    ):
        res[name] = {"full": summary(bal), "v2_size": summary(size_cut(bal, V2_ROWS))}
    OUT.write_text(json.dumps(res, indent=1))
    for name in ("A_plain_50_50", "B_shape_length_match", "C_match_plus_source_cap"):
        for size in ("full", "v2_size"):
            s = res[name][size]
            print(
                f"\n=== {name} [{size}] rows {s['rows']:,} train~{s['approx_train_rows']:,} (~{s['approx_train_hours']} h)"
            )
            for k in ("legitimate", "malicious"):
                x = s[k]
                print(
                    f"  {k}: shape {x['shape_pct']} | len {x['length_pct']} | 2026 {x['share_2026_pct']}% | "
                    f"max source {x['source_share_max']} | hosts {x['distinct_hosts']:,}"
                )
                print("     sources", x["sources"])
    print("\nwritten", OUT)


if __name__ == "__main__":
    main()
