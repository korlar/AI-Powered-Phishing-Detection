"""Download real 2019-2026 legitimate email from public archives into data/modern_email_sources/.

Apache and Python mailing lists (official mbox export), plus the Fauci FOIA emails (MIT licence).
The raw messages name real people: keep them local, never republish.
"""

import time
import urllib.request
from pathlib import Path

OUT = Path("data/modern_email_sources")
APACHE = [
    ("users", "kafka"), ("user", "spark"), ("users", "tomcat"), ("users", "airflow"),
    ("dev", "arrow"), ("users", "httpd"), ("users", "maven"), ("users", "nifi"),
    ("dev", "community"), ("general", "incubator"), ("users", "openoffice"), ("user", "flink"),
    ("users", "camel"), ("dev", "superset"), ("user", "cassandra"), ("announce", ""),
]  # fmt: skip
MONTHS = ["2019-03", "2021-09", "2023-04", "2024-10", "2025-10"]
PYTHON = [
    ("python-list@python.org", "2023-01-01", "2024-06-01"),
    ("python-dev@python.org", "2020-01-01", "2021-06-01"),
    ("python-ideas@python.org", "2021-01-01", "2022-06-01"),
    ("pypi-announce@python.org", "2019-01-01", "2026-11-01"),
    ("psf-community@python.org", "2019-01-01", "2026-11-01"),
]


def get(url: str, path: Path) -> None:
    if path.exists():
        return
    req = urllib.request.Request(url, headers={"User-Agent": "python-client"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    except Exception as e:
        print("failed", path.name, e, flush=True)
    time.sleep(1.5)


def main() -> None:
    (OUT / "apache").mkdir(parents=True, exist_ok=True)
    (OUT / "python").mkdir(exist_ok=True)
    for lst, a, b in PYTHON:
        base = f"https://mail.python.org/archives/list/{lst}/export/{lst}.mbox.gz"
        get(f"{base}?start={a}&end={b}", OUT / "python" / f"{lst.split('@')[0]}.mbox.gz")
    get(
        "https://raw.githubusercontent.com/nveldt/fauci-email/master/fauci-email-data.json",
        OUT / "fauci-email-data.json",
    )
    for m in MONTHS:
        for name, project in APACHE:
            domain = f"{project}.apache.org" if project else "apache.org"
            get(
                f"https://lists.apache.org/api/mbox.lua?list={name}&domain={domain}&d={m}",
                OUT / "apache" / f"{name}_{project or 'apache'}_{m}.mbox",
            )


if __name__ == "__main__":
    main()
