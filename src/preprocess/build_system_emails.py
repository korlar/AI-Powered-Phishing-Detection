"""Legitimate system emails from open-source software, with the blanks filled in.

The wording is what the software really sends (school notices, orders, invoices, sign-in and
password messages); names, dates, amounts, codes and links are invented. These are therefore
"real system email templates with filled-in details", NOT emails that people received.

Input : data/modern_email_sources/templates/<system>/ (shallow clones; see SYSTEMS)
Output: data/modern_email_sources/system_emails.csv  (system, template, variant, text)

Usage: python3 -m src.preprocess.build_system_emails [--variants 12]
"""

from __future__ import annotations

import argparse
import html
import random
import re
import zlib
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import yaml

BASE = Path("data/modern_email_sources")
T = BASE / "templates"
Rec = tuple[str, str, str]  # template id, subject, body with ⟦slot⟧ markers


def slot(name: str) -> str:
    return f"⟦{re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')}⟧"


def strip_html(s: str) -> str:
    s = re.sub(r"<!--.*?-->|<(style|script|head|title)\b.*?</\1>", " ", s, flags=re.S | re.I)
    s = re.sub(r"</?[a-zA-Z!][^<>]*>", " ", s)
    return html.unescape(s)


# ---------------------------------------------------------------- one reader per system
def keycloak() -> list[Rec]:
    p = T / "keycloak/themes/src/main/resources/theme/base/email/messages/messages_en.properties"
    kv = dict(x.split("=", 1) for x in p.read_text().splitlines() if "=" in x and x[0] != "#")
    out = []
    for k, v in kv.items():
        if not k.endswith("Body"):
            continue
        v = v.replace("\\n", "\n").replace("''", "'")
        v = re.sub(r"(expire within |expires? in )\{\d\}", r"\1⟦duration⟧", v)
        v = re.sub(r"(\son )\{0\}( from )\{1\}", r"\1⟦date⟧\2⟦ip_address⟧", v)
        v = re.sub(r"(?m)^\s*\{\d\}\s*$", "⟦url⟧", v)
        v = re.sub(r'(?i)hi, "\{\d\}" "\{\d\}"', "Hi ⟦full_name⟧", v)
        v = re.sub(r'"?\{\d\}"?', "⟦site_name⟧", v)
        subject = re.sub(r"\{\d\}", "⟦site_name⟧", kv.get(k[:-4] + "Subject", ""))
        out.append((k, subject, v))
    return out


def pkp() -> list[Rec]:
    text = (T / "pkp/locale/en/emails.po").read_text()
    kv = {}
    for m in re.finditer(r'msgid "(.+?)"\nmsgstr ((?:".*"\n?)+)', text):
        parts = re.findall(r'"(.*)"', m.group(2))
        kv[m.group(1)] = "".join(parts).replace('\\"', '"').replace("\\n", "\n")
    out = []
    for k, v in kv.items():
        if k.endswith(".body"):
            s = kv.get(k[:-5] + ".subject", "")
            fix = [re.sub(r"\{\$(\w+)\}", lambda m: slot(m.group(1)), x) for x in (s, v)]
            out.append((k, strip_html(fix[0]), strip_html(fix[1])))
    return out


def drop_else(text: str, opener: str, middle: str, closer: str) -> str:
    """Keep the first branch of every if/else block; loops and other tags are left alone."""
    out, skipping = [], []
    for part in re.split(rf"({opener}|{middle}|{closer})", text, flags=re.S):
        if re.fullmatch(opener, part, re.S):
            skipping.append(False)
        elif re.fullmatch(middle, part, re.S):
            if skipping:
                skipping[-1] = True
        elif re.fullmatch(closer, part, re.S):
            if skipping:
                skipping.pop()
        elif not any(skipping):
            out.append(part)
    return "".join(out)


def canvas() -> list[Rec]:
    out = []
    for f in sorted((T / "canvas/app/messages").glob("*.email.erb")):
        if f.name.startswith("_"):
            continue
        s = f.read_text()
        s = re.sub(r"<%\s*#.*?%>", "", s, flags=re.S)
        sub = re.search(r"define_content :subject do\s*-?%>(.*?)<%-?\s*end\s*-?%>", s, re.S)
        s = re.sub(r"<%-?\s*define_content .*?<%-?\s*end\s*-?%>", "", s, flags=re.S)

        def erb(m: re.Match[str]) -> str:
            code = m.group(1)
            if re.search(r"content[ (]:link|_url\b", code):
                return "⟦url⟧"
            lits = [a or b for a, b in re.findall(r"'((?:\\'|[^'])*)'|\"((?:\\\"|[^\"])*)\"", code)]
            sentences = [x for x in lits if " " in x]
            if re.match(r"\s*(t|before_label|mt|n)\b", code) and sentences:
                text = max(sentences, key=len).replace("\\'", "'").replace('\\"', '"')
                return re.sub(r"%\{(\w+)\}", lambda k: slot(k.group(1)), text)
            return slot(re.split(r"[(,]", code.strip())[0][-40:])

        def render(x: str) -> str:
            x = re.sub(r"<%=\s*(.*?)-?%>", erb, x, flags=re.S)
            x = drop_else(
                x,
                r"<%-?\s*(?:if|unless)\b(?:(?!%>).)*%>",
                r"<%-?\s*els(?:e|if)\b(?:(?!%>).)*%>",
                r"<%-?\s*end\b(?:(?!%>).)*%>",
            )
            return re.sub(r"<%.*?%>", "", x, flags=re.S)

        out.append((f.stem, render(sub.group(1)) if sub else "", render(s)))
    return out


def jinja(s: str) -> str:
    s = re.sub(r"\{#.*?#\}|\{%-?\s*comment.*?endcomment\s*-?%\}", "", s, flags=re.S)
    s = drop_else(
        s,
        r"\{%-?\s*if\b(?:(?!%\}).)*%\}",
        r"\{%-?\s*el(?:se|if)\b(?:(?!%\}).)*%\}",
        r"\{%-?\s*endif\s*-?%\}",
    )
    s = re.sub(r"\{%-?\s*(?:blocktrans|blocktranslate|trans)\b(?:(?!%\}).)*%\}", "", s, flags=re.S)
    s = re.sub(r"\{%.*?%\}", "", s, flags=re.S)
    s = re.sub(
        r"\{\{-?\s*(.*?)\s*-?\}\}",
        lambda m: "⟦url⟧" if "url" in m.group(1).lower() else slot(m.group(1).split("|")[0]),
        s,
        flags=re.S,
    )
    return strip_html(s)


def edx() -> list[Rec]:
    out = []
    for f in sorted((T / "edx").rglob("body.txt")):
        sub = f.with_name("subject.txt")
        tid = f.parent.parent.name
        out.append((tid, jinja(sub.read_text()) if sub.exists() else "", jinja(f.read_text())))
    return out


def indico() -> list[Rec]:
    out = []
    for f in sorted((T / "indico").rglob("*.txt")):
        if f.name.startswith(("_", "base")) or "emails" not in f.parts:
            continue
        s = f.read_text()
        m = re.search(r"\{% block subject -?%\}(.*?)\{%-? ?endblock", s, re.S)
        body = re.sub(r"\{% block subject -?%\}.*?\{%-? ?endblock\s*-?%\}", "", s, flags=re.S)
        out.append((f"{f.parts[-4]}_{f.stem}", jinja(m.group(1)) if m else "", jinja(body)))
    return out


ORDER = "\n⟦order_table⟧\n"


def magento() -> list[Rec]:
    out = []
    for f in sorted((T / "magento/app/code").rglob("*.html")):
        s = f.read_text()
        m = re.search(r"<!--@subject(.*?)@-->", s, re.S)

        def directive(x: re.Match[str]) -> str:
            d = x.group(1)
            t = re.match(r"\s*trans\s+(\"|')(.*?)(?<!\\)\1", d, re.S)
            if t:
                return re.sub(r"%(\w+)", lambda k: slot(k.group(1)), t.group(2))
            if "layout" in d and "items" in d:
                return ORDER
            v = re.match(r"\s*var\s+([\w.$()]+)", d)
            return ("⟦url⟧" if "url" in v.group(1).lower() else slot(v.group(1))) if v else ""

        def render(x: str) -> str:
            return strip_html(re.sub(r"\{\{(.*?)\}\}", directive, x, flags=re.S))

        body = re.sub(r"<!--.*?-->", "", s, flags=re.S)
        out.append((f.stem, render(m.group(1)) if m else "", render(body)))
    return out


def woo() -> list[Rec]:
    root = T / "woo/plugins/woocommerce"
    subjects = {}
    for f in (root / "includes/emails").glob("class-wc-email-*.php"):
        m = re.search(
            r"function get_default_subject.*?__\(\s*'((?:\\'|[^'])*)'", f.read_text(), re.S
        )
        if m:
            subjects[f.stem.replace("class-wc-email-", "")] = m.group(1)
    out = []
    for f in sorted((root / "templates/emails/plain").glob("*.php")):
        s = re.sub(r"/\*.*?\*/|//[^\n]*", "", f.read_text(), flags=re.S)
        s = re.sub(r"\}\s*else(?:if)?\b[^{]*\{[^{}]*\}", "}", s)
        parts = []
        for m in re.finditer(
            r"__\(\s*'((?:\\'|[^'])*)'|__\(\s*\"([^\"]*)\"|(woocommerce_email_order_details)", s
        ):
            parts.append(ORDER if m.group(3) else (m.group(1) or m.group(2)).replace("\\'", "'"))
        t = "\n".join(parts)
        t = re.sub(r"(?i)\b(hi|hello|dear|howdy) %(?:1\$)?s", r"\1 ⟦first_name⟧", t)
        t = re.sub(r"(?i)(order|number|#)(\s*#?)%(?:\d\$)?s", r"\1\2⟦order_number⟧", t)
        t = re.sub(r"(?i)username[^%\n]{0,12}%(?:\d\$)?s", "username is ⟦username⟧", t)
        t = re.sub(r"%(?:\d\$)?s", "⟦site_name⟧", t)
        sub = re.sub(r"\{(\w+)\}", lambda k: slot(k.group(1)), subjects.get(f.stem, ""))
        out.append((f.stem, sub.replace("\\'", "'"), strip_html(t)))
    return out


def saleor() -> list[Rec]:
    out = []
    for f in sorted((T / "saleor").rglob("*.html")):
        s = re.sub(r"\{\{[#/^!]?\s*(?:if|else|each|unless)[^}]*\}\}", "", f.read_text())
        s = re.sub(
            r"\{\{\{?\s*([^{}]+?)\s*\}?\}\}",
            lambda m: "⟦url⟧" if "url" in m.group(1) else slot(m.group(1)),
            s,
        )
        out.append(
            (f"{f.parts[-3]}_{f.stem}", f.stem.replace("_", " ").capitalize(), strip_html(s))
        )
    return out


def odoo() -> list[Rec]:
    out = []
    for f in sorted((T / "odoo/addons").rglob("*.xml")):
        for rec in re.findall(r"<record[^>]*mail\.template.*?</record>", f.read_text(), re.S):
            tid = re.search(r'id="([^"]+)"', rec)
            sub = re.search(r'name="subject"[^>]*>(.*?)</field>', rec, re.S)
            body = re.search(r'name="body_html"[^>]*>(.*)</field>', rec, re.S)
            if not (tid and body):
                continue
            b = re.sub(
                r"<(\w+)[^>]*\bt-el(?:se|if)\b[^>]*>(?:(?!<\1\b).)*?</\1>",
                "",
                body.group(1),
                flags=re.S,
            )
            b = re.sub(r'<t t-out="([^"]*)"\s*/>|<t t-out="([^"]*)">\s*</t>', lambda m: slot((m.group(1) or m.group(2)).split(" or ")[0][-40:]), b)  # fmt: skip
            s = re.sub(r"\{\{(.*?)\}\}", lambda m: slot(m.group(1).split(" or ")[0][-40:]), sub.group(1)) if sub else ""  # fmt: skip
            out.append((tid.group(1), strip_html(s), strip_html(strip_html(b))))
    return out


def ruby_slots(s: str) -> str:
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    return re.sub(r"%\{(\w+)\}", lambda m: slot(m.group(1)), s)


def discourse() -> list[Rec]:
    y = yaml.safe_load((T / "discourse/config/locales/server.en.yml").read_text())["en"]
    out: list[Rec] = []

    def walk(node: object, path: str) -> None:
        if isinstance(node, dict):
            s, b = node.get("subject_template"), node.get("text_body_template")
            if isinstance(b, str) and b.strip():
                out.append(
                    (path, ruby_slots(s if isinstance(s, str) else ""), strip_html(ruby_slots(b)))
                )
            for k, v in node.items():
                walk(v, f"{path}.{k}")

    for top in ("user_notifications", "system_messages", "invite_mailer", "invite_password_instructions", "test_mailer"):  # fmt: skip
        walk(y.get(top, {}), top)
    return out


def mastodon() -> list[Rec]:
    out: list[Rec] = []
    d = yaml.safe_load((T / "mastodon/config/locales/devise.en.yml").read_text())["en"]["devise"]
    e = yaml.safe_load((T / "mastodon/config/locales/en.yml").read_text())["en"]
    groups = {**d["mailer"], **e.get("user_mailer", {}), **e.get("notification_mailer", {})}
    for k, v in groups.items():
        if isinstance(v, dict):
            parts = [x for n, x in v.items() if isinstance(x, str) and n != "subject"]
            if parts:
                body = strip_html(ruby_slots("\n".join(parts)))
                out.append((k, ruby_slots(str(v.get("subject", ""))), body))
    return out


SYSTEMS: dict[str, Callable[[], list[Rec]]] = {
    f.__name__: f
    for f in (canvas, edx, woo, magento, odoo, saleor, keycloak, indico, pkp, discourse, mastodon)
}

# ---------------------------------------------------------------- invented details
FIRST = "Ada Amina Bola Chidi Emeka Fatima Grace Ibrahim Kemi Ngozi Sade Tunde Yusuf Zainab Anna Ben Carla David Elena Farid Hannah Ivan James Julia Kofi Liam Maria Mei Nadia Omar Peter Priya Rosa Sam Sofia Tom Wei Yara".split()  # fmt: skip
LAST = "Adeyemi Bello Eze Okafor Okoro Musa Danjuma Ogunleye Mensah Boateng Smith Jones Brown Garcia Martin Rossi Novak Kim Chen Singh Patel Khan Ali Silva Costa Weber Dubois Larsen Nowak Murphy".split()  # fmt: skip
ORG = "Northgate Brightfield Lakeside Oakwood Riverton Summit Harbour Greenleaf Bluebird Cedar Unity Horizon Maple Sterling Crescent Beacon Pioneer Willow Atlas Evergreen".split()  # fmt: skip
KIND = "University,College,Academy,Store,Market,Books,Electronics,Foods,Press,Studio,Labs,Community,Institute,Pharmacy,Fashion,Hub,Logistics,Clinic".split(",")  # fmt: skip
SUBJECTS = "Introduction to Biology,Data Structures,World History,Machine Learning,Organic Chemistry,Academic Writing,Microeconomics,Linear Algebra,Public Health,Computer Networks,Statistics 101,Business Law".split(",")  # fmt: skip
TITLES = "Essay 2,Lab report,Quiz 4,Final project,Reading response,Problem set 3,Group presentation,Midterm review,Budget plan,Weekly update,Site feedback,Travel tips".split(",")  # fmt: skip
ITEMS = "Cotton T-shirt,Wireless mouse,Desk lamp,Running shoes,Notebook A5,Phone case,Coffee beans 500g,USB-C cable,Backpack,Water bottle,Headphones,Face cream,Rice 5kg,Kettle".split(",")  # fmt: skip
TLD = "com org net edu io co.uk com.ng edu.ng".split()
MONTH = (
    "January February March April May June July August September October November December".split()
)


class Filler:
    def __init__(self, seed: int) -> None:
        self.r = r = random.Random(seed)
        self.first, self.last = r.choice(FIRST), r.choice(LAST)
        self.site = f"{r.choice(ORG)} {r.choice(KIND)}"
        host = re.sub(r"\W", "", self.site.lower())
        self.base = f"https://{r.choice(['', 'www.', 'my.', 'portal.'])}{host}.{r.choice(TLD)}"
        self.cur = r.choice(["$", "€", "£", "NGN ", "USD ", "₦"])
        self.course, self.order = r.choice(SUBJECTS), str(r.randint(1000, 999999))
        self.title = r.choice(TITLES)

    def date(self) -> str:
        r = self.r
        d, m, y = r.randint(1, 28), r.randrange(12), r.randint(2020, 2026)
        return r.choice(
            [
                f"{d} {MONTH[m]} {y}",
                f"{MONTH[m]} {d}, {y}",
                f"{MONTH[m][:3]} {d} at {r.randint(1, 12)}:{r.randint(0, 59):02}pm",
                f"{y}-{m + 1:02}-{d:02}",
            ]  # fmt: skip
        )

    def money(self, hi: int = 400) -> str:
        return f"{self.cur}{self.r.uniform(3, hi):,.2f}"

    def url(self) -> str:
        r = self.r
        tail = "".join(r.choices("abcdefghijkmnpqrstuvwxyz23456789", k=r.randint(6, 18)))
        return f"{self.base}/{r.choice(['account', 'orders', 'courses', 'login', 'view', 'reset', 'confirm', 'messages'])}/{tail}"

    def table(self) -> str:
        rows = [f"{i} x {self.r.randint(1, 3)} {self.money(90)}" for i in self.r.sample(ITEMS, self.r.randint(1, 4))]  # fmt: skip
        return (
            f"Order #{self.order} ({self.date()})\n"
            + "\n".join(rows)
            + f"\nSubtotal: {self.money()}\n"
            f"Shipping: {self.money(15)}\nTotal: {self.money()}\nPayment method: {self.r.choice(['Card', 'Bank transfer', 'PayPal', 'Cash on delivery'])}"
        )

    def value(self, n: str) -> str:
        r, has = self.r, lambda *k: any(x in n for x in k)
        if n == "order_table":
            return self.table()
        if has("url", "link", "href", "website", "domain"):
            return self.url()
        if has("email", "mail_to", "support_address"):
            return f"{self.first}.{self.last}@{re.sub(r'^(www|my|portal)[.]', '', self.base.split('//')[1])}".lower()
        if has("ip_address", "_ip"):
            return ".".join(str(r.randint(2, 250)) for _ in range(4))
        if has("phone", "tel", "hours"):
            return f"+{r.randint(1, 260)} {r.randint(200, 999)} {r.randint(1000000, 9999999)}"
        if has("code", "otp", "token", "password"):
            return str(r.randint(100000, 999999))
        if has("duration", "expir", "timeout"):
            return r.choice(["30 minutes", "1 hour", "12 hours", "24 hours", "3 days"])
        if has("date", "_at", "time", "deadline", "day", "start", "end_", "when"):
            return self.date()
        if has("price", "amount", "total", "balance", "fee", "cost", "payment"):
            return self.money()
        if has("count", "num_", "quantity", "points", "score", "days", "max", "min", "size"):
            return str(r.randint(2, 40))
        if has("order", "invoice", "increment", "number", "ref", "_id", "object_name"):
            return self.order
        if has("course", "context", "program", "section"):
            return self.course
        if has("site", "store", "platform", "company", "shop", "realm", "organization", "instance", "blog", "journal", "server"):  # fmt: skip
            return self.site
        if has("username", "login", "acct"):
            return f"{self.first}{r.randint(1, 99)}".lower()
        if has("first_name", "firstname"):
            return self.first
        if has("name", "user", "author", "recipient", "customer", "sender", "signature", "editor", "reviewer", "student", "person", "partner"):  # fmt: skip
            return f"{self.first} {self.last}" if "recipient" in n or "customer" in n else f"{r.choice(FIRST)} {r.choice(LAST)}"  # fmt: skip
        if has("title", "subject", "topic", "assignment", "event", "quiz", "submission", "group"):
            return self.title
        return ""


def fill(subject: str, body: str, seed: int) -> str:
    f = Filler(seed)
    text = f"{subject.strip()}\n{body}"
    text = re.sub(r"\{\{?\s*([\w.]+)\s*\}?\}", lambda m: slot(m.group(1)), text)
    text = re.sub(r"#%(?:\d\$)?[sd]", "#⟦order_number⟧", text)
    text = re.sub(r"%(?:\d\$)?[sd]", "⟦site_name⟧", text)
    text = re.sub(r"⟦(\w*)⟧", lambda m: f.value(m.group(1)), text)
    return re.sub(r"\s+", " ", re.sub(r"={3,}|-{3,}|\*{2,}|#{2,}", " ", text)).strip()


def main(variants: int) -> None:
    rows = []
    for system, reader in SYSTEMS.items():
        recs = reader()
        kept = 0
        seen: set[str] = set()
        for tid, subject, body in recs:
            words = re.findall(r"[a-zA-Z']+", re.sub(r"⟦\w*⟧", " ", f"{subject} {body}"))
            sig = " ".join(words).lower()
            if len(words) < 12 or sig in seen:
                continue
            seen.add(sig)
            kept += 1
            for v in range(variants):
                seed = zlib.crc32(f"{system}|{tid}|{v}".encode())
                rows.append((system, tid, v, fill(subject, body, seed)))
        print(f"{system:10} templates read {len(recs):4}  kept {kept:4}", flush=True)
    d = pd.DataFrame(rows, columns=["system", "template", "variant", "text"]).drop_duplicates(
        "text"
    )
    broken = d["text"].str.contains(r"[{}⟦⟧]|%\}|<%|\$\w+->|t-if|</|<>|<\w+[ >]", regex=True)
    d = d[~broken]
    d.to_csv(BASE / "system_emails.csv", index=False)
    print(f"{len(d):,} filled emails from {d.groupby(['system', 'template']).ngroups} templates")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=12)
    main(ap.parse_args().variants)
