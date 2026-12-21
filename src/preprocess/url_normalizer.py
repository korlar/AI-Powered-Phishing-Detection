from __future__ import annotations

import re
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit, urlunsplit

TRACKING_PREFIXES = ("utm_",)
TRACKING_KEYS = {"fbclid", "gclid", "mc_cid", "mc_eid"}
_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*://")


def canonical_model_input(url: str) -> str:
    """Canonical URL string fed to the v2 URL model, in training AND at inference.

    Removes the cues that differed systematically between benign and malicious training
    sources rather than between benign and malicious URLs: the scheme (49% of malicious
    vs 3% of benign v1 training URLs had one), a leading "www.", and a trailing "/".
    """
    candidate = str(url).strip().lower()
    candidate = _SCHEME_RE.sub("", candidate)
    if candidate.startswith("www."):
        candidate = candidate[4:]
    return candidate.rstrip("/")


def normalize_url(url: str) -> str:
    candidate = url.strip().lower()
    if "://" not in candidate:
        # Bare domains ("example.com/login") have no netloc for urlsplit; without a scheme they
        # became "https:///example.com/login" (empty host), defeating the allowlist check.
        candidate = f"https://{candidate}"

    try:
        split = urlsplit(candidate)
    except ValueError:
        # Malformed host (stray "[" / "]", or characters urlsplit rejects). Percent-encode it so the
        # URL is still scored; nothing is cut off, so it cannot turn into an allowlisted domain.
        scheme, rest = candidate.split("://", 1)
        split = urlsplit(f"{scheme}://{quote(rest, safe='/:?#&=%@+,;.~()')}")
    scheme = split.scheme.lower() or "https"
    netloc = split.netloc.lower()
    path = quote(unquote(split.path), safe="/:%")

    filtered_query = [
        (key, value)
        for key, value in parse_qsl(split.query, keep_blank_values=True)
        if key.lower() not in TRACKING_KEYS and not key.lower().startswith(TRACKING_PREFIXES)
    ]
    query = urlencode(filtered_query, doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))
