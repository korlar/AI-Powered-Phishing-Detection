"""Malformed links in an email must not crash the prediction endpoints."""

from urllib.parse import urlsplit

import pytest

from src.preprocess.email_parser import extract_urls
from src.preprocess.url_normalizer import normalize_url

MALFORMED = [
    "https://a.com](https://a.com",
    "https://[evil.com/login",
    "http://]",
    "https://google.com](https://evil.com/x",
    "https://a\u2100b.com/login",
]


@pytest.mark.parametrize("url", MALFORMED)
def test_normalize_does_not_raise_and_output_is_parseable(url):
    assert urlsplit(normalize_url(url)).netloc != "google.com"


def test_valid_ipv6_is_unchanged():
    assert normalize_url("http://[::1]:8080/a") == "http://[::1]:8080/a"


def test_markdown_link_yields_both_addresses():
    text = "see [https://google.com](https://evil.com/x). bye"
    assert extract_urls(text) == ["https://google.com", "https://evil.com/x"]


@pytest.mark.parametrize("url", MALFORMED)
def test_endpoints_return_200(client, auth_headers, url):
    body = {"text": f"hello {url} bye", "input_type": "email"}
    assert client.post("/api/v1/predict", json=body, headers=auth_headers).status_code == 200
    body = {"text": url, "input_type": "url"}
    assert client.post("/api/v1/predict", json=body, headers=auth_headers).status_code == 200
    for kind in ("email", "url"):
        body = {"texts": ["hi", f"x {url}"], "input_type": kind}
        r = client.post("/api/v1/predict/batch", json=body, headers=auth_headers)
        assert r.status_code == 200
