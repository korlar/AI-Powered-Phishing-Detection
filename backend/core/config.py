"""Centralized configuration for the phishing detection system.

All thresholds, model paths, and tunable parameters are defined here so they
can be imported from a single location across the backend and pipeline modules.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

# --- Model Paths ---
EMAIL_MODEL_PATH: str = os.environ.get("EMAIL_MODEL_PATH", "models/email-roberta-v2")
# v3 URL model (rebuilt, shape- and length-matched URL corpus; paper Section 10). Set
# URL_MODEL_PATH=models/url-roberta-v2 to serve the previous model.
URL_MODEL_PATH: str = os.environ.get("URL_MODEL_PATH", "models/url-roberta-v3")
# String fed to the URL model. "canonical": canonical_model_input() (no scheme, www. or trailing
# slash), identical to the v2 and v3 training data. "raw": the normalize_url() output (scheme added),
# as the v1 models were served. Must match the model in URL_MODEL_PATH (v1 models -> "raw").
URL_MODEL_INPUT: str = os.environ.get("URL_MODEL_INPUT", "canonical")
if URL_MODEL_INPUT not in {"raw", "canonical"}:
    raise ValueError(f"URL_MODEL_INPUT must be 'raw' or 'canonical', got {URL_MODEL_INPUT!r}")

# --- Classification Thresholds ---
# These thresholds control when the system flags content as phishing or spam.
# The aggregator uses URL_PHISHING_OVERRIDE_THRESHOLD to decide when a URL
# result is confident enough to override the email model's verdict.
EMAIL_THRESHOLD: float = float(os.environ.get("EMAIL_THRESHOLD", "0.7"))
URL_THRESHOLD: float = float(os.environ.get("URL_THRESHOLD", "0.85"))
URL_PHISHING_OVERRIDE_THRESHOLD: float = float(
    os.environ.get("URL_PHISHING_OVERRIDE_THRESHOLD", "0.80")
)
# Whether a high-confidence phishing URL overrides the email model's label. Off by default:
# on the v2 email test set the override at 0.80 caught 7 more phishing emails but labelled
# 6,504 more legitimate/spam emails as Phishing (paper_workspace/v2_results.json, "override").
# When off, URL scores are still reported in the verdict message as advisory evidence.
URL_OVERRIDE_ENABLED: bool = os.environ.get("URL_OVERRIDE_ENABLED", "false").lower() in {
    "1",
    "true",
    "yes",
}

# --- Inference ---
MAX_BATCH_SIZE: int = int(os.environ.get("MAX_BATCH_SIZE", "32"))

# --- Security ---
JWT_SECRET: str = os.environ.get("JWT_SECRET", "")
JWT_ALGORITHM: str = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.environ.get("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

# --- CORS ---
ALLOWED_ORIGINS: list[str] = os.environ.get("ALLOWED_ORIGINS", "http://localhost:8501").split(",")

# --- Enterprise Allowlist ---
KNOWN_SAFE_DOMAINS: set[str] = {
    "fastapi.tiangolo.com",
    "google.com",
    "github.com",
    "microsoft.com",
    "apple.com",
    "linkedin.com",
    "amazon.com",
    "youtube.com",
    "cloudflare.com",
}
