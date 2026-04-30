import re
from urllib.parse import urlparse

import numpy as np
import pandas as pd


URL_RE = re.compile(r"(https?://[^\s\"'<>]+|www\.[^\s\"'<>]+)", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
SUSPICIOUS_KEYWORDS = (
    "verify",
    "urgent",
    "account",
    "suspend",
    "login",
    "password",
    "security alert",
    "click here",
    "reset",
    "limited time",
)
OBFUSCATION_MARKERS = ("0x", "%", "@@", "///", "bit.ly", "tinyurl", "goo.gl")


def _extract_sender_domain(text: str) -> str:
    # Basic sender heuristic for patterns like "From: name@domain.com"
    sender_match = re.search(
        r"from\s*:\s*[^<\n\r]*<?([A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,}))>?",
        text,
        flags=re.IGNORECASE,
    )
    if sender_match:
        return sender_match.group(2).lower()
    return ""


def _extract_url_domains(text: str) -> list[str]:
    domains = []
    for raw_url in URL_RE.findall(text):
        candidate = raw_url if raw_url.startswith("http") else f"http://{raw_url}"
        parsed = urlparse(candidate)
        if parsed.netloc:
            domains.append(parsed.netloc.lower().replace("www.", ""))
    return domains


def _count_keyword_hits(text_lower: str) -> int:
    return sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in text_lower)


def _count_obfuscation_hits(text_lower: str) -> int:
    return sum(text_lower.count(marker) for marker in OBFUSCATION_MARKERS)


def extract_metadata_vector(text: str) -> list[float]:
    clean_text = str(text or "")
    text_lower = clean_text.lower()

    urls = URL_RE.findall(clean_text)
    url_domains = _extract_url_domains(clean_text)
    sender_domain = _extract_sender_domain(clean_text)
    domain_mismatch = 1.0 if sender_domain and any(d != sender_domain for d in url_domains) else 0.0

    html_tag_count = len(HTML_TAG_RE.findall(clean_text))
    has_form_tag = 1.0 if "<form" in text_lower else 0.0
    has_url = 1.0 if len(urls) > 0 else 0.0
    suspicious_keyword_count = _count_keyword_hits(text_lower)
    obfuscation_count = _count_obfuscation_hits(text_lower)

    return [
        float(len(urls)),
        has_url,
        domain_mismatch,
        float(html_tag_count),
        has_form_tag,
        float(suspicious_keyword_count),
        float(obfuscation_count),
    ]


def feature_names() -> list[str]:
    return [
        "url_count",
        "has_url",
        "sender_url_domain_mismatch",
        "html_tag_count",
        "has_form_tag",
        "suspicious_keyword_count",
        "obfuscation_marker_count",
    ]


def add_metadata_features(df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
    if text_column not in df.columns:
        raise ValueError(f"Missing text column '{text_column}'.")
    out = df.copy()
    vectors = out[text_column].astype(str).map(extract_metadata_vector).tolist()
    feat_df = pd.DataFrame(vectors, columns=feature_names(), index=out.index)
    out = pd.concat([out, feat_df], axis=1)
    return out


def to_metadata_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[feature_names()].astype(np.float32).to_numpy()
