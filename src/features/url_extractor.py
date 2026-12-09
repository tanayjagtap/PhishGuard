"""Phase 3: Offline URL Validation, Normalization, and Feature Extraction.

Security & ML Design Principles:
- 100% offline execution: uses Python's urllib.parse, ipaddress, re, and
  tldextract with suffix_list_urls=() and cache_dir=None (bundled PSL snapshot,
  zero HTTP requests, zero DNS lookups).
- Deterministic feature schema: FEATURE_NAMES defines the exact feature order
  used during both model training (Phase 4) and live prediction (Phase 6).
- Safe handling of malformed or adversarial URLs: rejects non-HTTP(S) schemes,
  oversized inputs, control characters, and malformed host/port syntax cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import re
from typing import Iterable
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import tldextract


MAX_URL_LENGTH_DEFAULT = 2048

# Bundle-only TLD extractor: completely offline, no network calls, no cache writes.
_OFFLINE_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

# Well-known public URL shortener domains (registered domain = domain.suffix).
URL_SHORTENER_DOMAINS = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "cutt.ly",
        "rebrand.ly",
        "shorturl.at",
        "rb.gy",
        "tiny.cc",
        "soo.gd",
        "bl.ink",
        "lnkd.in",
        "youtu.be",
        "v.gd",
        "short.io",
        "clck.ru",
        "s.id",
        "t.ly",
        "x.co",
        "adf.ly",
    }
)

# High-risk phishing keywords commonly abused in deceptive URLs.
SUSPICIOUS_KEYWORDS = (
    "login",
    "signin",
    "sign-in",
    "verify",
    "account",
    "update",
    "secure",
    "security",
    "password",
    "passwd",
    "banking",
    "bank",
    "confirm",
    "wallet",
    "paypal",
    "suspend",
    "unlock",
    "credential",
    "webscr",
    "recover",
    "billing",
    "invoice",
)

_PERCENT_ENCODING_RE = re.compile(r"%[0-9a-fA-F]{2}")
_SUSPICIOUS_ENCODINGS_RE = re.compile(r"%(?:00|25|2e|2f|40|5c)", re.IGNORECASE)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_DOMAIN_LABEL_RE = re.compile(r"^[a-zA-Z0-9-]{1,63}$")

# Exact ordered list of model input features.
FEATURE_NAMES: tuple[str, ...] = (
    "url_length",
    "domain_length",
    "num_dots",
    "num_subdomains",
    "num_hyphens",
    "num_underscores",
    "num_special_chars",
    "num_digits",
    "has_ip_address",
    "has_at_symbol",
    "has_suspicious_encoding",
    "has_unusual_port",
    "is_url_shortener",
    "is_https",
    "num_path_segments",
    "query_param_count",
    "has_suspicious_words",
    "suspicious_word_count",
    "digit_ratio",
    "special_char_ratio",
    "path_length",
    "query_length",
    "domain_digit_ratio",
    "has_punycode",
)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "url_length": "Total character length of the normalized URL string.",
    "domain_length": "Character length of the hostname (excluding port and credentials).",
    "num_dots": "Total count of '.' characters in the URL.",
    "num_subdomains": "Count of subdomain labels before the registered domain (via tldextract).",
    "num_hyphens": "Total count of '-' characters in the URL.",
    "num_underscores": "Total count of '_' characters in the URL.",
    "num_special_chars": "Total count of non-alphanumeric characters in the URL.",
    "num_digits": "Total count of numeric digit characters (0-9) in the URL.",
    "has_ip_address": "1 if hostname is a literal IPv4 or IPv6 address instead of a domain name, else 0.",
    "has_at_symbol": "1 if '@' appears in the URL (credential/host-masking technique), else 0.",
    "has_suspicious_encoding": "1 if URL uses obfuscated percent-encoding (e.g., %40, %2e, %25, %00, >=3 encoded bytes, or encoding in hostname), else 0.",
    "has_unusual_port": "1 if an explicit port other than 80 or 443 is present, else 0.",
    "is_url_shortener": "1 if registered domain matches a known URL shortening service, else 0.",
    "is_https": "1 if scheme is 'https', else 0 (treated as a weak signal, not proof of safety).",
    "num_path_segments": "Count of non-empty '/' segments in the URL path.",
    "query_param_count": "Number of key-value parameters parsed from the query string.",
    "has_suspicious_words": "1 if any phishing-associated keyword (login, verify, secure, etc.) appears in the URL, else 0.",
    "suspicious_word_count": "Total distinct suspicious keywords matched in the URL.",
    "digit_ratio": "Ratio of numeric digits to total URL length (num_digits / url_length).",
    "special_char_ratio": "Ratio of non-alphanumeric characters to total URL length.",
    "path_length": "Character length of the URL path component.",
    "query_length": "Character length of the URL query string component.",
    "domain_digit_ratio": "Ratio of numeric digits inside the hostname to domain_length.",
    "has_punycode": "1 if hostname contains 'xn--' (IDN homograph encoding indicator), else 0.",
}


@dataclass(frozen=True)
class URLValidationResult:
    """Result of validating and normalizing an untrusted user-submitted URL."""

    is_valid: bool
    normalized_url: str
    error_message: str | None = None


def _strip_brackets(host: str) -> str:
    if host.startswith("[") and host.endswith("]"):
        return host[1:-1]
    return host


def _is_ip_hostname(host: str) -> bool:
    """Return True if host is a valid IPv4 or IPv6 address (or integer IP)."""
    if not host:
        return False
    candidate = _strip_brackets(host)
    try:
        ipaddress.ip_address(candidate)
        return True
    except ValueError:
        pass
    # Also detect decimal-encoded IPv4 hosts like http://3232235777/
    if candidate.isdigit():
        try:
            val = int(candidate)
            if 0 <= val <= 0xFFFFFFFF:
                return True
        except ValueError:
            pass
    return False


def _extract_host_and_port(netloc: str) -> tuple[str, int | None, bool]:
    """Safely extract hostname and port from netloc without crashing on malformed ports."""
    if not netloc:
        return "", None, False

    # Strip userinfo (user:pass@host) if present
    host_port = netloc.rsplit("@", 1)[-1]

    # IPv6 literal in brackets
    if host_port.startswith("["):
        closing = host_port.find("]")
        if closing == -1:
            return "", None, False
        host = host_port[: closing + 1]
        remainder = host_port[closing + 1 :]
        if remainder.startswith(":"):
            port_str = remainder[1:]
            if not port_str.isdigit():
                return "", None, False
            port = int(port_str)
            if not (1 <= port <= 65535):
                return "", None, False
            return host.lower(), port, True
        if remainder:
            return "", None, False
        return host.lower(), None, True

    if ":" in host_port:
        parts = host_port.split(":")
        if len(parts) != 2:
            return "", None, False
        host, port_str = parts
        if not port_str.isdigit():
            return "", None, False
        port = int(port_str)
        if not (1 <= port <= 65535):
            return "", None, False
        return host.lower(), port, True

    return host_port.lower(), None, True


def validate_and_normalize_url(
    raw_url: object,
    max_length: int = MAX_URL_LENGTH_DEFAULT,
) -> URLValidationResult:
    """Validate untrusted URL input and return a normalized HTTP(S) URL.

    Rejects empty input, non-strings, oversized URLs, control characters,
    internal whitespace, dangerous schemes (e.g., javascript:, file:, data:),
    and malformed host/port combinations.
    """
    if not isinstance(raw_url, str):
        return URLValidationResult(False, "", "URL must be a text string.")

    cleaned = raw_url.strip()
    if not cleaned:
        return URLValidationResult(False, "", "Please enter a URL to scan.")

    if len(cleaned) > max_length:
        return URLValidationResult(
            False,
            "",
            f"URL exceeds maximum allowed length of {max_length} characters.",
        )

    if _CONTROL_CHAR_RE.search(cleaned) or any(ch.isspace() for ch in cleaned):
        return URLValidationResult(
            False,
            "",
            "URL contains invalid whitespace or control characters.",
        )

    # Prepend http:// only if the user omitted a scheme (e.g., "example.com/login").
    # Do not overwrite explicit non-HTTP schemes like javascript: or ftp:.
    if "://" in cleaned:
        candidate = cleaned
    elif ":" in cleaned.split("/", 1)[0] and not cleaned.split("/", 1)[0].split(":", 1)[1].isdigit():
        # Looks like a scheme without '://', such as 'javascript:alert(1)' or 'data:text/html,...'
        candidate = cleaned
    else:
        candidate = f"http://{cleaned}"

    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return URLValidationResult(False, "", "Malformed URL syntax.")

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return URLValidationResult(
            False,
            "",
            "Only http:// and https:// URLs are supported.",
        )

    host, _port, host_ok = _extract_host_and_port(parsed.netloc)
    if not host_ok or not host:
        return URLValidationResult(False, "", "URL must contain a valid hostname or IP address.")

    if not _is_ip_hostname(host):
        # Basic domain sanity check: at least one dot (or localhost) and valid labels
        if "." not in host and host != "localhost":
            return URLValidationResult(False, "", "Hostname must include a valid domain suffix.")
        labels = host.split(".")
        if any(not label or not _DOMAIN_LABEL_RE.match(label) for label in labels):
            return URLValidationResult(False, "", "Hostname contains invalid characters or empty labels.")

    # Normalize scheme and netloc to lowercase while preserving path/query casing.
    # Strip redundant bare root slash ('/') so 'https://example.com/' matches 'https://example.com'.
    normalized_path = "" if parsed.path == "/" else parsed.path
    normalized = f"{scheme}://{parsed.netloc.lower()}{normalized_path}"
    if parsed.query:
        normalized += f"?{parsed.query}"
    if parsed.fragment:
        normalized += f"#{parsed.fragment}"

    return URLValidationResult(True, normalized, None)


def extract_url_features(url: str, validate: bool = False) -> dict[str, float | int]:
    """Extract the deterministic URL-only feature dictionary for a single URL.

    When validate=True, runs validate_and_normalize_url first and raises ValueError
    if invalid. During bulk dataset extraction (validate=False), parses safely
    with fallbacks so clean dataset pipelines never crash on edge-case URLs.
    """
    target_url = url.strip() if isinstance(url, str) else ""
    if validate:
        validation = validate_and_normalize_url(target_url)
        if not validation.is_valid:
            raise ValueError(validation.error_message or "Invalid URL")
        target_url = validation.normalized_url
    elif "://" not in target_url:
        target_url = f"http://{target_url}"

    try:
        parsed = urlsplit(target_url)
    except ValueError:
        parsed = urlsplit("http://invalid.local")

    scheme = parsed.scheme.lower()
    netloc = parsed.netloc
    host, port, host_ok = _extract_host_and_port(netloc)
    if not host_ok:
        host = netloc.rsplit("@", 1)[-1].split(":", 1)[0].lower()
        port = None

    url_length = len(target_url)
    domain_length = len(host)

    has_ip = 1 if _is_ip_hostname(host) else 0

    if has_ip or not host:
        num_subdomains = 0
        registered_domain = ""
    else:
        ext = _OFFLINE_TLD_EXTRACTOR(host)
        subdomain_str = ext.subdomain.strip(".")
        num_subdomains = len([part for part in subdomain_str.split(".") if part]) if subdomain_str else 0
        registered_domain = f"{ext.domain}.{ext.suffix}".lower() if ext.domain and ext.suffix else host

    num_dots = target_url.count(".")
    num_hyphens = target_url.count("-")
    num_underscores = target_url.count("_")
    num_digits = sum(1 for ch in target_url if ch.isdigit())
    num_special_chars = sum(1 for ch in target_url if not ch.isalnum())

    has_at_symbol = 1 if "@" in target_url else 0

    encoded_matches = _PERCENT_ENCODING_RE.findall(target_url)
    has_suspicious_encoding = 1 if (
        bool(_PERCENT_ENCODING_RE.search(netloc))
        or bool(_SUSPICIOUS_ENCODINGS_RE.search(target_url))
        or len(encoded_matches) >= 3
    ) else 0

    has_unusual_port = 1 if (port is not None and port not in {80, 443}) else 0
    is_url_shortener = 1 if registered_domain in URL_SHORTENER_DOMAINS else 0
    is_https = 1 if scheme == "https" else 0

    path_segments = [seg for seg in parsed.path.split("/") if seg]
    num_path_segments = len(path_segments)
    query_param_count = len(parse_qs(parsed.query, keep_blank_values=True)) if parsed.query else 0

    lower_url = target_url.lower()
    matched_words = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_url)
    has_suspicious_words = 1 if matched_words > 0 else 0

    digit_ratio = round(num_digits / url_length, 6) if url_length > 0 else 0.0
    special_char_ratio = round(num_special_chars / url_length, 6) if url_length > 0 else 0.0

    path_length = len(parsed.path)
    query_length = len(parsed.query)

    domain_digits = sum(1 for ch in host if ch.isdigit())
    domain_digit_ratio = round(domain_digits / domain_length, 6) if domain_length > 0 else 0.0
    has_punycode = 1 if "xn--" in host else 0

    features: dict[str, float | int] = {
        "url_length": url_length,
        "domain_length": domain_length,
        "num_dots": num_dots,
        "num_subdomains": num_subdomains,
        "num_hyphens": num_hyphens,
        "num_underscores": num_underscores,
        "num_special_chars": num_special_chars,
        "num_digits": num_digits,
        "has_ip_address": has_ip,
        "has_at_symbol": has_at_symbol,
        "has_suspicious_encoding": has_suspicious_encoding,
        "has_unusual_port": has_unusual_port,
        "is_url_shortener": is_url_shortener,
        "is_https": is_https,
        "num_path_segments": num_path_segments,
        "query_param_count": query_param_count,
        "has_suspicious_words": has_suspicious_words,
        "suspicious_word_count": matched_words,
        "digit_ratio": digit_ratio,
        "special_char_ratio": special_char_ratio,
        "path_length": path_length,
        "query_length": query_length,
        "domain_digit_ratio": domain_digit_ratio,
        "has_punycode": has_punycode,
    }
    return features


def extract_features_batch(urls: Iterable[str]) -> pd.DataFrame:
    """Extract a DataFrame of features in exact FEATURE_NAMES column order."""
    rows = [extract_url_features(url, validate=False) for url in urls]
    return pd.DataFrame(rows, columns=list(FEATURE_NAMES))
