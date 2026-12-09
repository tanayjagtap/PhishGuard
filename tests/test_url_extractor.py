"""Unit tests for offline URL validation, normalization, and feature extraction."""

import pytest

from src.features.url_extractor import (
    FEATURE_NAMES,
    MODEL_FEATURE_NAMES,
    extract_url_features,
    validate_and_normalize_url,
)


def test_legitimate_normal_url_and_trailing_slash_normalization():
    res = validate_and_normalize_url("https://www.google.com/")
    assert res.is_valid is True
    assert res.normalized_url == "https://www.google.com"

    feats = extract_url_features("https://www.wikipedia.org", validate=True)
    assert set(FEATURE_NAMES).issubset(feats.keys())
    assert set(MODEL_FEATURE_NAMES).issubset(feats.keys())
    assert feats["is_https"] == 1
    assert feats["has_ip_address"] == 0
    assert feats["has_at_symbol"] == 0
    assert feats["excess_subdomains"] == 0


def test_www_canonicalization_parity():
    f_bare = extract_url_features("https://amazon.in", validate=True)
    f_www = extract_url_features("https://www.amazon.in", validate=True)
    for name in MODEL_FEATURE_NAMES:
        assert f_bare[name] == f_www[name]


def test_suspicious_long_url():
    long_url = (
        "http://secure-login.verify-account.example.com/"
        "auth/update/password/confirm?session=1234567890abcdef&redirect=bank"
    )
    feats = extract_url_features(long_url, validate=True)
    assert feats["url_length"] > 75
    assert feats["has_suspicious_words"] == 1
    assert feats["suspicious_word_count"] >= 4
    assert feats["query_param_count"] == 2
    assert feats["num_path_segments"] == 4


def test_url_with_ip_address_and_unusual_port():
    ip_url = "http://192.168.1.10:8080/login?verify=1"
    feats = extract_url_features(ip_url, validate=True)
    assert feats["has_ip_address"] == 1
    assert feats["has_unusual_port"] == 1
    assert feats["is_https"] == 0
    assert feats["has_suspicious_words"] == 1


def test_url_with_at_symbol():
    at_url = "https://trusted.com@evil-phish.example.org/login"
    feats = extract_url_features(at_url, validate=True)
    assert feats["has_at_symbol"] == 1
    assert feats["domain_length"] == len("evil-phish.example.org")


def test_url_with_multiple_subdomains():
    sub_url = "https://portal.login.security.verify.example.com/account"
    feats = extract_url_features(sub_url, validate=True)
    assert feats["num_subdomains"] == 4
    assert feats["num_dots"] >= 5


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        None,
        12345,
        "javascript:alert(1)",
        "file:///etc/passwd",
        "data:text/html,<script>alert(1)</script>",
        "http://[::1",
        "http://example.com:99999/login",
        "http://example.com:abc/login",
        "http://..invalid..com",
        "https://example.com/has space",
        "https://example.com/\nnewline",
    ],
)
def test_invalid_malformed_and_empty_inputs(bad_url):
    res = validate_and_normalize_url(bad_url)
    assert res.is_valid is False
    assert res.error_message

    with pytest.raises(ValueError):
        extract_url_features(bad_url, validate=True)


def test_oversized_url_rejected():
    oversized = "https://example.com/" + ("a" * 2100)
    res = validate_and_normalize_url(oversized, max_length=2048)
    assert res.is_valid is False
    assert "maximum" in (res.error_message or "").lower()
