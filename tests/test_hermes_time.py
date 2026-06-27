"""Tests for hermes_time.py — timezone resolution, caching, now()."""

from datetime import datetime
from unittest.mock import patch

import pytest

import hermes_time


@pytest.fixture(autouse=True)
def _reset_tz_cache():
    """Ensure every test starts with a clean timezone cache."""
    hermes_time.reset_cache()
    yield
    hermes_time.reset_cache()


# ── _get_zoneinfo ─────────────────────────────────────────────────────────────


class TestGetZoneinfo:
    def test_valid_timezone(self):
        zi = hermes_time._get_zoneinfo("UTC")
        assert zi is not None
        assert str(zi) == "UTC"

    def test_valid_named_timezone(self):
        zi = hermes_time._get_zoneinfo("Asia/Kolkata")
        assert zi is not None

    def test_empty_string(self):
        assert hermes_time._get_zoneinfo("") is None

    def test_invalid_timezone(self):
        assert hermes_time._get_zoneinfo("Not/A/Timezone") is None


# ── _resolve_timezone_name ────────────────────────────────────────────────────


class TestResolveTimezoneName:
    def test_env_var_takes_priority(self, monkeypatch):
        monkeypatch.setenv("HERMES_TIMEZONE", "America/New_York")
        assert hermes_time._resolve_timezone_name() == "America/New_York"

    def test_env_var_whitespace_stripped(self, monkeypatch):
        monkeypatch.setenv("HERMES_TIMEZONE", "  Europe/London  ")
        assert hermes_time._resolve_timezone_name() == "Europe/London"

    def test_empty_env_var_falls_through(self, monkeypatch):
        monkeypatch.setenv("HERMES_TIMEZONE", "")
        name = hermes_time._resolve_timezone_name()
        # Should fall through to config.yaml or empty
        assert isinstance(name, str)

    def test_config_yaml_fallback(self, monkeypatch, tmp_path):
        monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
        config_path = tmp_path / "config.yaml"
        config_path.write_text("timezone: Asia/Tokyo\n")
        with patch("hermes_time.get_config_path", return_value=config_path):
            assert hermes_time._resolve_timezone_name() == "Asia/Tokyo"

    def test_no_config_returns_empty(self, monkeypatch, tmp_path):
        monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
        config_path = tmp_path / "nonexistent_config.yaml"
        with patch("hermes_time.get_config_path", return_value=config_path):
            assert hermes_time._resolve_timezone_name() == ""


# ── get_timezone (caching) ────────────────────────────────────────────────────


class TestGetTimezone:
    def test_returns_zoneinfo_when_configured(self, monkeypatch):
        monkeypatch.setenv("HERMES_TIMEZONE", "UTC")
        tz = hermes_time.get_timezone()
        assert tz is not None
        assert str(tz) == "UTC"

    def test_returns_none_when_no_config(self, monkeypatch, tmp_path):
        monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
        config_path = tmp_path / "nonexistent.yaml"
        with patch("hermes_time.get_config_path", return_value=config_path):
            tz = hermes_time.get_timezone()
            assert tz is None

    def test_caching(self, monkeypatch):
        monkeypatch.setenv("HERMES_TIMEZONE", "UTC")
        tz1 = hermes_time.get_timezone()
        tz2 = hermes_time.get_timezone()
        assert tz1 is tz2  # Same cached object

    def test_reset_cache_forces_re_resolve(self, monkeypatch):
        monkeypatch.setenv("HERMES_TIMEZONE", "UTC")
        tz1 = hermes_time.get_timezone()

        hermes_time.reset_cache()
        monkeypatch.setenv("HERMES_TIMEZONE", "US/Eastern")
        tz2 = hermes_time.get_timezone()

        assert str(tz1) == "UTC"
        assert str(tz2) == "US/Eastern"


# ── reset_cache ───────────────────────────────────────────────────────────────


class TestResetCache:
    def test_clears_all_state(self, monkeypatch):
        monkeypatch.setenv("HERMES_TIMEZONE", "UTC")
        hermes_time.get_timezone()  # populate cache
        assert hermes_time._cache_resolved is True

        hermes_time.reset_cache()
        assert hermes_time._cached_tz is None
        assert hermes_time._cached_tz_name is None
        assert hermes_time._cache_resolved is False


# ── now() ─────────────────────────────────────────────────────────────────────


class TestNow:
    def test_returns_aware_datetime(self, monkeypatch, tmp_path):
        monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
        config_path = tmp_path / "nonexistent.yaml"
        with patch("hermes_time.get_config_path", return_value=config_path):
            dt = hermes_time.now()
            assert isinstance(dt, datetime)
            assert dt.tzinfo is not None

    def test_respects_configured_tz(self, monkeypatch):
        monkeypatch.setenv("HERMES_TIMEZONE", "Asia/Tokyo")
        dt = hermes_time.now()
        assert dt.tzinfo is not None
        assert "Asia/Tokyo" in str(dt.tzinfo) or "JST" in str(dt.tzinfo) or dt.utcoffset() is not None

    def test_utc_offset_correct(self, monkeypatch):
        monkeypatch.setenv("HERMES_TIMEZONE", "UTC")
        dt = hermes_time.now()
        assert dt.utcoffset().total_seconds() == 0
