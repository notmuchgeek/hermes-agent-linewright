"""Tests for utils.py — atomic writes, env helpers, proxy/URL utils, model detection."""

import json
import os
import stat
from pathlib import Path

import pytest
import yaml

from utils import (
    TRUTHY_STRINGS,
    _preserve_file_mode,
    _restore_file_mode,
    atomic_json_write,
    atomic_replace,
    atomic_roundtrip_yaml_update,
    atomic_yaml_write,
    base_url_host_matches,
    base_url_hostname,
    env_bool,
    env_float,
    env_int,
    env_var_enabled,
    is_truthy_value,
    model_forces_max_completion_tokens,
    normalize_proxy_env_vars,
    normalize_proxy_url,
    safe_json_loads,
)


# ── is_truthy_value / env_var_enabled ─────────────────────────────────────────


class TestIsTruthyValue:
    def test_none_returns_default(self):
        assert is_truthy_value(None) is False
        assert is_truthy_value(None, default=True) is True

    def test_bool_passthrough(self):
        assert is_truthy_value(True) is True
        assert is_truthy_value(False) is False

    @pytest.mark.parametrize("val", ["1", "true", "yes", "on", "TRUE", " Yes ", " ON "])
    def test_truthy_strings(self, val):
        assert is_truthy_value(val) is True

    @pytest.mark.parametrize("val", ["0", "false", "no", "off", "", "  ", "maybe"])
    def test_falsy_strings(self, val):
        assert is_truthy_value(val) is False

    def test_int_values(self):
        assert is_truthy_value(1) is True
        assert is_truthy_value(0) is False

    def test_truthy_strings_frozenset(self):
        assert isinstance(TRUTHY_STRINGS, frozenset)
        assert "1" in TRUTHY_STRINGS


class TestEnvVarEnabled:
    def test_truthy_env_var(self, monkeypatch):
        monkeypatch.setenv("TEST_FLAG", "true")
        assert env_var_enabled("TEST_FLAG") is True

    def test_missing_env_var(self, monkeypatch):
        monkeypatch.delenv("TEST_FLAG", raising=False)
        assert env_var_enabled("TEST_FLAG") is False

    def test_falsy_env_var(self, monkeypatch):
        monkeypatch.setenv("TEST_FLAG", "no")
        assert env_var_enabled("TEST_FLAG") is False


# ── File mode preservation ────────────────────────────────────────────────────


class TestPreserveFileMode:
    def test_existing_file(self, tmp_path):
        f = tmp_path / "hello.txt"
        f.write_text("x")
        os.chmod(f, 0o644)
        mode = _preserve_file_mode(f)
        assert mode == 0o644

    def test_nonexistent_file(self, tmp_path):
        f = tmp_path / "missing.txt"
        assert _preserve_file_mode(f) is None


class TestRestoreFileMode:
    def test_restores_mode(self, tmp_path):
        f = tmp_path / "hello.txt"
        f.write_text("x")
        os.chmod(f, 0o600)
        _restore_file_mode(f, 0o755)
        assert stat.S_IMODE(f.stat().st_mode) == 0o755

    def test_none_mode_is_noop(self, tmp_path):
        f = tmp_path / "hello.txt"
        f.write_text("x")
        os.chmod(f, 0o644)
        _restore_file_mode(f, None)
        assert stat.S_IMODE(f.stat().st_mode) == 0o644


# ── atomic_replace ────────────────────────────────────────────────────────────


class TestAtomicReplace:
    def test_basic_replace(self, tmp_path):
        src = tmp_path / "src.txt"
        dst = tmp_path / "dst.txt"
        src.write_text("new")
        dst.write_text("old")
        real = atomic_replace(src, dst)
        assert Path(real).read_text() == "new"
        assert not src.exists()

    def test_symlink_preserved(self, tmp_path):
        real_file = tmp_path / "real.txt"
        real_file.write_text("original")
        link = tmp_path / "link.txt"
        link.symlink_to(real_file)

        src = tmp_path / "src.txt"
        src.write_text("updated")

        atomic_replace(src, link)
        assert link.is_symlink()
        assert real_file.read_text() == "updated"

    def test_replace_nonexistent_target(self, tmp_path):
        src = tmp_path / "src.txt"
        dst = tmp_path / "new_dst.txt"
        src.write_text("data")
        real = atomic_replace(src, dst)
        assert Path(real).read_text() == "data"


# ── atomic_json_write ─────────────────────────────────────────────────────────


class TestAtomicJsonWrite:
    def test_writes_valid_json(self, tmp_path):
        target = tmp_path / "data.json"
        data = {"key": "value", "num": 42}
        atomic_json_write(target, data)
        loaded = json.loads(target.read_text())
        assert loaded == data

    def test_creates_parent_dirs(self, tmp_path):
        target = tmp_path / "sub" / "dir" / "data.json"
        atomic_json_write(target, [1, 2, 3])
        assert target.exists()
        assert json.loads(target.read_text()) == [1, 2, 3]

    def test_preserves_permissions(self, tmp_path):
        target = tmp_path / "data.json"
        target.write_text("{}")
        os.chmod(target, 0o644)
        atomic_json_write(target, {"a": 1})
        assert stat.S_IMODE(target.stat().st_mode) == 0o644

    def test_explicit_mode(self, tmp_path):
        target = tmp_path / "secret.json"
        atomic_json_write(target, {"key": "secret"}, mode=0o600)
        assert stat.S_IMODE(target.stat().st_mode) == 0o600

    def test_unicode_content(self, tmp_path):
        target = tmp_path / "i18n.json"
        data = {"greeting": "你好世界", "emoji": "🎉"}
        atomic_json_write(target, data)
        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded == data

    def test_custom_indent(self, tmp_path):
        target = tmp_path / "data.json"
        atomic_json_write(target, {"a": 1}, indent=4)
        content = target.read_text()
        assert "    " in content

    def test_dump_kwargs_forwarded(self, tmp_path):
        target = tmp_path / "data.json"
        from datetime import date
        atomic_json_write(target, {"d": date(2025, 1, 1)}, default=str)
        loaded = json.loads(target.read_text())
        assert loaded["d"] == "2025-01-01"


# ── atomic_yaml_write ─────────────────────────────────────────────────────────


class TestAtomicYamlWrite:
    def test_writes_valid_yaml(self, tmp_path):
        target = tmp_path / "config.yaml"
        data = {"key": "value", "items": [1, 2, 3]}
        atomic_yaml_write(target, data)
        loaded = yaml.safe_load(target.read_text())
        assert loaded == data

    def test_creates_parent_dirs(self, tmp_path):
        target = tmp_path / "nested" / "config.yaml"
        atomic_yaml_write(target, {"a": 1})
        assert target.exists()

    def test_preserves_permissions(self, tmp_path):
        target = tmp_path / "config.yaml"
        target.write_text("old: true\n")
        os.chmod(target, 0o644)
        atomic_yaml_write(target, {"new": True})
        assert stat.S_IMODE(target.stat().st_mode) == 0o644

    def test_extra_content_appended(self, tmp_path):
        target = tmp_path / "config.yaml"
        atomic_yaml_write(target, {"key": "val"}, extra_content="\n# Extra comment\n")
        content = target.read_text()
        assert "# Extra comment" in content
        assert "key: val" in content


# ── atomic_roundtrip_yaml_update ──────────────────────────────────────────────


class TestAtomicRoundtripYamlUpdate:
    def test_creates_new_file(self, tmp_path):
        target = tmp_path / "config.yaml"
        atomic_roundtrip_yaml_update(target, "a.b.c", 42)
        loaded = yaml.safe_load(target.read_text())
        assert loaded["a"]["b"]["c"] == 42

    def test_updates_existing_key(self, tmp_path):
        target = tmp_path / "config.yaml"
        target.write_text("model:\n  name: gpt-4\n  temp: 0.7\n")
        atomic_roundtrip_yaml_update(target, "model.temp", 0.9)
        loaded = yaml.safe_load(target.read_text())
        assert loaded["model"]["temp"] == 0.9
        assert loaded["model"]["name"] == "gpt-4"

    def test_preserves_comments(self, tmp_path):
        target = tmp_path / "config.yaml"
        target.write_text("# My config\nkey: old_value\n")
        atomic_roundtrip_yaml_update(target, "key", "new_value")
        content = target.read_text()
        assert "# My config" in content
        assert "new_value" in content

    def test_creates_nested_path(self, tmp_path):
        target = tmp_path / "config.yaml"
        target.write_text("existing: true\n")
        atomic_roundtrip_yaml_update(target, "deep.nested.key", "value")
        loaded = yaml.safe_load(target.read_text())
        assert loaded["deep"]["nested"]["key"] == "value"
        assert loaded["existing"] is True


# ── safe_json_loads ───────────────────────────────────────────────────────────


class TestSafeJsonLoads:
    def test_valid_json(self):
        assert safe_json_loads('{"a": 1}') == {"a": 1}

    def test_invalid_json_returns_default(self):
        assert safe_json_loads("not json") is None

    def test_custom_default(self):
        assert safe_json_loads("bad", default={}) == {}

    def test_none_input(self):
        assert safe_json_loads(None) is None

    def test_empty_string(self):
        assert safe_json_loads("") is None

    def test_array(self):
        assert safe_json_loads("[1, 2, 3]") == [1, 2, 3]


# ── env_int / env_float / env_bool ───────────────────────────────────────────


class TestEnvInt:
    def test_valid_int(self, monkeypatch):
        monkeypatch.setenv("MY_INT", "42")
        assert env_int("MY_INT") == 42

    def test_empty_returns_default(self, monkeypatch):
        monkeypatch.delenv("MY_INT", raising=False)
        assert env_int("MY_INT", 10) == 10

    def test_invalid_returns_default(self, monkeypatch):
        monkeypatch.setenv("MY_INT", "abc")
        assert env_int("MY_INT", 5) == 5

    def test_whitespace_stripped(self, monkeypatch):
        monkeypatch.setenv("MY_INT", "  7  ")
        assert env_int("MY_INT") == 7


class TestEnvFloat:
    def test_valid_float(self, monkeypatch):
        monkeypatch.setenv("MY_FLOAT", "3.14")
        assert env_float("MY_FLOAT") == 3.14

    def test_empty_returns_default(self, monkeypatch):
        monkeypatch.delenv("MY_FLOAT", raising=False)
        assert env_float("MY_FLOAT", 1.5) == 1.5

    def test_invalid_returns_default(self, monkeypatch):
        monkeypatch.setenv("MY_FLOAT", "nope")
        assert env_float("MY_FLOAT", 2.0) == 2.0


class TestEnvBool:
    def test_truthy(self, monkeypatch):
        monkeypatch.setenv("MY_BOOL", "yes")
        assert env_bool("MY_BOOL") is True

    def test_falsy(self, monkeypatch):
        monkeypatch.setenv("MY_BOOL", "no")
        assert env_bool("MY_BOOL") is False

    def test_missing_default_false(self, monkeypatch):
        monkeypatch.delenv("MY_BOOL", raising=False)
        assert env_bool("MY_BOOL") is False

    def test_missing_default_ignored(self, monkeypatch):
        # env_bool delegates to is_truthy_value(os.getenv(key, ""), default=default)
        # but os.getenv returns "" (not None), so is_truthy_value sees a
        # non-None value and "" is not in TRUTHY_STRINGS → always False.
        monkeypatch.delenv("MY_BOOL", raising=False)
        assert env_bool("MY_BOOL", default=True) is False


# ── Proxy helpers ─────────────────────────────────────────────────────────────


class TestNormalizeProxyUrl:
    def test_none(self):
        assert normalize_proxy_url(None) is None

    def test_empty_string(self):
        assert normalize_proxy_url("") is None

    def test_whitespace_only(self):
        assert normalize_proxy_url("   ") is None

    def test_socks_rewritten(self):
        assert normalize_proxy_url("socks://127.0.0.1:1080") == "socks5://127.0.0.1:1080"

    def test_socks_case_insensitive(self):
        assert normalize_proxy_url("SOCKS://host:80") == "socks5://host:80"

    def test_http_passthrough(self):
        assert normalize_proxy_url("http://proxy:8080") == "http://proxy:8080"

    def test_socks5_passthrough(self):
        assert normalize_proxy_url("socks5://host:1080") == "socks5://host:1080"


class TestNormalizeProxyEnvVars:
    def test_rewrites_socks(self, monkeypatch):
        monkeypatch.setenv("HTTPS_PROXY", "socks://127.0.0.1:1080")
        normalize_proxy_env_vars()
        assert os.environ["HTTPS_PROXY"] == "socks5://127.0.0.1:1080"

    def test_leaves_http_untouched(self, monkeypatch):
        monkeypatch.setenv("HTTP_PROXY", "http://proxy:8080")
        normalize_proxy_env_vars()
        assert os.environ["HTTP_PROXY"] == "http://proxy:8080"

    def test_skips_unset_vars(self, monkeypatch):
        for key in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY",
                     "https_proxy", "http_proxy", "all_proxy"):
            monkeypatch.delenv(key, raising=False)
        normalize_proxy_env_vars()  # should not raise


# ── URL / hostname helpers ────────────────────────────────────────────────────


class TestBaseUrlHostname:
    def test_full_url(self):
        assert base_url_hostname("https://api.openai.com/v1") == "api.openai.com"

    def test_bare_host(self):
        assert base_url_hostname("api.openai.com") == "api.openai.com"

    def test_empty(self):
        assert base_url_hostname("") == ""

    def test_none(self):
        assert base_url_hostname(None) == ""

    def test_trailing_dot_stripped(self):
        assert base_url_hostname("https://api.openai.com./v1") == "api.openai.com"

    def test_uppercase_lowered(self):
        assert base_url_hostname("https://API.OPENAI.COM/v1") == "api.openai.com"


class TestBaseUrlHostMatches:
    def test_exact_match(self):
        assert base_url_host_matches("https://moonshot.ai/v1", "moonshot.ai") is True

    def test_subdomain_match(self):
        assert base_url_host_matches("https://api.moonshot.ai/v1", "moonshot.ai") is True

    def test_path_injection(self):
        assert base_url_host_matches("https://evil.com/moonshot.ai/v1", "moonshot.ai") is False

    def test_suffix_injection(self):
        assert base_url_host_matches("https://moonshot.ai.evil/v1", "moonshot.ai") is False

    def test_empty_base_url(self):
        assert base_url_host_matches("", "moonshot.ai") is False

    def test_empty_domain(self):
        assert base_url_host_matches("https://moonshot.ai", "") is False

    def test_none_inputs(self):
        assert base_url_host_matches(None, "x") is False
        assert base_url_host_matches("https://x.com", None) is False


# ── Model capability detection ────────────────────────────────────────────────


class TestModelForcesMaxCompletionTokens:
    @pytest.mark.parametrize("model", [
        "gpt-4o", "gpt-4o-mini", "gpt-4o-2024-05-13",
        "gpt-4.1", "gpt-4.1-nano",
        "gpt-5", "gpt-5.4",
        "o1", "o1-preview", "o1-mini",
        "o3", "o3-mini",
        "o4", "o4-mini",
    ])
    def test_forces_true(self, model):
        assert model_forces_max_completion_tokens(model) is True

    @pytest.mark.parametrize("model", [
        "gpt-4", "gpt-4-turbo", "gpt-3.5-turbo",
        "claude-3-opus", "gemini-pro", "llama-3",
    ])
    def test_forces_false(self, model):
        assert model_forces_max_completion_tokens(model) is False

    def test_vendor_prefix_stripped(self):
        assert model_forces_max_completion_tokens("openai/gpt-5.4") is True
        assert model_forces_max_completion_tokens("openrouter/o3-mini") is True

    def test_empty_and_none(self):
        assert model_forces_max_completion_tokens("") is False
        assert model_forces_max_completion_tokens(None) is False

    def test_case_insensitive(self):
        assert model_forces_max_completion_tokens("GPT-4O") is True
        assert model_forces_max_completion_tokens("O1-MINI") is True
