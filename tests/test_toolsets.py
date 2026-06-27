"""Tests for toolsets.py — toolset CRUD, resolution, validation, composition."""

import pytest

from toolsets import (
    TOOLSETS,
    _HERMES_CORE_TOOLS,
    _HERMES_WEBHOOK_SAFE_TOOLS,
    create_custom_toolset,
    get_all_toolsets,
    get_toolset,
    get_toolset_info,
    get_toolset_names,
    resolve_multiple_toolsets,
    resolve_toolset,
    validate_toolset,
)


# ── Static data invariants ────────────────────────────────────────────────────


class TestCoreToolsList:
    def test_core_tools_non_empty(self):
        assert len(_HERMES_CORE_TOOLS) > 0

    def test_core_tools_are_strings(self):
        for tool in _HERMES_CORE_TOOLS:
            assert isinstance(tool, str)

    def test_essential_tools_present(self):
        for tool in ("terminal", "read_file", "write_file", "web_search", "todo"):
            assert tool in _HERMES_CORE_TOOLS, f"essential tool '{tool}' missing"

    def test_no_duplicates_in_core(self):
        assert len(_HERMES_CORE_TOOLS) == len(set(_HERMES_CORE_TOOLS))


class TestWebhookSafeTools:
    def test_constrained_set(self):
        assert "terminal" not in _HERMES_WEBHOOK_SAFE_TOOLS
        assert "read_file" not in _HERMES_WEBHOOK_SAFE_TOOLS
        assert "write_file" not in _HERMES_WEBHOOK_SAFE_TOOLS

    def test_has_safe_tools(self):
        assert "web_search" in _HERMES_WEBHOOK_SAFE_TOOLS
        assert "clarify" in _HERMES_WEBHOOK_SAFE_TOOLS


class TestToolsetStructure:
    def test_all_have_required_keys(self):
        for name, ts in TOOLSETS.items():
            assert "description" in ts, f"{name} missing description"
            assert "tools" in ts, f"{name} missing tools"
            assert "includes" in ts, f"{name} missing includes"

    def test_tools_are_lists(self):
        for name, ts in TOOLSETS.items():
            assert isinstance(ts["tools"], list), f"{name}.tools not a list"
            assert isinstance(ts["includes"], list), f"{name}.includes not a list"

    def test_descriptions_non_empty(self):
        for name, ts in TOOLSETS.items():
            assert len(ts["description"]) > 3, f"{name} has too short description"


# ── get_toolset ───────────────────────────────────────────────────────────────


class TestGetToolset:
    def test_known_toolset(self):
        ts = get_toolset("web")
        assert ts is not None
        assert "web_search" in ts["tools"]

    def test_unknown_returns_none(self):
        assert get_toolset("totally_nonexistent_xyz") is None

    def test_cli_toolset_has_core_tools(self):
        ts = get_toolset("hermes-cli")
        assert ts is not None
        for tool in ("terminal", "read_file", "web_search"):
            assert tool in ts["tools"]


# ── resolve_toolset ───────────────────────────────────────────────────────────


class TestResolveToolset:
    def test_leaf_toolset(self):
        tools = resolve_toolset("web")
        assert "web_search" in tools
        assert "web_extract" in tools

    def test_composite_toolset_includes(self):
        tools = resolve_toolset("debugging")
        assert "terminal" in tools
        assert "process" in tools
        # debugging includes "web" and "file"
        assert "web_search" in tools
        assert "read_file" in tools

    def test_safe_includes_web_vision_image(self):
        tools = resolve_toolset("safe")
        assert "web_search" in tools
        assert "vision_analyze" in tools
        assert "image_generate" in tools
        # safe should NOT have terminal
        assert "terminal" not in tools

    def test_unknown_returns_empty(self):
        assert resolve_toolset("zzz_nonexistent") == []

    def test_cycle_detection(self):
        # Manually create a cycle for testing
        TOOLSETS["_cycle_a"] = {"description": "a", "tools": [], "includes": ["_cycle_b"]}
        TOOLSETS["_cycle_b"] = {"description": "b", "tools": [], "includes": ["_cycle_a"]}
        try:
            result = resolve_toolset("_cycle_a")
            assert isinstance(result, list)  # should not infinite loop
        finally:
            del TOOLSETS["_cycle_a"]
            del TOOLSETS["_cycle_b"]

    def test_returns_sorted(self):
        tools = resolve_toolset("web")
        assert tools == sorted(tools)


# ── resolve_multiple_toolsets ─────────────────────────────────────────────────


class TestResolveMultipleToolsets:
    def test_combines_and_deduplicates(self):
        tools = resolve_multiple_toolsets(["web", "vision"])
        assert "web_search" in tools
        assert "vision_analyze" in tools
        assert len(tools) == len(set(tools))

    def test_empty_input(self):
        assert resolve_multiple_toolsets([]) == []

    def test_returns_sorted(self):
        tools = resolve_multiple_toolsets(["terminal", "web"])
        assert tools == sorted(tools)


# ── validate_toolset ──────────────────────────────────────────────────────────


class TestValidateToolset:
    def test_known_names_valid(self):
        for name in ("web", "terminal", "hermes-cli", "browser", "file"):
            assert validate_toolset(name) is True

    def test_special_aliases(self):
        assert validate_toolset("all") is True
        assert validate_toolset("*") is True

    def test_unknown_invalid(self):
        assert validate_toolset("zzz_nonexistent_xyz") is False


# ── create_custom_toolset ─────────────────────────────────────────────────────


class TestCreateCustomToolset:
    def test_creates_and_resolves(self):
        create_custom_toolset(
            name="_test_custom",
            description="Test toolset",
            tools=["web_search"],
            includes=["terminal"],
        )
        try:
            ts = get_toolset("_test_custom")
            assert ts is not None
            assert "web_search" in ts["tools"]

            tools = resolve_toolset("_test_custom")
            assert "web_search" in tools
            assert "terminal" in tools
        finally:
            del TOOLSETS["_test_custom"]

    def test_defaults_to_empty_lists(self):
        create_custom_toolset("_test_empty", "empty test")
        try:
            ts = get_toolset("_test_empty")
            assert ts["tools"] == []
            assert ts["includes"] == []
        finally:
            del TOOLSETS["_test_empty"]


# ── get_all_toolsets / get_toolset_names ──────────────────────────────────────


class TestGetAllToolsets:
    def test_returns_dict(self):
        result = get_all_toolsets()
        assert isinstance(result, dict)
        assert len(result) >= len(TOOLSETS)

    def test_contains_all_static_toolsets(self):
        result = get_all_toolsets()
        for name in TOOLSETS:
            assert name in result


class TestGetToolsetNames:
    def test_returns_sorted(self):
        names = get_toolset_names()
        assert names == sorted(names)

    def test_contains_expected(self):
        names = get_toolset_names()
        for name in ("web", "terminal", "hermes-cli", "browser"):
            assert name in names


# ── get_toolset_info ──────────────────────────────────────────────────────────


class TestGetToolsetInfo:
    def test_known_toolset(self):
        info = get_toolset_info("web")
        assert info is not None
        assert info["name"] == "web"
        assert info["tool_count"] > 0
        assert "resolved_tools" in info

    def test_composite_is_composite(self):
        info = get_toolset_info("debugging")
        assert info["is_composite"] is True

    def test_leaf_not_composite(self):
        info = get_toolset_info("web")
        assert info["is_composite"] is False

    def test_unknown_returns_none(self):
        assert get_toolset_info("zzz_nonexistent") is None


# ── Platform toolsets share core tools ────────────────────────────────────────


class TestPlatformToolsets:
    @pytest.mark.parametrize("platform", [
        "hermes-cli", "hermes-telegram", "hermes-discord",
        "hermes-whatsapp", "hermes-slack", "hermes-signal",
    ])
    def test_platform_has_core_tools(self, platform):
        ts = get_toolset(platform)
        assert ts is not None
        for tool in ("terminal", "read_file", "web_search"):
            assert tool in ts["tools"], f"{platform} missing {tool}"

    def test_webhook_is_constrained(self):
        ts = get_toolset("hermes-webhook")
        assert ts is not None
        assert "terminal" not in ts["tools"]
        assert "read_file" not in ts["tools"]
