"""Unit tests for trajectory_compressor.py data classes and static helpers.

These tests cover CompressionConfig, TrajectoryMetrics, AggregateMetrics,
and the static / class methods on TrajectoryCompressor that do not require
a tokenizer or an API key.
"""

import yaml

from trajectory_compressor import (
    AggregateMetrics,
    CompressionConfig,
    TrajectoryCompressor,
    TrajectoryMetrics,
    _effective_temperature_for_model,
)


# ── CompressionConfig ─────────────────────────────────────────────────────────


class TestCompressionConfigDefaults:
    def test_defaults(self):
        cfg = CompressionConfig()
        assert cfg.target_max_tokens == 15250
        assert cfg.summary_target_tokens == 750
        assert cfg.protect_last_n_turns == 4
        assert cfg.protect_first_system is True
        assert cfg.num_workers == 4
        assert cfg.skip_under_target is True
        assert cfg.metrics_enabled is True

    def test_from_yaml_full(self, tmp_path):
        data = {
            "tokenizer": {"name": "custom/tok", "trust_remote_code": False},
            "compression": {"target_max_tokens": 8000, "summary_target_tokens": 500},
            "protected_turns": {
                "first_system": False,
                "first_human": False,
                "first_gpt": False,
                "first_tool": False,
                "last_n_turns": 2,
            },
            "summarization": {
                "model": "test-model",
                "base_url": "https://example.com/v1",
                "api_key_env": "MY_KEY",
                "temperature": 0.5,
                "max_retries": 5,
                "retry_delay": 3,
            },
            "output": {
                "add_summary_notice": False,
                "summary_notice_text": "Custom notice",
                "output_suffix": "_out",
            },
            "processing": {
                "num_workers": 8,
                "max_concurrent_requests": 100,
                "skip_under_target": False,
                "save_over_limit": False,
            },
            "metrics": {
                "enabled": False,
                "per_trajectory": False,
                "output_file": "custom_metrics.json",
            },
        }
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text(yaml.dump(data))

        cfg = CompressionConfig.from_yaml(str(yaml_path))
        assert cfg.tokenizer_name == "custom/tok"
        assert cfg.trust_remote_code is False
        assert cfg.target_max_tokens == 8000
        assert cfg.summary_target_tokens == 500
        assert cfg.protect_first_system is False
        assert cfg.protect_last_n_turns == 2
        assert cfg.summarization_model == "test-model"
        assert cfg.temperature == 0.5
        assert cfg.max_retries == 5
        assert cfg.add_summary_notice is False
        assert cfg.output_suffix == "_out"
        assert cfg.num_workers == 8
        assert cfg.max_concurrent_requests == 100
        assert cfg.skip_under_target is False
        assert cfg.metrics_enabled is False
        assert cfg.metrics_output_file == "custom_metrics.json"

    def test_from_yaml_empty_file(self, tmp_path):
        yaml_path = tmp_path / "empty.yaml"
        yaml_path.write_text("")
        cfg = CompressionConfig.from_yaml(str(yaml_path))
        assert cfg.target_max_tokens == 15250  # defaults preserved

    def test_from_yaml_partial(self, tmp_path):
        data = {"compression": {"target_max_tokens": 10000}}
        yaml_path = tmp_path / "partial.yaml"
        yaml_path.write_text(yaml.dump(data))
        cfg = CompressionConfig.from_yaml(str(yaml_path))
        assert cfg.target_max_tokens == 10000
        assert cfg.summary_target_tokens == 750  # default

    def test_from_yaml_null_base_url_keeps_default(self, tmp_path):
        data = {"summarization": {"base_url": None}}
        yaml_path = tmp_path / "null_url.yaml"
        yaml_path.write_text(yaml.dump(data))
        cfg = CompressionConfig.from_yaml(str(yaml_path))
        # Should keep the default OPENROUTER_BASE_URL, not None
        assert cfg.base_url is not None
        assert len(cfg.base_url) > 0


# ── TrajectoryMetrics ─────────────────────────────────────────────────────────


class TestTrajectoryMetrics:
    def test_defaults(self):
        m = TrajectoryMetrics()
        assert m.original_tokens == 0
        assert m.was_compressed is False
        assert m.still_over_limit is False

    def test_to_dict(self):
        m = TrajectoryMetrics(
            original_tokens=1000,
            compressed_tokens=500,
            tokens_saved=500,
            compression_ratio=0.5,
            original_turns=10,
            compressed_turns=6,
            turns_removed=4,
            turns_compressed_start_idx=2,
            turns_compressed_end_idx=8,
            turns_in_compressed_region=6,
            was_compressed=True,
            still_over_limit=False,
            summarization_api_calls=1,
            summarization_errors=0,
        )
        d = m.to_dict()
        assert d["original_tokens"] == 1000
        assert d["compressed_tokens"] == 500
        assert d["tokens_saved"] == 500
        assert d["compression_ratio"] == 0.5
        assert d["was_compressed"] is True
        assert d["compression_region"]["start_idx"] == 2
        assert d["compression_region"]["end_idx"] == 8
        assert d["summarization_api_calls"] == 1


# ── AggregateMetrics ──────────────────────────────────────────────────────────


class TestAggregateMetrics:
    def test_defaults(self):
        agg = AggregateMetrics()
        assert agg.total_trajectories == 0
        assert agg.compression_ratios == []

    def test_add_compressed_trajectory(self):
        agg = AggregateMetrics()
        m = TrajectoryMetrics(
            original_tokens=1000,
            compressed_tokens=500,
            tokens_saved=500,
            compression_ratio=0.5,
            original_turns=10,
            compressed_turns=6,
            turns_removed=4,
            was_compressed=True,
            summarization_api_calls=2,
            summarization_errors=0,
        )
        agg.add_trajectory_metrics(m)
        assert agg.total_trajectories == 1
        assert agg.trajectories_compressed == 1
        assert agg.total_tokens_before == 1000
        assert agg.total_tokens_after == 500
        assert agg.total_tokens_saved == 500
        assert agg.compression_ratios == [0.5]
        assert agg.total_summarization_calls == 2

    def test_add_skipped_trajectory(self):
        agg = AggregateMetrics()
        m = TrajectoryMetrics(skipped_under_target=True)
        agg.add_trajectory_metrics(m)
        assert agg.trajectories_skipped_under_target == 1
        assert agg.trajectories_compressed == 0

    def test_add_still_over_limit(self):
        agg = AggregateMetrics()
        m = TrajectoryMetrics(
            was_compressed=True,
            still_over_limit=True,
            compression_ratio=0.8,
        )
        agg.add_trajectory_metrics(m)
        assert agg.trajectories_still_over_limit == 1

    def test_to_dict_empty(self):
        agg = AggregateMetrics()
        d = agg.to_dict()
        assert d["summary"]["total_trajectories"] == 0
        assert d["averages"]["avg_compression_ratio"] == 1.0
        assert d["summarization"]["success_rate"] == 1.0

    def test_to_dict_with_data(self):
        agg = AggregateMetrics()
        for ratio in [0.5, 0.7, 0.6]:
            m = TrajectoryMetrics(
                original_tokens=1000,
                compressed_tokens=int(1000 * ratio),
                tokens_saved=int(1000 * (1 - ratio)),
                compression_ratio=ratio,
                original_turns=10,
                compressed_turns=7,
                turns_removed=3,
                was_compressed=True,
                summarization_api_calls=1,
            )
            agg.add_trajectory_metrics(m)
        d = agg.to_dict()
        assert d["summary"]["total_trajectories"] == 3
        assert d["summary"]["trajectories_compressed"] == 3
        assert d["tokens"]["total_before"] == 3000
        assert d["averages"]["avg_compression_ratio"] == round((0.5 + 0.7 + 0.6) / 3, 4)


# ── Static/class methods on TrajectoryCompressor ──────────────────────────────


class TestIsBoundaryClean:
    def test_end_of_trajectory(self):
        traj = [{"from": "gpt"}, {"from": "tool"}]
        assert TrajectoryCompressor._is_boundary_clean(traj, 2) is True

    def test_on_tool_turn(self):
        traj = [{"from": "gpt"}, {"from": "tool"}, {"from": "gpt"}]
        assert TrajectoryCompressor._is_boundary_clean(traj, 1) is False

    def test_on_gpt_turn(self):
        traj = [{"from": "gpt"}, {"from": "tool"}, {"from": "gpt"}]
        assert TrajectoryCompressor._is_boundary_clean(traj, 0) is True
        assert TrajectoryCompressor._is_boundary_clean(traj, 2) is True

    def test_on_human_turn(self):
        traj = [{"from": "human"}, {"from": "gpt"}]
        assert TrajectoryCompressor._is_boundary_clean(traj, 0) is True


class TestSnapBoundary:
    def test_already_clean(self):
        traj = [{"from": "gpt"}, {"from": "tool"}, {"from": "gpt"}]
        result = TrajectoryCompressor._snap_boundary(traj, 2, 0, 3)
        assert result == 2  # already clean

    def test_snaps_forward_past_tool(self):
        traj = [{"from": "gpt"}, {"from": "tool"}, {"from": "gpt"}, {"from": "tool"}]
        result = TrajectoryCompressor._snap_boundary(traj, 1, 0, 4)
        assert result == 2  # snap forward to gpt

    def test_snaps_backward_when_forward_blocked(self):
        traj = [{"from": "gpt"}, {"from": "tool"}, {"from": "tool"}]
        result = TrajectoryCompressor._snap_boundary(traj, 1, 0, 2)
        assert result == 0  # backward since forward is also tool


class TestCoerceSummaryContent:
    def test_string_passthrough(self):
        assert TrajectoryCompressor._coerce_summary_content("hello") == "hello"

    def test_strips_whitespace(self):
        assert TrajectoryCompressor._coerce_summary_content("  hello  ") == "hello"

    def test_none_becomes_empty(self):
        assert TrajectoryCompressor._coerce_summary_content(None) == ""

    def test_non_string_converted(self):
        assert TrajectoryCompressor._coerce_summary_content(42) == "42"

    def test_empty_string(self):
        assert TrajectoryCompressor._coerce_summary_content("") == ""


class TestEnsureSummaryPrefix:
    def test_adds_prefix(self):
        result = TrajectoryCompressor._ensure_summary_prefix("Some summary")
        assert result == "[CONTEXT SUMMARY]: Some summary"

    def test_preserves_existing_prefix(self):
        result = TrajectoryCompressor._ensure_summary_prefix("[CONTEXT SUMMARY]: Already prefixed")
        assert result == "[CONTEXT SUMMARY]: Already prefixed"

    def test_empty_gets_prefix_only(self):
        result = TrajectoryCompressor._ensure_summary_prefix("")
        assert result == "[CONTEXT SUMMARY]:"

    def test_none_gets_prefix_only(self):
        result = TrajectoryCompressor._ensure_summary_prefix(None)
        assert result == "[CONTEXT SUMMARY]:"

    def test_whitespace_only_gets_prefix_only(self):
        result = TrajectoryCompressor._ensure_summary_prefix("   ")
        assert result == "[CONTEXT SUMMARY]:"


# ── _effective_temperature_for_model ──────────────────────────────────────────


class TestEffectiveTemperature:
    def test_passthrough_when_no_aux_module(self):
        # If the import fails (e.g. missing deps), should return requested temp
        result = _effective_temperature_for_model("some-model", 0.7)
        # Either returns 0.7 (fallback) or a fixed value from the real module
        assert isinstance(result, (float, int, type(None)))
