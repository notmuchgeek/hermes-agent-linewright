"""Extended tests for toolset_distributions.py — print_distribution_info and edge cases."""

import io
from contextlib import redirect_stdout

from toolset_distributions import (
    DISTRIBUTIONS,
    get_distribution,
    list_distributions,
    print_distribution_info,
    sample_toolsets_from_distribution,
    validate_distribution,
)


class TestPrintDistributionInfo:
    def test_known_distribution_prints_info(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_distribution_info("default")
        output = buf.getvalue()
        assert "default" in output
        assert "%" in output

    def test_unknown_distribution_prints_error(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_distribution_info("nonexistent_xyz")
        output = buf.getvalue()
        assert "nonexistent_xyz" in output

    def test_all_distributions_print_without_error(self):
        for name in DISTRIBUTIONS:
            buf = io.StringIO()
            with redirect_stdout(buf):
                print_distribution_info(name)
            assert len(buf.getvalue()) > 0


class TestSamplingEdgeCases:
    def test_terminal_only_always_returns_terminal_and_file(self):
        for _ in range(10):
            result = sample_toolsets_from_distribution("terminal_only")
            assert "terminal" in result
            assert "file" in result

    def test_creative_always_has_at_least_one(self):
        for _ in range(30):
            result = sample_toolsets_from_distribution("creative")
            assert len(result) >= 1

    def test_sample_returns_only_valid_toolset_names(self):
        for dist_name in DISTRIBUTIONS:
            result = sample_toolsets_from_distribution(dist_name)
            dist = get_distribution(dist_name)
            for ts in result:
                assert ts in dist["toolsets"], f"{ts} not in {dist_name}"


class TestDistributionToolsetProbabilities:
    def test_default_has_100_percent_for_all(self):
        dist = get_distribution("default")
        for ts_name, prob in dist["toolsets"].items():
            assert prob == 100, f"{ts_name} in default should be 100%"

    def test_minimal_has_only_web(self):
        dist = get_distribution("minimal")
        assert list(dist["toolsets"].keys()) == ["web"]
        assert dist["toolsets"]["web"] == 100

    def test_safe_has_no_terminal(self):
        dist = get_distribution("safe")
        assert "terminal" not in dist["toolsets"]


class TestValidateDistributionEdges:
    def test_all_known_distributions_valid(self):
        for name in DISTRIBUTIONS:
            assert validate_distribution(name) is True

    def test_empty_string_invalid(self):
        assert validate_distribution("") is False

    def test_case_sensitive(self):
        assert validate_distribution("Default") is False
        assert validate_distribution("default") is True


class TestListDistributionsMutation:
    def test_mutation_does_not_affect_original(self):
        dists = list_distributions()
        dists["injected"] = {"description": "bad", "toolsets": {}}
        assert "injected" not in DISTRIBUTIONS
