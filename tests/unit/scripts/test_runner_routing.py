"""Unit tests for the GitHub Actions ``runs-on`` routing expression evaluator."""

from __future__ import annotations

import pytest

from scripts.ci.runner_routing import ExpressionError, resolve_runner, runs_on_labels

pytestmark = pytest.mark.unit

OPT_IN = (
    "${{ !github.event.repository.private && vars.CI_RUNNER_MODE == 'hosted' "
    "&& 'ubuntu-latest' || 'd-sorg-fleet-docker' }}"
)


@pytest.mark.parametrize(
    "private, mode",
    [
        (False, "hosted"),
    ],
)
def test_opt_in_expression_reaches_hosted_only_on_explicit_hosted(
    private: bool, mode: str
) -> None:
    assert (
        resolve_runner(OPT_IN, private=private, ci_runner_mode=mode) == "ubuntu-latest"
    )


@pytest.mark.parametrize(
    "private, mode",
    [
        (False, "local"),
        (False, ""),
        (False, None),
        (False, "auto"),
        (False, "Hosted"),
        (False, "HOSTED"),
        (False, "hosted other"),
        (True, "hosted"),
        (True, ""),
    ],
)
def test_opt_in_expression_stays_local_otherwise(
    private: bool, mode: str | None
) -> None:
    assert resolve_runner(OPT_IN, private=private, ci_runner_mode=mode) == (
        "d-sorg-fleet-docker"
    )


def test_plain_literal_passes_through() -> None:
    assert resolve_runner("d-sorg-fleet-docker") == "d-sorg-fleet-docker"


def test_literal_hosted_label_passes_through() -> None:
    assert resolve_runner("ubuntu-latest", private=False, ci_runner_mode="local") == (
        "ubuntu-latest"
    )


def test_equality_comparison_is_case_sensitive_for_two_strings() -> None:
    assert resolve_runner(OPT_IN, private=False, ci_runner_mode="HOSTED") != (
        "ubuntu-latest"
    )


def test_not_of_literal_true_is_false() -> None:
    assert resolve_runner("${{ !true && 'a' || 'b' }}") == "b"


def test_parentheses_group_the_disjunction() -> None:
    expression = "${{ !(github.event.repository.private) && vars.CI_RUNNER_MODE == 'hosted' && 'h' || 'l' }}"
    assert resolve_runner(expression, private=False, ci_runner_mode="hosted") == "h"


def test_and_returns_right_operand_and_or_returns_left_operand() -> None:
    assert resolve_runner("${{ true && 'a' || 'b' }}") == "a"
    assert resolve_runner("${{ false && 'a' || 'b' }}") == "b"


def test_not_equal_operator_is_supported() -> None:
    assert resolve_runner("${{ vars.CI_RUNNER_MODE != 'hosted' && 'a' || 'b' }}", ci_runner_mode="local") == "a"  # fmt: skip
    assert resolve_runner("${{ vars.CI_RUNNER_MODE != 'hosted' && 'a' || 'b' }}", ci_runner_mode="hosted") == "b"  # fmt: skip


def test_boolean_context_compared_against_string_literal() -> None:
    assert resolve_runner("${{ github.event.repository.private == 'true' && 'p' || 'l' }}", private=True) == "p"  # fmt: skip


def test_numeric_literal_is_parsed() -> None:
    assert resolve_runner("${{ 0 && 'a' || 'b' }}") == "b"


def test_unsupported_context_reference_raises() -> None:
    with pytest.raises(ExpressionError):
        resolve_runner("${{ needs.pick-runner.outputs.runner }}")
    with pytest.raises(ExpressionError, match="unsupported context reference"):
        resolve_runner("${{ needs.other.outputs.runner && 'a' || 'b' }}")


def test_unsupported_operator_raises() -> None:
    with pytest.raises(ExpressionError, match="unsupported syntax"):
        resolve_runner("${{ 1 + 1 && 'a' || 'b' }}")


def test_unclosed_parenthesis_raises() -> None:
    with pytest.raises(ExpressionError, match="unclosed parenthesis"):
        resolve_runner("${{ (true && 'a' || 'b' }}")


def test_unclosed_expression_delimiter_raises() -> None:
    with pytest.raises(ExpressionError, match="closing delimiter"):
        resolve_runner("${{ true && 'a'")


def test_missing_operand_raises() -> None:
    with pytest.raises(ExpressionError):
        resolve_runner("${{ vars.CI_RUNNER_MODE == && 'a' || 'b' }}")


def test_non_string_resolution_raises() -> None:
    with pytest.raises(ExpressionError, match="not a runner label"):
        resolve_runner(
            "${{ vars.CI_RUNNER_MODE == 'hosted' }}", ci_runner_mode="hosted"
        )


def test_empty_or_non_string_runs_on_raises() -> None:
    with pytest.raises(ExpressionError):
        resolve_runner("")
    with pytest.raises(ExpressionError):
        resolve_runner(None)


def test_list_runs_on_raises() -> None:
    with pytest.raises(ExpressionError, match="list-valued"):
        resolve_runner(["self-hosted", "Linux", "X64", "d-sorg-fleet-docker"])


def test_doubled_quote_escape_is_unquoted() -> None:
    assert resolve_runner("${{ true && 'it''s' || 'b' }}") == "it's"


def test_runs_on_labels_normalizes_absent_scalar_and_list() -> None:
    assert runs_on_labels({}) == []
    assert runs_on_labels({"runs-on": "x"}) == ["x"]
    assert runs_on_labels({"runs-on": ["a", "b"]}) == ["a", "b"]
