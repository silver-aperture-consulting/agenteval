"""pytest plugin for agenteval CI integration.

Registered via entry point:
    [project.entry-points."pytest11"]
    agenteval = "agenteval.ci.pytest_plugin"

Usage
-----
Decorate a function that returns an ``(EvalResult, ThresholdConfig)`` tuple
(or just an ``EvalResult``) with ``@agenteval.suite``:

    import agenteval

    @agenteval.suite
    def my_eval():
        result = Runner(agent=..., suite=...).run()
        config = ThresholdConfig(accuracy=0.80)
        return result, config

Then run pytest with the ``--agent-eval`` flag:

    pytest --agent-eval
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import pytest

from agenteval.ci.threshold import ThresholdConfig, check_thresholds
from agenteval.core.models import EvalResult

# Registry of functions decorated with @agenteval.suite
_SUITE_REGISTRY: list[Callable[[], Any]] = []

# ---------------------------------------------------------------------------
# Public decorator — usable as ``import agenteval; @agenteval.suite``
# ---------------------------------------------------------------------------


def suite(fn: Callable[[], Any]) -> Callable[[], Any]:
    """Mark a zero-argument function as an agenteval suite provider.

    The function should return either:
    - an ``EvalResult`` (no threshold checking is performed), or
    - a ``(EvalResult, ThresholdConfig)`` tuple.

    The decorated function is registered in the plugin's suite registry so
    pytest can collect and run it when ``--agent-eval`` is active.
    """

    @functools.wraps(fn)
    def wrapper() -> Any:
        return fn()

    _SUITE_REGISTRY.append(wrapper)
    return wrapper


# ---------------------------------------------------------------------------
# pytest plugin hooks
# ---------------------------------------------------------------------------


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("agenteval", "agenteval CI integration")
    group.addoption(
        "--agent-eval",
        action="store_true",
        default=False,
        help="Run @agenteval.suite functions and assert threshold compliance.",
    )


def pytest_collection_modifyitems(
    session: pytest.Session,
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    """Inject synthetic test items for each registered suite when --agent-eval is set."""
    if not config.getoption("--agent-eval", default=False):
        return

    for fn in _SUITE_REGISTRY:
        item = _SuiteItem.from_parent(session, name=f"agenteval::{fn.__name__}", suite_fn=fn)
        items.append(item)


# ---------------------------------------------------------------------------
# Synthetic pytest item
# ---------------------------------------------------------------------------


class _SuiteItem(pytest.Item):
    """A synthetic pytest item that runs a single @agenteval.suite function."""

    def __init__(self, *, suite_fn: Callable[[], Any], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._suite_fn = suite_fn

    @classmethod
    def from_parent(  # type: ignore[override]
        cls,
        parent: pytest.Session,
        *,
        name: str,
        suite_fn: Callable[[], Any],
    ) -> _SuiteItem:
        return super().from_parent(parent, name=name, suite_fn=suite_fn)  # type: ignore[return-value]

    def runtest(self) -> None:
        payload = self._suite_fn()

        if isinstance(payload, tuple):
            eval_result, threshold_cfg = payload
        elif isinstance(payload, EvalResult):
            eval_result = payload
            threshold_cfg = ThresholdConfig()
        else:
            raise TypeError(
                f"@agenteval.suite function '{self._suite_fn.__name__}' must return "
                "an EvalResult or (EvalResult, ThresholdConfig) tuple, "
                f"got {type(payload)!r}"
            )

        violations = check_thresholds(eval_result, threshold_cfg)
        if violations:
            lines = [f"agenteval threshold violations for '{eval_result.suite_name}':"]
            for v in violations:
                lines.append(f"  - {v.message}")
            raise _ThresholdError("\n".join(lines), violations=violations)

    def repr_failure(self, excinfo: Any) -> str:  # type: ignore[override]
        if isinstance(excinfo.value, _ThresholdError):
            return str(excinfo.value)
        return super().repr_failure(excinfo)

    def reportinfo(self) -> tuple[Any, int | None, str]:
        return self.fspath, None, self.name


class _ThresholdError(AssertionError):
    """Raised when one or more thresholds are violated."""

    def __init__(self, message: str, violations: list) -> None:
        super().__init__(message)
        self.violations = violations
