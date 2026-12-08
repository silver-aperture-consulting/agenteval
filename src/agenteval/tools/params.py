"""Parameter validation for tool calls against JSON Schema specs."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from agenteval.tools.models import ToolCallTrace

# Map JSON Schema type names to Python types
_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


class ParamValidationResult(BaseModel):
    """Result of parameter validation for a single tool call."""

    model_config = ConfigDict(frozen=True)

    tool_name: str
    valid: bool
    missing_params: list[str]
    extra_params: list[str]
    type_errors: list[str]
    value_errors: list[str]


class ParameterValidator:
    """Validate that tool call parameters meet specifications.

    Args:
        tool_specs: Mapping of tool_name -> JSON Schema dict describing
                    the expected parameters.
    """

    def __init__(self, tool_specs: dict[str, dict[str, Any]]) -> None:
        self._specs = tool_specs

    def validate(self, call: ToolCallTrace) -> ParamValidationResult:
        """Validate a single tool call's parameters against its spec."""
        if call.name not in self._specs:
            return ParamValidationResult(
                tool_name=call.name,
                valid=True,
                missing_params=[],
                extra_params=[],
                type_errors=[],
                value_errors=[],
            )

        spec = self._specs[call.name]
        required = set(spec.get("required", []))
        properties = spec.get("properties", {})
        actual_keys = set(call.arguments.keys())

        # Missing required params
        missing = sorted(required - actual_keys)

        # Extra params (not in spec properties)
        known_keys = set(properties.keys())
        extra = sorted(actual_keys - known_keys) if known_keys else []

        # Type checking
        type_errors: list[str] = []
        value_errors: list[str] = []

        for param_name, param_spec in properties.items():
            if param_name not in call.arguments:
                continue

            value = call.arguments[param_name]
            expected_type = param_spec.get("type")

            if expected_type and expected_type in _TYPE_MAP:
                py_type = _TYPE_MAP[expected_type]
                if not isinstance(value, py_type):
                    type_errors.append(
                        f"{param_name}: expected {expected_type}, got {type(value).__name__}"
                    )

            # Enum validation
            enum_values = param_spec.get("enum")
            if enum_values is not None and value not in enum_values:
                value_errors.append(
                    f"{param_name}: {value!r} not in {enum_values}"
                )

        valid = not missing and not type_errors and not value_errors

        return ParamValidationResult(
            tool_name=call.name,
            valid=valid,
            missing_params=missing,
            extra_params=extra,
            type_errors=type_errors,
            value_errors=value_errors,
        )

    def validate_trace(self, calls: list[ToolCallTrace]) -> list[ParamValidationResult]:
        """Validate all tool calls in a trace."""
        return [self.validate(c) for c in calls]
