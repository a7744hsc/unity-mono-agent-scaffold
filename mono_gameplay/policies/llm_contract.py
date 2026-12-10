"""Shared schema and validators for the compact model boundary."""

from copy import deepcopy
from functools import cache
import hashlib
from typing import Any

from .. import decision_protocol_v1 as p


SCHEMA_PATH = p.ROOT / "docs/llm-policy.schema.json"


@cache
def _schema_bytes() -> bytes:
    try:
        return SCHEMA_PATH.read_bytes()
    except OSError as error:
        raise p.DecisionError("POLICY_UNAVAILABLE", "Cannot read the compact model schema.") from error


@cache
def _definitions() -> dict[str, Any]:
    return p.loads(_schema_bytes(), p.REQUEST_BYTES)["$defs"]


@cache
def fingerprint() -> str:
    return hashlib.sha256(_schema_bytes()).hexdigest()


def next_turn_plan_limit() -> int:
    return _definitions()["NextTurnPlan"]["maxLength"]


def _inline(fragment: Any) -> Any:
    """Keep the request's response constraint self-contained for both APIs."""
    if isinstance(fragment, dict):
        if "$ref" in fragment:
            return _inline(_definitions()[fragment["$ref"].removeprefix("#/$defs/")])
        return {key: _inline(value) for key, value in fragment.items()}
    if isinstance(fragment, list):
        return [_inline(item) for item in fragment]
    return fragment


def output_schema(
    option_count: int,
    *,
    max_picks: int | None = None,
    reason_max_length: int,
    next_turn_plan_max_length: int | None = None,
) -> dict[str, Any]:
    p.require(type(option_count) is int and option_count > 0, "INVALID_REQUEST", "Model selection needs options.")
    multi = max_picks is not None
    schema = _inline(_definitions()["PlanOutput" if multi else "PickOutput"])
    properties = schema["properties"]
    if multi:
        p.require(type(max_picks) is int and 1 <= max_picks <= properties["picks"]["maxItems"],
                  "INVALID_REQUEST", "Model plan length exceeds the schema limit.")
        properties["picks"]["maxItems"] = max_picks
        properties["picks"]["items"]["maximum"] = option_count - 1
    else:
        properties["pick"]["maximum"] = option_count - 1
    properties["reason"]["maxLength"] = reason_max_length
    if next_turn_plan_max_length is None:
        properties.pop("next_turn_plan")
    else:
        p.require(type(next_turn_plan_max_length) is int and 1 <= next_turn_plan_max_length <= next_turn_plan_limit(),
                  "INVALID_REQUEST", "Model next-turn plan length exceeds the schema limit.")
        properties["next_turn_plan"]["maxLength"] = next_turn_plan_max_length
        schema["required"].append("next_turn_plan")
    return schema


def _validator(schema: dict[str, Any]):
    # Use the same exact-integer and finite-number checks as the decision protocol.
    cls = type(p.validator())
    return cls(schema)


@cache
def _input_validator():
    return _validator({"$defs": deepcopy(_definitions()), "$ref": "#/$defs/Input"})


def _validate(validator, value: Any, *, direction: str, code: str) -> None:
    error = next(validator.iter_errors(value), None)
    if error is not None:
        path = "/".join(str(part) for part in error.absolute_path)
        raise p.DecisionError(code, f"Compact model {direction} violates {error.validator} at /{path}.")


def validate_input(value: Any) -> None:
    _validate(_input_validator(), value, direction="input", code="strategy_state_incomplete")
    p.require(all(row["index"] == index for index, row in enumerate(value["options"])),
              "strategy_state_incomplete", "Compact model options must have consecutive indices starting at zero.")


def validate_output(value: Any, schema: dict[str, Any]) -> None:
    """Strictly validate a raw reply against the schema sent with its request."""
    _validate(_validator(schema), value, direction="output", code="INVALID_RESPONSE")
