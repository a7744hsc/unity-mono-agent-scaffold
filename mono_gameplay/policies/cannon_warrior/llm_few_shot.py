"""Cannon Warrior v8: six examples and single-use next-turn advice on UnifiedLLMPolicy."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, StrictUndefined, TemplateError

from ... import decision_protocol_v1 as p, policy_api as sp
from .. import llm_client, llm_core
from . import llm_strategic


VERSION = "cannon-warrior-few-shot-llm-v8"
PROMPT_PATH = p.ROOT / "benchmark/prompts/cannon-warrior/minimal-six-examples-next-turn-plan.md.jinja"
PROMPT_TEMPLATE_SHA256 = "8308204017eab7eb331e422bf9e3c7d80435b354843686f43e825158e43d5baa"


def _render_prompt_template(source: str) -> tuple[str, llm_client.UserPromptRenderer]:
    environment = Environment(autoescape=False, undefined=StrictUndefined)
    environment.filters["compact_json"] = lambda value: json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    )
    try:
        roles = environment.from_string(source).module
        system_prompt = roles.system_message()
        render_user = roles.user_message
    except (TemplateError, AttributeError) as error:
        raise p.DecisionError("POLICY_UNAVAILABLE", f"Cannot render the v8 prompt template: {error}") from error

    def render_user_prompt(view: dict[str, Any]) -> str:
        try:
            return render_user(view)
        except (TemplateError, ValueError, TypeError) as error:
            raise p.DecisionError("strategy_state_incomplete", f"Cannot render the v8 user message: {error}") from error

    return system_prompt, render_user_prompt


class CannonWarriorV8Extension(llm_strategic.CannonWarriorV7Extension):
    """Cannon Warrior v8 pluggable extension: Jinja six-example template + deck_tactics + confirmed next_turn_plan."""

    policy_name = sp.WARRIOR_V8_POLICY
    version = VERSION
    guidance_id = "cannon_warrior_minimal_six_examples_next_turn_plan"
    selector = "cannon_warrior_v8_few_shot"

    def __init__(self) -> None:
        try:
            prompt_bytes = PROMPT_PATH.read_bytes()
        except OSError as error:
            raise p.DecisionError("POLICY_UNAVAILABLE", f"Cannot read the v8 prompt: {error}") from error
        p.require(
            hashlib.sha256(prompt_bytes).hexdigest() == PROMPT_TEMPLATE_SHA256,
            "VERSION_UNSUPPORTED",
            "warrior_llm_v8 requires the pinned next-turn-plan template bytes.",
        )
        self._prompt_bytes = prompt_bytes
        self._prompt, self._render_user_prompt = _render_prompt_template(prompt_bytes.decode("utf-8"))

    def source_files(self) -> tuple[Path, ...]:
        return (*super().source_files(), Path(__file__), PROMPT_PATH)

    def system_prompts(self) -> tuple[str, str, llm_client.UserPromptRenderer | None]:
        return self._prompt, self._prompt, self._render_user_prompt

    def descriptor_config(self, base_config: dict[str, Any]) -> dict[str, Any]:
        return super().descriptor_config({
            **base_config,
            "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
        })


class WarriorFewShotLLMPolicy(llm_core.UnifiedLLMPolicy):
    """Cannon Warrior v8 on UnifiedLLMPolicy + CannonWarriorV8Extension."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(CannonWarriorV8Extension(), **kwargs)
