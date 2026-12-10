"""Verify dual-model selection with controlled model transports and shared deadlines."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from unittest import TestCase
from unittest.mock import patch

from mono_gameplay import decision_protocol_v1 as p, policy_api as sp, policy_service, service_stack
from mono_gameplay.policies import compact_player_view_v2 as v2, general_llm_dual
from tests.test_general_llm_policy import _arena_request, _non_warrior_request, _responses_single
from tests.test_warrior_planner_llm_policy import _responses_plan


class DualLLMPolicyTests(TestCase):
    def policy(self, **kwargs):
        policy = general_llm_dual.GeneralDualLLMPolicy(models=sp.DualModelConfig(), **kwargs)
        self.addCleanup(policy._pool.shutdown)
        return policy

    def test_slow_has_priority_over_an_earlier_fast_pick_on_identical_input(self):
        start = Barrier(2, timeout=1)
        fast_replied = Event()
        sent = {}

        def fast(payload, timeout):
            sent["fast"] = (payload, timeout)
            start.wait()
            fast_replied.set()
            return _responses_plan([0], "fast")

        def slow(payload, timeout):
            sent["slow"] = (payload, timeout)
            start.wait()
            self.assertTrue(fast_replied.wait(1))
            return _responses_plan([1], "slow")

        with TemporaryDirectory() as tmp:
            policy = self.policy(fast_transport=fast, slow_transport=slow, diagnostics_dir=Path(tmp))
            inp = sp.PolicyInput.from_request({**_non_warrior_request(), "max_actions": 8, "decision_budget_ms": 10_000})
            decision = policy.decide(inp)
            self.assertEqual(decision.steps[0].candidate_id, inp.legal_actions[1]["candidate_id"])
            self.assertEqual(decision.metadata["dual_model"]["selected"], "slow")
            self.assertEqual(decision.metadata["dual_model"]["effective_timeout_ms"], 8400)
            policy._pool.shutdown()
            self.assertEqual(sent["fast"][0]["input"], sent["slow"][0]["input"])
            self.assertEqual([sent[role][0]["reasoning"]["effort"] for role in ("fast", "slow")], ["low", "medium"])
            self.assertTrue(all(0 < timeout <= 8.4 for _, timeout in sent.values()))
            selection, = Path(tmp).glob("dual-*/selection.json")
            self.assertEqual(json.loads(selection.read_bytes())["selected"], "slow")
            for role, picked in (("fast", [0]), ("slow", [1])):
                model_log, = (selection.parent / role).glob("llm-call-*.json")
                self.assertEqual(json.loads(model_log.read_bytes())["parsed_selection"]["picks"], picked)
                self.assertEqual(json.loads((selection.parent / f"{role}.json").read_bytes())["request_id"],
                                 inp.request_id)

    def test_late_slow_cannot_replace_the_returned_fast_pick(self):
        release_slow = Event()
        slow_started = Event()
        fast_finished = Event()
        with TemporaryDirectory() as tmp:
            def slow(*_):
                slow_started.set()
                self.assertTrue(release_slow.wait(2))
                return _responses_single(1, "late slow")

            def fast(*_):
                fast_finished.set()
                return _responses_single(0, "fast")

            policy = self.policy(fast_transport=fast, slow_transport=slow, timeout_ms=450, diagnostics_dir=Path(tmp))
            inp = sp.PolicyInput.from_request({**_non_warrior_request(), "max_actions": 1})
            try:
                decision = policy.decide(inp)
                self.assertTrue(slow_started.is_set() and fast_finished.is_set())
                self.assertEqual(decision.steps[0].candidate_id, inp.legal_actions[0]["candidate_id"])
                self.assertEqual(decision.metadata["dual_model"]["branches"], {
                    "fast": "completed", "slow": "deadline_exceeded",
                })
            finally:
                release_slow.set()
                policy._pool.shutdown()
            late, = Path(tmp).glob("dual-*/slow.json")
            selection = json.loads((late.parent / "selection.json").read_bytes())
            self.assertEqual(json.loads(late.read_bytes())["status"], "late")
            self.assertEqual(selection["selected"], "fast")

    def test_valid_slow_returns_without_waiting_for_fast(self):
        release_fast = Event()
        fast_started = Event()

        def fast(*_):
            fast_started.set()
            self.assertTrue(release_fast.wait(2))
            return _responses_single(0)

        def slow(*_):
            self.assertTrue(fast_started.wait(1))
            return _responses_single(1)

        policy = self.policy(fast_transport=fast, slow_transport=slow, timeout_ms=1_000)
        try:
            decision = policy.decide(sp.PolicyInput.from_request({**_non_warrior_request(), "max_actions": 1}))
            self.assertEqual(decision.metadata["dual_model"]["selected"], "slow")
            self.assertEqual(decision.metadata["dual_model"]["branches"]["fast"], "pending_at_selection")
        finally:
            release_fast.set()

    def test_invalid_slow_uses_fast_and_two_timeouts_call_arena_fallback_once(self):
        def timed_out(*_):
            raise TimeoutError("test")

        invalid = self.policy(fast_transport=lambda *_: _responses_single(0),
                              slow_transport=lambda *_: _responses_single(99))
        inp = sp.PolicyInput.from_request({**_arena_request(), "max_actions": 1})
        decision = invalid.decide(inp)
        self.assertEqual(decision.metadata["dual_model"]["selected"], "fast")
        self.assertNotEqual(decision.metadata["dual_model"]["branches"]["slow"], "completed")

        dual = self.policy(fast_transport=timed_out, slow_transport=timed_out)
        with patch.object(dual._arena, "_fallback", wraps=dual._arena._fallback) as fallback:
            decision = dual.decide(inp)
        fallback.assert_called_once()
        self.assertEqual(decision.metadata["generator_kind"], "deterministic_fallback")
        self.assertEqual(decision.metadata["dual_model"]["branches"], {"fast": "timeout", "slow": "timeout"})
        self.assertEqual(decision.metadata["dual_model"]["selected"], "fallback")

    def test_one_candidate_and_insufficient_rope_never_call_models(self):
        def unexpected(*_):
            self.fail("Called a model without usable decision budget.")

        dual = self.policy(fast_transport=unexpected, slow_transport=unexpected)
        inp = sp.PolicyInput.from_request(_arena_request(remaining_time_ms=v2.DECISION_GUARD_MS))
        decision = dual.decide(inp)
        self.assertEqual(decision.metadata["dual_model"]["selection_reason"], "budget_exhausted")
        del inp.legal_actions[1:]
        decision = dual.decide(inp)
        self.assertEqual(decision.steps[0].candidate_id, inp.legal_actions[0]["candidate_id"])

    def test_configured_roles_roundtrip_via_policy_journal(self):
        args = service_stack.build_parser().parse_args([
            "start", "--default-policy", sp.DUAL_LLM_POLICY, "--llm-fast-model", "gemini-2.5-pro",
            "--llm-fast-reasoning-effort", "high", "--llm-slow-model", "o4-mini",
        ])
        roles = sp.DualModelConfig(**sp.dual_model_overrides(args))
        with TemporaryDirectory(dir=p.ROOT / "local") as tmp:
            records = Path(tmp)
            catalog = policy_service.PolicyCatalog(records, default_backend=sp.DUAL_LLM_POLICY, llm_dual=roles)
            state = catalog.select(sp.DUAL_LLM_POLICY)
            config = state.marker["config"]
            self.assertEqual(config["timeout_ms"], 15_000)
            self.assertEqual(config["models"]["fast"], {
                "model": "gemini-2.5-pro", "reasoning_effort": "high", "endpoint": v2.DEFAULT_CHAT_ENDPOINT,
            })
            self.assertEqual(config["models"]["slow"]["reasoning_effort"], "medium")
            _, reopened = catalog.reopen(records / "policy-catalog" / sp.DUAL_LLM_POLICY, state.marker)
            self.assertEqual(reopened.marker, state.marker)
            self.assertEqual(catalog.select("general_llm").marker["name"], "general_llm")
