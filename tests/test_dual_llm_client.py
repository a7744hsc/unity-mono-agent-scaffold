"""Focused tests for orthogonal DualCompactPlanClient across all major policies."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest

from mono_gameplay import decision_protocol_v1 as p, policy_api as sp, policy_service, service_stack
from mono_gameplay.policies import arena_play, general_llm, llm_client
from mono_gameplay.policies.cannon_warrior import llm_planner, llm_strategic
from tests.test_general_llm_dual_policy import _arena_request
from tests.test_warrior_planner_llm_policy import _responses_plan
from tests.test_warrior_strategic_llm_policy import _cannon_warrior_board_request


class OrthogonalDualClientTests(unittest.TestCase):
    def test_slow_grace_window_switches_to_fast_without_waiting_full_deadline(self):
        release_slow = threading.Event()

        def slow_transport(_payload, _timeout):
            release_slow.wait(timeout=2.0)
            return {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text",
                            "text": p.canonical({"picks": [0], "reason": "迟到的慢路", "next_turn_plan": "迟到建议"}).decode()}]}],
            }

        def fast_transport(_payload, _timeout):
            return {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text",
                            "text": p.canonical({"picks": [1], "reason": "快路先完成", "next_turn_plan": "下回合保持压制"}).decode()}]}],
            }

        dual = sp.DualModelConfig(
            fast_model="o4-mini", fast_reasoning_effort="low",
            slow_model="o4-mini", slow_reasoning_effort="medium",
            slow_grace_ms=80,
        )
        policy = llm_strategic.WarriorStrategicLLMPolicy(
            llm_dual=dual,
            timeout_ms=3_000,
            fast_transport=fast_transport,
            slow_transport=slow_transport,
        )
        inp = sp.PolicyInput.from_request(_cannon_warrior_board_request(match_id="grace-test"))
        started = time.monotonic()
        try:
            decision = policy.decide(inp)
            elapsed_ms = (time.monotonic() - started) * 1000.0
        finally:
            release_slow.set()

        self.assertEqual(decision.metadata["generator_kind"], "llm")
        self.assertEqual(decision.metadata["dual_model"]["selected"], "fast")
        self.assertEqual(decision.metadata["dual_model"]["branches"]["slow"], "grace_exceeded")
        self.assertEqual(decision.metadata["dual_model"]["slow_grace_ms"], 80)
        # Must finish well before full 3000ms deadline!
        self.assertLess(elapsed_ms, 1_000.0)
        # Winning fast branch updates confirmed cross-turn advice cleanly.
        policy.observe_plan_report(inp.contract_id, inp.request_id, confirmed=True)
        next_req = _cannon_warrior_board_request(match_id="grace-test", turn=7, decision_seq=2)
        next_ctx = next_req["payload"]["snapshot"]["context"]
        next_ctx["controller_session_id"] = inp.context["controller_session_id"]
        next_req["payload"]["snapshot"]["control"]["controller_session_id"] = inp.context["controller_session_id"]
        from mono_gameplay import decision_protocol_v2 as wire
        next_ctx["decision_fingerprint"] = wire.snapshot_fingerprint(next_req["payload"]["snapshot"])
        for row in next_req["payload"]["snapshot"]["legal_actions"]:
            row["candidate_id"] = wire.candidate_id(next_ctx, row["action"])
        next_inp = sp.PolicyInput.from_request(next_req)
        ctx = policy._memory.snapshot_for(next_inp)
        self.assertEqual(ctx, {"source_turn": 5, "next_turn_plan": "下回合保持压制"})

    def test_slow_completing_within_grace_window_wins_over_earlier_fast(self):
        def slow_transport(_payload, _timeout):
            time.sleep(0.04)
            return {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text",
                            "text": p.canonical({"picks": [1, 0], "reason": "慢路宽限窗内胜出", "next_turn_plan": "保留火炮耐久"}).decode()}]}],
            }

        def fast_transport(_payload, _timeout):
            return {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text",
                            "text": p.canonical({"picks": [0], "reason": "快路备选", "next_turn_plan": "快路不应覆盖记忆"}).decode()}]}],
            }

        dual = sp.DualModelConfig(
            fast_model="o4-mini", fast_reasoning_effort="low",
            slow_model="o4-mini", slow_reasoning_effort="medium",
            slow_grace_ms=500,
        )
        policy = llm_strategic.WarriorStrategicLLMPolicy(
            llm_dual=dual,
            timeout_ms=3_000,
            fast_transport=fast_transport,
            slow_transport=slow_transport,
        )
        inp = sp.PolicyInput.from_request(_cannon_warrior_board_request(match_id="grace-win"))
        decision = policy.decide(inp)
        self.assertEqual(decision.metadata["dual_model"]["selected"], "slow")
        self.assertEqual(decision.metadata["dual_model"]["selection_reason"], "preferred_valid_within_grace")
        self.assertEqual(len(decision.steps), 2)
        policy.observe_plan_report(inp.contract_id, inp.request_id, confirmed=True)
        next_req = _cannon_warrior_board_request(match_id="grace-win", turn=7, decision_seq=2)
        next_ctx = next_req["payload"]["snapshot"]["context"]
        next_ctx["controller_session_id"] = inp.context["controller_session_id"]
        next_req["payload"]["snapshot"]["control"]["controller_session_id"] = inp.context["controller_session_id"]
        from mono_gameplay import decision_protocol_v2 as wire
        next_ctx["decision_fingerprint"] = wire.snapshot_fingerprint(next_req["payload"]["snapshot"])
        for row in next_req["payload"]["snapshot"]["legal_actions"]:
            row["candidate_id"] = wire.candidate_id(next_ctx, row["action"])
        next_inp = sp.PolicyInput.from_request(next_req)
        ctx = policy._memory.snapshot_for(next_inp)
        self.assertEqual(ctx, {"source_turn": 5, "next_turn_plan": "保留火炮耐久"})

    def test_invalid_slow_multi_step_plan_falls_over_to_valid_fast_and_each_policy_keeps_native_fallback(self):
        # 1. warrior_llm_v7: slow returns illegal [end_turn, attack], validator rejects it -> fast wins!
        dual = sp.DualModelConfig(slow_grace_ms=200)
        v7 = llm_strategic.WarriorStrategicLLMPolicy(
            llm_dual=dual,
            slow_transport=lambda _p, _t: _responses_plan([4, 0], "非法end_turn前缀"),
            fast_transport=lambda _p, _t: _responses_plan([2], "快路合法直伤。计划：控场"),
        )
        w_inp = sp.PolicyInput.from_request(_cannon_warrior_board_request(match_id="validator-failover"))
        d_v7 = v7.decide(w_inp)
        self.assertEqual(d_v7.metadata["dual_model"]["selected"], "fast")
        self.assertEqual(d_v7.metadata["dual_model"]["branches"]["slow"], "invalid_plan_end_turn_prefix")

        # 2. Both fail -> warrior_llm_v7 falls back to beam, arena_play falls back to arena heuristic!
        def fail(_p, _t):
            raise TimeoutError("boom")

        v7_fb = llm_strategic.WarriorStrategicLLMPolicy(llm_dual=dual, slow_transport=fail, fast_transport=fail)
        d_wfb = v7_fb.decide(w_inp)
        self.assertEqual(d_wfb.metadata["generator_kind"], "beam_fallback")
        self.assertEqual(d_wfb.metadata["dual_model"]["selected"], "fallback")

        ap_fb = arena_play.ArenaPlayPolicy(llm_dual=dual, slow_transport=fail, fast_transport=fail)
        a_inp = sp.PolicyInput.from_request(_arena_request())
        d_afb = ap_fb.decide(a_inp)
        self.assertEqual(d_afb.metadata["generator_kind"], "deterministic_fallback")
        self.assertEqual(d_afb.metadata["dual_model"]["selected"], "fallback")

        # 3. arena_play succeeds on dual client without writing any arena-specific concurrency code
        ap_ok = arena_play.ArenaPlayPolicy(
            llm_dual=dual,
            slow_transport=lambda _p, _t: _responses_plan([0], "竞技场慢路"),
            fast_transport=lambda _p, _t: _responses_plan([0], "竞技场快路"),
        )
        d_aok = ap_ok.decide(a_inp)
        self.assertEqual(d_aok.metadata["generator_kind"], "llm")
        self.assertEqual(d_aok.metadata["dual_model"]["selected"], "slow")

    def test_all_dual_capable_policies_resolve_cli_parse_and_reopen_roundtrip(self):
        for policy_name in ("warrior_llm_v8", "warrior_llm_v7", "warrior_llm_v6", "arena_play", "general_llm"):
            with self.subTest(policy=policy_name):
                args = service_stack.build_parser().parse_args([
                    "start", "--default-policy", policy_name,
                    "--llm-slow-model", "o4-mini", "--llm-slow-reasoning-effort", "medium",
                    "--llm-fast-model", "o4-mini", "--llm-fast-reasoning-effort", "low",
                    "--llm-slow-grace-ms", "2500",
                ])
                roles = sp.DualModelConfig(**sp.dual_model_overrides(args))
                self.assertEqual(roles.slow_grace_ms, 2500)
                pol, _ = sp.resolve_policy(policy_name, llm_dual=roles)
                self.assertIsInstance(pol.client, llm_client.DualCompactPlanClient)
                cfg = pol.descriptor().config
                self.assertEqual(cfg["dual_models"]["slow_grace_ms"], 2500)
                self.assertEqual(cfg["dual_models"]["fast"]["reasoning_effort"], "low")
                self.assertEqual(cfg["dual_models"]["slow"]["reasoning_effort"], "medium")

                with TemporaryDirectory(dir=p.ROOT / "local") as tmp:
                    records = Path(tmp)
                    catalog = policy_service.PolicyCatalog(records, default_backend=policy_name, llm_dual=roles)
                    state = catalog.select(policy_name)
                    key, reopened = catalog.reopen(records / "policy-catalog" / policy_name, state.marker)
                    self.assertTrue(key.startswith("resume_"))
                    self.assertEqual(reopened.marker, state.marker)


if __name__ == "__main__":
    unittest.main()
