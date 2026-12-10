"""Automated offline tests for the unified Cannon Warrior policy benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mono_gameplay import decision_protocol_v1 as p, policy_api as sp
from mono_gameplay.policies.arena_play import ArenaPlayPolicy
from mono_gameplay.policies import compact_player_view_v1 as v1
from mono_gameplay.policies import compact_player_view_v2 as v2
from mono_gameplay.policies.cannon_warrior import beam
from mono_gameplay.policies.cannon_warrior import llm_tactical as tactical_v5
from tools import evaluate_policy_benchmark as bench


class UnifiedPolicyBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = bench.load_benchmark_cases()

    def test_benchmark_covers_all_four_suites_with_clean_snapshots(self):
        self.assertEqual(len(self.cases), 38)
        suites = {row["suite"] for row in self.cases}
        self.assertEqual(suites, set(bench.SUITES))
        case_ids = {row["case_id"] for row in self.cases}
        self.assertIn("classic_hook_discover_engineer", case_ids)
        self.assertIn("classic_crowley_free_slot_with_location", case_ids)
        for row in self.cases:
            raw = json.dumps(row["request"], ensure_ascii=False)
            self.assertNotIn("/Users/", raw)
            self.assertNotIn("local/", raw)
            offered = {
                cand["candidate_id"]
                for cand in row["request"]["payload"]["snapshot"]["legal_actions"]
            }
            acceptable = set(row["acceptable_candidate_ids"])
            self.assertTrue(acceptable)
            self.assertLessEqual(acceptable, offered)
            if row["case_id"] != "v4_rewind_history_s21":
                self.assertLess(acceptable, offered, f"{row['case_id']} must reject at least one bad option")

    def test_report_output_allows_runs_but_rejects_inputs_and_symlink_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve() / "repo"
            root.mkdir()
            with patch.object(bench, "ROOT", root):
                for path in ("local/report.json", "benchmark/llm-tests/arena/runs/new/report.json"):
                    self.assertEqual(bench._report_output_path(Path(path)), root / path)
                for path in ("benchmark/llm-tests/arena/inputs/report.json",
                             "benchmark/llm-tests/arena/manifest.json",
                             "benchmark/llm-tests/arena/runs/../inputs/report.json",
                             "docs/report.json"):
                    with self.subTest(path=path), self.assertRaises(ValueError):
                        bench._report_output_path(Path(path))
                with patch.object(sp, "resolve_policy") as resolve:
                    with self.assertRaises(ValueError):
                        bench.main(["--output", "benchmark/llm-tests/arena/manifest.json"])
                    resolve.assert_not_called()
                outside = root.parent / "outside"
                outside.mkdir()
                runs = root / "benchmark/llm-tests/arena/runs"
                runs.parent.mkdir(parents=True)
                runs.symlink_to(outside, target_is_directory=True)
                with self.assertRaises(ValueError):
                    bench._report_output_path(runs / "report.json")

    def test_compact_v2_closes_all_benchmark_cases_while_v1_exhibits_known_history_gaps(self):
        v1_failures: list[str] = []
        for row in self.cases:
            inp = sp.PolicyInput.from_request(row["request"])
            built_v2 = v2.build_compact_request(inp, list(inp.legal_actions))
            self.assertLessEqual(built_v2.input_bytes, v2.MAX_INPUT_BYTES)
            self.assertEqual(len(built_v2.index_to_candidate_id), len(inp.legal_actions))
            try:
                v1.build_compact_request(inp, list(inp.legal_actions))
            except p.DecisionError:
                v1_failures.append(row["case_id"])
        self.assertEqual(
            sorted(v1_failures),
            ["v4_overload_history_s10", "v4_rewind_history_s21"],
        )

    def test_beam_policy_passes_all_consolidated_classic_beam_cases(self):
        beam_cases = bench.load_benchmark_cases(beam_modeled_only=True)
        self.assertEqual(len(beam_cases), 9)
        report = bench.evaluate_policy_on_benchmark(beam.WarriorBeamPolicy(seed=42), beam_cases)
        self.assertEqual(report["passed"], 9)
        self.assertEqual(report["fallbacks"], 0)

        rewind_case = [row for row in self.cases if row["case_id"] == "v4_rewind_history_s21"]
        rewind_report = bench.evaluate_policy_on_benchmark(beam.WarriorBeamPolicy(seed=42), rewind_case)
        self.assertEqual(rewind_report["fallbacks"], 1)
        self.assertEqual(rewind_report["passed"], 0)

    def test_evaluator_scores_llm_v5_and_rejects_fallback_when_required(self):
        sample_cases = self.cases[:4]
        case_by_req_id = {row["request"]["request_id"]: row for row in sample_cases}

        def perfect_transport(payload, _timeout):
            user_obj = json.loads(payload["input"][1]["content"][0]["text"])
            # Pick the first acceptable index for whichever case is currently evaluated
            return {
                "status": "completed",
                "output": [{
                    "type": "message",
                    "content": [{
                        "type": "output_text",
                        "text": p.canonical({"pick": pick_queue.pop(0), "reason": "ok"}).decode(),
                    }],
                }],
            }

        pick_queue = []
        for row in sample_cases:
            offered = [c["candidate_id"] for c in row["request"]["payload"]["snapshot"]["legal_actions"]]
            good_cid = row["acceptable_candidate_ids"][0]
            pick_queue.append(offered.index(good_cid))

        pol_ok = tactical_v5.WarriorTacticalLLMPolicy(transport=perfect_transport)
        ok_report = bench.evaluate_policy_on_benchmark(pol_ok, sample_cases)
        self.assertEqual(ok_report["passed"], 4)
        self.assertEqual(ok_report["fallbacks"], 0)

        # Even if Beam fallback happens to pick an acceptable candidate, require_no_fallback fails the case
        good_cid_0 = sample_cases[0]["acceptable_candidate_ids"][0]
        beam_good = sp.PolicyDecision.act(good_cid_0, reason="beam", metadata={"generator_kind": "beam_search"})
        pol_fb = tactical_v5.WarriorTacticalLLMPolicy(
            transport=lambda _p, _t: {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
        )
        with patch.object(beam.WarriorBeamPolicy, "decide", return_value=beam_good):
            fb_report = bench.evaluate_policy_on_benchmark(pol_fb, [sample_cases[0]])
        self.assertEqual(fb_report["fallbacks"], 1)
        self.assertEqual(fb_report["passed"], 0)



class ArenaPolicyBenchmarkTests(unittest.TestCase):
    def test_lethal_is_scored_but_reasoning_cases_require_review(self):
        cases = {case["case_id"]: case for case in bench.load_benchmark_cases(suites=(bench.ARENA_SUITE,))}
        lethal = cases["choice_buff_lethal"]
        reborn = cases["split_damage_reborn"]
        deathrattle = cases["deathrattle_trigger_timing"]
        attack_first = cases["damage_deathrattle_attack_first"]
        policy = ArenaPlayPolicy()
        inp = sp.PolicyInput.from_request(lethal["request"])
        mapping = policy._build_request(inp, inp.legal_actions).index_to_candidate_id
        buff_id, = lethal["acceptable_candidate_ids"]
        servants_id = next(c["candidate_id"] for c in inp.legal_actions if c["action"]["entity_ids"] == [72])
        inp = sp.PolicyInput.from_request(attack_first["request"])
        attack_mapping = policy._build_request(inp, inp.legal_actions).index_to_candidate_id
        attack_id = next(c["candidate_id"] for c in inp.legal_actions if c["action"] == {
            "kind": "attack", "source_entity_id": 30, "target_entity_id": 20,
        })
        removal_id = next(c["candidate_id"] for c in inp.legal_actions if c["action"]["kind"] == "cast_spell")

        def replay(cases, picks):
            replies = iter(picks)

            def transport(payload, _timeout):
                sent = json.dumps(payload, ensure_ascii=False)
                self.assertNotIn("review_checks", sent)
                self.assertNotIn("acceptable_candidate_ids", sent)
                self.assertNotIn("/Users/", sent)
                return {"status": "completed", "output": [{"type": "message", "content": [{
                    "type": "output_text",
                    "text": p.canonical({"pick": next(replies), "reason": "待审核的选择理由"}).decode(),
                }]}]}

            return bench.evaluate_policy_on_benchmark(ArenaPlayPolicy(transport=transport), cases)

        report = replay([lethal, reborn, deathrattle, attack_first],
                        [mapping.index(buff_id), 0, 0, attack_mapping.index(attack_id)])
        self.assertEqual([r["passed"] for r in report["results"]], [True, None, None, True])
        self.assertEqual((report["passed"], report["scored"], report["needs_review"]), (2, 2, 2))
        self.assertEqual(report["fixture"], bench.ARENA_FIXTURE)
        self.assertEqual(report["results"][1]["review_checks"], reborn["review_checks"])
        self.assertEqual(replay([lethal], [mapping.index(servants_id)])["passed"], 0)
        self.assertEqual(replay([attack_first], [attack_mapping.index(removal_id)])["passed"], 0)

    def test_fallback_does_not_count_as_reason_to_review(self):
        reborn = next(case for case in bench.load_benchmark_cases(suites=(bench.ARENA_SUITE,))
                      if case["case_id"] == "split_damage_reborn")
        policy = ArenaPlayPolicy(transport=lambda *_: {"status": "incomplete",
                                                        "incomplete_details": {"reason": "max_output_tokens"}})
        report = bench.evaluate_policy_on_benchmark(policy, [reborn])
        self.assertIs(report["results"][0]["passed"], False)
        self.assertEqual((report["fallbacks"], report["needs_review"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
