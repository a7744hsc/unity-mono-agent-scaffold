from copy import deepcopy
import json
from pathlib import Path
import unittest

from mono_gameplay import decision_protocol_v1 as p

EXAMPLES = Path(__file__).resolve().parents[1] / "docs/strategy-api/examples"


def example(name):
    return json.loads((EXAMPLES / (name + ".synthetic.json")).read_text())


class StrategyProtocolTests(unittest.TestCase):
    def test_current_definition_metadata_is_additive_strict_and_requires_complete_declared_fields(self):
        request = example("decision-request")
        row = request["observation"]["entities"][-1]
        row.update(definition_source="dynamic", effective_name="Synthetic current name",
                   effective_classes=["mage"], effective_tribes=["pirate"], effective_text="Synthetic effective text.")
        request["observation"]["state_hash"] = p.state_hash(request["observation"])
        p.validate_request(request)
        for mutation in ("source", "tribes", "name", "missing"):
            wrong = deepcopy(request)
            entity = wrong["observation"]["entities"][-1]
            if mutation == "source":
                entity["definition_source"] = "canonical_cache"
            elif mutation == "tribes":
                entity["effective_tribes"] = ["pirate", "pirate"]
            elif mutation == "name":
                entity["effective_name"] = ""
            else:
                del entity["effective_classes"]
            wrong["observation"]["state_hash"] = p.state_hash(wrong["observation"])
            with self.subTest(mutation=mutation), self.assertRaises(p.DecisionError):
                p.validate_request(wrong)

    def test_terminal_or_opponent_turn_never_becomes_a_decision_request(self):
        for phase in ("terminal", "opponent_turn"):
            request = example("decision-request")
            request["observation"].update(phase=phase, active_side="opponent" if phase == "opponent_turn" else None)
            request["observation"]["state_hash"] = p.state_hash(request["observation"])
            with self.subTest(phase=phase), self.assertRaises(p.DecisionError) as error:
                p.validate_request(request)
            self.assertEqual(error.exception.code, "INVALID_RESPONSE")

    def test_all_contract_examples_and_complete_request(self):
        for path in EXAMPLES.glob("*.json"):
            p.validate(json.loads(path.read_text()))
        p.validate_request(example("decision-request"))
        for name in ("decision-single", "decision-sequence", "decision-wait", "decision-stop"):
            p.validate_response(example(name), example("decision-request"))
        p.validate_report(example("execution-report"), example("decision-sequence"))
        p.validate_end(example("match-end"))

    def test_duplicate_keys_nonfinite_invalid_utf8_and_limits(self):
        for body in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}', b'{"x":', b'\xff'):
            with self.subTest(body=body), self.assertRaises(p.DecisionError):
                p.loads(body)
        with self.assertRaises(p.DecisionError):
            p.loads(b" " * 11, 10)

    def test_integer_fields_reject_float_and_boolean(self):
        for value in (True, 1.0, -1):
            request = example("decision-request")
            request["decision_seq"] = value
            with self.subTest(value=value), self.assertRaises(p.DecisionError):
                p.validate_request(request)

    def test_unknown_fields_and_hidden_opponent_identities_never_pass(self):
        for mutation in ("field", "hidden", "unreferenced", "duplicate", "bad_zone"):
            request = example("decision-request")
            obs = request["observation"]
            if mutation == "field":
                request["native_pointer"] = "0x1234"
            elif mutation == "hidden":
                obs["entities"][1].update(zone="hand", visibility="self")
            elif mutation == "unreferenced":
                obs["entities"].append({**deepcopy(obs["entities"][-1]), "entity_id": 99})
            elif mutation == "duplicate":
                obs["entities"].append(deepcopy(obs["entities"][-1]))
            else:
                obs["self"]["board_entity_ids"] = [42]
            obs["state_hash"] = p.state_hash(obs)
            with self.subTest(mutation=mutation), self.assertRaises(p.DecisionError):
                p.validate_request(request)

    def test_complete_profile_not_null_shaped_success(self):
        for field in ("health", "armor"):
            request = example("decision-request")
            request["observation"]["entities"][0]["attributes"][field] = None
            request["observation"]["state_hash"] = p.state_hash(request["observation"])
            with self.subTest(field=field), self.assertRaises(p.DecisionError) as error:
                p.validate_request(request)
            self.assertEqual(error.exception.code, "strategy_state_incomplete")
        for field in ("keywords", "effects"):
            request = example("decision-request")
            request["observation"]["entities"][-1][field] = None
            request["observation"]["state_hash"] = p.state_hash(request["observation"])
            with self.subTest(field=field), self.assertRaises(p.DecisionError):
                p.validate_request(request)

    def test_catalog_history_and_positions_must_be_consistent(self):
        for mutation in ("catalog", "history", "position", "hash"):
            request = example("decision-request")
            if mutation == "catalog":
                request["card_catalog"]["cards"].pop()
            elif mutation == "history":
                request["history"]["to_seq"] = 2
            elif mutation == "position":
                request["observation"]["entities"][-1]["position"] = 1
                request["observation"]["state_hash"] = p.state_hash(request["observation"])
            else:
                request["observation"]["turn"] += 1
            with self.subTest(mutation=mutation), self.assertRaises(p.DecisionError):
                p.validate_request(request)

    def test_response_identity_sequences_and_no_substitution(self):
        for mutation in ("request", "observation", "duplicate", "end_first", "unknown", "hero_attack", "first_not_offered"):
            response = example("decision-sequence")
            if mutation == "request":
                response["request_id"] = "old-request"
            elif mutation == "observation":
                response["observation_id"] = "old-observation"
            elif mutation == "duplicate":
                response["actions"][1]["step_id"] = response["actions"][0]["step_id"]
            elif mutation == "end_first":
                response["actions"] = response["actions"][::-1]
            elif mutation == "unknown":
                response["actions"][1]["action"]["source_entity_id"] = 9999
            elif mutation == "hero_attack":
                response["actions"][1]["action"]["source_entity_id"] = 1
            else:
                response["actions"][0]["action"]["placement"] = {"mode": "before_entity", "entity_id": 31}
            with self.subTest(mutation=mutation), self.assertRaises(p.DecisionError):
                p.validate_response(response, example("decision-request"))

    def test_report_never_confirms_or_executes_after_unknown_prefix(self):
        report = example("execution-report")
        report["step_results"][0]["outcome"] = "effect_unknown"
        with self.assertRaises(p.DecisionError):
            p.validate_report(report, example("decision-sequence"))
        report = example("execution-report")
        report["status"] = "completed"
        with self.assertRaises(p.DecisionError):
            p.validate_report(report)

    def test_hash_excludes_envelope_but_not_game_state(self):
        obs = example("decision-request")["observation"]
        hashed = p.state_hash(obs)
        obs.update(observation_id="different", observed_at_ms=9000, remaining_time_ms=12)
        self.assertEqual(hashed, p.state_hash(obs))
        obs["turn"] += 1
        self.assertNotEqual(hashed, p.state_hash(obs))
