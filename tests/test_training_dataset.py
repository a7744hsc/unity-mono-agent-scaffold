from __future__ import annotations

import gzip
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from mono_gameplay import decision_protocol_v1 as p
from mono_gameplay import private_store, policy_service, decision_store, training_dataset
from tests.test_random_policy import _rich_main_snapshot


def read_gzip(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


class TrainingDatasetTest(unittest.TestCase):
    def setUp(self):
        local = p.ROOT / "local"
        local.mkdir(mode=0o700, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=local)
        self.root = Path(self.tmp.name)
        self.slot = self.root / "slot"
        self.controller = self.slot / "controller"
        self.service = self.root / "service"
        self.output = self.slot / "training-episode-v1"

    def tearDown(self):
        self.tmp.cleanup()

    def seed(
        self,
        outcome: str | None = "win",
        *,
        dispatched: bool = True,
        policy: str = "warrior_beam",
        llm_model: str | None = None,
        llm_reasoning_effort: str = "none",
    ) -> None:
        _, request = _rich_main_snapshot()
        match_id = "match-" + "a" * 48
        snapshot = request["payload"]["snapshot"]
        snapshot["context"]["match_id"] = match_id
        candidate = snapshot["legal_actions"][0]
        decision_id, execution_id = "decision-" + "b" * 48, "execution-" + "c" * 48
        response = {
            "schema_version": "2.0", "message_type": "decision_response",
            "request_id": request["request_id"], "contract_id": request["contract_id"],
            "decision_id": decision_id, "decision_context_id": snapshot["context"]["decision_context_id"],
            "status": "act", "wait_ms": 0, "reason": "synthetic-policy-v1: first",
            "actions": [{"step_id": "step-1", "candidate_id": candidate["candidate_id"], "action": candidate["action"]}],
        }
        facts = {
            "dispatch": "dispatched" if dispatched else "not_dispatched",
            "submission": "confirmed" if dispatched else "not_submitted",
            "effect": "confirmed" if dispatched else "unknown",
            "progress": "complete" if dispatched else "awaiting_input",
        }
        receipt = {
            "execution_id": execution_id, "match_id": match_id, "decision_id": decision_id,
            "step_id": "step-1", "controller_session_id": snapshot["context"]["controller_session_id"],
            "connection_generation": snapshot["context"]["connection_generation"], "revision": 0,
            "code": "OK", "facts": facts, "observation_refs": [snapshot["context"]["snapshot_id"]],
            "evidence_refs": ["synthetic"],
        }
        record = {"receipt": receipt, "updates": [], "view": {
            "execution_id": execution_id, "match_id": match_id, "revision": 0,
            "receipt_sha256": "d" * 64, "facts": facts,
            "observation_refs": receipt["observation_refs"], "evidence_refs": ["synthetic"],
        }}

        controller = decision_store.DecisionStore(self.controller)
        with controller.connect() as db:
            db.execute("CREATE TABLE game_adapter_events (sequence INTEGER PRIMARY KEY, event_json TEXT NOT NULL)")
            payloads = [request["payload"], record]
            if outcome:
                payloads.append({"match_id": match_id, "outcome": outcome, "observation_ref": snapshot["context"]["snapshot_id"]})
            for sequence, payload in enumerate(payloads, 1):
                event = {
                    "schema_version": "2.0", "message_type": "event", "contract_id": request["contract_id"],
                    "event_id": f"event-{sequence:048x}", "sequence": sequence, "payload": payload,
                }
                db.execute("INSERT INTO game_adapter_events VALUES(?,?)", (sequence, p.canonical(event).decode()))
        private_store.write(self.controller / "owned-match.json", {
            "epoch": "e" * 64, "mode": "constructed", "queue": "ranked",
            "format": "FT_STANDARD", "deck_id": "1000000001", "mission_id": None,
        })
        if outcome:
            private_store.write(self.slot / "slot-summary.json", {"status": "completed", "outcome": outcome})

        service = policy_service.PolicyServiceState(
            self.service,
            policy=policy,
            seed=7,
            llm_model=llm_model,
            llm_reasoning_effort=llm_reasoning_effort,
        )
        with service.store.connect() as db:
            db.execute("INSERT INTO v2_exchanges VALUES(?,?,?,?)", (
                "/v2/decide", p.canonical(request["request_id"]).decode(),
                p.canonical(request), p.canonical(response).decode(),
            ))
            db.execute("INSERT INTO v2_service_receipts VALUES(?,?)", (execution_id, p.canonical(record).decode()))
            if outcome:
                db.execute("INSERT INTO v2_service_ends VALUES(?,?)", (
                    match_id, p.canonical({
                        "match_id": match_id, "outcome": outcome,
                        "observation_ref": snapshot["context"]["snapshot_id"],
                    }).decode(),
                ))

    def test_completed_episode_supports_all_model_views(self):
        self.seed()
        summary_path = self.slot / "slot-summary.json"
        summary = private_store.read(summary_path)
        summary["training_dataset"] = {"episode_id": "older-derived-export"}
        summary_path.unlink()
        private_store.write(summary_path, summary)
        manifest = training_dataset.export_episode(
            self.controller, self.service, self.output,
            assistance="none", source_commit="1" * 40,
        )
        self.assertEqual(manifest["match"]["terminal_reward"], 1.0)
        self.assertEqual(manifest["policy"]["policy"], "cannon-warrior-beam-v3")
        self.assertIsNone(manifest["provenance"]["source_worktree_dirty"])
        self.assertNotIn("training_dataset", manifest["provenance"]["slot_summary"])
        self.assertTrue(manifest["eligibility"]["offline_rl"])
        self.assertEqual(manifest["counts"]["offline_rl_transitions"], 1)
        decision = read_gzip(self.output / "decisions.jsonl.gz")[0]
        self.assertEqual(decision["slot_encoding"]["status"], "available")
        self.assertEqual(len(decision["slot_encoding"]["action_mask"]), 781)
        self.assertEqual(read_gzip(self.output / "transitions.jsonl.gz")[0]["reward"], 1.0)
        self.assertEqual(len(read_gzip(self.output / "events.jsonl.gz")), 3)

    def test_llm_episode_manifest_records_model_and_reasoning_effort(self):
        self.seed(
            policy="warrior_llm_v4",
            llm_model="gpt-synthetic",
            llm_reasoning_effort="high",
        )
        manifest = training_dataset.export_episode(
            self.controller,
            self.service,
            self.output,
            assistance="none",
            source_commit="1" * 40,
        )
        self.assertEqual(manifest["policy"]["config"]["model"], "gpt-synthetic")
        self.assertEqual(manifest["policy"]["config"]["reasoning_effort"], "high")

    def test_incomplete_and_changed_sources_are_explicit(self):
        self.seed(outcome=None)
        manifest = training_dataset.export_episode(self.controller, self.service, self.output)
        self.assertTrue(manifest["eligibility"]["behavior_cloning"])
        self.assertFalse(manifest["eligibility"]["value_training"])
        self.assertFalse(manifest["eligibility"]["offline_rl"])
        self.assertEqual(manifest, training_dataset.export_episode(self.controller, self.service, self.output))
        with sqlite3.connect(self.service / "strategy.sqlite") as db:
            db.execute("INSERT INTO v2_contracts VALUES(?,?)", ("contract-extra", "{}"))
        self.assertEqual(manifest, training_dataset.export_episode(self.controller, self.service, self.output))
        with sqlite3.connect(self.service / "strategy.sqlite") as db:
            row = db.execute("SELECT response_json FROM v2_exchanges WHERE route='/v2/decide'").fetchone()
            response = json.loads(row[0])
            response["reason"] = "changed-matching-record"
            db.execute(
                "UPDATE v2_exchanges SET response_json=? WHERE route='/v2/decide'",
                (json.dumps(response, sort_keys=True, separators=(",", ":")),),
            )
        with self.assertRaisesRegex(training_dataset.TrainingDatasetError, "different source journals"):
            training_dataset.export_episode(self.controller, self.service, self.output)

    def test_selected_but_not_dispatched_action_is_bc_only(self):
        self.seed(dispatched=False)
        manifest = training_dataset.export_episode(self.controller, self.service, self.output)
        self.assertTrue(manifest["eligibility"]["behavior_cloning"])
        self.assertTrue(manifest["eligibility"]["value_training"])
        self.assertFalse(manifest["eligibility"]["offline_rl"])
        self.assertEqual(manifest["model_views"]["offline_rl"]["status"], "incomplete")
        transition = read_gzip(self.output / "transitions.jsonl.gz")[0]
        self.assertFalse(transition["eligible"])

    def test_multi_step_episode_preserves_intents_without_initial_snapshot_labels(self):
        self.seed(policy="general_llm")
        with sqlite3.connect(self.service / "strategy.sqlite") as db:
            body, response_json = db.execute("SELECT body,response_json FROM v2_exchanges").fetchone()
            request, response = json.loads(body), json.loads(response_json)
            first = response["actions"][0]
            other = next(row for row in request["payload"]["snapshot"]["legal_actions"]
                         if row["candidate_id"] != first["candidate_id"])
            tail = {"step_id": "step-2", "candidate_id": None, "action": other["action"]}
            response["actions"].append(tail)
            db.execute("UPDATE v2_exchanges SET response_json=?", (json.dumps(response),))

        manifest = training_dataset.export_episode(self.controller, self.service, self.output)
        decision = read_gzip(self.output / "decisions.jsonl.gz")[0]
        self.assertEqual(decision["policy_decision"]["actions"], [first, tail])
        self.assertEqual(decision["labels"]["selected_candidate_ids"], [first["candidate_id"]])
        self.assertIsNone(decision["execution_records"][1])
        self.assertFalse(manifest["eligibility"]["offline_rl"])

        invalid = deepcopy(response)
        invalid["actions"][1]["candidate_id"] = other["candidate_id"]
        with sqlite3.connect(self.service / "strategy.sqlite") as db:
            db.execute("UPDATE v2_exchanges SET response_json=?", (json.dumps(invalid),))
        with self.assertRaisesRegex(training_dataset.TrainingDatasetError, "Future steps"):
            training_dataset.export_episode(self.controller, self.service, self.slot / "invalid-export")


if __name__ == "__main__":
    unittest.main()
