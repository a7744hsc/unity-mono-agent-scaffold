import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from mono_gameplay import game_observation
from mono_gameplay import job_progress as progress, decision_protocol_v1 as p
from tests.test_decision_protocol_v1 import example


class TimelineTests(unittest.TestCase):
    def test_action_summary_uses_current_instance_name_without_changing_the_shared_catalog(self):
        frame = game_observation.from_request(example("decision-request"))
        row = next(item for item in frame.observation["entities"] if item["entity_id"] == 31)
        row["effective_name"] = "Synthetic changed instance"
        summary = progress.action_summary({"kind": "attack", "source_entity_id": 31, "target_entity_id": 2}, frame)
        self.assertIn("Synthetic changed instance (#31)", summary)
        self.assertNotEqual(next(item for item in frame.catalog["cards"] if item["card_id"] == row["card_id"])["name"],
                            row["effective_name"])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stream = io.StringIO()

    def events(self, path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_info_shows_actions_not_debug_details_but_records_both(self):
        with progress.Timeline(self.root / "run", level="info", stream=self.stream) as timeline:
            progress.emit("model_request", request_id="synthetic-request", budget_ms=1000)
            progress.emit("step_dispatch", step="1/1", action="结束回合", synthetic=True)
            progress.emit("step_result", step="1/1", outcome="not_dispatched", code="STATE_STALE")
            progress.emit("session_stopped", code="EFFECT_UNKNOWN")
            self.assertIn("结束回合", self.stream.getvalue())
            self.assertNotIn("请求策略", self.stream.getvalue())
            self.assertIn("未派发", self.stream.getvalue())
            self.assertIn("尚未确认派发", self.stream.getvalue())
            self.assertIn("WARNING", self.stream.getvalue())
            # The event file must be readable before closing the timeline.
            events = self.events(timeline.path)
            self.assertEqual([row["level"] for row in events], ["debug", "info", "info", "warning"])
        self.assertEqual(timeline.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(timeline.directory.stat().st_mode & 0o777, 0o700)

        warn_stream = io.StringIO()
        with progress.Timeline(self.root / "run-warn", level="warning", stream=warn_stream):
            progress.emit("model_request", request_id="synthetic-request", budget_ms=1000)
            progress.emit("step_dispatch", step="1/1", action="结束回合", synthetic=True)
            progress.emit("session_stopped", code="EFFECT_UNKNOWN")
        self.assertNotIn("结束回合", warn_stream.getvalue())
        self.assertNotIn("请求策略", warn_stream.getvalue())
        self.assertIn("WARNING", warn_stream.getvalue())

    def test_debug_includes_http_details_and_immediate_flushes(self):
        stream = Mock()
        with progress.Timeline(self.root / "run", level="debug", stream=stream):
            progress.emit("model_request", request_id="synthetic-request", budget_ms=1000)
            progress.emit("notify_ack", notification="execution_report", event_id="synthetic-event", status="accepted")
        rendered = "".join(str(call.args[0]) for call in stream.write.call_args_list)
        self.assertIn("DEBUG 请求策略", rendered)
        self.assertIn("反馈已确认", rendered)
        self.assertEqual(stream.flush.call_count, 2)

    def test_json_progress_is_valid_jsonl_with_level_and_monotonic_sequence(self):
        with progress.Timeline(self.root / "run", mode="json", level="debug", stream=self.stream,
                               clock=Mock(side_effect=[10, 10.1, 10.2])) as timeline:
            progress.emit("capture_start")
            progress.emit("step_result", outcome="effect_unknown", message="\x1b[31m\nuntrusted")
        events = [json.loads(line) for line in self.stream.getvalue().splitlines()]
        self.assertEqual([row["seq"] for row in events], [1, 2])
        self.assertEqual([row["elapsed_ms"] for row in events], [100, 200])
        self.assertEqual(events, self.events(timeline.path))
        self.assertNotIn("\x1b", self.stream.getvalue())

    def test_quiet_mode_preserves_all_events_without_terminal_output(self):
        with progress.Timeline(self.root / "run", mode="off", stream=self.stream) as timeline:
            progress.emit("capture_start")
            progress.emit("session_stopped", code="EFFECT_UNKNOWN")
        self.assertEqual(self.stream.getvalue(), "")
        self.assertEqual(len(self.events(timeline.path)), 2)

    def test_each_invocation_preserves_prior_event_file(self):
        with progress.Timeline(self.root / "run", stream=self.stream) as first:
            progress.emit("run_start", mode="synthetic")
        original = first.path.read_bytes()
        with progress.Timeline(self.root / "run", stream=self.stream) as second:
            progress.emit("run_done", status="completed")
        self.assertNotEqual(first.path, second.path)
        self.assertEqual(first.path.read_bytes(), original)
        self.assertEqual(self.events(second.path)[0]["seq"], 1)

    def test_context_is_restored_after_exception(self):
        with self.assertRaises(RuntimeError), progress.Timeline(self.root / "run", stream=self.stream):
            progress.emit("run_start", mode="synthetic")
            raise RuntimeError("synthetic interrupt")
        self.assertIsNone(progress.CURRENT.get())
        progress.emit("run_done", status="completed")

    def test_terminal_control_sequences_and_multiline_values_are_escaped(self):
        with progress.Timeline(self.root / "run", stream=self.stream):
            progress.emit("step_result", action="name\x1b[2J\r\n\u202e\u2028", outcome="effect_unknown")
        text = self.stream.getvalue()
        self.assertEqual(len(text.splitlines()), 1)
        for control in ("\x1b", "\r", "\u202e", "\u2028"):
            self.assertNotIn(control, text)
        self.assertIn("禁止重发", text)
        self.assertIn("\\u001b", text)

    def test_broken_output_is_explicit_not_a_silent_success(self):
        stream = Mock()
        stream.write.side_effect = BrokenPipeError("synthetic closed terminal")
        with progress.Timeline(self.root / "run", stream=stream) as timeline, self.assertRaises(p.DecisionError) as error:
            progress.emit("step_dispatch", action="结束回合")
        self.assertEqual(error.exception.code, "job_progress_write")
        self.assertEqual(self.events(timeline.path)[0]["event"], "step_dispatch")

    def test_action_names_keep_exact_entity_and_target_ids(self):
        frame = game_observation.from_request(example("decision-request"))
        for action in frame.candidates:
            with self.subTest(kind=action["kind"]):
                summary = progress.action_summary(action, frame)
                for key in ("source_entity_id", "target_entity_id"):
                    if action.get(key) is not None:
                        self.assertIn(f"#{action[key]}", summary)



if __name__ == "__main__":
    unittest.main()
