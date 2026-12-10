from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from mono_gameplay import decision_debug as debug, job_progress as progress
from mono_gameplay import decision_protocol_v1 as p
from mono_probe.process import ProbeError


class DebugEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(patch.object(p, "ROOT", self.root))
        self.patches.enter_context(patch.object(debug, "LOCAL", self.root / "local/debug"))
        self.stream = io.StringIO()

    def test_default_info_suppresses_debug_trace_while_explicit_debug_saves_exact_internal_state(self):
        # Normal runs default to level='info' and write zero debug trace files
        default_trace = debug.Trace("synthetic-default")
        self.assertFalse(default_trace.enabled)
        self.assertIsNone(default_trace.record("poll", {"bridge": {"state": "ready"}}))
        self.assertFalse(default_trace.path.exists())
        self.assertEqual(default_trace.export()["level"], "info")

        value = {"bridge": {"state": "rejected", "reason": "game_not_running",
                           "debug": {"observation": {"state_at_read": 3, "local_playstate": 2, "opponent_playstate": 3}}},
                 "native": {"error": 0, "sequence": 7}}
        with progress.Timeline(self.root / "timeline", level="debug", stream=self.stream):
            trace = debug.Trace("synthetic-native", target={"scope": "synthetic"}, request_id="a" * 32)
            path = trace.record("poll", value)
        self.assertIsNotNone(path)
        row = json.loads(path.read_text())
        self.assertEqual(row["level"], "debug")
        self.assertEqual(row["value"], value)
        self.assertFalse(row["fresh_game_read_performed_by_logger"])
        self.assertFalse(row["game_input_sent_by_logger"])
        self.assertIn("内部调试状态", self.stream.getvalue())
        self.assertIn("state_at_read", self.stream.getvalue())
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)

    def test_explicit_info_and_warning_disable_extra_native_trace_without_overwriting_previous_debug(self):
        trace = debug.Trace("synthetic", level="debug")
        path = trace.record("status", {"bridge": None})
        before = path.read_bytes()
        with progress.Timeline(self.root / "timeline", level="info", stream=self.stream):
            quiet = debug.Trace("synthetic-info")
            self.assertIsNone(quiet.record("poll", {"bridge": {"state": "ready"}}))
            self.assertFalse(quiet.path.exists())
        with progress.Timeline(self.root / "timeline", level="warning", stream=self.stream):
            warn_trace = debug.Trace("synthetic-warn")
            self.assertIsNone(warn_trace.record("poll", {"bridge": {"state": "ready"}}))
            self.assertFalse(warn_trace.path.exists())
            self.assertEqual(warn_trace.export()["level"], "info")
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(quiet.export()["level"], "info")
        self.assertIsNone(quiet.export()["file"])
        with self.assertRaises(ProbeError):
            debug.Trace("synthetic", level="verbose")

    def test_bounds_fail_explicitly_and_preserve_the_complete_prior_records(self):
        trace = debug.Trace("synthetic", level="debug")
        path = trace.record("status", {"data": "one"})
        before = path.read_bytes()
        with patch.object(debug, "MAX_TRACE_RECORDS", 1):
            with self.assertRaises(ProbeError) as error:
                trace.record("poll", {"data": "two"})
        self.assertEqual(error.exception.code, "decision_debug_budget")
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(trace.export()["complete"])
        self.assertEqual(trace.export()["records"], 1)
        self.assertEqual(trace.export()["error"]["stage"], "poll")
        with patch.object(debug, "MAX_RECORD_BYTES", 10), self.assertRaises(ProbeError):
            debug.Trace("synthetic", level="debug").record("poll", {"data": "oversized"})
        invalid = debug.Trace("synthetic", level="debug")
        with self.assertRaises(ProbeError):
            invalid.record("poll", {"value": float("nan")})
        self.assertFalse(invalid.export()["complete"])
        self.assertEqual(invalid.export()["error"]["code"], "decision_debug_encoding")

    def test_trace_cannot_append_to_a_public_file_or_follow_a_link(self):
        trace = debug.Trace("synthetic", level="debug")
        path = trace.record("status", {})
        before = path.read_bytes()
        os.chmod(path, 0o644)
        with self.assertRaises(ProbeError) as error:
            trace.record("poll", {})
        self.assertEqual(error.exception.code, "decision_debug_privacy")
        self.assertEqual(path.read_bytes(), before)

    def test_source_reference_keeps_exact_hashes_and_rejects_a_missing_source(self):
        source = self.root / "local/original.json"
        source.parent.mkdir()
        source.write_text('{"state":3}\n')
        with progress.Timeline(self.root / "timeline", stream=self.stream) as timeline:
            debug.reference("component", source, expected_epoch="b" * 64)
            with self.assertRaises(ProbeError):
                debug.reference("component", self.root / "missing.json")
        row = json.loads(timeline.path.read_text())
        self.assertEqual(row["source"], "local/original.json")
        self.assertEqual(row["expected_epoch"], "b" * 64)
        self.assertEqual(len(row["sha256"]), 64)

