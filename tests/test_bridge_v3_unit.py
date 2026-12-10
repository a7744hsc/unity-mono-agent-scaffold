from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import unittest
from unittest.mock import Mock, patch

from mono_gameplay.bridge import dispatcher, runtime
from mono_gameplay.bridge.action_leases import ActionLeaseStore
from mono_probe.process import Identity, ProbeError
from mono_probe.target_lock import assert_owned_host_nonce, hold_target_lock


def _owned_identity() -> Identity:
    return Identity(
        pid=54321,
        uid=os.geteuid(),
        start_seconds=1795000000,
        start_microseconds=42,
        executable="/tmp/v3-owned-host",
    )


class BridgeV3UnitTests(unittest.TestCase):
    def test_missing_or_malformed_owner_nonce_is_rejected_immediately(self):
        for bad in (None, "", "short", "Z" * 64):
            with self.subTest(nonce=bad), self.assertRaises(ProbeError) as err:
                assert_owned_host_nonce(bad)
            self.assertEqual(err.exception.code, "unowned_target_forbidden")
        self.assertEqual(assert_owned_host_nonce("a" * 64), "a" * 64)

    def test_cancelled_attach_is_reported_and_releases_target_lock(self):
        import frida

        device = Mock(type="local")
        device.attach.side_effect = frida.OperationCancelledError("cancelled")
        manifest = {"outputs": {"demo": {"profile": {}}}, "runtime": {"path": "unused"}}
        with patch.object(runtime.BridgeRuntime, "verify_target_alive"),              patch.object(runtime, "build_engine_script_source"),              patch.object(runtime, "TargetProcessLease") as lease,              patch.object(frida, "get_local_device", return_value=device):
            with self.assertRaises(ProbeError) as caught:
                runtime.BridgeRuntime(_owned_identity(), owner_nonce="b" * 64, manifest=manifest)
        self.assertEqual(caught.exception.code, "bridge_attach_cancelled")
        lease.return_value.release.assert_called_once()

    def test_read_rejects_mismatched_request_id(self):
        rt = Mock(profile={"tokens": {}}, _read_lock=Lock())
        rt._rpc.side_effect = [
            {"submitted": True, "expected_generation": 3},
            {"ready": True, "bridge": {"request_id": "previous", "channel": "read.connection"}},
        ]
        spec = runtime.ReadSpec("read.connection", "current", required_roots=())
        with self.assertRaises(ProbeError) as caught:
            runtime.BridgeRuntime.execute_read(rt, spec, timeout_s=0.25)
        self.assertEqual(caught.exception.code, "bridge_read_mismatch")

    def test_wal_action_lease_barriers_and_tamper_refusal(self):
        target = _owned_identity()
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "local") as tmp:
            root = Path(tmp).resolve()
            leases = ActionLeaseStore(root / "control.sqlite", artifacts_dir=root / "receipts")
            claim = leases.claim(target, "scaffold.play_card")
            req_id = claim["request_id"]
            with self.assertRaises(ProbeError) as busy:
                leases.claim(target, "scaffold.end_turn")
            self.assertEqual(busy.exception.code, "action_in_flight")
            leases.finalize(
                req_id,
                outcome_state="unknown",
                dispatch_attempts=1,
                result_payload={"request_id": req_id, "lease_outcome": "unknown"},
            )
            with self.assertRaises(ProbeError) as unk:
                leases.claim(target, "scaffold.play_card")
            self.assertEqual(unk.exception.code, "unresolved_action_barrier")

            # Tampering with preserved receipt blocks op=4 resolution
            artifact = root / "receipts" / f"{req_id}.result.json"
            artifact.write_bytes(artifact.read_bytes() + b" ")
            with self.assertRaises(ProbeError) as tamp:
                leases.resolve_unknown_via_bridge(
                    Mock(target=target),
                    req_id,
                    reason="test",
                    evidence={},
                )
            self.assertEqual(tamp.exception.code, "lease_artifact_tampered")

    def test_dispatcher_four_phase_op_cycle(self):
        now = 0.0
        operations = []

        def advance(_interval):
            nonlocal now
            now += 1.0

        def command(spec, *, host):
            operations.append(spec.operation)
            states = ("ready", "queued", "completed" if now >= 1.0 else "dispatched", "completed")
            return {"bridge": {"snapshot_version": 1, "state": states[spec.operation], "dispatch_attempts": int(spec.operation >= 2)}}

        rt = Mock(target=_owned_identity())
        rt.execute_command.side_effect = command
        leases = Mock()
        leases.claim.return_value = {"request_id": "a" * 32, "sequence": 1}
        leases.finalize.return_value = {"result_relpath": "unused", "result_sha256": "unused"}
        with patch.object(dispatcher, "time", Mock(monotonic=lambda: now, sleep=advance)),              patch.object(dispatcher, "op_quiescent", return_value=True),              patch.object(dispatcher.job_control, "check_stop"):
            result = dispatcher.execute_leased_action(rt, leases, channel="scaffold.play_card")
        self.assertEqual((result["lease_outcome"], result["dispatch_attempt_count"]), ("completed", 1))
        self.assertEqual(operations[:2], [0, 1])
        self.assertEqual(operations[-1], 3)

    def test_target_lock_reentrant_and_releases(self):
        target = _owned_identity()
        with TemporaryDirectory() as tmp:
            with hold_target_lock(target, lock_dir=Path(tmp) / "locks") as l1:
                with hold_target_lock(target, lock_dir=Path(tmp) / "locks") as l2:
                    self.assertEqual(l1.key, l2.key)


if __name__ == "__main__":
    unittest.main()
