import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from offline_il.catalog import import_edges, import_index, local_output
from offline_il.tooling import DOTNET, ILSPY, LOCAL, ROOT, environment, run_tool


@unittest.skipUnless(DOTNET.is_file() and ILSPY.is_file(), "Optional project-local .NET/ILSpy toolchain absent.")
class OfflineILTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for project in ("metadata/MetadataIndex.csproj", "fixture/Fixture.csproj"):
            run_tool("dotnet", [
                "build", "offline_il/" + project, "--artifacts-path", "local/offline-il/build",
                "-c", "Release", "--disable-build-servers",
                "-p:RestoreConfigFile=" + str(ROOT / "offline_il/NuGet.Config"), "--nologo", "-v:q",
            ])
        cls.indexer = LOCAL / "build/bin/MetadataIndex/release/MetadataIndex.dll"
        cls.fixture = LOCAL / "build/bin/Fixture/release/Fixture.dll"

    def setUp(self):
        (LOCAL / "test-runs").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=LOCAL / "test-runs")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def index(self):
        output = self.directory / "fixture.jsonl"
        run_tool("dotnet", [str(self.indexer), "index", str(self.fixture)], output)
        return output, [json.loads(line) for line in output.read_text().splitlines()]

    def test_metadata_signatures_and_identity_are_decoded_without_execution(self):
        _, rows = self.index()
        identity = rows[0]
        self.assertEqual(identity["name"], "Fixture")
        self.assertEqual(identity["sha256"], hashlib.sha256(self.fixture.read_bytes()).hexdigest())
        self.assertRegex(identity["mvid"], r"^[0-9a-f-]{36}$")
        self.assertEqual(identity["type_count"], sum(row["kind"] == "type" for row in rows))
        types = {row["name"] for row in rows if row["kind"] == "type"}
        self.assertIn("Synthetic.State`1", types)
        self.assertIn("Synthetic.State`1+Entity", types)
        methods = {row["name"]: row for row in rows if row["kind"] == "method"}
        self.assertIn(".cctor", methods)
        self.assertEqual(methods["Echo"]["signature"],
                         "!!0 Synthetic.State`1::Echo``1(!!0&)")
        self.assertGreater(methods["Advance"]["rva"], 0)
        self.assertTrue(all(row["token"].startswith("0x") for row in rows[1:]))

    def test_cil_calls_and_field_accesses_keep_verified_tokens_and_offsets(self):
        source, rows = self.index()
        database = self.directory / "catalog.sqlite"
        import_index(source, database)
        output = self.directory / "edges.jsonl"
        run_tool("dotnet", [str(self.indexer), "edges", str(self.fixture), "Synthetic.State`1"], output)
        records = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(records[0]["kind"], "edge_scope")
        self.assertEqual(records[0]["sha256"], rows[0]["sha256"])
        self.assertEqual(records[-1]["kind"], "edge_complete")
        edges = [row for row in records if row["kind"] == "edge"]
        advance = next(row for row in rows if row["kind"] == "method" and row["name"] == "Advance")
        relevant = [row for row in edges if row["source_token"] == advance["token"]]
        self.assertTrue(any("::Reset()" in row["target_signature"] for row in relevant))
        self.assertTrue(any(row["opcode"] == "stfld" and "::Turn" in row["target_signature"] for row in relevant))
        self.assertTrue(all(row["il_offset"].startswith("IL_") for row in relevant))
        report = import_edges(output, database)
        self.assertEqual(report["imported_edges"], len(edges))
        with sqlite3.connect(database) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM edges").fetchone()[0], len(edges))

    def test_official_ilspy_reconstructs_a_fixture_method_not_just_metadata(self):
        _, rows = self.index()
        reset = next(row for row in rows if row["kind"] == "method" and row["name"] == "Reset")
        output = self.directory / "Reset.cs"
        run_tool("ilspy", ["-m", reset["token"], str(self.fixture)], output)
        code = output.read_text()
        self.assertIn("void Reset()", code)
        self.assertIn("Turn = 0;", code)
        self.assertNotIn("could not", code.lower())

    def test_unknown_type_and_invalid_pe_fail_without_publishing_partial_output(self):
        for parameters in (
            ["edges", str(self.fixture), "Synthetic.DoesNotExist"],
            ["index", str(ROOT / "offline_il/NuGet.Config")],
        ):
            output = self.directory / "failure.jsonl"
            with self.subTest(parameters=parameters), self.assertRaises(RuntimeError):
                run_tool("dotnet", [str(self.indexer)] + parameters, output)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_name(output.name + ".partial").exists())

    def test_incomplete_index_cannot_look_like_empty_success(self):
        source, rows = self.index()
        source.write_text(json.dumps(rows[0]) + "\n")
        destination = self.directory / "incomplete.sqlite"
        with self.assertRaisesRegex(ValueError, "incomplete"):
            import_index(source, destination)
        self.assertFalse(destination.exists())

    def test_edges_from_another_source_signature_are_not_silently_accepted(self):
        source, rows = self.index()
        destination = self.directory / "catalog.sqlite"
        import_index(source, destination)
        edges = self.directory / "bad-edges.jsonl"
        edges.write_text(json.dumps({
            "kind": "edge_scope", "mvid": rows[0]["mvid"], "sha256": rows[0]["sha256"],
            "selected_types": ["Synthetic.State`1"],
        }) + "\n" + json.dumps({
            "kind": "edge", "source_token": "0x06000001", "source_signature": "wrong source",
            "il_offset": "IL_0000", "opcode": "call", "target_token": "0x06000001",
            "target_kind": "MethodDefinition", "target_signature": "wrong target",
        }) + "\n")
        with self.assertRaisesRegex(ValueError, "authenticated"):
            import_edges(edges, destination)

    def test_il_scope_hash_and_completeness_are_not_assumed_from_matching_tokens(self):
        source, _ = self.index()
        destination = self.directory / "catalog.sqlite"
        import_index(source, destination)
        edges = self.directory / "edges.jsonl"
        run_tool("dotnet", [str(self.indexer), "edges", str(self.fixture), "Synthetic.State`1"], edges)
        original = edges.read_text()
        rows = [json.loads(line) for line in original.splitlines()]
        rows[0]["sha256"] = "0" * 64
        edges.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        with self.assertRaisesRegex(ValueError, "MVID/SHA256"):
            import_edges(edges, destination)
        edges.write_text("\n".join(original.splitlines()[:-1]) + "\n")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            import_edges(edges, destination)
        with sqlite3.connect(destination) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM edges").fetchone()[0], 0)

    def test_identity_only_emits_mvid_and_counts_without_member_inventory(self):
        output = self.directory / "identity.json"
        run_tool("dotnet", [str(self.indexer), "identity", str(self.fixture)], output)
        rows = output.read_text().splitlines()
        self.assertEqual(len(rows), 1)
        self.assertEqual(json.loads(rows[0])["name"], "Fixture")

    def test_exact_native_constant_rows_keep_signed_sparse_alias_values_and_description(self):
        output = self.directory / "constants.jsonl"
        run_tool("dotnet", [str(self.indexer), "constants", str(self.fixture), "Synthetic.SparseKind"], output)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(rows[0]["sha256"], hashlib.sha256(self.fixture.read_bytes()).hexdigest())
        self.assertEqual(rows[1], {"kind": "constant_scope", "selected_types": ["Synthetic.SparseKind"]})
        constants = [row for row in rows if row["kind"] == "enum_constant"]
        self.assertEqual({row["name"]: row["value"] for row in constants},
                         {"Negative": -7, "Zero": 0, "High": 42, "Alias": 42, "LowerAfterHigh": 3})
        negative = next(row for row in constants if row["name"] == "Negative")
        self.assertEqual(negative["raw_le_hex"], "f9ffffff")
        self.assertEqual(negative["native_description"], "Synthetic negative value; not game data.")
        self.assertTrue(all(row["constant_type"] == "System.Int32" and row["owner"] == "Synthetic.SparseKind"
                            for row in constants))
        self.assertEqual(rows[-1], {"kind": "constants_complete", "type_count": 1, "constant_count": 5})

    def test_invalid_constant_scope_cannot_publish_partial_or_success_shaped_output(self):
        for names in ([], ["Synthetic.DoesNotExist"], ["Synthetic.State`1"], ["Synthetic.UnsupportedByteKind"],
                      ["Synthetic.SparseKind", "Synthetic.SparseKind"], ["Synthetic.SparseKind", "Synthetic.DoesNotExist"]):
            output = self.directory / "invalid-constants.jsonl"
            with self.subTest(names=names), self.assertRaises(RuntimeError):
                run_tool("dotnet", [str(self.indexer), "constants", str(self.fixture), *names], output)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_name(output.name + ".partial").exists())

    def test_all_owned_tool_environment_paths_are_project_local(self):
        env = environment()
        for key in ("HOME", "DOTNET_ROOT", "DOTNET_CLI_HOME", "NUGET_PACKAGES",
                    "NUGET_HTTP_CACHE_PATH", "NUGET_SCRATCH", "TMPDIR",
                    "DOTNET_BUNDLE_EXTRACT_BASE_DIR", "XDG_CACHE_HOME"):
            self.assertTrue(Path(env[key]).is_relative_to(LOCAL), key)
        self.assertEqual(env["DOTNET_CLI_TELEMETRY_OPTOUT"], "1")
        self.assertEqual(env["DOTNET_GENERATE_ASPNET_CERTIFICATE"], "false")
        with self.assertRaisesRegex(ValueError, "must stay"):
            local_output(ROOT / "not-a-local-output.sqlite")


if __name__ == "__main__":
    unittest.main()
