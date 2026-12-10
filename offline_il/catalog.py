"""Import metadata/IL evidence as a local searchable SQLite catalog."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "local/offline-il"


def local_output(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(LOCAL):
        raise ValueError("Generated evidence must stay under local/offline-il.")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def import_index(source: Path, destination: Path) -> dict:
    destination = local_output(destination)
    if destination.exists():
        raise ValueError("Refusing to overwrite an existing metadata catalog.")
    counts = dict.fromkeys(("type", "field", "method"), 0)
    identity = None
    try:
        with sqlite3.connect(destination) as db, source.open() as stream:
            db.executescript("""
                CREATE TABLE artifact (json TEXT NOT NULL);
                CREATE TABLE members (
                  kind TEXT NOT NULL, token TEXT PRIMARY KEY, owner TEXT NOT NULL,
                  name TEXT NOT NULL, signature TEXT, attributes TEXT NOT NULL,
                  rva INTEGER, base_type TEXT
                );
                CREATE INDEX member_owner ON members(owner,kind);
                CREATE INDEX member_name ON members(name,kind);
                CREATE TABLE edges (
                  source_token TEXT NOT NULL, il_offset TEXT NOT NULL, opcode TEXT NOT NULL,
                  target_token TEXT NOT NULL, target_kind TEXT NOT NULL,
                  target_signature TEXT NOT NULL, source_signature TEXT NOT NULL,
                  PRIMARY KEY(source_token,il_offset)
                );
            """)
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                if number == 1:
                    if row.get("kind") != "assembly" or not all(
                        key in row for key in ("sha256", "mvid", "name", "version",
                                               "type_count", "field_count", "method_count")
                    ):
                        raise ValueError("The first row must identify a complete assembly.")
                    identity = row
                    db.execute("INSERT INTO artifact VALUES (?)", (json.dumps(row),))
                    continue
                kind = row.get("kind")
                if kind not in counts or not all(key in row for key in ("token", "name", "attributes")):
                    raise ValueError(f"Unknown or incomplete metadata row {number}.")
                if kind != "type" and not all(key in row for key in ("owner", "signature")):
                    raise ValueError(f"Member identity missing at row {number}.")
                db.execute("INSERT INTO members VALUES (?,?,?,?,?,?,?,?)", (
                    kind, row["token"], row["name"] if kind == "type" else row["owner"],
                    row["name"], row.get("signature"), row["attributes"],
                    row.get("rva"), row.get("base_type"),
                ))
                counts[kind] += 1
            if identity is None or any(identity[key + "_count"] != value for key, value in counts.items()):
                raise ValueError("Metadata row counts are incomplete; refusing a success-shaped catalog.")
        return {"artifact": identity, "counts": counts, "catalog": str(destination.relative_to(ROOT))}
    except (OSError, ValueError, sqlite3.Error):
        destination.unlink(missing_ok=True)
        raise


def import_edges(source: Path, destination: Path) -> dict:
    destination = local_output(destination)
    if not destination.is_file():
        raise ValueError("Create the assembly catalog first.")
    count = 0
    scope = complete = None
    with sqlite3.connect(destination) as db, source.open() as stream:
        artifact = json.loads(db.execute("SELECT json FROM artifact").fetchone()[0])
        db.execute("CREATE TABLE IF NOT EXISTS edge_scopes (json TEXT NOT NULL)")
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if number == 1:
                if (set(row) != {"kind", "mvid", "sha256", "selected_types"}
                        or row["kind"] != "edge_scope" or row["mvid"] != artifact["mvid"]
                        or row["sha256"] != artifact["sha256"] or not row["selected_types"]
                        or not isinstance(row["selected_types"], list)
                        or not all(isinstance(name, str) for name in row["selected_types"])):
                    raise ValueError("IL edge scope does not match the catalog MVID/SHA256.")
                scope = row
                continue
            if row.get("kind") == "edge_complete":
                if complete is not None or set(row) != {"kind", "decoded_methods", "edge_count"}:
                    raise ValueError("Invalid IL completion record.")
                complete = row
                continue
            if complete is not None:
                raise ValueError("IL edges after the completion record.")
            keys = {"kind", "source_token", "source_signature", "il_offset", "opcode",
                    "target_token", "target_kind", "target_signature"}
            if set(row) != keys or row["kind"] != "edge":
                raise ValueError(f"Incomplete IL edge row {number}.")
            method = db.execute("SELECT signature FROM members WHERE token=? AND kind='method'",
                                (row["source_token"],)).fetchone()
            if method is None or method[0] != row["source_signature"]:
                raise ValueError("IL edge source is not an authenticated method in this catalog.")
            db.execute("INSERT OR REPLACE INTO edges VALUES (?,?,?,?,?,?,?)", (
                row["source_token"], row["il_offset"], row["opcode"], row["target_token"],
                row["target_kind"], row["target_signature"], row["source_signature"],
            ))
            count += 1
        if scope is None or complete is None or complete["edge_count"] != count:
            raise ValueError("IL coverage is incomplete; no complete/empty success is inferred.")
        expected = 0
        for owner in scope["selected_types"]:
            if db.execute("SELECT 1 FROM members WHERE kind='type' AND name=?", (owner,)).fetchone() is None:
                raise ValueError("IL selection includes a type absent from the source catalog.")
            expected += db.execute("SELECT COUNT(*) FROM members WHERE kind='method' AND owner=?",
                                   (owner,)).fetchone()[0]
        if complete["decoded_methods"] != expected:
            raise ValueError("IL selected-method coverage is incomplete.")
        db.execute("INSERT INTO edge_scopes VALUES (?)", (json.dumps({**scope, **complete}),))
    return {"imported_edges": count, "catalog": str(destination.relative_to(ROOT)),
            "coverage": "only explicitly selected source types; not assembly-wide callers"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("index", "edges"))
    parser.add_argument("source", type=Path)
    parser.add_argument("catalog", type=Path)
    args = parser.parse_args(argv)
    try:
        report = (import_index if args.operation == "index" else import_edges)(args.source, args.catalog)
        print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"offline-il catalog: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
