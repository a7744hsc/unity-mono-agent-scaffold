"""Decompile exact, catalog-authenticated member tokens with official ILSpyCmd."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

from offline_il.tooling import LOCAL, ROOT, run_tool


def decompile(catalog: Path, assembly: Path, tokens: list[str], il: bool = False) -> dict:
    output = LOCAL / "analysis/decompiled"
    output.mkdir(parents=True, exist_ok=True)
    receipts = output.parent / "decompilation.json"
    previous = json.loads(receipts.read_text()) if receipts.exists() else {}
    with sqlite3.connect(f"file:{catalog.resolve()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        artifact = json.loads(db.execute("SELECT json FROM artifact").fetchone()[0])
        digest = hashlib.sha256()
        with assembly.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != artifact["sha256"]:
            raise ValueError("Source SHA256 differs from the metadata/token catalog.")
        for token in tokens:
            if re.fullmatch(r"0x[0-9a-fA-F]{8}", token) is None:
                raise ValueError("A full build-local metadata token is required.")
            token = "0x" + token[2:].upper()
            row = db.execute("SELECT * FROM members WHERE token=?", (token,)).fetchone()
            if row is None or row["kind"] not in {"method", "field"}:
                raise ValueError(f"No exact member {token} in the authenticated catalog.")
            label = re.sub(r"[^A-Za-z0-9._-]", "_", row["owner"] + "." + row["name"])
            path = output / (token + "-" + label + (".il" if il else ".cs"))
            args = ["-m", token, "-r", str(assembly.parent), str(assembly)]
            if il:
                args.insert(0, "-il")
            run = run_tool("ilspy", args, path)
            if not path.stat().st_size:
                raise ValueError(f"ILSpy returned no reconstruction for {token}.")
            record = {
                "mvid": artifact["mvid"], "assembly_sha256": artifact["sha256"],
                "token": token, "signature": row["signature"],
                "file": str(path.relative_to(ROOT)), "format": "IL" if il else "C#",
                "producer": "ILSpyCmd 11.2.0.10050", "status": "decompiled",
                "stderr": run.stderr.strip(),
            }
            previous[token + (":il" if il else ":cs")] = record
    receipts.write_text(json.dumps(previous, indent=2) + "\n")
    return {"selected_members": len(tokens), "format": "IL" if il else "C#",
            "receipt": str(receipts.relative_to(ROOT))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("assembly", type=Path)
    parser.add_argument("tokens", nargs="+")
    parser.add_argument("--il", action="store_true")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(decompile(args.catalog, args.assembly, args.tokens, args.il)))
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"offline-il decompile: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
