"""Loopback Cannon Warrior policy server used only by tests."""

import argparse
import hashlib
import json
from pathlib import Path
import secrets

from tests import v1_policy_server as transport
from mono_gameplay import decision_protocol_v1 as p
from mono_gameplay import private_store
from mono_gameplay.policies.cannon_warrior import rules as warrior_rules


class WarriorState(transport.MockState):
    """Reuse the existing strict HTTP journal and ACKs; never expose mock fault modes."""

    def __init__(self, directory):
        super().__init__(directory, scenario="single")
        marker = self.store.directory / "warrior-policy.json"
        expected = {"policy": warrior_rules.VERSION,
                    "source_sha256": hashlib.sha256(Path(warrior_rules.__file__).read_bytes()).hexdigest(),
                    "schema_sha256": hashlib.sha256(p.SCHEMA_PATH.read_bytes()).hexdigest()}
        if not marker.exists():
            with self.store.connect() as db:
                p.require(db.execute("SELECT COUNT(*) FROM mock_messages").fetchone()[0] == 0,
                          "VERSION_UNSUPPORTED", "Do not reuse another policy's journal; choose a fresh records directory.")
        try:
            private_store.write(marker, expected)
        except FileExistsError:
            p.require(private_store.read(marker) == expected, "VERSION_UNSUPPORTED",
                      "Rule sources/schema changed; start a new private records directory.")

    def response(self, request):
        return warrior_rules.decide(request)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--records", default=str(p.ROOT / "local/warrior-strategy" / secrets.token_hex(16)))
    args = parser.parse_args(argv)
    service = transport.Server((args.host, args.port), WarriorState(args.records))
    try:
        print(json.dumps({"status": "listening", "host": args.host, "port": service.server_port,
                          "policy": warrior_rules.VERSION, "records": str(service.state.store.directory),
                          "execution_mode": "single", "game_input_sent": False}), flush=True)
        service.serve_forever(poll_interval=.1)
    except KeyboardInterrupt:
        return 0
    finally:
        service.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
