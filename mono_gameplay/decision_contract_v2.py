"""Version 2 decision contract parts and pure checks; no client I/O."""

from copy import deepcopy
from functools import lru_cache
import hashlib
import re

from . import lab_logging, decision_protocol_v1 as p

SCHEMA_PATH = p.ROOT / "docs/decision-contract-v2.schema.json"
GUARD_FIELDS = ("match", "connection", "phase", "interaction", "state", "legal_actions")
BINDING_CHECKS = ("start", "identity", "mode", "opponent", "connection", "prior_executions", "cleanup")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_KNOWN_CONTRACT_KINDS = frozenset({
    "Id", "Digest", "Refs", "Evidence", "ObservationQuality", "ConsistencyCheck",
    "SnapshotConsistency", "BindingCheck", "ControlBinding", "ExecutionFacts",
    "ExecutionReceipt", "ExecutionUpdate",
})


@lru_cache(maxsize=1)
def validator():
    schema = p.loads(SCHEMA_PATH.read_bytes(), p.REQUEST_BYTES)
    base = p.validator()
    type(base).check_schema(schema)
    return type(base)(schema)


def _inline_refs(node, defs):
    if isinstance(node, dict):
        if set(node) == {"$ref"} and isinstance(node["$ref"], str) and node["$ref"].startswith("#/$defs/"):
            target = node["$ref"].split("#/$defs/", 1)[1]
            return _inline_refs(defs[target], defs)
        return {k: _inline_refs(v, defs) for k, v in node.items()}
    if isinstance(node, list):
        return [_inline_refs(item, defs) for item in node]
    return node


@lru_cache(maxsize=64)
def _kind_validator(kind):
    base = validator()
    inlined = _inline_refs(base.schema["$defs"][kind], base.schema["$defs"])
    return type(base)(inlined)


def _validate_semantics(kind, value):
    if kind == "ObservationQuality":
        complete = {"state": value["state"] == "sufficient", "legal_actions": value["legal_actions"] == "complete",
                    "adapter": value["adapter"] == "ready", "decision": value["decision"] != "unknown"}
        p.require(not any(gap["blocks_decision"] and complete[gap["dimension"]] for gap in value["gaps"]),
                  "INVALID_V2_CONTRACT", "A blocking gap contradicts its dimension's claimed completeness.")
        p.require(value["legal_actions"] != "not_applicable" or value["decision"] == "not_required",
                  "INVALID_V2_CONTRACT", "Actions are not applicable only when no decision is required.")
    elif kind == "SnapshotConsistency":
        checks = value["checks"].values()
        expected = "changed" if "changed" in checks else "coherent" if all(
            check == "verified" for check in checks) else "unknown"
        p.require(value["status"] == expected, "INVALID_V2_CONTRACT", "Consistency contradicts its checks.")
        p.require(value["method"] != "legacy_unverified" or all(check == "unknown" for check in checks),
                  "INVALID_V2_CONTRACT", "Legacy records cannot acquire missing boundary evidence.")
    elif kind == "ControlBinding":
        if value["status"] == "unbound":
            p.require(value["observed_game_id"] is None and value["match_id"] is None,
                      "INVALID_V2_CONTRACT", "An unbound client has no observed or owned match.")
        else:
            p.require(value["observed_game_id"] is not None, "INVALID_V2_CONTRACT", "Observed game identity is required.")
        if value["status"] == "confirmed":
            p.require(value["match_id"] is not None and value["start_execution_id"] is not None and
                      value["evidence_refs"] and not value["unresolved_execution_ids"] and
                      all(check == "verified" for check in value["checks"].values()),
                      "INVALID_V2_CONTRACT", "Control requires correlated Start, verified connection and resolved history.")
    elif kind in ("ExecutionReceipt", "ExecutionUpdate"):
        _validate_semantics("ExecutionFacts", value["facts"])
    elif kind == "ExecutionFacts":
        p.require(value["dispatch"] != "not_dispatched" or
                  (value["submission"] == "not_submitted" and value["effect"] == "not_applicable"),
                  "INVALID_V2_CONTRACT", "Zero dispatch cannot claim an effect or an unknown submission.")
        p.require(value["submission"] != "confirmed" or value["dispatch"] == "dispatched",
                  "INVALID_V2_CONTRACT", "Confirmed submission requires confirmed dispatch.")
        p.require(value["effect"] != "confirmed" or value["submission"] == "confirmed",
                  "INVALID_V2_CONTRACT", "Confirmed effect requires confirmed submission.")
        p.require(
            value["progress"] != "superseded"
            or (
                (value["dispatch"] == "unknown" or value["submission"] == "unknown")
                and value["effect"] == "unknown"
            ),
            "INVALID_V2_CONTRACT",
            "Superseded progress preserves an unknown historical action outcome.",
        )


def validate(kind, value):
    if kind == "Id":
        p.require(type(value) is str and _ID_RE.match(value) is not None,
                  "INVALID_V2_CONTRACT", "Invalid Id structure.")
        return value
    if lab_logging.should_skip_jsonschema():
        p.require(kind in _KNOWN_CONTRACT_KINDS, "INVALID_V2_CONTRACT", "Unknown contract type.")
        try:
            p.canonical(value)
            _validate_semantics(kind, value)
        except Exception as err:
            lab_logging.dump_error_json(f"v2_contract.{kind}", value, err, schema_kind=kind)
            if isinstance(err, p.DecisionError):
                raise
            raise p.DecisionError("INVALID_V2_CONTRACT", f"Invalid {kind} structure: {err}") from err
        return value
    p.require(kind in validator().schema["$defs"], "INVALID_V2_CONTRACT", "Unknown contract type.")
    error = next(_kind_validator(kind).iter_errors(value), None)
    p.require(error is None, "INVALID_V2_CONTRACT", f"Invalid {kind} structure.")
    p.canonical(value)
    _validate_semantics(kind, value)
    return value


def semantic_guard(*, match, connection, phase, interaction, state, legal_actions):
    p.require(type(state) is dict and type(legal_actions) is list and
              all(type(action) is dict and type(action.get("kind")) is str and
                  "candidate_id" not in action for action in legal_actions),
              "INVALID_V2_CONTRACT", "Guards require the public state and semantic actions, not candidate wrappers.")
    actions = sorted(legal_actions, key=p.canonical)
    p.require(len({p.canonical(action) for action in actions}) == len(actions),
              "INVALID_V2_CONTRACT", "A legal action set cannot duplicate a semantic action.")
    semantic_state = lab_logging.strip_volatile_observation_fields(state)
    result = {"match": match, "connection": connection, "phase": phase, "interaction": interaction,
              "state": semantic_state, "legal_actions": actions}
    p.canonical(result)
    return deepcopy(result)


def compare_guards(before, after, *, sample_guards, observation_refs):
    """Compare boundaries AND collected component projections; missing evidence stays unknown."""
    p.require(type(sample_guards) is list and 0 < len(sample_guards) <= 64,
              "INVALID_V2_CONTRACT", "Provide the guarded component projections, not just two endpoints.")
    guards = [before, *sample_guards, after]
    p.require(all(type(guard) is dict and set(guard) <= set(GUARD_FIELDS) for guard in guards),
              "INVALID_V2_CONTRACT", "Capture guards use only the fixed semantic dimensions.")
    checks = {}
    for field in GUARD_FIELDS:
        known = [p.canonical(guard[field]) for guard in guards if field in guard and
                 (guard[field] is not None or field in ("match", "interaction"))]
        checks[field] = "changed" if len(set(known)) > 1 else "verified" if len(known) == len(guards) else "unknown"
    status = "changed" if "changed" in checks.values() else "coherent" if all(
        check == "verified" for check in checks.values()) else "unknown"
    return validate("SnapshotConsistency", {"method": "guarded", "status": status, "checks": checks,
                                           "observation_refs": list(observation_refs)})


def legacy_consistency(observation_ref):
    return validate("SnapshotConsistency", {"method": "legacy_unverified", "status": "unknown",
        "checks": dict.fromkeys(GUARD_FIELDS, "unknown"), "observation_refs": [observation_ref]})


def decision_blockers(quality, consistency, binding):
    for kind, value in (("ObservationQuality", quality), ("SnapshotConsistency", consistency),
                        ("ControlBinding", binding)):
        validate(kind, value)
    expected = {"state": "sufficient", "legal_actions": "complete", "adapter": "ready", "decision": "required"}
    blockers = [key + ":" + quality[key] for key, wanted in expected.items() if quality[key] != wanted]
    if consistency["status"] != "coherent":
        blockers.append("consistency:" + consistency["status"])
    if binding["status"] != "confirmed":
        blockers.append("control:" + binding["status"])
    return blockers


def receipt_digest(receipt):
    validate("ExecutionReceipt", receipt)
    return hashlib.sha256(p.canonical(receipt)).hexdigest()


def execution_view(receipt, updates):
    """Validate an append-only stream and project its latest facts without rewriting history."""
    digest = receipt_digest(receipt)
    p.require(type(updates) is list and len(updates) <= 256, "INVALID_V2_CONTRACT", "Invalid update window.")
    facts, revision = deepcopy(receipt["facts"]), 0
    evidence, observations = list(receipt["evidence_refs"]), list(receipt["observation_refs"])
    events = {}
    transitions = {
        "unknown": {"unknown", "resolving", "awaiting_input", "stable", "terminal", "superseded"},
        "resolving": {"resolving", "awaiting_input", "stable", "terminal", "superseded"},
        "awaiting_input": {"awaiting_input", "resolving", "stable", "terminal"},
        "stable": {"stable", "terminal"},
        "terminal": {"terminal"},
        "superseded": {"superseded"},
    }
    for update in updates:
        validate("ExecutionUpdate", update)
        p.require(update["execution_id"] == receipt["execution_id"] and update["match_id"] == receipt["match_id"] and
                  update["receipt_sha256"] == digest, "INVALID_V2_CONTRACT", "Update refers to another original receipt.")
        event_id = update["event_id"]
        if event_id in events:
            p.require(events[event_id] == p.canonical(update), "INVALID_V2_CONTRACT", "Event identity changed.")
            continue
        p.require(update["revision"] == revision + 1, "INVALID_V2_CONTRACT", "Update revisions must be contiguous.")
        new = update["facts"]
        p.require(all(facts[key] == "unknown" or facts[key] == new[key]
                      for key in ("dispatch", "submission", "effect")),
                  "INVALID_V2_CONTRACT", "Confirmed execution facts cannot regress or contradict history.")
        p.require(new["progress"] in transitions[facts["progress"]],
                  "INVALID_V2_CONTRACT", "Execution progress cannot regress to unknown or leave terminal.")
        facts, revision = deepcopy(new), update["revision"]
        events[event_id] = p.canonical(update)
        evidence.extend(ref for ref in update["evidence_refs"] if ref not in evidence)
        observations.extend(ref for ref in update["observation_refs"] if ref not in observations)
    return {"execution_id": receipt["execution_id"], "match_id": receipt["match_id"],
            "receipt_sha256": digest, "revision": revision, "facts": facts,
            "evidence_refs": evidence, "observation_refs": observations}


def execution_blocks_future_input(view):
    p.require(type(view) is dict and type(view.get("facts")) is dict,
              "INVALID_V2_CONTRACT", "Execution blocking checks require a projected execution view.")
    facts = view["facts"]
    return (
        facts["progress"] != "superseded"
        and (facts["dispatch"] == "unknown" or facts["submission"] == "unknown")
    )
