#!/usr/bin/env python3
"""Evaluate policies on recorded or synthetic decisions without operating a game client."""

from __future__ import annotations

import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mono_gameplay import decision_protocol_v1 as p, decision_protocol_v2 as wire
from mono_gameplay import policy_api as sp, private_store
from mono_gameplay.policies.cannon_warrior import beam


BENCHMARK_FIXTURE = "fixtures/cannon_warrior_policy_benchmark.jsonl.gz"
SUITES = ("classic_mechanics", "v4_guardrail", "diamond_dev", "diamond_heldout")
ARENA_FIXTURE = "fixtures/arena_policy_benchmark.synthetic.jsonl.gz"
ARENA_SUITE = "arena_mechanics"
def load_benchmark_cases(
    fixture_path: Path | None = None,
    *,
    suites: tuple[str, ...] | None = None,
    beam_modeled_only: bool = False,
) -> list[dict[str, Any]]:
    arena = suites is not None and ARENA_SUITE in suites
    p.require(not arena or (set(suites) == {ARENA_SUITE} and not beam_modeled_only), "INVALID_REQUEST",
              "Use the Arena suite on its own, without --beam-modeled-only.")
    path = fixture_path if fixture_path is not None else ROOT / (ARENA_FIXTURE if arena else BENCHMARK_FIXTURE)
    cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            case_id = row["case_id"]
            p.require(case_id not in seen_ids, "INVALID_REQUEST", f"Duplicate benchmark case_id: {case_id}")
            seen_ids.add(case_id)
            p.require(row["suite"] in (*SUITES, ARENA_SUITE), "INVALID_REQUEST", f"Unknown benchmark suite: {row['suite']}")
            wire.validate(row["request"], "decision_request")
            offered = {
                cand["candidate_id"]
                for cand in row["request"]["payload"]["snapshot"]["legal_actions"]
            }
            if "review_checks" in row:
                checks = row["review_checks"]
                p.require(row["suite"] == ARENA_SUITE and "acceptable_candidate_ids" not in row
                          and isinstance(checks, list) and bool(checks)
                          and all(isinstance(check, str) and check.strip() for check in checks),
                          "INVALID_REQUEST", f"Benchmark case {case_id} has invalid review_checks.")
            else:
                acceptable = set(row["acceptable_candidate_ids"])
                p.require(bool(acceptable) and acceptable <= offered, "INVALID_REQUEST",
                          f"Benchmark case {case_id} has invalid acceptable_candidate_ids.")
            if suites is not None and row["suite"] not in suites:
                continue
            if beam_modeled_only and not row.get("beam_modeled"):
                continue
            cases.append(row)
    if arena:
        p.require(bool(cases), "INVALID_REQUEST", "Arena benchmark contains no cases.")
    return cases



def _is_fallback_generator(gen_kind: Any) -> bool:
    return isinstance(gen_kind, str) and (
        gen_kind.endswith("fallback") or gen_kind == "seeded_random"
    )


def evaluate_policy_on_benchmark(
    policy: sp.PolicyBackend,
    cases: list[dict[str, Any]],
    *,
    repeats: int = 1,
) -> dict[str, Any]:
    p.require(type(repeats) is int and repeats >= 1, "INVALID_REQUEST", "repeats must be >= 1.")
    descriptor = policy.descriptor()
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    fallbacks = 0
    passes = 0
    needs_review = 0
    unsupported = 0

    for case in cases:
        acceptable = set(case.get("acceptable_candidate_ids", ()))
        checks = case.get("review_checks")
        for trial in range(1, repeats + 1):
            traces: list[dict[str, Any]] = []
            started = time.perf_counter()
            response = sp.execute_policy_request(
                policy,
                case["request"],
                trace_sink=traces.append,
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            latencies.append(elapsed_ms)
            meta = (traces[-1].get("metadata") if traces else None) or {}
            gen_kind = meta.get("generator_kind", "unknown")
            is_fallback = _is_fallback_generator(gen_kind)
            if is_fallback:
                fallbacks += 1
            actions = response.get("actions") or []
            chosen_cid = actions[0]["candidate_id"] if actions else None
            chosen_action = actions[0]["action"] if actions else None
            score = None
            if checks:
                ok = None if chosen_cid and response.get("reason", "").strip() else False
            else:
                ok = chosen_cid in acceptable
            if case.get("require_no_fallback") and is_fallback:
                ok = False
                if score is not None:
                    score = "fallback"
            if score == "unsupported":
                unsupported += 1
            elif ok is None:
                needs_review += 1
            elif ok:
                passes += 1
            rows.append({
                "case_id": case["case_id"],
                "suite": case["suite"],
                "trial": trial,
                "passed": ok,
                "chosen_candidate_id": chosen_cid,
                "chosen_action": chosen_action,
                "generator_kind": gen_kind,
                "failure": meta.get("failure"),
                "elapsed_ms": elapsed_ms,
                "reason": response.get("reason", ""),
                **({"sequence_score": score, "actions": actions} if score is not None else {}),
                **({"review_checks": checks} if checks else {}),
            })

    total_runs = len(rows)
    scored = total_runs - needs_review - unsupported
    by_suite: dict[str, dict[str, Any]] = {}
    for suite in (*SUITES, ARENA_SUITE):
        s_rows = [r for r in rows if r["suite"] == suite]
        if not s_rows:
            continue
        s_pass = sum(r["passed"] is True for r in s_rows)
        s_unsupported = sum(r.get("sequence_score") == "unsupported" for r in s_rows)
        s_review = sum(r["passed"] is None for r in s_rows) - s_unsupported
        s_scored = len(s_rows) - s_review - s_unsupported
        by_suite[suite] = {
            "passed": s_pass,
            "total": len(s_rows),
            "scored": s_scored,
            "needs_review": s_review,
            "unsupported": s_unsupported,
            "pass_rate": round(s_pass / s_scored, 4) if s_scored else None,
            "fallbacks": sum(1 for r in s_rows if _is_fallback_generator(r["generator_kind"])),
        }

    sorted_lat = sorted(latencies)
    return {
        "schema_version": "hearthstone-policy-benchmark-report-v1",
        "fixture": ARENA_FIXTURE if cases and all(c["suite"] == ARENA_SUITE for c in cases) else BENCHMARK_FIXTURE,
        "policy": descriptor.service_marker(wire.fingerprint()),
        "repeats": repeats,
        "total_cases": len(cases),
        "total_runs": total_runs,
        "passed": passes,
        "scored": scored,
        "needs_review": needs_review,
        "unsupported": unsupported,
        "pass_rate": round(passes / scored, 4) if scored else None,
        "fallbacks": fallbacks,
        "latency_ms": {
            "min": sorted_lat[0] if sorted_lat else None,
            "p50": sorted_lat[len(sorted_lat) // 2] if sorted_lat else None,
            "p95": sorted_lat[int(len(sorted_lat) * 0.95)] if sorted_lat else None,
            "max": sorted_lat[-1] if sorted_lat else None,
        },
        "by_suite": by_suite,
        "results": rows,
    }


def _report_output_path(path: Path) -> Path:
    resolved = (path if path.is_absolute() else ROOT / path).resolve()
    if resolved.is_relative_to((ROOT / "local").resolve()):
        return resolved
    collections = (ROOT / "benchmark" / "llm-tests").resolve()
    if resolved.is_relative_to(collections):
        relative = resolved.relative_to(collections)
        if len(relative.parts) >= 3 and relative.parts[1] == "runs":
            return resolved
    raise ValueError(
        "Benchmark reports must be written under ignored local/ or "
        "benchmark/llm-tests/<collection>/runs/."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=sp.POLICY_NAMES, default=None)
    parser.add_argument("--suite", action="append", choices=(*SUITES, ARENA_SUITE),
                        help="Filter to one or more suites.")
    parser.add_argument("--beam-modeled-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-endpoint", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--llm-reasoning-effort", choices=sp.LLM_REASONING_EFFORTS, default=None)
    parser.add_argument("--llm-max-output-tokens", type=int, default=None)
    parser.add_argument("--llm-timeout-ms", type=int, default=None)
    sp.add_dual_model_args(parser)
    parser.add_argument("--output", type=Path, default=None,
                        help="JSON report under local/ or benchmark/llm-tests/<collection>/runs/.")
    args = parser.parse_args(argv)
    output = _report_output_path(args.output) if args.output is not None else None

    cases = load_benchmark_cases(
        suites=tuple(args.suite) if args.suite else None,
        beam_modeled_only=args.beam_modeled_only,
    )
    policy_name = args.policy or ("arena_play" if args.suite and ARENA_SUITE in args.suite else "warrior_llm_v5")
    policy, _ = sp.resolve_policy(
        policy_name,
        seed=args.seed,
        llm_endpoint=args.llm_endpoint,
        llm_model=args.llm_model,
        llm_reasoning_effort=args.llm_reasoning_effort,
        llm_max_output_tokens=args.llm_max_output_tokens,
        llm_timeout_ms=args.llm_timeout_ms,
        llm_dual=sp.DualModelConfig(**roles) if (roles := sp.dual_model_overrides(args)) else None,
    )
    assert policy is not None
    report = evaluate_policy_on_benchmark(policy, cases, repeats=args.repeats)
    for row in report["results"]:
        status = (row["sequence_score"].upper() if "sequence_score" in row else
                  "REVIEW" if row["passed"] is None else
                  "PASS" if row["passed"] else f"FAIL({row['generator_kind']})")
        kind = (row["chosen_action"] or {}).get("kind", "none")
        print(
            f"[{status:18s}] {row['suite']:18s} {row['case_id']:32s} "
            f"pick={kind:18s} {row['elapsed_ms']:6.1f}ms",
            flush=True,
        )
        if row["passed"] is None and "review_checks" in row:
            print(f"  reason: {row['reason']}\n  check: " + "\n  check: ".join(row["review_checks"]))
    print(
        f"\nPolicy={policy_name} passed={report['passed']}/{report['scored']} "
        f"review={report['needs_review']} unsupported={report['unsupported']} fallbacks={report['fallbacks']} "
        f"p50={report['latency_ms']['p50']}ms p95={report['latency_ms']['p95']}ms",
        flush=True,
    )
    for suite, stats in report["by_suite"].items():
        print(
            f"  {suite:18s}: {stats['passed']:2d}/{stats['scored']:2d} "
            f"review={stats['needs_review']} unsupported={stats['unsupported']} fallbacks={stats['fallbacks']}",
            flush=True,
        )
    if output is not None:
        private_store.private_directory(output.parent)
        tmp_path = output.with_name(f".{output.name}.{time.time_ns()}.tmp")
        private_store.write(tmp_path, report)
        tmp_path.replace(output)
        print(f"Saved report to {output}", flush=True)
    if report["passed"] != report["scored"]:
        return 1
    return 2 if report["needs_review"] or report["unsupported"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
