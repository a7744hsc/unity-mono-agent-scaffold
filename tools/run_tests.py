#!/usr/bin/env python3
"""Run repository tests by explicit execution and evidence tier."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONTRACT_MODULES = frozenset({
    "tests.test_no_jit_hooks",
})
OWNED_MODULES = frozenset({
    "tests.test_bridge_v3_owned",
})
SPECIAL_MODULES = CONTRACT_MODULES | OWNED_MODULES

LAYER_DESCRIPTIONS = {
    "targeted": "Only caller-selected tests directly covering the current change.",
    "fast": "Offline unit, protocol, and policy tests without contract sweep or real owned Frida host.",
    "contract": "Repository-wide static safety, zero-JIT-hook, and clean-room target-neutrality sweeps.",
    "owned": "Real Frida/native execution + 3-layer HTTP stack against synthetic owned-v3-host only.",
    "full": "All discoverable tests: fast + contract + owned.",
}


def _walk(suite: unittest.TestSuite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _walk(item)
        else:
            yield item


def _suite(cases) -> unittest.TestSuite:
    return unittest.TestSuite(list(cases))


def _discover(loader: unittest.TestLoader) -> unittest.TestSuite:
    return loader.discover(str(TESTS), pattern="test_*.py", top_level_dir=str(ROOT))


def _normalize_target(value: str) -> str:
    target = value.removesuffix(".py").replace("/", ".")
    if target.startswith("test_"):
        target = "tests." + target
    return target


def build_suite(layer: str, targets: list[str] | tuple[str, ...] = ()) -> unittest.TestSuite:
    loader = unittest.TestLoader()
    if layer == "targeted":
        if not targets:
            raise ValueError("The targeted layer requires one or more unittest modules, classes, or methods.")
        return loader.loadTestsFromNames([_normalize_target(value) for value in targets])
    if targets:
        raise ValueError("Explicit test names are accepted only by the targeted layer.")
    if layer == "contract":
        return loader.loadTestsFromNames(sorted(CONTRACT_MODULES))
    if layer == "owned":
        return loader.loadTestsFromNames(sorted(OWNED_MODULES))
    discovered = _discover(loader)
    if layer == "full":
        return discovered
    if layer == "fast":
        return _suite(
            test for test in _walk(discovered)
            if test.__class__.__module__ not in SPECIAL_MODULES
        )
    raise ValueError(f"Unknown test layer: {layer}")


def test_ids(suite: unittest.TestSuite) -> list[str]:
    return [test.id() for test in _walk(suite)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layer", choices=tuple(LAYER_DESCRIPTIONS))
    parser.add_argument("tests", nargs="*", help="unittest names for the targeted layer")
    parser.add_argument("--durations", type=int, default=10, help="number of slowest tests to report")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--failfast", action="store_true")
    parser.add_argument("--list", action="store_true", help="list selected test IDs without running them")
    args = parser.parse_args(argv)
    try:
        suite = build_suite(args.layer, args.tests)
    except ValueError as error:
        parser.error(str(error))
    ids = test_ids(suite)
    print(f"layer={args.layer} tests={len(ids)} responsibility={LAYER_DESCRIPTIONS[args.layer]}")
    if args.list:
        print("\n".join(ids))
        return 0
    runner_args = {
        "verbosity": 0 if args.quiet else 2,
        "failfast": args.failfast,
    }
    if "durations" in inspect.signature(unittest.TextTestRunner).parameters:
        runner_args["durations"] = args.durations
    result = unittest.TextTestRunner(**runner_args).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
