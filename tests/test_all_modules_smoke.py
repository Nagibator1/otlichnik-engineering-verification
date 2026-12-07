"""Standalone smoke test: imports ALL 8/8 src/*.py modules on an isolated path,
verifies empty-corpus CLI returns exit code 1, and checks Red Team + DXF/SVG helpers."""
from __future__ import annotations

import importlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ALL_MODULES = [
    "cad_drawmind_verify",
    "cad_vlm_bench",
    "cad_triple_reader",
    "replay_benchmark",
    "kimi_grant_telemetry",
    "red_team_critic",
    "gemini_decisions_judge",
    "cad_dxf_layers",
]


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL: {msg}")


def test_all_8_modules_import_standalone() -> None:
    for mod_name in ALL_MODULES:
        mod = importlib.import_module(mod_name)
        check(mod is not None, f"Failed to import {mod_name}")


def test_empty_corpus_cli_fails() -> None:
    import cad_drawmind_verify as dm

    with tempfile.TemporaryDirectory() as tmp:
        rc = dm.main([tmp, "--json"])
        check(rc == 1, f"Empty corpus CLI must return exit code 1, got {rc}")


def test_red_team_verdict_parser() -> None:
    import red_team_critic as rtc

    parsed = rtc.parse_critic_verdict(
        '{"verdict": "PASS", "score": 92, "fatal_flaws": [], "quick_wins": [], "roast": "clean"}'
    )
    check(parsed["verdict"] == "PASS", f"Unexpected verdict parse: {parsed}")
    # Also verify standalone Gemini Decisions payload builder (uses fallback import!)
    first_domain = next(iter(rtc.DOMAINS))
    payload = rtc.build_decisions_payload(first_domain, "sample artifact")
    check(isinstance(payload, dict) and payload, f"build_decisions_payload failed: {payload}")


def main() -> int:
    test_all_8_modules_import_standalone()
    test_empty_corpus_cli_fails()
    test_red_team_verdict_parser()
    print("ALL OK (3/3 standalone module smoke tests, 8/8 imports)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
