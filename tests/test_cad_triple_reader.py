"""Standalone tests for Triple-Reader (qwen4-max + kimi-k2.5 + MechVL-4B-RL) quorum voting."""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

import cad_drawmind_verify as dm
import cad_triple_reader as tr


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL: {msg}")


def test_trio_quorum_filters_hallucination() -> None:
    preds = {
        "qwen4": [
            dm.CadFeature("bore", 38.0, extra="H7", raw="⌀38H7"),
            dm.CadFeature("hole_array", 11.0, count=4, raw="4 отв. ⌀11"),
        ],
        "kimi": [
            dm.CadFeature("bore", 38.0, extra="H7", raw="⌀38H7"),
            dm.CadFeature("hole_array", 11.0, count=4, raw="4 отв. ⌀11"),
            dm.CadFeature("fillet", 10.0, raw="R10"),
        ],
        "mechvl": [
            dm.CadFeature("fillet", 10.0, raw="R10"),
            dm.CadFeature("thread", 99.0, extra="2", raw="M99×2"),
        ],
    }
    res = tr.merge_trio_votes(preds, min_quorum=2)
    conf_raws = {f.raw for f in res["confirmed"]}
    check("⌀38H7" in conf_raws and "4 отв. ⌀11" in conf_raws and "R10" in conf_raws, f"confirmed missing: {conf_raws}")
    check("M99×2" not in conf_raws, "hallucination leaked into confirmed")
    check(any(d["feature"] == "M99×2" for d in res["disputes"]), "hallucination missing from disputes")


def test_graceful_degradation() -> None:
    preds = {
        "qwen4": [dm.CadFeature("bore", 40.0, extra="H7", raw="⌀40H7")],
        "kimi": [dm.CadFeature("bore", 40.0, extra="H7", raw="⌀40H7")],
        "mechvl": [],
    }
    res = tr.merge_trio_votes(preds, min_quorum=2)
    check(res["active_models"] == 2 and len(res["confirmed"]) == 1, f"degradation failed: {res}")


def main() -> int:
    test_trio_quorum_filters_hallucination()
    test_graceful_degradation()
    print("ALL OK (2/2)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
