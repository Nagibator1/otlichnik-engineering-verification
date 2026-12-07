"""Standalone tests for 6-VLM GOST/ESKD benchmark scoring and Dual-Reader merger."""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

import cad_vlm_bench as vb


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL: {msg}")


def test_parse_json_loose() -> None:
    raw = '```json\n{"hole_arrays": [{"count": 4, "d": 11}], "chamfers": [{"count": 4, "size": 1,6}], "fillets": [10.0,]}\n```'
    d = vb._parse_json_loose(raw)
    check(len(d.get("hole_arrays") or ()) == 1, f"hole_arrays failed: {d}")
    check(d["chamfers"][0]["size"] == 1.6, f"comma decimal fix failed: {d}")
    check(d["fillets"] == [10.0], f"trailing comma fix failed: {d}")


def test_score_and_dual_reader() -> None:
    spec = {
        "features": [
            {"op": "box", "size": [140, 86, 18], "fillet": 10.0},
            {"op": "cyl", "d": 64.0, "len": 42.0},
            {"op": "hole", "d": 38.0, "fit": "H7"},
            {"op": "hole", "d": 11.0, "pattern": {"type": "grid", "nx": 2, "ny": 2}},
        ]
    }
    pred_a = vb.vlm_json_to_features({
        "hole_arrays": [{"count": 4, "d": 11.0}],
        "bores": [{"d": 38.0, "fit": "H7"}],
        "fit_diams": [{"d": 64.0, "fit": ""}],
        "fillets": [],
    })
    pred_b = vb.vlm_json_to_features({
        "hole_arrays": [{"count": 4, "d": 11.0}],
        "bores": [{"d": 38.0, "fit": "H7"}],
        "fit_diams": [],
        "fillets": [10.0],
    })
    check(vb.score_features_vs_spec(pred_a, spec)["recall"] == 0.75, "single recall A")
    check(vb.score_features_vs_spec(pred_b, spec)["recall"] == 0.75, "single recall B")
    merged = vb.merge_dual_reader(pred_a, pred_b)
    sc_u = vb.score_features_vs_spec(merged["union"], spec)
    check(sc_u["recall"] == 1.0 and sc_u["precision"] == 1.0, f"dual union must be 1.0: {sc_u}")


def main() -> int:
    test_parse_json_loose()
    test_score_and_dual_reader()
    print("ALL OK (2/2)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
