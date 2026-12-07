"""Standalone tests for deterministic PDF <-> PartSpec JSON Hungarian verification."""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

import cad_drawmind_verify as dm


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL: {msg}")


def test_hungarian_assign() -> None:
    mat = [
        [9.0, 1.0, 5.0],
        [8.0, 7.0, 1.0],
        [1.0, 6.0, 4.0],
    ]
    pairs = dm.hungarian_assign(mat)
    total = sum(mat[r][c] for r, c in pairs)
    check(total == 3.0, f"expected 3.0, got {total}")

    mat2 = [
        [10.0, 2.0, 5.0, 8.0],
        [3.0, 9.0, 4.0, 1.0],
    ]
    pairs2 = dm.hungarian_assign(mat2)
    check(sum(mat2[r][c] for r, c in pairs2) == 3.0 and len(pairs2) == 2, f"rect mismatch: {pairs2}")


def test_kompas_glyph_normalization() -> None:
    check(dm._norm_kompas_text("Ç38H7") == "⌀38H7", "diameter glyph")
    check(dm._norm_kompas_text("4 отв. Ç11") == "4 отв. ⌀11", "hole array glyph")
    check(dm._norm_kompas_text("4 фаски 1,6•45°") == "4 фаски 1,6×45°", "chamfer multiply glyph")


def test_spec_extraction_and_mutation_cost() -> None:
    spec = {
        "features": [
            {"op": "box", "size": [140, 86, 18], "fillet": 10.0},
            {"op": "cyl", "d": 64.0, "len": 42.0},
            {"op": "hole", "d": 38.0, "fit": "H7"},
            {"op": "hole", "d": 11.0, "pattern": {"type": "grid", "nx": 2, "ny": 2}},
        ]
    }
    feats = dm.extract_spec_features(spec)
    kinds = {f.kind for f in feats}
    check({"fillet", "fit_diam", "bore", "hole_array"}.issubset(kinds), f"missing kinds: {kinds}")

    # Mutation: hole count 4 vs 6 must incur penalty >= 0.35
    f_ok = dm.CadFeature("hole_array", 11.0, count=4, raw="4 отв. ⌀11")
    f_mut = dm.CadFeature("hole_array", 11.0, count=6, raw="6 отв. ⌀11")
    check(dm._pair_cost(f_ok, f_ok) == 0.0, "exact match must cost 0.0")
    check(dm._pair_cost(f_ok, f_mut) >= 0.35, "hole count mutation must be flagged")


def main() -> int:
    test_hungarian_assign()
    test_kompas_glyph_normalization()
    test_spec_extraction_and_mutation_cost()
    print("ALL OK (3/3)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
