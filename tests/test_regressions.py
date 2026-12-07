"""Regression tests covering all 6 P0 algorithmic fixes + live 15/15 benchmark verification."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cad_drawmind_verify as dm
import cad_triple_reader as tr
import cad_vlm_bench as vb


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL: {msg}")


def test_p0_01_case_sensitive_fits() -> None:
    hole_h7 = dm.CadFeature("bore", 38.0, extra="H7", raw="⌀38H7")
    shaft_h7 = dm.CadFeature("bore", 38.0, extra="h7", raw="⌀38h7")
    check(dm._pair_cost(hole_h7, shaft_h7) >= 0.50, "H7 vs h7 must not match")


def test_p0_02_quorum_never_drops_to_one() -> None:
    preds = {
        "qwen4": [dm.CadFeature("bore", 38.0, extra="H7", raw="⌀38H7")],
        "kimi": [],
        "mechvl": [],
    }
    statuses = {"qwen4": "success", "kimi": "error", "mechvl": "timeout"}
    res = tr.merge_trio_votes(preds, min_quorum=2, model_statuses=statuses)
    check(res["abstention"] is True and not res["quorum_met"] and len(res["confirmed"]) == 0,
          f"single active model must abstain: {res}")


def test_p0_03_empty_spec_hallucination_zero_f1() -> None:
    empty_spec = {"features": []}
    halluc = [dm.CadFeature("thread", 12.0, extra="1.25", raw="M12×1.25")]
    sc = vb.score_features_vs_spec(halluc, empty_spec)
    check(sc["precision"] == 0.0 and sc["f1"] == 0.0, f"hallucination got {sc}")


def test_p0_04_missing_fine_thread_pitch() -> None:
    spec_thr = dm.CadFeature("thread", 12.0, extra="1.25", raw="M12×1.25")
    pdf_no_pitch = dm.CadFeature("thread", 12.0, extra="", raw="M12")
    check(dm._pair_cost(spec_thr, pdf_no_pitch) >= 0.45, "missing fine pitch must fail")


def test_p0_05_chamfer_count_mismatch() -> None:
    spec_ch = dm.CadFeature("chamfer", 1.6, count=4, raw="4 фасок 1.6×45°")
    pdf_ch1 = dm.CadFeature("chamfer", 1.6, count=1, raw="1×45°")
    check(dm._pair_cost(spec_ch, pdf_ch1) >= 0.35, "4 chamfers vs 1 must be partial")


def test_p0_06_live_15_parts_and_phantom_extra() -> None:
    parts_dir = ROOT / "benchmark" / "parts"
    spec_files = sorted(parts_dir.rglob("partspec.json"))
    check(len(spec_files) == 15, f"expected 15 benchmark parts, found {len(spec_files)}")
    for sp in spec_files:
        pdf = sorted(sp.parent.glob("*.pdf"))[0]
        res = dm.verify_pdf_vs_spec(pdf, json.loads(sp.read_text(encoding="utf-8")))
        check(res["ok"] and res["recall"] == 1.0, f"benchmark part failed: {pdf.name} -> {res}")

    # Phantom extra hole_array in PDF must fail ok=False
    pdf3 = parts_dir / "03_Корпус_подшипника_КП403" / "03_Корпус_подшипника_КП403.pdf"
    spec_no_holes = {
        "features": [
            {"op": "box", "size": [140, 86, 18], "fillet": 10.0},
            {"op": "cyl", "d": 64.0, "len": 42.0},
            {"op": "hole", "d": 38.0, "fit": "H7"},
        ]
    }
    res_ph = dm.verify_pdf_vs_spec(pdf3, spec_no_holes)
    check(not res_ph["ok"] and len(res_ph.get("extra_in_pdf") or ()) >= 1,
          f"phantom hole_array must block ok=False: {res_ph}")


def main() -> int:
    test_p0_01_case_sensitive_fits()
    test_p0_02_quorum_never_drops_to_one()
    test_p0_03_empty_spec_hallucination_zero_f1()
    test_p0_04_missing_fine_thread_pitch()
    test_p0_05_chamfer_count_mismatch()
    test_p0_06_live_15_parts_and_phantom_extra()
    print("ALL OK (6/6 P0 regressions + 15/15 live PDFs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
