"""Standalone P0 regression tests (P0-01 through P0-09) for the public showcase."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cad_drawmind_verify as dm
import cad_triple_reader as tr
import cad_vlm_bench as vb


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL: {msg}")


def test_p0_01_case_sensitive_fits() -> None:
    hole_h7 = dm.CadFeature("bore", 38.0, extra="H7", raw="⌀38H7")
    shaft_h7 = dm.CadFeature("bore", 38.0, extra="h7", raw="⌀38h7")
    cost = dm._pair_cost(hole_h7, shaft_h7)
    check(cost >= 0.50, f"P0-01 FAIL: H7 vs h7 must cost >=0.50, got {cost}")


def test_p0_02_quorum_never_drops_to_one() -> None:
    preds = {
        "qwen4": [dm.CadFeature("bore", 38.0, extra="H7", raw="⌀38H7")],
        "kimi": [],
        "mechvl": [],
    }
    statuses = {"qwen4": "success", "kimi": "error", "mechvl": "timeout"}
    res = tr.merge_trio_votes(preds, min_quorum=2, model_statuses=statuses)
    check(res["abstention"] is True and res["quorum_met"] is False, f"P0-02 FAIL: must abstain: {res}")
    check(len(res["confirmed"]) == 0, f"P0-02 FAIL: single model must not confirm: {res['confirmed']}")
    check(len(res["disputes"]) == 1, f"P0-02 FAIL: single vote must go to disputes: {res['disputes']}")


def test_p0_03_empty_spec_hallucination_zero_f1() -> None:
    empty_spec = {"features": []}
    hallucination = [dm.CadFeature("thread", 12.0, extra="1.25", raw="M12×1.25")]
    sc = vb.score_features_vs_spec(hallucination, empty_spec)
    check(sc["precision"] == 0.0 and sc["f1"] == 0.0, f"P0-03 FAIL: hallucination got F1={sc['f1']}, P={sc['precision']}")

    sc_ok = vb.score_features_vs_spec([], empty_spec)
    check(sc_ok["precision"] == 1.0 and sc_ok["f1"] == 1.0, f"P0-03 empty==empty must be 1.0: {sc_ok}")


def test_p0_04_missing_fine_thread_pitch() -> None:
    spec_thr = dm.CadFeature("thread", 12.0, extra="1.25", raw="M12×1.25")
    pdf_no_pitch = dm.CadFeature("thread", 12.0, extra="", raw="M12")
    cost = dm._pair_cost(spec_thr, pdf_no_pitch)
    check(cost >= 0.45, f"P0-04 FAIL: missing fine pitch must cost >=0.45, got {cost}")


def test_p0_05_chamfer_count_mismatch() -> None:
    spec_ch = dm.CadFeature("chamfer", 1.6, count=4, raw="4 фасок 1.6×45°")
    pdf_ch1 = dm.CadFeature("chamfer", 1.6, count=1, raw="1×45°")
    cost = dm._pair_cost(spec_ch, pdf_ch1)
    check(cost >= 0.35, f"P0-05 FAIL: 4 chamfers vs 1 must be partial (>=0.35), got {cost}")


def test_p0_06_phantom_critical_extra_blocks_ok() -> None:
    pdf3 = ROOT / "benchmark" / "parts" / "03_Корпус_подшипника_КП403" / "03_Корпус_подшипника_КП403.pdf"
    check(pdf3.is_file(), f"Missing benchmark PDF: {pdf3}")
    spec_no_holes = {
        "features": [
            {"op": "box", "size": [140, 86, 18], "fillet": 10.0},
            {"op": "cyl", "d": 64.0, "len": 42.0},
            {"op": "hole", "d": 38.0, "fit": "H7"},
        ]
    }
    res = dm.verify_pdf_vs_spec(pdf3, spec_no_holes)
    check(not res["ok"] and len(res.get("extra_in_pdf") or ()) >= 1,
          f"P0-06 FAIL: phantom hole_array in PDF must block ok=False: {res}")


def test_p0_07_reverse_chamfer_count_mismatch() -> None:
    spec_ch1 = dm.CadFeature("chamfer", 1.6, count=1, raw="1.6×45°")
    pdf_ch4 = dm.CadFeature("chamfer", 1.6, count=4, raw="4 фаски 1.6×45°")
    cost = dm._pair_cost(spec_ch1, pdf_ch4)
    check(cost >= 0.35, f"P0-07 FAIL: 1 chamfer vs 4 must be partial (>=0.35), got {cost}")


def test_p0_08_empty_spec_with_phantom_pdf_callouts() -> None:
    pdf3 = ROOT / "benchmark" / "parts" / "03_Корпус_подшипника_КП403" / "03_Корпус_подшипника_КП403.pdf"
    check(pdf3.is_file(), f"Missing benchmark PDF: {pdf3}")
    res = dm.verify_pdf_vs_spec(pdf3, {"features": []})
    check(not res["ok"] and len(res.get("extra_in_pdf") or ()) >= 1,
          f"P0-08 FAIL: empty spec with phantom PDF callouts must return ok=False: {res}")


def test_p0_09_malformed_vlm_json_not_counted_as_success() -> None:
    data_bad, ok_bad = vb.parse_json_with_status("Sorry, I cannot read this drawing.")
    check(ok_bad is False and data_bad == {}, f"P0-09 FAIL: plain text must be parse_ok=False: {(data_bad, ok_bad)}")
    data_trunc, ok_trunc = vb.parse_json_with_status('{"bores": [{"d": 38')
    check(ok_trunc is False and data_trunc == {}, f"P0-09 FAIL: truncated JSON must be parse_ok=False: {(data_trunc, ok_trunc)}")
    data_ok, ok_ok = vb.parse_json_with_status('{"bores": []}')
    check(ok_ok is True and data_ok == {"bores": []}, f"P0-09 FAIL: valid empty JSON must be parse_ok=True: {(data_ok, ok_ok)}")

    preds = {
        "qwen4": [dm.CadFeature("bore", 38.0, extra="H7", raw="⌀38H7")],
        "kimi": [],
        "mechvl": [],
    }
    statuses = {"qwen4": "success", "kimi": "parse_error", "mechvl": "parse_error"}
    res = tr.merge_trio_votes(preds, min_quorum=2, model_statuses=statuses)
    check(res["active_models"] == 1 and res["abstention"] is True and len(res["confirmed"]) == 0,
          f"P0-09 FAIL: parse_error must NOT count as successful reader: {res}")


def test_p0_10_cluster_threshold_blocks_chamfer_merge() -> None:
    preds = {
        "qwen4": [dm.CadFeature("chamfer", 1.6, count=4, raw="4 фаски 1.6×45°")],
        "kimi": [dm.CadFeature("chamfer", 1.6, count=1, raw="1×45°")],
        "mechvl": [],
    }
    statuses = {"qwen4": "success", "kimi": "success", "mechvl": "empty"}
    res = tr.merge_trio_votes(preds, min_quorum=2, model_statuses=statuses)
    check(len(res["confirmed"]) == 0 and len(res["disputes"]) == 2,
          f"P0-10 FAIL: 4 vs 1 chamfers must NOT merge into confirmed cluster: {res}")


def test_p0_11_unconfirmed_fit_not_promoted_to_quorum() -> None:
    preds = {
        "qwen4": [dm.CadFeature("bore", 38.0, extra="", raw="⌀38")],
        "kimi": [dm.CadFeature("bore", 38.0, extra="H7", raw="⌀38H7")],
        "mechvl": [],
    }
    statuses = {"qwen4": "success", "kimi": "success", "mechvl": "empty"}
    res = tr.merge_trio_votes(preds, min_quorum=2, model_statuses=statuses)
    check(len(res["confirmed"]) == 0,
          f"P0-11 FAIL: unconfirmed fit H7 must NOT be promoted to quorum: {res['confirmed']}")


def test_p0_12_error_status_model_excluded_from_voting() -> None:
    preds = {
        "qwen4": [dm.CadFeature("bore", 38.0, extra="", raw="⌀38")],
        "kimi": [dm.CadFeature("bore", 38.0, extra="", raw="⌀38")],
        "mechvl": [],
    }
    statuses = {"qwen4": "success", "kimi": "error", "mechvl": "empty"}
    res = tr.merge_trio_votes(preds, min_quorum=2, model_statuses=statuses)
    check(len(res["confirmed"]) == 0,
          f"P0-12 FAIL: model with status='error' must NOT contribute votes: {res}")


def main() -> int:
    test_p0_01_case_sensitive_fits()
    test_p0_02_quorum_never_drops_to_one()
    test_p0_03_empty_spec_hallucination_zero_f1()
    test_p0_04_missing_fine_thread_pitch()
    test_p0_05_chamfer_count_mismatch()
    test_p0_06_phantom_critical_extra_blocks_ok()
    test_p0_07_reverse_chamfer_count_mismatch()
    test_p0_08_empty_spec_with_phantom_pdf_callouts()
    test_p0_09_malformed_vlm_json_not_counted_as_success()
    test_p0_10_cluster_threshold_blocks_chamfer_merge()
    test_p0_11_unconfirmed_fit_not_promoted_to_quorum()
    test_p0_12_error_status_model_excluded_from_voting()
    print("ALL OK (12/12 P0 regressions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
