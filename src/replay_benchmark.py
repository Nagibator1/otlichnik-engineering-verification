"""Offline benchmark replay & verification script (0 API calls, 0 LLM tokens).

Re-evaluates saved Triple-Reader structured outputs (`benchmark/results/triple_reader.json`)
against ground-truth 3D `partspec.json` files (`benchmark/parts/*/partspec.json`) using the
current deterministic Hungarian scorer, and prints summary metrics for saved API and local
VLM benchmark runs.

Usage:
  python -B -O src/replay_benchmark.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cad_drawmind_verify as dm
import cad_vlm_bench as vb


def replay_triple_reader() -> tuple[float, float]:
    trio_path = ROOT / "benchmark" / "results" / "triple_reader.json"
    trio = json.loads(trio_path.read_text(encoding="utf-8"))
    parts_root = ROOT / "benchmark" / "parts"

    q_r, q_p, q_f1 = [], [], []
    u_r, u_p, u_f1 = [], [], []
    for row in trio:
        part_name = Path(row["image"]).parent.name
        spec = json.loads((parts_root / part_name / "partspec.json").read_text(encoding="utf-8"))
        conf = [dm.CadFeature(**f) for f in row["confirmed"]]
        union = [dm.CadFeature(**f) for f in row["union"]]
        sc_c = vb.score_features_vs_spec(conf, spec)
        sc_u = vb.score_features_vs_spec(union, spec)
        q_r.append(sc_c["recall"])
        q_p.append(sc_c["precision"])
        q_f1.append(sc_c["f1"])
        u_r.append(sc_u["recall"])
        u_p.append(sc_u["precision"])
        u_f1.append(sc_u["f1"])
        print(
            f"  {part_name}: QUORUM(>=2/3) R={sc_c['recall']:.3f} P={sc_c['precision']:.3f} F1={sc_c['f1']:.3f} | "
            f"UNION R={sc_u['recall']:.3f} P={sc_u['precision']:.3f} F1={sc_u['f1']:.3f}"
        )

    n = len(trio)
    m_qr, m_qp, m_qf = sum(q_r) / n, sum(q_p) / n, sum(q_f1) / n
    m_ur, m_up, m_uf = sum(u_r) / n, sum(u_p) / n, sum(u_f1) / n
    print(f"REPLAY TRIPLE-READER QUORUM (>=2/3): macro-R={m_qr:.3f} macro-P={m_qp:.3f} macro-F1={m_qf:.5f} (rounded: {m_qf:.3f})")
    print(f"REPLAY TRIPLE-READER UNION  (>=1/3): macro-R={m_ur:.3f} macro-P={m_up:.3f} macro-F1={m_uf:.5f} (rounded: {m_uf:.3f})")
    return m_qf, m_uf


def summarize_saved_vlm_reports() -> None:
    for fname in ("vlm_benchmark_api.json", "vlm_benchmark_local.json"):
        p = ROOT / "benchmark" / "results" / fname
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, dict):
            continue
        print(f"\nSaved single-VLM report ({fname}):")
        for model, mdata in models.items():
            if not isinstance(mdata, dict):
                continue
            rows = mdata.get("rows") or mdata.get("per_part") or []
            if isinstance(mdata.get("avg_f1"), (int, float)):
                print(
                    f"  {model}: macro-R={mdata.get('avg_recall', 0):.3f} "
                    f"macro-P={mdata.get('avg_precision', 0):.3f} "
                    f"macro-F1={mdata.get('avg_f1', 0):.3f} "
                    f"({mdata.get('total_sec', 0):.1f}s, ${mdata.get('total_cost_usd', 0):.4f})"
                )
            elif isinstance(rows, list) and rows:
                f1s = [r.get("score", {}).get("f1", 0.0) for r in rows if isinstance(r, dict)]
                if f1s:
                    print(f"  {model}: N={len(f1s)} saved macro-F1={sum(f1s)/len(f1s):.3f}")


def main() -> int:
    print("=== Offline Replay: Triple-Reader vs Ground-Truth PartSpec (N=6) ===")
    m_qf, m_uf = replay_triple_reader()
    if round(m_qf, 3) != 0.936 or round(m_uf, 3) != 0.875:
        raise RuntimeError(f"Replay mismatch: expected Quorum=0.936/Union=0.875, got {m_qf:.5f}/{m_uf:.5f}")
    summarize_saved_vlm_reports()
    print("\nOFFLINE REPLAY VERIFIED OK (Quorum F1=0.936, Union F1=0.875)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
