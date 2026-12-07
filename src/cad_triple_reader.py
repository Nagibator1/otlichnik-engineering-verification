"""WAVE-66 (TRIO-CAD-READER): Параллельное чтение растровых ГОСТ/ЕСКД чертежей трио-связкой:
  1. `qwen/qwen4-max` (OpenRouter API) — лучшая точность на русских ГОСТ-чертежах (F1=0.924);
  2. `moonshotai/kimi-k2.5` (OpenRouter API) — быстрая (3 с) независимая модель другого семейства (F1=0.876);
  3. `ollama:hf.co/mradermacher/MechVL-4B-RL-GGUF:Q4_K_M` (RTX 4070, $0) — спецмодель MechVQA 4B.

Все 3 модели опрашиваются параллельно (`ThreadPoolExecutor(max_workers=3)`), поэтому задержка равна
медленнейшей из трёх (~10 с), а стоимость — ~$0.01/лист.

Голосование кворумом (венгерское сопоставление `cad_drawmind_verify.hungarian_assign`):
  - `confirmed` (≥2 из 3 моделей согласны) — высокая достоверность, минимум галлюцинаций;
  - `single_vote` (увидела только 1 модель) — выносится в список `disputes` на проверку;
  - `union` — полное объединение (максимальный Recall).

Если локальная Ollama выключена или модель не установлена, связка мягко работает в режиме 2/2 (API) без падения.

CLI:
  python tools/cad_triple_reader.py <png_или_папка> [--parts 01,02,03,04,05,08] [--out trio.json]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

try:
    from tools import cad_drawmind_verify as dm
except ImportError:
    import cad_drawmind_verify as dm
try:
    from tools import cad_vlm_bench as vb
except ImportError:
    import cad_vlm_bench as vb

DEFAULT_TRIO_MODELS = (
    "or:qwen/qwen4-max",
    "or:moonshotai/kimi-k2.5",
    "ollama:hf.co/mradermacher/MechVL-4B-RL-GGUF:Q4_K_M",
)


def merge_trio_votes(
    model_preds: dict[str, list[dm.CadFeature]],
    min_quorum: int = 2,
    model_statuses: dict[str, str] | None = None,
) -> dict:
    """Кластеризация и кворумное голосование по результатам N (обычно 3) независимых VLM.

    P0-02: Кворум НИКОГДА не снижается автоматически до 1 голоса.
    Если успешных моделей меньше `min_quorum`, возвращается `abstention=True`, `confirmed=[]`.
    """
    if model_statuses is not None:
        successful_models = [m for m, st in model_statuses.items() if st in ("success", "empty")]
    else:
        successful_models = [m for m, fl in model_preds.items() if fl]
    quorum_met = len(successful_models) >= min_quorum
    abstention = not quorum_met

    clusters: list[dict] = []
    for m_name, feats in model_preds.items():
        # P0-12: модели со статусом error/timeout/parse_error НИКОГДА не участвуют в голосовании!
        if model_statuses is not None and model_statuses.get(m_name) not in ("success", "empty"):
            continue
        used_clusters: set[int] = set()
        for feat in feats:
            best_idx = -1
            best_cost = 0.35  # P0-10: порог кластеризации строго < 0.35 (partial), чтобы расхождение фасок (0.40) не склеивалось!
            for idx, cl in enumerate(clusters):
                if idx in used_clusters:
                    continue
                # P0-13: симметричный max(), чтобы неподтверждённый допуск/шаг (cost=0.40) от 1 модели не протаскивался в кворум!
                c = max(dm._pair_cost(cl["rep"], feat), dm._pair_cost(feat, cl["rep"]))
                if c < best_cost:
                    best_cost = c
                    best_idx = idx
            if best_idx >= 0:
                cl = clusters[best_idx]
                cl["votes"].add(m_name)
                if feat.extra and not cl["rep"].extra:
                    cl["rep"] = feat
                used_clusters.add(best_idx)
            else:
                clusters.append({"rep": feat, "votes": {m_name}})

    confirmed: list[dm.CadFeature] = []
    union: list[dm.CadFeature] = []
    disputes: list[dict] = []
    for cl in clusters:
        feat = cl["rep"]
        votes = sorted(cl["votes"])
        union.append(feat)
        if quorum_met and len(votes) >= min_quorum:
            confirmed.append(feat)
        else:
            disputes.append({"feature": feat.raw, "kind": feat.kind, "votes": votes})

    return {
        "confirmed": confirmed,
        "union": union,
        "disputes": disputes,
        "active_models": len(successful_models),
        "quorum": min_quorum,
        "quorum_met": quorum_met,
        "abstention": abstention,
        "clusters": [
            {"feature": cl["rep"].raw, "kind": cl["rep"].kind, "votes": sorted(cl["votes"])}
            for cl in clusters
        ],
    }


def _call_one(mspec: str, img_path: Path) -> tuple[str, list[dm.CadFeature], float, float, str | None]:
    try:
        if mspec.startswith("ollama:"):
            raw, sec, cost = vb.call_ollama_vlm(mspec.split(":", 1)[1], img_path, timeout=90)
        elif mspec.startswith("or:"):
            raw, sec, cost = vb.call_openrouter_vlm(mspec.split(":", 1)[1], img_path)
        else:
            raise ValueError(f"Unknown model spec: {mspec}")
        parsed, parse_ok = vb.parse_json_with_status(raw)
        if not parse_ok:
            return mspec, [], sec, cost, "parse_error: malformed or non-JSON VLM output"
        feats = vb.vlm_json_to_features(parsed)
        return mspec, feats, sec, cost, None
    except Exception as exc:
        return mspec, [], 0.0, 0.0, str(exc)[:200]


def read_drawing_trio(
    img_path: str | Path,
    *,
    models: tuple[str, ...] = DEFAULT_TRIO_MODELS,
    spec: dict | None = None,
) -> dict:
    """Параллельное чтение одного чертежа трио-связкой `qwen4-max + kimi-k2.5 + MechVL-4B-RL`."""
    img_path = Path(img_path)
    t0 = time.perf_counter()
    model_preds: dict[str, list[dm.CadFeature]] = {}
    per_model: dict[str, dict] = {}
    total_cost = 0.0

    model_statuses: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(models)) as ex:
        futs = [ex.submit(_call_one, m, img_path) for m in models]
        for fut in concurrent.futures.as_completed(futs):
            mspec, feats, sec, cost, err = fut.result()
            model_preds[mspec] = feats
            total_cost += cost
            if err:
                el = err.lower()
                if el.startswith("parse_error"):
                    st = "parse_error"
                elif "timed out" in el or "timeout" in el:
                    st = "timeout"
                else:
                    st = "error"
            elif not feats:
                st = "empty"
            else:
                st = "success"
            model_statuses[mspec] = st
            per_model[mspec] = {
                "status": st,
                "count": len(feats),
                "sec": sec,
                "cost_usd": cost,
                "error": err,
                "features": [f.raw for f in feats],
            }

    # Сохраняем канонический порядок моделей для детерминированного голосования
    ordered_preds = {m: model_preds.get(m, []) for m in models}
    ordered_statuses = {m: model_statuses.get(m, "error") for m in models}
    merged = merge_trio_votes(ordered_preds, min_quorum=2, model_statuses=ordered_statuses)
    wall_sec = round(time.perf_counter() - t0, 2)

    out: dict = {
        "image": str(img_path),
        "wall_sec": wall_sec,
        "total_cost_usd": round(total_cost, 5),
        "active_models": merged["active_models"],
        "quorum": merged["quorum"],
        "quorum_met": merged["quorum_met"],
        "abstention": merged["abstention"],
        "per_model": per_model,
        "confirmed": [asdict(f) for f in merged["confirmed"]],
        "union": [asdict(f) for f in merged["union"]],
        "disputes": merged["disputes"],
        "clusters": merged["clusters"],
    }
    if spec is not None:
        out["score_confirmed"] = vb.score_features_vs_spec(merged["confirmed"], spec)
        out["score_union"] = vb.score_features_vs_spec(merged["union"], spec)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WAVE-66: Triple-Reader (qwen4-max + kimi-k2.5 + MechVL-4B-RL)")
    ap.add_argument("target", help="PNG-файл чертежа или папка эталонных деталей")
    ap.add_argument("--parts", default="01,02,03,04,05,08", help="Префиксы деталей для папки")
    ap.add_argument("--out", help="Сохранить JSON-отчёт")
    args = ap.parse_args(argv)

    target = Path(args.target)
    results = []
    if target.is_file():
        sp_p = target.parent / "partspec.json"
        spec = json.loads(sp_p.read_text(encoding="utf-8")) if sp_p.is_file() else None
        results.append(read_drawing_trio(target, spec=spec))
    else:
        prefixes = [p.strip() for p in args.parts.split(",") if p.strip()]
        for d in sorted(target.iterdir()):
            if d.is_dir() and any(d.name.startswith(p) for p in prefixes):
                png = d / f"{d.name}_drawing.png"
                sp_p = d / "partspec.json"
                if png.is_file():
                    spec = json.loads(sp_p.read_text(encoding="utf-8")) if sp_p.is_file() else None
                    r = read_drawing_trio(png, spec=spec)
                    results.append(r)
                    sc_c = r.get("score_confirmed") or {}
                    sc_u = r.get("score_union") or {}
                    print(
                        f"{d.name}: QUORUM(>=2) R={sc_c.get('recall',0):.2f} P={sc_c.get('precision',0):.2f} F1={sc_c.get('f1',0):.2f} | "
                        f"UNION R={sc_u.get('recall',0):.2f} P={sc_u.get('precision',0):.2f} F1={sc_u.get('f1',0):.2f} | "
                        f"{r['wall_sec']}s ${r['total_cost_usd']:.4f} active={r['active_models']}/3 disputes={len(r['disputes'])}",
                        flush=True,
                    )

    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    scored = [r for r in results if "score_confirmed" in r]
    if scored:
        n = len(scored)
        avg_cr = sum(r["score_confirmed"]["recall"] for r in scored) / n
        avg_cp = sum(r["score_confirmed"]["precision"] for r in scored) / n
        avg_cf = sum(r["score_confirmed"]["f1"] for r in scored) / n
        avg_ur = sum(r["score_union"]["recall"] for r in scored) / n
        avg_up = sum(r["score_union"]["precision"] for r in scored) / n
        avg_uf = sum(r["score_union"]["f1"] for r in scored) / n
        tot_cost = sum(r["total_cost_usd"] for r in scored)
        avg_sec = sum(r["wall_sec"] for r in scored) / n
        print("\n=== ИТОГ TRIPLE-READER (qwen4-max + kimi-k2.5 + MechVL-4B-RL) ===", flush=True)
        print(f"  Кворум (>=2/3): Recall={avg_cr:.3f} | Prec={avg_cp:.3f} | F1={avg_cf:.3f}", flush=True)
        print(f"  Объединение:    Recall={avg_ur:.3f} | Prec={avg_up:.3f} | F1={avg_uf:.3f}", flush=True)
        print(f"  Среднее время:  {avg_sec:.1f} с/лист (параллельно) | Суммарно: ${tot_cost:.4f} за {n} листов", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
