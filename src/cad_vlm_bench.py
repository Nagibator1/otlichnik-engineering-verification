"""WAVE-65 (CAD-LOCAL-VLM-BENCH + CAD-DUAL-READER): Бенчмарк чтения ГОСТ/ЕСКД чертежей локальными и API VLM.

Объективно оценивает любую VLM (локальную через Ollama на RTX 4070 или облачную через OpenRouter API)
на эталонном наборе чертежей (`partspec.json` ↔ `_drawing.png`, БЕЗ подсказок из текста PDF):
  - Извлечение: отверстия (`count`, `d`), расточки (`d`, `fit`), посадки (`d`, `fit`), резьбы (`d`, `pitch`),
    фаски (`count`, `size`), радиусы (`r`), шпонки (`w`, `fit`), параметры зубчатого венца (`m`, `z`).
  - Оценка: венгерский алгоритм (`cad_drawmind_verify.hungarian_assign`) против реального 3D `partspec.json` —
    считает `recall`, `precision`, `f1`, число галлюцинаций (выдуманных элементов), задержку (с) и стоимость ($).
  - Dual-Reader: перекрёстная сверка 2 независимых моделей (согласованные + спорные элементы до генерации `partspec.json`).

CLI:
  python tools/cad_vlm_bench.py --models ollama:gemma4:12b,or:z-ai/glm-4.6v --parts 01,02,03,04,05,08 --out bench.json
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

try:
    from tools import cad_drawmind_verify as dm
except ImportError:
    import cad_drawmind_verify as dm

BENCH_PROMPT = """Ты инженер-конструктор по ЕСКД/ГОСТ. Внимательно прочитай машиностроительный чертёж на изображении и верни ТОЛЬКО валидный JSON (без пояснений и без markdown) со следующими полями:
{
  "hole_arrays": [{"count": <int>, "d": <float>}],
  "bores": [{"d": <float>, "fit": "<str>"}],
  "fit_diams": [{"d": <float>, "fit": "<str>"}],
  "threads": [{"d": <float>, "pitch": <float>}],
  "chamfers": [{"count": <int>, "size": <float>}],
  "fillets": [<float>],
  "keyways": [{"w": <float>, "fit": "<str>"}],
  "gear": {"m": <float>, "z": <int>} или null
}
Правила:
- Если элемента нет на чертеже, верни пустой массив [] (для "gear" — null). Ничего не придумывай!
- В "hole_arrays" включай массивы крепёжных отверстий вида «N отв. ⌀D».
- В "bores" включай внутренние отверстия/расточки с допуском (H7 и др.) или глубиной.
- В "fit_diams" включай наружные диаметры с допуском (k6, h6, h7, h11), а также диаметры бобышек и делительных окружностей отверстий.
- Числа пиши с точкой (например 1.5, а не 1,5)."""


BENCH_PROMPT_EN = """You are a mechanical engineering drawing reader (GOST/ESKD). Carefully read all annotations on this engineering drawing and return ONLY a valid JSON object (no markdown, no explanation):
{
  "hole_arrays": [{"count": 0, "d": 0.0}],
  "bores": [{"d": 0.0, "fit": ""}],
  "fit_diams": [{"d": 0.0, "fit": ""}],
  "threads": [{"d": 0.0, "pitch": 0.0}],
  "chamfers": [{"count": 0, "size": 0.0}],
  "fillets": [],
  "keyways": [{"w": 0.0, "fit": ""}],
  "gear": null
}
Rules:
- Replace the template with ONLY the real features visible on THIS drawing. Use [] for absent arrays, null for absent gear.
- "hole_arrays": hole patterns like "4 отв. ⌀11" or "6 отв. ⌀9".
- "bores": internal hole diameters with fits (e.g. H7) or depth ("глуб.").
- "fit_diams": external fitted diameters (k6, h6, h7, h11), boss diameters, and bolt-circle diameters (PCD).
- "threads": metric threads like M20x1.5 or M18x1.5.
- "chamfers": chamfers like "4 фаски 1,6x45°" or "1x45°" (use dot decimal: 1.6).
- "fillets": corner/fillet radii like R10, R12, R1.6, R4 (numbers only).
- "keyways": keyway width + fit like 8N9, 8Js9.
- "gear": {"m": <module>, "z": <teeth>} if a gear parameter table is present, else null."""


def _img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def parse_json_with_status(text: str) -> tuple[dict, bool]:
    """Парсит JSON из ответа VLM и явно возвращает `(data, ok)`.
    P0-09: отличает валидный пустой JSON `{}` (`ok=True`) от невалидного текста/обрыва (`ok=False`).
    """
    t = str(text or "").strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return {}, False
    raw = m.group(0)
    try:
        obj = json.loads(raw)
        return (obj, True) if isinstance(obj, dict) else ({}, False)
    except Exception:
        # Чиним частые запятые в числах вроде 1,6 внутри JSON
        fixed = re.sub(r":\s*(\d+),(\d+)", r": \1.\2", raw)
        fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
        try:
            obj = json.loads(fixed)
            return (obj, True) if isinstance(obj, dict) else ({}, False)
        except Exception:
            return {}, False


def _parse_json_loose(text: str) -> dict:
    data, _ = parse_json_with_status(text)
    return data


def vlm_json_to_features(data: dict) -> list[dm.CadFeature]:
    """Переводит JSON-ответ VLM в список CadFeature для венгерского сопоставления."""
    feats: list[dm.CadFeature] = []
    if not isinstance(data, dict):
        return feats

    def _f(v) -> float:
        try:
            return float(str(v).replace(",", "."))
        except Exception:
            return 0.0

    for h in data.get("hole_arrays") or ():
        if isinstance(h, dict) and _f(h.get("d")) > 0:
            cnt = int(_f(h.get("count")) or 1)
            d = _f(h.get("d"))
            feats.append(dm.CadFeature(kind="hole_array", value=d, count=cnt, raw=f"{cnt} отв. ⌀{d:g}"))

    for b in data.get("bores") or ():
        if isinstance(b, dict) and _f(b.get("d")) > 0:
            d = _f(b.get("d"))
            fit = dm._norm_fit(b.get("fit") or "")
            feats.append(dm.CadFeature(kind="bore", value=d, extra=fit, raw=f"⌀{d:g}{fit}"))

    for fd in data.get("fit_diams") or ():
        if isinstance(fd, dict) and _f(fd.get("d")) > 0:
            d = _f(fd.get("d"))
            fit = dm._norm_fit(fd.get("fit") or "")
            feats.append(dm.CadFeature(kind="fit_diam", value=d, extra=fit, raw=f"⌀{d:g}{fit}"))

    for th in data.get("threads") or ():
        if isinstance(th, dict) and _f(th.get("d")) > 0:
            d = _f(th.get("d"))
            p = _f(th.get("pitch"))
            feats.append(dm.CadFeature(kind="thread", value=d, extra=(f"{p:g}" if p > 0 else ""), raw=f"M{d:g}×{p:g}" if p else f"M{d:g}"))

    for ch in data.get("chamfers") or ():
        if isinstance(ch, dict) and _f(ch.get("size")) > 0:
            sz = _f(ch.get("size"))
            cnt = int(_f(ch.get("count")) or 1)
            feats.append(dm.CadFeature(kind="chamfer", value=sz, count=cnt, raw=f"{cnt} фасок {sz:g}×45°"))

    for r in data.get("fillets") or ():
        rv = _f(r.get("r") if isinstance(r, dict) else r)
        if rv > 0:
            feats.append(dm.CadFeature(kind="fillet", value=rv, raw=f"R{rv:g}"))

    for kw in data.get("keyways") or ():
        if isinstance(kw, dict) and _f(kw.get("w")) > 0:
            w = _f(kw.get("w"))
            fit = dm._norm_fit(kw.get("fit") or "")
            feats.append(dm.CadFeature(kind="keyway", value=w, extra=fit, raw=f"{w:g}{fit}"))

    gear = data.get("gear")
    if isinstance(gear, dict):
        if _f(gear.get("m")) > 0:
            feats.append(dm.CadFeature(kind="gear_m", value=_f(gear["m"]), raw=f"m={gear['m']}"))
        if _f(gear.get("z")) > 0:
            feats.append(dm.CadFeature(kind="gear_z", value=_f(gear["z"]), raw=f"z={gear['z']}"))

    return feats


def score_features_vs_spec(pred_feats: list[dm.CadFeature], spec: dict) -> dict:
    """Венгерская оценка предсказанных VLM элементов против эталонного 3D partspec.json."""
    spec_feats = dm.extract_spec_features(spec)
    n_s, n_p = len(spec_feats), len(pred_feats)
    if n_s == 0:
        # P0-03: на пустом эталоне выдуманные элементы (галлюцинации) ОБЯЗАНЫ давать Precision=0, F1=0, а не 1.0!
        if n_p > 0:
            return {
                "expected": 0, "predicted": n_p, "matched": 0, "partial": 0,
                "recall": 1.0, "precision": 0.0, "f1": 0.0,
                "miss": [], "partial_list": [], "extra": [p.raw for p in pred_feats],
            }
        return {"expected": 0, "predicted": 0, "matched": 0, "partial": 0, "recall": 1.0, "precision": 1.0, "f1": 1.0, "miss": [], "partial_list": [], "extra": []}

    UNMATCHED = 0.99
    cost_mat = [
        [dm._pair_cost(sf, pc) for pc in pred_feats] + [UNMATCHED] * n_s
        for sf in spec_feats
    ]
    pairs = dm.hungarian_assign(cost_mat)
    matched = partial = 0
    matched_p: set[int] = set()
    miss: list[str] = []
    partial_list: list[str] = []

    for r, c in pairs:
        if c < n_p and cost_mat[r][c] < UNMATCHED:
            matched_p.add(c)
            if cost_mat[r][c] >= 0.35:
                partial += 1
                partial_list.append(f"{spec_feats[r].raw}!={pred_feats[c].raw}")
            else:
                matched += 1
        else:
            miss.append(spec_feats[r].raw)

    extra = [pred_feats[j].raw for j in range(n_p) if j not in matched_p]
    recall = (matched + 0.5 * partial) / n_s
    precision = (matched + 0.5 * partial) / n_p if n_p > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "expected": n_s,
        "predicted": n_p,
        "matched": matched,
        "partial": partial,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "miss": miss,
        "partial_list": partial_list,
        "extra": extra,
    }


def merge_dual_reader(feats_a: list[dm.CadFeature], feats_b: list[dm.CadFeature]) -> dict:
    """CAD-DUAL-READER: перекрёстная сверка двух независимых VLM.

    Возвращает:
      - `agreed`: элементы, подтверждённые обеими моделями (высокая достоверность);
      - `union`: объединённый дедуплицированный список;
      - `disputes`: элементы, увиденные только одной моделью (требуют проверки).
    """
    n_a, n_b = len(feats_a), len(feats_b)
    if n_a == 0 or n_b == 0:
        return {"agreed": [], "union": list(feats_a) + list(feats_b), "disputes": [f.raw for f in list(feats_a) + list(feats_b)]}

    UNMATCHED = 0.99
    cost_mat = [
        [dm._pair_cost(fa, fb) for fb in feats_b] + [UNMATCHED] * n_a
        for fa in feats_a
    ]
    pairs = dm.hungarian_assign(cost_mat)
    agreed: list[dm.CadFeature] = []
    union: list[dm.CadFeature] = []
    disputes: list[str] = []
    used_b: set[int] = set()

    for r, c in pairs:
        if c < n_b and cost_mat[r][c] < 0.35:
            agreed.append(feats_a[r])
            union.append(feats_a[r])
            used_b.add(c)
        else:
            union.append(feats_a[r])
            disputes.append(f"A_only:{feats_a[r].raw}")
    for j, fb in enumerate(feats_b):
        if j not in used_b:
            union.append(fb)
            disputes.append(f"B_only:{fb.raw}")
    return {"agreed": agreed, "union": union, "disputes": disputes}


def call_ollama_vlm(model: str, img_path: Path, timeout: int = 120, prompt: str = BENCH_PROMPT) -> tuple[str, float, float]:
    """Вызов локальной VLM через Ollama API (http://127.0.0.1:11434/api/chat), стоимость $0."""
    t0 = time.perf_counter()
    use_en = "mechvl" in model.lower()
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 2000},
        "messages": [
            {"role": "user", "content": (BENCH_PROMPT_EN if use_en else prompt), "images": [_img_b64(img_path)]}
        ],
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = (data.get("message") or {}).get("content") or ""
    return txt, round(time.perf_counter() - t0, 2), 0.0


_OR_PRICES = {
    "z-ai/glm-4.6v": (0.30, 0.90),
    "qwen/qwen3-vl-8b-instruct": (0.18, 0.70),
    "qwen/qwen4-max": (1.20, 6.00),
    "moonshotai/kimi-k2.5": (0.60, 2.50),
}


def call_openrouter_vlm(model: str, img_path: Path, max_usd: float = 0.08) -> tuple[str, float, float]:
    """Вызов облачной VLM через OpenRouter/Moonshot.

    Внутри «Отличника» использует `providers.LLM` + `keystore`, а в автономной публичной
    витрине автоматически переключается на стандартный HTTP-клиент (`OPENROUTER_API_KEY`
    или `MOONSHOT_API_KEY` из переменных окружения).
    """
    import os

    p_in, p_out = _OR_PRICES.get(model, (1.00, 3.00))
    t0 = time.perf_counter()
    try:
        import keystore
        import providers
        use_internal = True
    except ImportError:
        use_internal = False

    if use_internal:
        cfg = keystore.load_config(APP / "config.json")
        prov = (cfg.get("providers") or {}).get("OpenRouter")
        if not prov or not prov.get("api_key"):
            raise RuntimeError("OpenRouter не настроен")
        llm = providers.LLM(
            {
                "model": model,
                "provider": "OpenRouter",
                "vision": True,
                "price_in": p_in,
                "price_out": p_out,
                "max_tokens": 4000,
                "reasoning_effort": "low",
                "reasoning_max_tokens": 800,
            },
            prov,
        )
        llm.budget = providers.Budget(max_usd)
        msg = [{
            "role": "user",
            "content": [
                {"type": "text", "text": BENCH_PROMPT},
                {"type": "image", "media_type": "image/png", "data": _img_b64(img_path)},
            ],
        }]
        txt = str(llm.complete("", msg, max_tokens=4000, allow_expensive=False) or "").strip()
        cost = float(getattr(llm.budget, "spent", 0.0) or 0.0)
        return txt, round(time.perf_counter() - t0, 2), round(cost, 5)

    # Автономный OpenAI-совместимый клиент (stdlib urllib, без внутренних зависимостей)
    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("MOONSHOT_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY or MOONSHOT_API_KEY to run live cloud VLM calls")
    base_url = (
        "https://openrouter.ai/api/v1/chat/completions"
        if os.environ.get("OPENROUTER_API_KEY")
        else "https://api.moonshot.ai/v1/chat/completions"
    )
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 4000,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": BENCH_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_img_b64(img_path)}"}},
            ],
        }],
    }
    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    usage = data.get("usage") or {}
    in_tok = int(usage.get("prompt_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or 0)
    cost = (in_tok * p_in + out_tok * p_out) / 1_000_000.0
    return txt, round(time.perf_counter() - t0, 2), round(cost, 5)


def run_benchmark(models: list[str], parts_dir: Path, prefixes: list[str]) -> dict:
    part_dirs = []
    for d in sorted(parts_dir.iterdir()):
        if d.is_dir() and any(d.name.startswith(p) for p in prefixes):
            sp = d / "partspec.json"
            png = d / f"{d.name}_drawing.png"
            if sp.is_file() and png.is_file():
                part_dirs.append((d.name, sp, png))

    report: dict = {"parts": [p[0] for p in part_dirs], "models": {}, "dual_reader": {}}
    preds_cache: dict[str, dict[str, list[dm.CadFeature]]] = {}

    for mspec in models:
        preds_cache[mspec] = {}
        rows = []
        tot_cost = 0.0
        tot_sec = 0.0
        for pname, sp, png in part_dirs:
            spec = json.loads(sp.read_text(encoding="utf-8"))
            try:
                if mspec.startswith("ollama:"):
                    raw, sec, cost = call_ollama_vlm(mspec.split(":", 1)[1], png)
                elif mspec.startswith("or:"):
                    raw, sec, cost = call_openrouter_vlm(mspec.split(":", 1)[1], png)
                else:
                    raise ValueError(f"Unknown prefix in {mspec}")
                parsed, parse_ok = parse_json_with_status(raw)
                if not parse_ok:
                    raise ValueError("parse_error: malformed or non-JSON VLM output")
                feats = vlm_json_to_features(parsed)
                sc = score_features_vs_spec(feats, spec)
                preds_cache[mspec][pname] = feats
                err = None
            except Exception as exc:
                sec, cost, err = 0.0, 0.0, str(exc)[:200]
                sc = {"expected": len(dm.extract_spec_features(spec)), "predicted": 0, "matched": 0, "partial": 0,
                      "recall": 0.0, "precision": 0.0, "f1": 0.0, "miss": ["ERROR"], "extra": []}
                preds_cache[mspec][pname] = []
            tot_cost += cost
            tot_sec += sec
            rows.append({"part": pname, "sec": sec, "cost_usd": cost, "error": err, **sc})
            print(f"[{mspec}] {pname}: R={sc['recall']:.2f} P={sc['precision']:.2f} F1={sc['f1']:.2f} ({sec}s, ${cost:.4f}) miss={sc['miss']} err={err}", flush=True)

        avg_r = round(sum(r["recall"] for r in rows) / max(1, len(rows)), 4)
        avg_p = round(sum(r["precision"] for r in rows) / max(1, len(rows)), 4)
        avg_f1 = round(sum(r["f1"] for r in rows) / max(1, len(rows)), 4)
        report["models"][mspec] = {
            "avg_recall": avg_r,
            "avg_precision": avg_p,
            "avg_f1": avg_f1,
            "total_sec": round(tot_sec, 2),
            "total_cost_usd": round(tot_cost, 5),
            "rows": rows,
        }

    # Если моделей >= 2, считаем Dual-Reader (union) для лучшей пары
    if len(models) >= 2:
        m_a, m_b = models[0], models[1]
        u_rows = []
        for pname, sp, _ in part_dirs:
            spec = json.loads(sp.read_text(encoding="utf-8"))
            merged = merge_dual_reader(preds_cache[m_a][pname], preds_cache[m_b][pname])
            sc_u = score_features_vs_spec(merged["union"], spec)
            u_rows.append({"part": pname, "disputes": len(merged["disputes"]), **sc_u})
        report["dual_reader"][f"{m_a} + {m_b}"] = {
            "avg_recall": round(sum(r["recall"] for r in u_rows) / max(1, len(u_rows)), 4),
            "avg_precision": round(sum(r["precision"] for r in u_rows) / max(1, len(u_rows)), 4),
            "avg_f1": round(sum(r["f1"] for r in u_rows) / max(1, len(u_rows)), 4),
            "rows": u_rows,
        }
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WAVE-65: Бенчмарк VLM на ГОСТ/ЕСКД чертежах")
    ap.add_argument("--models", required=True, help="Список моделей через запятую (ollama:..., or:...)")
    ap.add_argument("--dir", default="benchmark/parts", help="Папка эталонных деталей")
    ap.add_argument("--parts", default="01,02,03,04,05,08", help="Префиксы деталей через запятую")
    ap.add_argument("--out", help="Сохранить JSON-отчёт")
    args = ap.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    prefixes = [p.strip() for p in args.parts.split(",") if p.strip()]
    rep = run_benchmark(models, Path(args.dir), prefixes)
    if args.out:
        Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== СВОДКА БЕНЧМАРКА ===", flush=True)
    for m, st in rep["models"].items():
        print(f"  {m:32s} | Recall={st['avg_recall']:.3f} | Prec={st['avg_precision']:.3f} | F1={st['avg_f1']:.3f} | {st['total_sec']}s | ${st['total_cost_usd']:.4f}", flush=True)
    for pair, st in rep["dual_reader"].items():
        print(f"  DUAL[{pair}] | Recall={st['avg_recall']:.3f} | Prec={st['avg_precision']:.3f} | F1={st['avg_f1']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
