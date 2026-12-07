"""WAVE-64 (CAD-DRAWMIND-MATCH): Детерминированная сверка PDF чертежа ↔ 3D PartSpec JSON.

Идея DrawMind3D (адаптирована под ГОСТ ЕСКД + КОМПАС-3D):
  1. Vector-first извлечение всех выносок/размеров/обозначений из PDF (PyMuPDF, 0 токенов LLM):
     отверстия (`4 отв. ⌀11`), резьбы (`M20×1,5`), посадки (`⌀38H7`, `⌀28k6`), фаски (`4 фаски 1,6×45°`),
     радиусы (`R10`, `R1,6`), шпонки (`8N9`, `8Js9`), шероховатости (`Ra 1,6`), зубчатые параметры (`m`, `z`).
  2. Извлечение эталонного списка конструктивных элементов из 3D `partspec.json`.
  3. Оптимальное двудольное сопоставление 1-к-1 венгерским алгоритмом (Kuhn–Munkres, чистый Python, O(n³)).
  4. Выявление:
     - `missing_in_pdf` — элементы 3D-модели, потерянные на чертеже (пропущенные отверстия, резьбы, посадки, Ra);
     - `partial_matches` — расхождение числа отверстий/фасок, шага резьбы или поля допуска;
     - `recall`, `precision`, `f1`, `ok`.

CLI:
  python tools/cad_drawmind_verify.py <pdf_или_папка> [--spec partspec.json] [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf as fitz

PT_TO_MM = 25.4 / 72.0
INF = 1e6

_DEC = r"\d+(?:[,.]\d+)?"
_FIT_RE = r"[A-Za-z]{1,2}\d{1,2}"


@dataclass
class CadFeature:
    kind: str  # hole_array, bore, thread, fit_diam, chamfer, fillet, keyway, rough, gear_m, gear_z
    value: float
    count: int = 1
    extra: str = ""  # fit (H7, k6, N9), pitch (1.5), depth (42), etc.
    raw: str = ""
    box: tuple[float, float, float, float] | None = None


def _num(s: str) -> float:
    return float(str(s).replace(",", ".").strip())


def _norm_fit(s: str) -> str:
    return re.sub(r"\s+", "", str(s or "")).replace("jS", "Js").replace("JS", "Js")


def _norm_kompas_text(s: str) -> str:
    """Нормализация глифов шрифта GOST type A из PDF КОМПАС-3D (Ç → ⌀, • → ×)."""
    return (
        str(s or "")
        .replace("\u00c7", "⌀")  # GOST type A diameter glyph 'Ç'
        .replace("\u2022", "×")  # GOST type A multiplication glyph '•'
        .replace("Ø", "⌀")
        .replace("ø", "⌀")
        .replace("∅", "⌀")
    )


def hungarian_assign(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Чисто-питоновский венгерский алгоритм (Jonker–Volgenant / Kuhn–Munkres, O(n^3)).

    Возвращает список пар (row_idx, col_idx) минимальной суммарной стоимости.
    Поддерживает прямоугольные матрицы любых размеров.
    """
    n_rows = len(cost)
    n_cols = len(cost[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return []

    transposed = n_rows > n_cols
    if transposed:
        mat = [[cost[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n, m = n_cols, n_rows
    else:
        mat = [list(row) for row in cost]
        n, m = n_rows, n_cols

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row_i0 = mat[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, m + 1):
        if p[j] > 0:
            r, c = (j - 1, p[j] - 1) if transposed else (p[j] - 1, j - 1)
            pairs.append((r, c))
    pairs.sort()
    return pairs


def extract_spec_features(spec: dict) -> list[CadFeature]:
    """Извлекает все проверяемые конструктивные элементы из 3D partspec.json."""
    feats: list[CadFeature] = []
    chamfer_counts: dict[float, int] = {}
    fillet_seen: list[float] = []

    def _add_chamfer(val, cnt=1):
        if val and float(val) > 0:
            v = round(float(val), 2)
            chamfer_counts[v] = chamfer_counts.get(v, 0) + cnt

    for f in spec.get("features") or ():
        op = f.get("op", "")
        if op == "shaft":
            seen_shaft_fits: set[tuple[float, str]] = set()
            steps = list(f.get("steps") or ())
            for idx, st in enumerate(steps):
                d_val = float(st.get("d") or st.get("diameter") or 0)
                fit = _norm_fit(st.get("fit") or st.get("tol") or "")
                thr = str(st.get("thread") or "")
                ra = st.get("ra")
                if thr:
                    m_t = re.match(r"^[MМ]\s*(\d+(?:[.,]\d+)?)(?:[xх×](\d+(?:[.,]\d+)?))?", thr, re.I)
                    if m_t:
                        feats.append(CadFeature(
                            kind="thread",
                            value=_num(m_t.group(1)),
                            extra=str(_num(m_t.group(2))) if m_t.group(2) else "",
                            raw=thr,
                        ))
                elif fit and d_val > 0:
                    key_sf = (round(d_val, 2), fit)
                    if key_sf not in seen_shaft_fits:
                        seen_shaft_fits.add(key_sf)
                        feats.append(CadFeature(kind="fit_diam", value=d_val, extra=fit, raw=f"⌀{d_val:g}{fit}"))
                if ra:
                    feats.append(CadFeature(kind="rough", value=_num(str(ra)), raw=f"Ra {ra}"))
                if st.get("ra_left"):
                    feats.append(CadFeature(kind="rough", value=_num(str(st["ra_left"])), raw=f"Ra {st['ra_left']}"))
                if st.get("ra_right"):
                    feats.append(CadFeature(kind="rough", value=_num(str(st["ra_right"])), raw=f"Ra {st['ra_right']}"))
                if st.get("chamfer"):
                    # Геометрически точный подсчёт наружных кромок ступени (левый/правый торец или уступ вниз)
                    prev_d = float(steps[idx - 1].get("d") or steps[idx - 1].get("diameter") or 0) if idx > 0 else 0.0
                    next_d = float(steps[idx + 1].get("d") or steps[idx + 1].get("diameter") or 0) if idx + 1 < len(steps) else 0.0
                    outer_edges = (1 if (idx == 0 or prev_d < d_val) else 0) + (1 if (idx + 1 == len(steps) or next_d < d_val) else 0)
                    _add_chamfer(st["chamfer"], max(1, outer_edges))
                for ck in ("chamfer_left", "chamfer_right", "chamfer_l", "chamfer_r"):
                    if st.get(ck):
                        _add_chamfer(st[ck], 1)
                for fk in ("fillet", "fillet_left", "fillet_right", "fillet_l", "fillet_r"):
                    if st.get(fk):
                        fillet_seen.append(round(float(st[fk]), 2))
                gear = st.get("gear")
                if isinstance(gear, dict):
                    if gear.get("m"):
                        feats.append(CadFeature(kind="gear_m", value=float(gear["m"]), raw=f"m={gear['m']}"))
                    if gear.get("z"):
                        feats.append(CadFeature(kind="gear_z", value=float(gear["z"]), raw=f"z={gear['z']}"))
            # Внутренние отверстия (bore) внутри op=='shaft' (колесо, стакан, фланец, втулка, шкив, гайка, кольцо)
            for b_st in f.get("bore") or ():
                if not isinstance(b_st, dict):
                    continue
                bd = float(b_st.get("d") or 0)
                bfit = _norm_fit(b_st.get("fit") or b_st.get("tol") or "")
                bthr = str(b_st.get("thread") or "")
                if bthr:
                    m_t = re.match(r"^[MМ]\s*(\d+(?:[.,]\d+)?)(?:[xх×](\d+(?:[.,]\d+)?))?", bthr, re.I)
                    if m_t:
                        feats.append(CadFeature(
                            kind="thread",
                            value=_num(m_t.group(1)),
                            extra=str(_num(m_t.group(2))) if m_t.group(2) else "",
                            raw=bthr,
                        ))
                elif bd > 0:
                    feats.append(CadFeature(kind="bore", value=bd, extra=bfit, raw=f"⌀{bd:g}{bfit}"))
                if b_st.get("ra"):
                    feats.append(CadFeature(kind="rough", value=_num(str(b_st["ra"])), raw=f"Ra {b_st['ra']}"))
                bkey = b_st.get("key")
                if isinstance(bkey, dict) and bkey.get("b"):
                    kw_fit = _norm_fit(bkey.get("fit") or "")
                    feats.append(CadFeature(kind="keyway", value=float(bkey["b"]), extra=kw_fit, raw=f"{bkey['b']:g}{kw_fit}"))
                if b_st.get("chamfer"):
                    _add_chamfer(b_st["chamfer"], 2 if b_st.get("chamfer_both") else 1)
        elif op in ("bore", "hole"):
            d_val = float(f.get("d") or f.get("diameter") or 0)
            cnt = int(f.get("count") or 1)
            pat = f.get("pattern")
            if isinstance(pat, dict):
                if pat.get("type") == "grid":
                    cnt = max(cnt, int(pat.get("nx") or 1) * int(pat.get("ny") or 1))
                elif pat.get("type") == "circle":
                    cnt = max(cnt, int(pat.get("count") or 1))
                    at = f.get("at") or [0, 0, 0]
                    ctr = pat.get("center") or [0, 0]
                    ax = str(pat.get("axis") or f.get("axis") or "X").upper()
                    c2 = (at[1] - ctr[0], at[2] - ctr[1]) if ax == "X" else (at[0] - ctr[0], at[1] - ctr[1])
                    pcd = round(2.0 * math.hypot(c2[0], c2[1]), 1)
                    if pcd > 0:
                        feats.append(CadFeature(kind="fit_diam", value=pcd, extra="", raw=f"⌀{pcd:g}"))
            if f.get("positions") and isinstance(f["positions"], list):
                cnt = max(cnt, len(f["positions"]))
            fit = _norm_fit(f.get("fit") or f.get("tol") or "")
            thr = str(f.get("thread") or "")
            depth = f.get("depth")
            if thr:
                m_t = re.match(r"^[MМ]\s*(\d+(?:[.,]\d+)?)(?:[xх×](\d+(?:[.,]\d+)?))?", thr, re.I)
                if m_t:
                    feats.append(CadFeature(
                        kind="thread",
                        value=_num(m_t.group(1)),
                        count=cnt,
                        extra=str(_num(m_t.group(2))) if m_t.group(2) else "",
                        raw=thr,
                    ))
            elif cnt > 1 and d_val > 0:
                feats.append(CadFeature(kind="hole_array", value=d_val, count=cnt, extra=fit, raw=f"{cnt} отв. ⌀{d_val:g}"))
            elif d_val > 0 and (fit or depth or op == "bore"):
                ext = fit
                feats.append(CadFeature(kind="bore", value=d_val, count=1, extra=ext, raw=f"⌀{d_val:g}{fit}"))
            if f.get("ra"):
                feats.append(CadFeature(kind="rough", value=_num(str(f["ra"])), raw=f"Ra {f['ra']}"))
            for ck in ("chamfer", "chamfer_left", "chamfer_right", "chamfer_top", "chamfer_bottom"):
                if f.get(ck):
                    _add_chamfer(f[ck], 1)
        elif op == "cyl":
            d_val = float(f.get("d") or 0)
            fit = _norm_fit(f.get("fit") or "")
            if d_val > 0:
                feats.append(CadFeature(kind="fit_diam", value=d_val, extra=fit, raw=f"⌀{d_val:g}{fit}"))
            if f.get("ra"):
                feats.append(CadFeature(kind="rough", value=_num(str(f["ra"])), raw=f"Ra {f['ra']}"))
        elif op in ("bolt_circle", "holes", "hole_pattern"):
            d_val = float(f.get("d") or f.get("diameter") or 0)
            cnt = int(f.get("count") or f.get("n") or 1)
            if d_val > 0:
                feats.append(CadFeature(kind="hole_array", value=d_val, count=cnt, raw=f"{cnt} отв. ⌀{d_val:g}"))
            if f.get("pcd") or f.get("D"):
                pcd = float(f.get("pcd") or f.get("D"))
                feats.append(CadFeature(kind="fit_diam", value=pcd, extra="", raw=f"⌀{pcd:g}"))
        elif op in ("slot", "keyway"):
            w = float(f.get("width") or f.get("w") or 0)
            fit = _norm_fit(f.get("fit") or "")
            if w > 0:
                feats.append(CadFeature(kind="keyway", value=w, extra=fit, raw=f"{w:g}{fit}"))
            if f.get("ra"):
                feats.append(CadFeature(kind="rough", value=_num(str(f["ra"])), raw=f"Ra {f['ra']}"))
        elif op in ("plate", "box", "flange"):
            if f.get("fillet") or f.get("corner_r"):
                fillet_seen.append(round(float(f.get("fillet") or f.get("corner_r")), 2))
            if f.get("ra"):
                feats.append(CadFeature(kind="rough", value=_num(str(f["ra"])), raw=f"Ra {f['ra']}"))

    # Уникальные номиналы фасок (на чертеже ЕСКД они объединяются в «N фасок C×45°»)
    for ch_val, ch_cnt in sorted(chamfer_counts.items()):
        feats.append(CadFeature(kind="chamfer", value=ch_val, count=ch_cnt, raw=f"{ch_cnt} фасок {ch_val:g}×45°"))

    # Уникальные радиусы скруглений (по номиналу — на чертеже указываются 1-2 раза)
    for rv in sorted(set(fillet_seen)):
        feats.append(CadFeature(kind="fillet", value=rv, raw=f"R{rv:g}"))

    return feats


def _in_stamp_or_corner(x0: float, y0: float, pw: float, ph: float) -> bool:
    if x0 > pw - 190 and y0 > ph - 65:
        return True
    if x0 > pw - 85 and y0 < 38:
        return True
    if x0 < 80 and y0 < 22:
        return True
    return False


def _in_tt_zone(x0: float, y0: float, pw: float, ph: float, txt: str) -> bool:
    if x0 > pw - 210 and y0 > ph - 115 and re.match(r"^\d+\.\s", txt):
        return True
    return False


def extract_pdf_callouts(pdf_path: str | Path) -> list[CadFeature]:
    """Vector-first извлечение всех инженерных выносок и обозначений из PDF."""
    callouts: list[CadFeature] = []
    with fitz.open(str(pdf_path)) as doc:
        page = doc[0]
        pw, ph = page.rect.width * PT_TO_MM, page.rect.height * PT_TO_MM
        blocks = page.get_text("dict").get("blocks") or ()
        lines_out: list[tuple[tuple[float, float, float, float], str]] = []
        for b in blocks:
            for ln in b.get("lines") or ():
                spans = ln.get("spans") or ()
                txt = "".join(s.get("text", "") for s in spans).strip()
                if not txt:
                    continue
                bx = ln.get("bbox") or (0, 0, 0, 0)
                box_mm = tuple(round(c * PT_TO_MM, 1) for c in bx)
                if _in_stamp_or_corner(box_mm[0], box_mm[1], pw, ph):
                    continue
                if _in_tt_zone(box_mm[0], box_mm[1], pw, ph, txt):
                    continue
                lines_out.append((box_mm, txt))

    # Объединяем рядом стоящие фрагменты на одной ГОРИЗОНТАЛЬНОЙ строке (напр. «Ra» + «1,6», «4 отв.» + «⌀11»).
    # Вертикальные надписи (повёрнутые на 90°, напр. «⌀95h11» рядом с «⌀30H7») НЕ склеиваем!
    def _is_vert(b):
        return (b[3] - b[1]) > max(6.0, (b[2] - b[0]) * 1.35)

    merged: list[tuple[tuple[float, float, float, float], str]] = []
    used = [False] * len(lines_out)
    for i, (bi, ti) in enumerate(lines_out):
        if used[i]:
            continue
        cur_b, cur_t = bi, ti
        used[i] = True
        if not _is_vert(cur_b):
            changed = True
            while changed:
                changed = False
                for j, (bj, tj) in enumerate(lines_out):
                    if used[j] or _is_vert(bj):
                        continue
                    same_y = abs(bj[1] - cur_b[1]) <= 2.8 and abs(bj[3] - cur_b[3]) <= 3.5
                    gap_x = bj[0] - cur_b[2]
                    if same_y and -1.5 <= gap_x <= 6.0:
                        cur_t = f"{cur_t} {tj}".strip()
                        cur_b = (min(cur_b[0], bj[0]), min(cur_b[1], bj[1]), max(cur_b[2], bj[2]), max(cur_b[3], bj[3]))
                        used[j] = True
                        changed = True
        merged.append((cur_b, cur_t))

    full_text = "\n".join(t for _, t in merged)

    for box, txt in merged:
        s = _norm_kompas_text(txt).strip()
        # 1. Массив отверстий: «4 отв. ⌀11», «6 отв. Ø9»
        m = re.search(rf"(\d+)\s*отв\.?\s*[⌀Øø∅]?\s*({_DEC})({_FIT_RE})?", s, re.I)
        if m:
            callouts.append(CadFeature(
                kind="hole_array",
                value=_num(m.group(2)),
                count=int(m.group(1)),
                extra=_norm_fit(m.group(3) or ""),
                raw=s,
                box=box,
            ))
            continue

        # 2. Фаски: «4 фаски 1,6×45°», «5 фасок 1,6x45°», «1×45°»
        m = re.search(rf"(?:(\d+)\s*фас[ок][ки]?\s*)?({_DEC})\s*[×xх]\s*45°?", s, re.I)
        if m:
            callouts.append(CadFeature(
                kind="chamfer",
                value=_num(m.group(2)),
                count=int(m.group(1)) if m.group(1) else 1,
                raw=s,
                box=box,
            ))
            continue

        # 3. Шероховатость: «Ra 1,6», «Ra 0,8»
        m = re.search(rf"\bRa\s*({_DEC})", s, re.I)
        if m:
            callouts.append(CadFeature(kind="rough", value=_num(m.group(1)), raw=s, box=box))
            continue

        # 4. Метрическая резьба: «M20×1,5», «М36х2»
        m = re.search(rf"\b[MМ]\s*(\d+(?:[,.]\d+)?)\s*(?:[×xх]\s*({_DEC}))?", s)
        if m and not re.search(r"ГОСТ|Масса|Масштаб", s, re.I):
            callouts.append(CadFeature(
                kind="thread",
                value=_num(m.group(1)),
                extra=str(_num(m.group(2))) if m.group(2) else "",
                raw=s,
                box=box,
            ))
            continue

        # 5. Радиус: «R1,6», «R10», «R4»
        m = re.match(rf"^R\s*({_DEC})\b", s)
        if m:
            callouts.append(CadFeature(kind="fillet", value=_num(m.group(1)), raw=s, box=box))
            continue

        # 6. Диаметр (с посадкой, глубиной или без): «⌀38H7», «⌀16H7, глуб. 42», «⌀114»
        m = re.search(rf"[⌀Øø∅]\s*({_DEC})\s*({_FIT_RE})?", s)
        if m:
            val = _num(m.group(1))
            fit = _norm_fit(m.group(2) or "")
            is_hole_fit = bool(fit and fit[0].isupper()) or ("глуб" in s.lower())
            callouts.append(CadFeature(
                kind="bore" if is_hole_fit else "fit_diam",
                value=val,
                extra=fit,
                raw=s,
                box=box,
            ))
            continue

        # 7. Ширина шпоночного паза с допуском: «8N9», «8Js9», «6N9»
        m = re.match(rf"^({_DEC})\s*([NJ][sS]?\d{{1,2}})$", s)
        if m:
            callouts.append(CadFeature(
                kind="keyway",
                value=_num(m.group(1)),
                extra=_norm_fit(m.group(2)),
                raw=s,
                box=box,
            ))
            continue

    # 8. Таблица параметров зубчатого колеса (ГОСТ 2.403): «Модуль | m | 2,5», «Число зубьев | z | 36»
    if "Модуль" in full_text:
        for i, (_, t) in enumerate(merged):
            if "Модуль" in t:
                for j in range(max(0, i - 2), min(len(merged), i + 5)):
                    mm = re.match(rf"^({_DEC})$", merged[j][1].strip())
                    if mm:
                        callouts.append(CadFeature(kind="gear_m", value=_num(mm.group(1)), raw=f"m={mm.group(1)}"))
                        break
            if "Число зубьев" in t and "измерен" not in t:
                for j in range(max(0, i - 2), min(len(merged), i + 5)):
                    mz = re.match(r"^(\d{1,3})$", merged[j][1].strip())
                    if mz:
                        callouts.append(CadFeature(kind="gear_z", value=float(mz.group(1)), raw=f"z={mz.group(1)}"))
                        break

    return callouts


def _pair_cost(sf: CadFeature, pc: CadFeature) -> float:
    """Стоимость сопоставления 3D-элемента sf с 2D-выноской pc (0.0 = идеально, INF = несовместимо)."""
    # Совместимость классов (bore и fit_diam могут пересекаться для гладких отверстий без H7)
    compat = (sf.kind == pc.kind) or ({sf.kind, pc.kind} == {"bore", "fit_diam"})
    if not compat:
        return INF

    # Проверка числового значения (допуск 0.15 мм / 1%)
    tol = max(0.15, 0.01 * max(abs(sf.value), 1.0))
    if abs(sf.value - pc.value) > tol:
        return INF

    cost = 0.0
    if sf.kind != pc.kind:
        cost += 0.10

    if sf.kind == "hole_array":
        if sf.count != pc.count:
            cost += 0.45  # диаметр совпал, но число отверстий другое!
    elif sf.kind == "chamfer":
        # P0-05 + P0-07: любое расхождение числа фасок в обе стороны (4 vs 1 и 1 vs 4) — частичное совпадение (>= 0.35)!
        if sf.count != pc.count:
            cost += 0.40
    elif sf.kind in ("bore", "fit_diam", "keyway"):
        # P0-01: в ЕСКД/ISO 286 регистр поля допуска критичен (H7 != h7 — отверстие vs вал)!
        if sf.extra and pc.extra and sf.extra != pc.extra:
            cost += 0.50  # несовпадение поля допуска (напр. H7 vs h7)!
        elif sf.extra and not pc.extra:
            cost += 0.40  # потерян допуск посадки!
    elif sf.kind == "thread":
        # P0-04: потеря обязательного шага мелкой резьбы (M12x1.25 vs M12) или несовпадение шага!
        if sf.extra and pc.extra and abs(_num(sf.extra) - _num(pc.extra)) > 0.05:
            cost += 0.50
        elif sf.extra and not pc.extra:
            cost += 0.45  # потерян шаг резьбы!

    return round(cost, 3)


def verify_pdf_vs_spec(pdf_path: str | Path, spec: dict) -> dict:
    """Полная двусторонняя сверка PDF ↔ 3D partspec.json венгерским алгоритмом."""
    spec_feats = extract_spec_features(spec)
    pdf_callouts = extract_pdf_callouts(pdf_path)

    _CRITICAL_EXTRA_KINDS = {"thread", "hole_array", "keyway", "gear_m", "gear_z"}

    if not spec_feats:
        # P0-08: даже при пустом PartSpec критические фантомные выноски в PDF блокируют ok=False!
        extra_critical = [
            asdict(pc) for pc in pdf_callouts if pc.kind in _CRITICAL_EXTRA_KINDS
        ]
        return {
            "ok": len(extra_critical) == 0,
            "pdf": str(pdf_path),
            "expected": 0,
            "extracted": len(pdf_callouts),
            "matched": 0,
            "partial": [],
            "missing_in_pdf": [],
            "extra_in_pdf": extra_critical,
            "recall": 1.0,
        }

    # Строим матрицу стоимостей с фиктивными столбцами «не найдено» (стоимость 0.99),
    # чтобы венгерский алгоритм всегда выбирал валидные совпадения (cost < 0.99).
    n_s = len(spec_feats)
    n_p = len(pdf_callouts)
    UNMATCHED_COST = 0.99
    cost_mat: list[list[float]] = []
    for sf in spec_feats:
        row = [_pair_cost(sf, pc) for pc in pdf_callouts] + [UNMATCHED_COST] * n_s
        cost_mat.append(row)

    pairs = hungarian_assign(cost_mat)
    matched: list[dict] = []
    partial: list[dict] = []
    missing: list[dict] = []
    matched_pdf_idx: set[int] = set()

    for r, c in pairs:
        sf = spec_feats[r]
        if c < n_p and cost_mat[r][c] < UNMATCHED_COST:
            pc = pdf_callouts[c]
            matched_pdf_idx.add(c)
            rec = {
                "spec": asdict(sf),
                "pdf": asdict(pc),
                "cost": cost_mat[r][c],
            }
            if cost_mat[r][c] >= 0.35:
                partial.append(rec)
            else:
                matched.append(rec)
        else:
            missing.append(asdict(sf))

    # P0-06: двусторонняя проверка — критические фантомные выноски в PDF (резьба, массив отверстий, шпонка, зубчатый венец),
    # которых нет в 3D partspec.json, фиксируются в extra_in_pdf и блокируют ok=False!
    extra_critical = [
        asdict(pdf_callouts[j])
        for j in range(n_p)
        if j not in matched_pdf_idx and pdf_callouts[j].kind in _CRITICAL_EXTRA_KINDS
    ]

    recall = round((len(matched) + 0.5 * len(partial)) / n_s, 4)
    ok = (len(missing) == 0 and len(partial) == 0 and len(extra_critical) == 0)
    return {
        "ok": ok,
        "pdf": str(pdf_path),
        "expected": n_s,
        "extracted": n_p,
        "matched": len(matched),
        "partial": partial,
        "missing_in_pdf": missing,
        "extra_in_pdf": extra_critical,
        "recall": recall,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WAVE-64: DrawMind3D-сверка PDF ↔ 3D partspec.json")
    ap.add_argument("target", help="PDF-файл или папка с подпапками деталей")
    ap.add_argument("--spec", help="Путь к partspec.json (для одиночного PDF)")
    ap.add_argument("--json", action="store_true", help="Вывести JSON")
    args = ap.parse_args(argv)

    target = Path(args.target)
    results = []
    if target.is_file():
        spec_p = Path(args.spec) if args.spec else target.parent / "partspec.json"
        spec = json.loads(spec_p.read_text(encoding="utf-8"))
        results.append(verify_pdf_vs_spec(target, spec))
    else:
        for sp in sorted(target.rglob("partspec.json")):
            pdfs = sorted(sp.parent.glob("*.pdf"))
            if not pdfs:
                continue
            spec = json.loads(sp.read_text(encoding="utf-8"))
            results.append(verify_pdf_vs_spec(pdfs[0], spec))

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        ok_n = sum(1 for r in results if r["ok"])
        for r in results:
            name = Path(r["pdf"]).stem
            miss = [m["raw"] for m in r["missing_in_pdf"]]
            part = [f"{p['spec']['raw']}!={p['pdf']['raw']}" for p in r["partial"]]
            print(f"{name}: ok={r['ok']} matched={r['matched']}/{r['expected']} recall={r['recall']:.2f} miss={miss} partial={part}")
        print(f"ИТОГ: {ok_n}/{len(results)} без расхождений PDF ↔ 3D")
    if not results:
        if not args.json:
            print("ОШИБКА: не найдено ни одного чертежа для проверки")
        return 1
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
