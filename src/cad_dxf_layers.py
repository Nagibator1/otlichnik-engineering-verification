#!/usr/bin/env python3
"""ARC-CAD-DXF-LAYERS — план в миллиметрах, DXF R12 и два SVG листа."""

from __future__ import annotations

import argparse
from html import escape
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from typing import NamedTuple


CAD_LAYERS = {
    "AXES": {"aci": 8, "dark": "#64748b", "linetype": "DASHED", "width": 0.18},
    "WALLS": {"aci": 7, "dark": "#f8fafc", "light": "#0f172a", "width": 0.5},
    "PARTITIONS": {"aci": 3, "dark": "#22c55e", "width": 0.25},
    "DOORS": {"aci": 2, "dark": "#f59e0b", "width": 0.35},
    "WINDOWS": {"aci": 4, "dark": "#38bdf8", "width": 0.35},
    "DIMENSIONS": {"aci": 6, "dark": "#e879f9", "width": 0.18},
    "LABELS": {"aci": 5, "dark": "#60a5fa", "width": 0.25},
    "FRAME_GOST": {"aci": 7, "dark": "#e2e8f0", "light": "#0f172a", "width": 0.35},
}

_FRAME = "FRAME_GOST"
_OPENING_LAYERS = {"door": "DOORS", "window": "WINDOWS"}
_COORDS = ("x1", "y1", "x2", "y2")
_STEM = re.compile(r"[a-zA-Z0-9._-]{1,60}")
_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", re.I)
_NON_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_PAPER_FORMATS = ((210, 297), (297, 420), (420, 594), (594, 841), (841, 1189))


def _text(value, field: str, *, required: bool = False) -> str:
    if not isinstance(value, str) or (required and not value.strip()):
        expected = "непустая строка" if required else "строка"
        raise ValueError(f"{field}: ожидается {expected}")
    if _NON_XML.search(value):
        raise ValueError(f"{field}: недопустимый символ XML")
    return value


def _finite(value, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field}: ожидается число")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{field}: число вне диапазона") from error
    if not math.isfinite(number) or (positive and number <= 0):
        expected = "конечное число больше нуля" if positive else "конечное число"
        raise ValueError(f"{field}: ожидается {expected}")
    return number


def _choice(value, choices, field: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{field}: ожидается одно из значений {', '.join(choices)}")
    return value


def _items(spec: dict, key: str):
    items = spec.get(key, [])
    if not isinstance(items, list) or (key == "walls" and not items):
        expected = "непустой список" if key == "walls" else "список"
        raise ValueError(f"{key}: ожидается {expected}")
    for index, item in enumerate(items):
        field = f"{key}[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{field}: ожидается словарь")
        yield item, field


def _segment(item: dict, field: str) -> dict:
    coords = {key: _finite(item.get(key), f"{field}.{key}") for key in _COORDS}
    length = math.hypot(coords["x2"] - coords["x1"], coords["y2"] - coords["y1"])
    _finite(length, f"{field}: длина отрезка", positive=True)
    return coords


def validate_plan_spec(spec: dict) -> dict:
    """Проверить поля и вернуть новый план с числовыми полями типа float."""
    if not isinstance(spec, dict):
        raise ValueError("plan_spec: ожидается словарь")
    return {
        "title": _text(spec.get("title"), "title", required=True),
        "scale": _text(spec.get("scale", "1:100"), "scale", required=True),
        "width_mm": _finite(spec.get("width_mm"), "width_mm", positive=True),
        "height_mm": _finite(spec.get("height_mm"), "height_mm", positive=True),
        "walls": [
            dict(
                _segment(item, field),
                thickness_mm=_finite(item.get("thickness_mm"), f"{field}.thickness_mm", positive=True),
                layer=_choice(item.get("layer", "WALLS"), ("WALLS", "PARTITIONS"), f"{field}.layer"),
            )
            for item, field in _items(spec, "walls")
        ],
        "openings": [
            dict(_segment(item, field), kind=_choice(item.get("kind"), _OPENING_LAYERS, f"{field}.kind"))
            for item, field in _items(spec, "openings")
        ],
        "axes": [
            {
                "label": _text(item.get("label"), f"{field}.label"),
                "orientation": _choice(item.get("orientation"), ("x", "y"), f"{field}.orientation"),
                "pos_mm": _finite(item.get("pos_mm"), f"{field}.pos_mm"),
            }
            for item, field in _items(spec, "axes")
        ],
        "dimensions": [
            dict(_segment(item, field), text=_text(item.get("text"), f"{field}.text"))
            for item, field in _items(spec, "dimensions")
        ],
        "labels": [
            {
                "x": _finite(item.get("x"), f"{field}.x"),
                "y": _finite(item.get("y"), f"{field}.y"),
                "text": _text(item.get("text"), f"{field}.text"),
            }
            for item, field in _items(spec, "labels")
        ],
    }


class _Line(NamedTuple):
    layer: str
    x1: float
    y1: float
    x2: float
    y2: float


class _Circle(NamedTuple):
    layer: str
    x: float
    y: float
    radius: float


class _Text(NamedTuple):
    layer: str
    x: float
    y: float
    height: float
    value: str
    max_width: float | None = None

    def width(self) -> float:
        estimated = self.height * len(self.value)
        return estimated if self.max_width is None else min(self.max_width, estimated)


_Entity = _Line | _Circle | _Text


def _rectangle(layer: str, left: float, bottom: float, right: float, top: float) -> list[_Line]:
    return [
        _Line(layer, left, bottom, right, bottom),
        _Line(layer, right, bottom, right, top),
        _Line(layer, right, top, left, top),
        _Line(layer, left, top, left, bottom),
    ]


def _model_units_per_mm(scale: str) -> float:
    numerator, colon, denominator = scale.partition(":")
    if not colon:
        return 100.0
    try:
        first, second = float(numerator), float(denominator)
    except ValueError:
        return 100.0
    _finite(first, "scale", positive=True)
    _finite(second, "scale", positive=True)
    return _finite(second / first, "scale", positive=True)


def _plan_entities(plan: dict, unit: float) -> list[_Entity]:
    width, height = plan["width_mm"], plan["height_mm"]
    entities: list[_Entity] = []
    for axis in plan["axes"]:
        pos = axis["pos_mm"]
        if axis["orientation"] == "x":
            end_x, end_y = pos, height + 5 * unit
            entities.append(_Line("AXES", pos, -5 * unit, end_x, end_y))
        else:
            end_x, end_y = width + 5 * unit, pos
            entities.append(_Line("AXES", -5 * unit, pos, end_x, end_y))
        entities.append(_Circle("AXES", end_x, end_y, 3 * unit))
        entities.append(_Text("AXES", end_x - 2 * unit, end_y - unit, 2 * unit, axis["label"], 4 * unit))

    for index, wall in enumerate(plan["walls"]):
        x1, y1, x2, y2 = (wall[key] for key in _COORDS)
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        half = wall["thickness_mm"] / 2
        # W18A: смещение по единичной нормали сохраняет толщину и на диагоналях.
        ox, oy = -dy / length * half, dx / length * half
        first = _Line(wall["layer"], x1 + ox, y1 + oy, x2 + ox, y2 + oy)
        second = _Line(wall["layer"], x1 - ox, y1 - oy, x2 - ox, y2 - oy)
        if first == second or first[1:3] == first[3:] or second[1:3] == second[3:]:
            raise ValueError(f"walls[{index}]: контур вне точности координат")
        entities.extend((first, second))

    for opening in plan["openings"]:
        entities.append(_Line(_OPENING_LAYERS[opening["kind"]], *(opening[key] for key in _COORDS)))
    for dim in plan["dimensions"]:
        x1, y1, x2, y2 = (dim[key] for key in _COORDS)
        entities.append(_Line("DIMENSIONS", x1, y1, x2, y2))
        for x, y in ((x1, y1), (x2, y2)):
            entities.append(_Line("DIMENSIONS", x - unit, y - unit, x + unit, y + unit))
        entities.append(_Text("DIMENSIONS", x1 / 2 + x2 / 2, y1 / 2 + y2 / 2 + 2 * unit, 2.5 * unit, dim["text"]))
    for label in plan["labels"]:
        entities.append(_Text("LABELS", label["x"], label["y"], 3.5 * unit, label["text"]))
    return entities


def _bounds(entity: _Entity) -> tuple[float, float, float, float]:
    if isinstance(entity, _Line):
        return min(entity.x1, entity.x2), min(entity.y1, entity.y2), max(entity.x1, entity.x2), max(entity.y1, entity.y2)
    if isinstance(entity, _Circle):
        return entity.x - entity.radius, entity.y - entity.radius, entity.x + entity.radius, entity.y + entity.radius
    return entity.x, entity.y, entity.x + entity.width(), entity.y + entity.height


def _sheet_size(width: float, height: float) -> tuple[float, float]:
    for short, long in _PAPER_FORMATS:
        if width <= short and height <= long:
            return short, long
        if width <= long and height <= short:
            return long, short
    return max(210, width), max(297, height)


def _frame_entities(left: float, bottom: float, right: float, top: float, unit: float, plan: dict) -> list[_Entity]:
    # W18A: поля 20/5 мм и сетка основной надписи формы 1, как в gost_dxf_frame.py.
    inner_left, inner_bottom = left + 20 * unit, bottom + 5 * unit
    inner_right, inner_top = right - 5 * unit, top - 5 * unit
    stamp_x, stamp_y = inner_right - 185 * unit, inner_bottom
    entities: list[_Entity] = _rectangle(_FRAME, inner_left, inner_bottom, inner_right, inner_top)
    entities += _rectangle(_FRAME, stamp_x, stamp_y, inner_right, stamp_y + 55 * unit)
    grid = (
        (65, 0, 65, 55), (65, 40, 185, 40), (65, 15, 185, 15),
        (135, 0, 135, 40), (135, 20, 185, 20), (135, 35, 150, 35),
        (150, 20, 150, 40), (167, 20, 167, 40), (165, 15, 165, 20),
        (140, 20, 140, 35), (145, 20, 145, 35),
        *((0, y, 65, y) for y in range(5, 55, 5)),
        (7, 30, 7, 55), *((x, 0, x, 55) for x in (17, 40, 55)),
    )
    for x1, y1, x2, y2 in grid:
        entities.append(_Line(_FRAME, stamp_x + x1 * unit, stamp_y + y1 * unit, stamp_x + x2 * unit, stamp_y + y2 * unit))
    for value, x, y, size, width in (
        ("Изм.", 1, 31, 2, 5), ("Лист", 8, 31, 2, 8), ("№ докум.", 18, 31, 2, 21),
        ("Подп.", 41, 31, 2, 13), ("Дата", 56, 31, 2, 8), ("Разраб.", 1, 26, 2, 15),
        ("Пров.", 1, 21, 2, 15), ("Т. контр.", 1, 16, 2, 15),
        ("Н. контр.", 1, 6, 2, 15), ("Утв.", 1, 1, 2, 15),
        ("Лит.", 136, 36, 2, 13), ("Масса", 151, 36, 2, 15), ("Масштаб", 168, 36, 2, 16),
        ("Лист", 136, 16, 2, 11), ("Листов", 166, 16, 2, 13),
        (plan["title"], 66, 26, 5, 68), (plan["scale"], 168, 26, 3.5, 16),
        ("1", 152, 16, 2.5, 5), ("1", 180, 16, 2.5, 4),
    ):
        entities.append(_Text(_FRAME, stamp_x + x * unit, stamp_y + y * unit, size * unit, value, width * unit))
    return entities


class _Drawing(NamedTuple):
    entities: list[_Entity]
    unit: float
    left: float
    bottom: float
    right: float
    top: float
    paper_width: float
    paper_height: float


def _drawing(plan: dict) -> _Drawing:
    unit = _model_units_per_mm(plan["scale"])
    entities = _plan_entities(plan, unit)
    min_x, min_y, max_x, max_y = 0.0, 0.0, plan["width_mm"], plan["height_mm"]
    for entity in entities:
        x1, y1, x2, y2 = (_finite(value, "границы плана") for value in _bounds(entity))
        min_x, min_y = min(min_x, x1), min(min_y, y1)
        max_x, max_y = max(max_x, x2), max(max_y, y2)
    # W18A: весь план над штампом, исходные координаты модели остаются в миллиметрах.
    left, bottom = min_x - 28 * unit, min_y - 68 * unit
    needed_width = _finite((max_x - left) / unit + 13, "ширина листа", positive=True)
    needed_height = _finite((max_y - bottom) / unit + 13, "высота листа", positive=True)
    paper_width, paper_height = _sheet_size(needed_width, needed_height)
    left = _finite(left - (paper_width - needed_width) / 2 * unit, "левая граница листа")
    bottom = _finite(bottom - (paper_height - needed_height) / 2 * unit, "нижняя граница листа")
    right = _finite(left + paper_width * unit, "правая граница листа")
    top = _finite(bottom + paper_height * unit, "верхняя граница листа")
    if left == min_x or bottom == min_y or right <= max_x or top <= max_y:
        raise ValueError("границы листа вне точности координат")
    entities = _frame_entities(left, bottom, right, top, unit, plan) + entities
    return _Drawing(entities, unit, left, bottom, right, top, paper_width, paper_height)


def _dxf_text(value: str) -> str:
    # W18A: ASCII-кодирование текста DXF; управляющие символы не создают новые записи.
    output = []
    for ch in value.replace("\r\n", " "):
        if ch in "\r\n\t":
            output.append(" ")
        elif " " <= ch <= "~" and ch not in "\\%":
            output.append(ch)
        else:
            data = ch.encode("utf-16-be")
            output.extend(f"\\U+{data[i:i + 2].hex().upper()}" for i in range(0, len(data), 2))
    return "".join(output)


def _render_dxf(drawing: _Drawing) -> str:
    left, bottom, right, top = drawing.left, drawing.bottom, drawing.right, drawing.top
    unit = drawing.unit
    records = [
        (0, "SECTION"), (2, "HEADER"), (9, "$ACADVER"), (1, "AC1009"),
        (9, "$DWGCODEPAGE"), (3, "ANSI_1251"),
        (9, "$EXTMIN"), (10, left), (20, bottom), (30, 0),
        (9, "$EXTMAX"), (10, right), (20, top), (30, 0), (0, "ENDSEC"),
        (0, "SECTION"), (2, "TABLES"),
        (0, "TABLE"), (2, "LTYPE"), (70, 2),
        (0, "LTYPE"), (2, "CONTINUOUS"), (70, 0), (3, "Solid line"), (72, 65), (73, 0), (40, 0),
        (0, "LTYPE"), (2, "DASHED"), (70, 0), (3, "Dashed line"), (72, 65), (73, 2),
        (40, 5 * unit), (49, 3 * unit), (49, -2 * unit), (0, "ENDTAB"),
        (0, "TABLE"), (2, "LAYER"), (70, len(CAD_LAYERS) + 1),
        (0, "LAYER"), (2, "0"), (70, 0), (62, 7), (6, "CONTINUOUS"),
    ]
    for name, style in CAD_LAYERS.items():
        records.extend(((0, "LAYER"), (2, name), (70, 0), (62, style["aci"]), (6, style.get("linetype", "CONTINUOUS"))))
    records.extend((
        (0, "ENDTAB"), (0, "TABLE"), (2, "STYLE"), (70, 1),
        (0, "STYLE"), (2, "STANDARD"), (70, 0), (40, 0), (41, 1), (50, 0),
        (71, 0), (42, 2.5), (3, "txt"), (4, ""), (0, "ENDTAB"), (0, "ENDSEC"),
        (0, "SECTION"), (2, "BLOCKS"), (0, "ENDSEC"), (0, "SECTION"), (2, "ENTITIES"),
    ))
    for entity in drawing.entities:
        if isinstance(entity, _Line):
            layer, x1, y1, x2, y2 = entity
            records.extend(((0, "LINE"), (8, layer), (10, x1), (20, y1), (30, 0), (11, x2), (21, y2), (31, 0)))
        elif isinstance(entity, _Circle):
            layer, x, y, radius = entity
            records.extend(((0, "CIRCLE"), (8, layer), (6, "CONTINUOUS"), (10, x), (20, y), (30, 0), (40, radius)))
        elif entity.value.strip():
            layer, x, y, height, value, _ = entity
            width_factor = min(1.0, entity.width() / (height * len(value)))
            records.extend((
                (0, "TEXT"), (8, layer), (10, x), (20, y), (30, 0),
                (40, height), (1, _dxf_text(value)), (41, width_factor), (7, "STANDARD"),
            ))
    records.extend(((0, "ENDSEC"), (0, "EOF")))
    return "".join(f"{code}\n{value}\n" for code, value in records)


def build_dxf(spec: dict) -> str:
    """Вернуть ASCII DXF AC1009, с координатами стен в миллиметрах модели."""
    return _render_dxf(_drawing(validate_plan_spec(spec)))


def _svg_entity(entity: _Entity, unit: float, color: str, line_width: float) -> str:
    if isinstance(entity, _Line):
        dash = f' stroke-dasharray="{3 * unit} {2 * unit}"' if entity.layer == "AXES" else ""
        return (
            f'<line x1="{entity.x1}" y1="{-entity.y1}" x2="{entity.x2}" y2="{-entity.y2}" '
            f'stroke="{color}" stroke-width="{line_width}"{dash}/>'
        )
    if isinstance(entity, _Circle):
        return (
            f'<circle cx="{entity.x}" cy="{-entity.y}" r="{entity.radius}" '
            f'fill="none" stroke="{color}" stroke-width="{line_width}"/>'
        )
    if not entity.value.strip():
        return ""
    fit = ""
    if entity.max_width is not None and entity.height * len(entity.value) > entity.max_width:
        fit = f' textLength="{entity.max_width}" lengthAdjust="spacingAndGlyphs"'
    return (
        f'<text x="{entity.x}" y="{-entity.y}" font-size="{entity.height}" fill="{color}"{fit}>'
        f'{escape(entity.value)}</text>'
    )


def _render_svg(plan: dict, drawing: _Drawing, theme: str) -> str:
    dark = theme == "dark"
    unit = drawing.unit
    width = drawing.paper_width + (55 if dark else 0)
    height = drawing.paper_height
    view_width = _finite(width * unit, "ширина SVG", positive=True)
    view_height = _finite(height * unit, "высота SVG", positive=True)
    background = "#0b1220" if dark else "#ffffff"
    foreground = CAD_LAYERS[_FRAME]["light"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" height="{height}mm" '
        f'viewBox="{drawing.left} {-drawing.top} {view_width} {view_height}" '
        f'font-family="sans-serif" role="img">',
        f'<title>{escape(plan["title"])}</title>',
        f'<rect x="{drawing.left}" y="{-drawing.top}" width="{view_width}" height="{view_height}" fill="{background}"/>',
    ]
    layers: dict[str, list[_Entity]] = {name: [] for name in CAD_LAYERS}
    for entity in drawing.entities:
        layers[entity.layer].append(entity)
    for name, entities in layers.items():
        style = CAD_LAYERS[name]
        color = style["dark"] if dark else style.get("light", foreground)
        parts.append(f'<g id="{name}">')
        parts.extend(_svg_entity(entity, unit, color, style["width"] * unit) for entity in entities)
        parts.append("</g>")
    if dark:
        parts.append('<g id="legend" aria-label="Слои">')
        x = drawing.right + 5 * unit
        for i, (name, style) in enumerate(CAD_LAYERS.items()):
            y = drawing.top - (10 + 7 * i) * unit
            parts.append(_svg_entity(_Line(name, x, y, x + 12 * unit, y), unit, style["dark"], style["width"] * unit))
            parts.append(_svg_entity(_Text(name, x + 15 * unit, y - unit, 3 * unit, name), unit, style["dark"], 0))
        parts.append("</g>")
    return "\n".join((*parts, "</svg>", ""))


def build_svg_preview(spec: dict, *, theme: str = "dark") -> str:
    """Вернуть цветной CAD-предпросмотр или белый лист со штампом."""
    _choice(theme, ("dark", "gost_light"), "theme")
    plan = validate_plan_spec(spec)
    return _render_svg(plan, _drawing(plan), theme)


def export_cad_package(spec: dict, out_dir: str | Path, stem: str) -> dict:
    """Записать пакет и вернуть пути с ключами dxf, dark_svg и gost_svg."""
    if not isinstance(stem, str) or not _STEM.fullmatch(stem) or stem in (".", ".."):
        raise ValueError("stem: ожидается от 1 до 60 символов A–Z, a–z, 0–9, точки, дефиса или подчёркивания")
    filenames = {"dxf": f"{stem}.dxf", "dark_svg": f"{stem}_dark.svg", "gost_svg": f"{stem}_gost.svg"}
    is_reserved = getattr(os.path, "isreserved", None)
    if any(_DEVICE.match(name) or (is_reserved and is_reserved(name)) for name in filenames.values()):
        raise ValueError("stem: зарезервированное имя Windows")

    plan = validate_plan_spec(spec)
    drawing = _drawing(plan)
    content = {
        "dxf": _render_dxf(drawing).encode("ascii"),
        "dark_svg": _render_svg(plan, drawing, "dark").encode("utf-8"),
        "gost_svg": _render_svg(plan, drawing, "gost_light").encode("utf-8"),
    }
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {key: directory / name for key, name in filenames.items()}
    for path in paths.values():
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"выходной путь должен быть обычным файлом: {path}")

    # W18A: сначала записываем весь пакет, затем публикуем каждый готовый файл.
    staged: dict[str, Path] = {}
    try:
        for key, data in content.items():
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
                staged[key] = Path(stream.name)
                stream.write(data)
        for key, path in paths.items():
            os.replace(staged[key], path)
            del staged[key]
    finally:
        for path in staged.values():
            path.unlink(missing_ok=True)
    return paths


def _demo_room() -> dict:
    return {
        "title": "План комнаты",
        "width_mm": 6000,
        "height_mm": 4200,
        "walls": [
            {"x1": 0, "y1": 0, "x2": 900, "y2": 0, "thickness_mm": 200},
            {"x1": 1800, "y1": 0, "x2": 6000, "y2": 0, "thickness_mm": 200},
            {"x1": 6000, "y1": 0, "x2": 6000, "y2": 4200, "thickness_mm": 200},
            {"x1": 0, "y1": 4200, "x2": 2200, "y2": 4200, "thickness_mm": 200},
            {"x1": 3800, "y1": 4200, "x2": 6000, "y2": 4200, "thickness_mm": 200},
            {"x1": 0, "y1": 0, "x2": 0, "y2": 4200, "thickness_mm": 200},
            {"x1": 4200, "y1": 0, "x2": 4200, "y2": 1600, "thickness_mm": 100, "layer": "PARTITIONS"},
        ],
        "openings": [
            {"kind": "door", "x1": 900, "y1": 0, "x2": 1800, "y2": 0},
            {"kind": "window", "x1": 2200, "y1": 4200, "x2": 3800, "y2": 4200},
        ],
        "axes": [{"label": "1", "orientation": "x", "pos_mm": 0}, {"label": "А", "orientation": "y", "pos_mm": 0}],
        "dimensions": [{"x1": 0, "y1": -900, "x2": 6000, "y2": -900, "text": "6000"}],
        "labels": [{"x": 2300, "y": 2100, "text": "Комната"}],
    }


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--spec", type=Path, help="описание плана в JSON")
    source.add_argument("--demo-room", action="store_true", help="встроенный план комнаты")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stem", help="имя выходного пакета, для демо по умолчанию demo_room")
    args = parser.parse_args(argv)
    if args.spec is not None and args.stem is None:
        parser.error("для --spec требуется --stem")
    try:
        plan = _demo_room() if args.demo_room else json.loads(args.spec.read_text(encoding="utf-8-sig"))
        paths = export_cad_package(plan, args.out_dir, args.stem if args.stem is not None else "demo_room")
    except RecursionError:
        parser.error("JSON слишком глубоко вложен")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for path in paths.values():
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
