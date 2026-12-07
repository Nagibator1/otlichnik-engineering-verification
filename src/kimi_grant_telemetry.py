"""WAVE-23E: отчёт по локальным вызовам OpenRouter, дни в UTC.

Без --input читается .cache/openrouter_calls.jsonl проекта. --input можно
повторять, передавая файлы или каталоги с журналами (один уровень). JSON
содержит записи вызовов: объект, массив или объект с полем data. JSONL и
.log содержат по одному объекту на строку. USD в JSON — десятичные строки.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import ntpath
import os
from pathlib import Path
import re
import stat
import sys

try:
    from savings import in_includes_cache
except ImportError:
    def in_includes_cache(provider: str = "", model: str = "") -> bool:
        return True

DEFAULT_LOG = Path(__file__).absolute().parents[1] / ".cache" / "openrouter_calls.jsonl"
EXTENSIONS = {".json", ".jsonl", ".ndjson", ".log"}
MAX_BYTES = 64 * 1024 * 1024
BLOCKED = {"config.json", "auth.json", ".env", ".hub_key", ".hub_secrets", "ключи", "codex-home",
           "copilot-cli", "user data", "profiles", "credentials.json", "secrets.json", "keys.json"}
MODEL = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}/[a-z0-9][a-z0-9._:-]{0,95}", re.IGNORECASE | re.ASCII)
KEY = re.compile(r"sk[-_]|AIza[\w-]{30,}|(?:ghp_|github_pat_|xox[baprs]-)", re.IGNORECASE | re.ASCII)
KIMI = "moonshotai/kimi-"
METRICS = ("calls", "input_tokens", "output_tokens", "total_tokens", "cost_usd")


class BlockedInput(ValueError):
    pass


def checked_input(raw):
    # SEC-2: отсекаем сетевые, служебные и секретные пути до первого lstat.
    drive, tail = ntpath.splitdrive(raw)
    if (raw.replace("/", "\\").startswith("\\\\") or ".." in tail.replace("\\", "/").split("/")
            or (drive and not tail.startswith(("/", "\\")))):
        raise BlockedInput
    path = Path(raw).absolute()
    if path.anchor.startswith(("\\\\", "//")):
        raise BlockedInput
    for part in path.parts[1:]:
        name = part.rstrip(" .").casefold()
        if (not name or name in BLOCKED or name.startswith(".env.") or name.endswith(".dpapi")
                or "~" in part or ntpath.isreserved(part)):
            raise BlockedInput
    if os.name == "nt":
        from ctypes import windll
        if windll.kernel32.GetDriveTypeW(path.anchor) == 4:  # DRIVE_REMOTE (SEC-2)
            raise BlockedInput
    current = Path(path.anchor)
    info = current.lstat()
    for part in path.parts[1:]:
        current /= part
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise BlockedInput
    return path, info


def input_records(path, expected):
    # SEC-2: сверяем открытый дескриптор до чтения и ограничиваем объём.
    if not stat.S_ISREG(expected.st_mode) or expected.st_nlink != 1:
        raise BlockedInput
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, os.O_RDONLY | flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if not os.path.samestat(opened, expected) or opened.st_nlink != 1 or not stat.S_ISREG(opened.st_mode):
            raise BlockedInput
        if opened.st_size > MAX_BYTES:
            raise ValueError
        content = stream.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES or b"\x00" in content:
        raise ValueError
    text = content.decode("utf-8-sig")
    if path.suffix.lower() == ".json":
        if text.strip():
            value = json.loads(text, parse_float=Decimal)
            if isinstance(value, dict) and "data" in value:
                value = value["data"]
            if isinstance(value, dict) and "model" not in value:
                raise ValueError
            yield from value if isinstance(value, list) else (value,)
    else:
        for line in text.split("\n"):
            if line.strip():
                try:
                    yield json.loads(line, parse_float=Decimal)
                except (ValueError, RecursionError, InvalidOperation):
                    yield None


def token_count(value):
    if value is None:
        return 0
    if type(value) is not int or not 0 <= value <= sys.maxsize:
        raise ValueError
    return value


def telemetry_row(row):
    if not isinstance(row, dict) or not isinstance(row.get("model"), str) or not row["model"]:
        raise ValueError
    model = row["model"]
    # SEC-2: в отчёт попадает только проверенный идентификатор модели.
    if not MODEL.fullmatch(model) or KEY.search(model):
        model = "[скрыто]"
    stamp = row.get("t", row.get("created_at", row.get("timestamp", row.get("date"))))
    if isinstance(stamp, str):
        time = datetime.fromisoformat(stamp)
        if time.tzinfo is None:
            time = time.replace(tzinfo=timezone.utc)
    elif type(stamp) in (int, Decimal):
        time = datetime.fromtimestamp(float(stamp), timezone.utc)
    else:
        raise ValueError
    usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
    incoming = token_count(row.get("in", row.get("tokens_prompt", row.get("prompt_tokens", usage.get("prompt_tokens")))))
    outgoing = token_count(row.get("out", row.get("tokens_completion", row.get("completion_tokens", usage.get("completion_tokens")))))
    if "cached" in row and any(k in row for k in ("in", "tokens_prompt", "prompt_tokens")) or ("cached" in row and "prompt_tokens" in usage):
        cached = token_count(row.get("cached"))
        if not in_includes_cache({**row, "in": incoming, "cached": cached}):
            incoming += cached
    raw_cost = row.get("cost", row.get("total_cost", row.get("cost_usd", usage.get("cost"))))
    if raw_cost is not None and type(raw_cost) not in (str, int, Decimal):
        raise ValueError
    cost = Decimal(0 if raw_cost is None else raw_cost)
    if not cost.is_finite() or not 0 <= cost < 10**9 or cost.as_tuple().exponent < -12:
        raise ValueError
    return time.astimezone(timezone.utc).date().isoformat(), model, incoming, outgoing, cost, raw_cost is None


def telemetry_report(sources):
    groups = defaultdict(lambda: [0, 0, 0, 0, Decimal(0)])
    groups.update({(name, ""): groups.default_factory() for name in ("total", "kimi")})
    skipped = estimated = unpriced = 0
    for path, info in sorted(sources.items()):
        for row in input_records(path, info):
            if isinstance(row, dict) and row.get("event") == "possible_double_payment":
                continue  # WAVE-23E: предупреждение не является отдельным вызовом (spend_report.py).
            try:
                day, model, incoming, outgoing, cost, missing_cost = telemetry_row(row)
            except (ValueError, OverflowError, OSError, InvalidOperation):
                skipped += 1
                continue
            estimated += row.get("unknown") is True
            unpriced += missing_cost
            keys = [("total", ""), ("by_model", model), ("by_day", day)]
            if model.startswith(KIMI):
                keys.append(("kimi", ""))
            for key in keys:
                bucket = groups[key]
                for index, value in enumerate((1, incoming, outgoing, incoming + outgoing, cost)):
                    bucket[index] += value

    result = {"by_model": {}, "by_day": {}, "skipped_rows": skipped,
              "estimated_calls": estimated, "unpriced_calls": unpriced}
    for (group, label), values in sorted(groups.items()):
        cost = format(values[-1], "f")
        bucket = dict(zip(METRICS, [*values[:-1], cost.rstrip("0").rstrip(".") if "." in cost else cost]))
        if label:
            result[group][label] = bucket
        else:
            result[group] = bucket
    return result


def render_grant_markdown(report):
    lines = ["# Вызовы OpenRouter для грантовой заявки", ""]
    for title, rows in (("Итоги", {"Все модели": report["total"], "Moonshot Kimi": report["kimi"]}),
                        ("По моделям", report["by_model"]), ("По дням (UTC)", report["by_day"])):
        lines += [f"## {title}", "", "| Группа | Вызовы | Вход | Выход | Токены | USD |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for label, metrics in rows.items():
            lines.append("| " + " | ".join([label, *map(str, metrics.values())]) + " |")
        lines.append("")
    lines.append(f"Оценочных вызовов: {report['estimated_calls']}. Без цены: {report['unpriced_calls']}. "
                 f"Пропущено повреждённых записей: {report['skipped_rows']}.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", help="локальный файл или каталог с журналами")
    parser.add_argument("--format", choices=("json", "md"), default="md")
    args = parser.parse_args()
    sources = {}
    try:
        for raw in args.input or [str(DEFAULT_LOG)]:
            try:
                path, info = checked_input(raw)
            except FileNotFoundError:
                if args.input:
                    raise
                continue
            if stat.S_ISDIR(info.st_mode) and args.input:
                for item in path.iterdir():
                    if item.suffix.lower() in EXTENSIONS:
                        member, member_info = checked_input(str(item))
                        if not stat.S_ISDIR(member_info.st_mode):
                            sources[member] = member_info
            elif path.suffix.lower() in EXTENSIONS:
                sources[path] = info
            else:
                raise ValueError
        report = telemetry_report(sources)
    except BlockedInput:
        print("SEC-2: входной путь или тип файла запрещён.", file=sys.stderr)
        return 2
    except (OSError, ValueError, RecursionError, InvalidOperation):
        print("Ошибка чтения телеметрии. Проверьте путь, формат UTF-8 и размер файла.", file=sys.stderr)
        return 2
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True) if args.format == "json" else render_grant_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
