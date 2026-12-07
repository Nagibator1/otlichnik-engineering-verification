"""WAVE-24B: локальный контракт судьи Gemini Decisions для CLI и транспорта.

Транспорт принимает (origin, request) и возвращает нормализованный ответ.
Формат HTTP Google задаёт транспорт после сверки со спецификацией Decisions.
"""

import argparse
import json
import math
import sys


GOOGLE_ORIGIN = "https://generativelanguage.googleapis.com"
MAX_CRITERIA = 1000
MODES = ("yes_no", "choice", "rubric")
YES_NO = ("yes", "no")

# WAVE-24B: домены tools/red_team_critic.py, категории space.py, правила tools/sheet_check.py.
PRESETS = {
    "red_team_critic": {
        "mode": "rubric",
        "criteria": {
            "ui_mobile": "Проходит ли главный сценарий интерфейса с понятными действиями и состояниями ошибок?",
            "website": "Понятен ли оффер и работает ли путь от призыва к действию на мобильном сайте?",
            "venture_card": "Подкреплены ли спрос, цена, себестоимость и сроки карточки исходными данными?",
            "code": "Работает ли код через обычную точку входа, в том числе на границах и при частичном сбое?",
        },
    },
    "inbox_triage": {
        "mode": "choice",
        "question": "Куда отнести файл: справочное в «Материалы», работу автора в «Мои работы», чужой образец в «Примеры»?",
        "choices": ["Материалы", "Мои работы", "Примеры"],
    },
    "gost_sheet": {
        "mode": "rubric",
        "criteria": {
            "Л0": "Построен ли лист?",
            "Л1": "Свободны ли размерные числа от контуров, посторонних линий и стрелок?",
            "Л2": "Соответствует ли высота надписей размеров основной высоте чисел листа?",
            "Л3": "Подтверждены ли размеры с сотыми и укладываются ли размеры в габарит?",
            "Л4": "Достаточно ли заполнен лист и центрирован ли блок видов?",
            "Л5": "Верны ли обозначение, материал и масштаб в штампе, согласована ли масса с плотностью материала?",
            "Л6": "Опущена ли маркировка разреза по плоскости симметрии в проекционной связи?",
            "Л7": "Проставлены ли на сборочном чертеже позиции из спецификации?",
            "Л8": "Свободны ли лист и спецификация от служебных фраз?",
            "Л9": "Свободны ли надписи Ra/Rz от контура, осевой и штриховки?",
        },
    },
}


def _nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def build_request(mode, text, *, question=None, choices=None, criteria=None, preset=None):
    """Собрать локальный запрос. Для рубрики критерии задаются словарём ID → вопрос."""
    if mode not in MODES or not _nonblank(text):
        raise ValueError("Укажите режим судьи и непустой текст")
    if preset is not None:
        template = PRESETS.get(preset) if isinstance(preset, str) else None
        if template is None or template["mode"] != mode:
            raise ValueError("Неизвестный пресет или режим не соответствует пресету")
        if any(value is not None for value in (question, choices, criteria)):
            raise ValueError("Пресет задаётся отдельно от вопроса, вариантов и критериев")
        question, choices, criteria = (template.get(key) for key in ("question", "choices", "criteria"))

    request = {"mode": mode, "text": text}
    if mode == "rubric":
        if question is not None or choices is not None or not isinstance(criteria, dict):
            raise ValueError("В рубрике задайте только словарь критериев")
        if not 1 <= len(criteria) <= MAX_CRITERIA or not all(
            _nonblank(key) and _nonblank(value) for key, value in criteria.items()
        ):
            raise ValueError(f"Рубрика требует от 1 до {MAX_CRITERIA} непустых именованных критериев")
        return {**request, "criteria": dict(criteria)}

    if not _nonblank(question) or criteria is not None:
        raise ValueError("Для yes_no и choice нужен вопрос, критерии задаются только в rubric")
    if mode == "yes_no":
        if choices is not None:
            raise ValueError("Варианты в yes_no фиксированы")
        choices = YES_NO
    elif (not isinstance(choices, (list, tuple)) or len(choices) < 2
          or not all(_nonblank(label) for label in choices) or len(set(choices)) != len(choices)):
        raise ValueError("В choice нужны хотя бы два различных непустых варианта")
    return {**request, "question": question, "choices": list(choices)}


def estimate_cost(input_tokens, output_tokens=0):
    """Оценка в USD по счётчикам токенов. Тариф из tests/data/news_dig_1211.json."""
    if any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens)):
        raise ValueError("Счётчики токенов должны быть целыми неотрицательными числами")
    try:
        return input_tokens / 10_000_000  # WAVE-24B: $0.10 за 1 млн входных токенов, выход бесплатный.
    except OverflowError as exc:
        raise ValueError("Стоимость не представима числом") from exc


def _distribution(values, labels):
    if not isinstance(values, dict) or values.keys() != set(labels):
        raise ValueError("Набор вероятностей не соответствует вариантам запроса")
    if any(type(p) not in (int, float) or not 0 <= p <= 1 for p in values.values()):
        raise ValueError("Вероятности должны быть числами от 0 до 1")
    if not math.isclose(math.fsum(values.values()), 1, rel_tol=0, abs_tol=1e-6):
        raise ValueError("Сумма вероятностей должна быть равна 1 с учётом округления")
    verdict = max(labels, key=values.__getitem__)
    tied = sum(p == values[verdict] for p in values.values()) > 1
    return {"verdict": None if tied else verdict, "probabilities": {key: values[key] for key in labels}}


def parse_response(request, response):
    """Сохранить вероятности транспорта и получить вердикт по максимуму. При ничьей вердикт пуст."""
    if isinstance(response, (str, bytes)):
        try:
            response = json.loads(response)
        except (ValueError, RecursionError) as exc:
            raise ValueError("Некорректный JSON ответа судьи") from exc
    if not isinstance(response, dict):
        raise ValueError("Ответ судьи должен быть объектом JSON")
    if request["mode"] != "rubric":
        return _distribution(response.get("probabilities"), request["choices"])

    criteria = request["criteria"]
    values = response.get("criteria")
    if not isinstance(values, dict) or values.keys() != criteria.keys():
        raise ValueError("Набор оценок не соответствует критериям запроса")
    return {"criteria": {key: _distribution(values[key], YES_NO) for key in criteria}}


def judge(request, *, url=GOOGLE_ORIGIN, dry=False, transport=None):
    """Выполнить запрос через явно переданный доверенный транспорт или показать его план."""
    # SEC-2: точное совпадение origin исключает userinfo, порты, пути и чужие хосты.
    if url != GOOGLE_ORIGIN:
        raise ValueError("Разрешён только прямой origin Google AI Studio")
    if dry:
        return {"url": GOOGLE_ORIGIN, "request": request}
    if transport is None:
        raise ValueError("Для выполнения требуется транспорт Gemini Decisions")
    return parse_response(request, transport(GOOGLE_ORIGIN, request))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--mode", choices=MODES)
    selector.add_argument("--preset", choices=PRESETS)
    parser.add_argument("--dry", action="store_true", required=True)
    parser.add_argument("--url", default=GOOGLE_ORIGIN)
    parser.add_argument("--text", required=True)
    parser.add_argument("--question")
    parser.add_argument("--choice", action="append")
    parser.add_argument("--criterion", action="append", metavar="ID=ВОПРОС")
    parser.add_argument("--input-tokens", type=int)
    args = parser.parse_args(argv)
    try:
        criteria = None
        if args.criterion is not None:
            criteria = {}
            for entry in args.criterion:
                key, sep, value = entry.partition("=")
                if not sep or key in criteria:
                    raise ValueError("Критерии задаются как ID=ВОПРОС с уникальными ID")
                criteria[key] = value
        mode = PRESETS[args.preset]["mode"] if args.preset else args.mode
        request = build_request(mode, args.text, question=args.question, choices=args.choice,
                                criteria=criteria, preset=args.preset)
        plan = judge(request, url=args.url, dry=args.dry)
        if args.input_tokens is not None:
            plan["estimated_cost_usd"] = estimate_cost(args.input_tokens)
    except ValueError as exc:
        parser.error(str(exc))

    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(plan, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
