"""Поправка за повторный учёт характеристик товара в признаках соответствия запросу."""

from functools import lru_cache
import re
import numpy as np
from src.features.vocab import tokens

# Ищем группы характеристик. Если характеристика есть и в запросе, и в заголовке,
# точное совпадение деталей товара может получить завышенный вес.
FAMILIES = [
    "муж мужской мужская мужские мужчина мужчин парня мальчика мальчик мальчиков мужское жен женский женская женское женские девушка девушки женщина женщин девочка девочки девочку девочек",
    "зимняя зима зимние зимний зимнее лето летние летняя летний летнее деми осень весна демисезонный демисезонная весенний весенняя осенний осенняя",
    "белый белая белые белое white черный черная черные черное black синий синяя синее синие голубой голубая голубые blue красная красные красный красное red зеленый зеленая зеленые зеленое green фиолетовый сиреневый фиолетовая сиреневая фиолетовые сиреневые purple розовый розовая розовые розовое pink серый серая серые серое gray grey коричневый коричневая коричневые коричневое рыжая brown беж бежевый бежевые бежевая бежевое желтый желтая желтые желтое yellow",
    "передний передняя передние передних переднего переднее передней задний задняя задние задних заднего заднее задней",
    "левый левая левые левое левого левой правый правая правые правое правого правой",
    "бу бывший подержанный новый новая новые новое новых",
    "ддр ddr gddr",
    "playstation ps пс xbox иксбокс nintendo нинтендо",
]
LEX = [set(tokens(t)) for t in FAMILIES]
RANGE = re.compile(r"(?<!\d)(\d{2,3})\s*[-–—/]\s*(\d{2,3})(?!\d)")
MODEL = re.compile(r"(?<![a-zа-я])([a-zа-я]{1,18})[\s\-]*(\d{1,6})(?!\d)")
TIRE = re.compile(r"(?<![а-яa-z])[rр]\s?(1[2-9]|2[0-5])(?!\d)")
UNITS = re.compile(r"(?<!\d)(\d{1,4})\s*(гб|gb|тб|tb|кг|kg|см|cm|мм|mm)(?![а-яa-z])")
CANONICAL = {
    "гб": "gb",
    "gb": "gb",
    "тб": "gb",
    "tb": "gb",
    "см": "mm",
    "cm": "mm",
    "мм": "mm",
    "mm": "mm",
    "кг": "kg",
    "kg": "kg",
}
SCALE = {"тб": 1024, "tb": 1024, "см": 10, "cm": 10}


@lru_cache(maxsize=90000)
def attrs(s):
    s = (s or "").lower().replace("ё", "е").replace("б/у", "бу")
    t = set(tokens(s))
    values = {i for i, words in enumerate(LEX) if not t.isdisjoint(words)}
    nums = {int(w) for w in t if w.isdigit() and len(w) < 6}
    models = {}
    for match in MODEL.finditer(s):
        word, number = match.groups()
        # Одно число не должно учитываться одновременно как номер модели и как величина с единицей измерения.
        if TIRE.match(s, match.start()) or UNITS.match(s, match.start(2)):
            continue
        name = tokens(word)
        if name:
            allowed = models.setdefault(name[0], set())
            allowed.add(int(number))
            span = RANGE.match(s, match.start(2))
            if span and 0 < int(span[2]) - int(number) <= 6:
                allowed.update(range(int(number), int(span[2]) + 1))
    for x, unit in UNITS.findall(s):
        a = int(x) * SCALE.get(unit, 1)
        models.setdefault("unit_" + CANONICAL[unit], set()).add(a)
    for x in TIRE.findall(s):
        models.setdefault("radius", set()).add(int(x))
    for a, b in RANGE.findall(s):
        if 0 < int(b) - int(a) <= 6:
            nums.update(range(int(a), int(b) + 1))
    return values, nums, models


def adjust(q, t, category):
    qf, qn, qm = attrs(q)
    f, tn, tm = attrs(t)
    both = len(qf & f)
    wrong = sum(qm[key].isdisjoint(tm[key]) for key in qm.keys() & tm.keys())
    size = (category == 27 and any(30 <= n <= 74 for n in qn & tn)) or (
        category == 29 and any(14 <= n <= 176 for n in qn & tn)
    )
    return -0.20 * both - 0.16 * size - 0.20 * wrong


def adjustments(rows, category):
    if len(rows) != len(category):
        raise ValueError("Mismatched categories")
    pairs = rows.select("query", "title").iter_rows()
    return np.fromiter(
        (adjust(q, t, c) for (q, t), c in zip(pairs, category, strict=True)),
        float,
        count=len(rows),
    )
