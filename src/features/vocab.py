"""Нормализация названий товаров и выделение основ русских слов."""

from functools import lru_cache
import re
import Stemmer
from src.features.matching import latin

stemmer = Stemmer.Stemmer("russian")
pieces = re.compile("[a-zа-я]+|[0-9]+")
skip = set(
    "в по а с и на за из для о купить продам авито от у к или под при я без до".split()
)
# Частые сокращения и варианты написания названий товаров.
synonyms = {}
for line in """
iphone айфон айфона айфоны
samsung самсунг
apple эппл эпл
watch вотч
pro про
max макс
xiaomi сяоми ксиаоми
redmi редми
airpods аирподс эйрподс
macbook макбук
playstation плейстейшен плейстейшн ps пс
sony сони
nike найк
adidas адидас
bmw бмв
toyota тойота
lada лада
kia киа
ford форд
honda хонда
hyundai хендай хундай
nissan ниссан
mercedes мерседес
renault рено
volkswagen фольксваген
skoda шкода
chevrolet шевроле
gb гб гигов
tb тб
см cm
мм mm
кг kg
размер рр
телефон смартфон смартфоны
пк компьютер комп
оригинал оригинальный оригинальные
""".strip().splitlines():
    key, *variants = line.split()
    synonyms.update({w: key for w in [key, *variants]})


@lru_cache(maxsize=200000)
def normal(w):
    if w.isdigit():
        return w
    if w in synonyms:
        return latin(synonyms[w])
    return latin(stemmer.stemWord(w) if len(w) > 3 and "а" <= w[0] <= "я" else w)


def tokens(title):
    return list(
        dict.fromkeys(
            normal(w)
            for w in pieces.findall((title or "").lower().replace("ё", "е"))
            if w not in skip and normal(w)
        )
    )
