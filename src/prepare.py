"""Формируем блоки признаков в едином порядке без целевой переменной."""

from pathlib import Path
import sys
import numpy as np
import polars as pl

from src.features.features import features
from src.features.extra import relative
from src.features.textmatch import add_text
from src.features.context import context
from src.features.matching import matching
from src.features.focus import focus
from src.features.neighbors import features as near
from src.features.intent import features as intent
from src.metric import dcg
from src.rerank.exposure import FIELDS, exposure_history

KEYS = ["search_id", "item_id"]
INPUT = [
    "search_id",
    "item_id",
    "pctr",
    "price",
    "item_age_days",
    "category",
    "location_id",
    "query",
    "title",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
BLOCKS = {
    "base": features,
    "extra": relative,
    "text": add_text,
    "ctx": context,
    "match": matching,
    "focus": focus,
    "near": near,
    "intent": intent,
}
EXCLUDE = {"day", "search_id", "item_id", "target", "score", "g", "index"}
C = pl.col


def read(root, part):
    data = pl.read_csv(
        root / (part + ".csv.gz"),
        infer_schema_length=5000,
        schema_overrides={k: pl.String for k in KEYS + ["query", "title"]},
    )
    if data.is_empty() or any(data[k].null_count() for k in KEYS + ["day"]):
        raise ValueError("Empty table or missing key/day")
    if part == "test" and "target" in data.columns:
        raise ValueError("Unexpected test label")
    if part == "train" and (
        data["target"].null_count() or not data["target"].is_in([0, 1, 3]).all()
    ):
        raise ValueError("Invalid training label")
    if data.select(KEYS).is_duplicated().any():
        raise ValueError("Duplicate search_id,item_id")
    info = data.group_by("search_id").agg(C("day").n_unique(), C("query").n_unique())
    if info["day"].max() != 1 or info["query"].max() != 1:
        raise ValueError("Ambiguous day or query within one search")
    # Проверяем сортировку по двум строковым идентификаторам на случай перемешанных строк.
    ids = data.select(KEYS)
    if not ids.equals(ids.sort(KEYS)):
        data = data.sort(KEYS)
    return data, info["search_id"]


def build_block(frame, fn):
    # Передаём только разрешённые поля. День, метка и лишние столбцы CSV в функцию не попадают.
    out = fn(frame.select(INPUT))
    if out.height != frame.height or EXCLUDE.intersection(out.columns):
        raise ValueError(f"Invalid feature block from {fn.__name__}")
    return out


def prepare(root):
    train_ids = None
    for part in ["train", "test"]:
        train = part == "train"
        data, ids = read(root, part)
        days = sorted(data["day"].unique())
        print(part, len(data), "rows,", len(ids), "searches, days", days)
        if train:
            # Для истории показов и цен исключаем действия и сведения о пользователях.
            data.select(
                "day", "search_id", "item_id", "price", "query", "pctr"
            ).write_parquet("history.parquet")
            data.select("day", "query", "title").write_parquet("rawtexts.parquet")
            train_ids = ids
            last = days[-1]
            if days != [0, 1, 2, 3, 4]:
                raise ValueError("Update time splits for different training days")
        else:
            if ids.is_in(train_ids.implode()).any():
                raise ValueError("Search appears in both datasets")
            if days[0] < last + 2:
                raise ValueError("Need a full clear day for label maturation")
            data.select(KEYS + ["day"]).write_parquet("test.parquet")
        blocks = {k: [] for k in BLOCKS}
        labels = []
        rows = []
        exposure = []
        older_exposure = []
        for day in days:
            d = data.filter(C("day") == day)
            # Учитываем все показы, включая выдачи без действий. Историю строим до фильтрации,
            # чтобы отбор выдач не раскрывал информацию о прошлых действиях.
            lag, older = exposure_history(d.select(FIELDS))
            base = build_block(d, features)
            if train:
                # Метрика пропускает выдачи без действий. В остальных выдачах сохраняем
                # всех кандидатов, включая объявления с нулевой меткой.
                keep = d.select(C("target").max().over("search_id") > 0).to_series()
                lag = lag[keep.to_numpy()]
                older = older[keep.to_numpy()]
                d = d.filter(keep)
                base = base.filter(keep)
                sizes = d["search_id"].rle().struct.field("len").to_numpy().astype(int)
                y = d["target"].to_numpy().astype("float32")
                ideal = np.repeat(dcg(sizes, y, y), sizes)
                np.testing.assert_array_equal(
                    base["size"].to_numpy(), np.repeat(sizes, sizes)
                )
                labels.append((y, sizes, ideal, d["day"].to_numpy()))
            exposure.append(lag)
            older_exposure.append(older)
            rows.append(
                d.select(
                    "search_id",
                    "item_id",
                    "title",
                    "query",
                    "price",
                    "item_age_days",
                    "pctr",
                )
            )
            blocks["base"].append(base)
            for block, fn in list(BLOCKS.items())[1:]:
                blocks[block].append(build_block(d, fn))
            print("day", day, "rows", len(d), flush=True)
        np.save(part + "_exposure.npy", np.concatenate(exposure))
        np.save(part + "_older.npy", np.concatenate(older_exposure))
        pl.concat(rows).write_parquet(part + "_rows.parquet")
        del rows
        for block, frames in blocks.items():
            name = (
                ("positive" if train else "test_x")
                if block == "base"
                else f"{part}_{block}"
            )
            pl.concat(frames).write_parquet(name + ".parquet")
        if train:
            y, g, ideal, days = map(np.concatenate, zip(*labels))
            np.savez("labels.npz", y=y, g=g, ideal=ideal, days=days)
        del data, blocks, frames, d, base


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
