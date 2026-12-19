"""Учитываем только более ранние показы объявления в тот же день без сведений о действиях."""
import numpy as np
import polars as pl

FIELDS = ["day", "item_id", "location_id", "query", "item_age_days"]


def exposure_history(frame, match_query=True, references=None):
    """Вычисляем время с предыдущего показа и с последнего показа давностью не менее 30 секунд.

    Строки кандидатов одновременно задают историю показов. Маска позволяет проверить
    неполную историю. Показы с одинаковым возрастом объявления считаются одновременными.
    """
    keys = ["day", "item_id", "location_id"]
    if match_query:
        keys.append("query")
    age = "item_age_days"
    df = frame.select(keys + [age]).with_row_index("row")
    if references is not None:
        df = df.with_columns(pl.Series("ref", references))
    df = df.filter(pl.col(age).is_finite().fill_null(False)).sort(keys + [age])
    out = np.full(len(frame), np.inf)
    if df.is_empty():
        return out, out.copy()
    switch = df.select(pl.any_horizontal(
        [pl.col(k).ne_missing(pl.col(k).shift()) for k in keys]
    )).to_series().to_numpy()
    a = df[age].to_numpy().astype(float)
    starts = np.flatnonzero(switch | np.r_[True, a[1:] != a[:-1]])
    # Для группы с одинаковым временем берём предыдущий показ. Порядок ID не учитываем.
    prev = starts - 1
    if references is not None:
        marked = np.where(df["ref"].to_numpy(), np.arange(len(df)), -1)
        prev = np.r_[-1, np.maximum.accumulate(marked)][starts]
    boundaries = np.maximum.accumulate(np.where(switch[starts], starts, 0))
    lag = np.where(prev >= boundaries, (a[starts] - a[prev]) * 86400, np.inf)
    # Быстрое обновление может скрыть более ранний показ. Ищем только по тому же ключу
    # до текущего момента. Для одинакового возраста используем общую границу времени.
    fast = lag < 30
    older = lag.copy()
    end = starts[fast]
    low = boundaries[fast].copy()
    high = end.copy()
    while (low < high).any():
        mid = (low + high) // 2
        eligible = (a[end] - a[mid]) * 86400 >= 30
        low = np.where((low < high) & eligible, mid + 1, low)
        high = np.where(eligible, high, mid)
    before = low - 1
    if references is not None:
        before = np.r_[-1, np.maximum.accumulate(marked)][low]
    older[fast] = np.where(before >= boundaries[fast], (a[end] - a[before]) * 86400, np.inf)
    order = df["row"].to_numpy()
    counts = np.diff(np.r_[starts, len(df)])
    delayed = out.copy()
    out[order] = np.repeat(lag, counts)
    delayed[order] = np.repeat(older, counts)
    return out, delayed


def delays(frame, match_query=True, references=None):
    return exposure_history(frame, match_query, references)[0]


def refresh_penalty(lag, older):
    """Добавляем штраф только для интервалов, которые пропустило правило v12."""
    return 0.75 * ((lag < 30) & (older >= 30) & (older <= 1800))


def penalty(sizes, lag):
    """Отдаём предпочтение новым вариантам, если повторных объявлений меньше половины."""
    sizes = np.asarray(sizes, dtype=int)
    if sizes.sum() != len(lag) or np.any(sizes <= 0):
        raise ValueError("Mismatch between exposure rows and searches")
    repeated = (lag >= 30) & (lag <= 1800)
    counts = np.add.reduceat(repeated, sizes.cumsum() - sizes)
    weight = np.clip(2 * (0.65 - counts / sizes), 0, 1)
    return np.repeat(weight, sizes) * repeated


def apply_exposure(estimates, sizes, name):
    from src.models import split

    if name == "full":
        lag = np.load("test_exposure.npy")
        older = np.load("test_older.npy")
    else:
        mask = split(name)[1]
        lag = np.load("train_exposure.npy")[mask]
        older = np.load("train_older.npy")[mask]
    correction = penalty(sizes, lag)
    estimates["v10_repeat"] = estimates["v10"] - correction
    estimates["v12"] = estimates["v11"] - correction
    estimates["v13"] = estimates["v12"] - refresh_penalty(lag, older)
    return estimates
