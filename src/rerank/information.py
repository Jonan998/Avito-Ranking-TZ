"""Поправка за дополнительные сведения о предложении в заголовке."""
import numpy as np


SIZE = r"\b(?:р[. ]?[0-9]|размер|рост|р-р|евроразм|разм\b)"
LOGISTICS = r"\b(?:доставк|отправлю|отправка|пересыл|досыл|самовывоз)"


def detail(rows):
    def flag(field, pattern):
        return (
            rows[field].fill_null("").str.to_lowercase().str.replace_all("ё", "е")
            .str.contains(pattern).to_numpy()
        )

    def extra(pattern):
        return (flag("title", pattern) & ~flag("query", pattern)).astype(float)

    long = rows["title"].fill_null("").str.len_chars().to_numpy() > 50
    return extra(SIZE), extra(LOGISTICS), long.astype(float)


def correction(rows):
    size, shipping, long = detail(rows)
    return 0.20 * (size + shipping) - 0.12 * long


if __name__ == "__main__":
    import polars as pl
    rows = pl.DataFrame({
        "title": ["Р.42", "Самовывоз", "ДОСТАВКА размер 43", None, "A"*51, "A"*50],
        "query": ["ботинки", "самовывоз", "пальто", None, "A", "A"],
    })
    expected = np.array([0.2, 0, 0.4, 0, -0.12, 0])
    np.testing.assert_array_equal(correction(rows), expected)
    np.testing.assert_array_equal(correction(rows.reverse()), expected[::-1])
