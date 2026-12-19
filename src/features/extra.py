import polars as pl

c = pl.col


def relative(d):
    g = "g"
    d = d.with_columns(
        c("search_id").rle_id().alias(g),
        c("price").clip(0).log1p().alias("cost"),
        c("item_age_days").clip(0).log1p().alias("age"),
        c("price_vs_user_logcat_median_7d").abs().alias("gap"),
        c("user_logcat_views_7d").fill_null(0).alias("views"),
        c("user_logcat_hours_since_view").fill_null(999).alias("since"),
        c("title").str.to_lowercase().fill_null("").alias("t"),
    )
    # Сравниваем цену с ценами объявлений с высоким pCTR и наоборот.
    a = c("pctr")
    price = c("cost")
    x = d.select(
        (price - price.filter(a >= a.median()).median().over(g)).alias(
            "top_price_delta"
        ),
        (price - price.median().over(g)).abs().alias("price_deviation"),
        (a / (a.mean().over(g) + 1e-6)).alias("ctr_ratio"),
        ((a - a.mean().over(g)) / (a.std().over(g) + 1e-6)).alias("ctr_z"),
        ((a - a.min().over(g)) / (a.max().over(g) - a.min().over(g) + 1e-6)).alias(
            "ctr_range"
        ),
        (a - a.mean().over([g, "t"])).alias("ctr_title"),
        (price - price.mean().over([g, "t"])).alias("price_title"),
        pl.len().over([g, "t"]).alias("title_repeats"),
        pl.len().over([g, "views"]).alias("interest_count"),
        (c("views") - c("views").max().over(g)).alias("views_delta"),
        (c("since") - c("since").min().over(g)).alias("recency_delta"),
        (c("user_item_hours_since_view") - c("since")).alias("view_time_difference"),
        (c("item_age_days") * 24 - c("since")).alias("age_at_view"),
        (c("age") - c("age").min().over(g)).alias("age_min_delta"),
        (c("gap") - c("gap").min().over(g)).alias("gap_delta"),
        (c("gap").rank("average").over(g) / pl.len().over(g)).alias("budget_rank"),
        c("t").str.contains("скрыто").alias("hidden"),
        c("t").str.count_matches(r"\d+").alias("digits"),
        c("title").str.count_matches(r"[А-ЯA-Z]").alias("capitals"),
        c("t").str.count_matches("[a-z]").alias("latin"),
        c("t").str.count_matches("[^a-zа-я0-9 ]").alias("punctuation"),
        c("t").str.contains("новы|нова|ново|новая").alias("new_word"),
    )
    return x.cast(pl.Float32)
