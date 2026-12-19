import polars as pl

c = pl.col


def features(d):
    # Каждый пакет содержит только полные выдачи.
    d = d.with_columns(
        c("search_id").rle_id().alias("g"),
        c("price").clip(0).log1p().alias("lp"),
        c("item_age_days").clip(0).log1p().alias("age"),
    )
    out = d.drop("title", "query", "item_id", "search_id", "lp", "age").with_columns(
        pl.len().over("g").alias("size"),
        pl.len().over(["g", "location_id"]).alias("nearby_count"),
        pl.len().over(["g", "price"]).alias("same_price"),
        c("price_vs_user_logcat_median_7d").abs().alias("budget_gap"),
        c("price").mod(1000).alias("price_tail"),
        c("location_id").cast(pl.Float64).alias("location"),
    )
    for name in ["pctr", "lp", "age"]:
        x = c(name)
        out = out.hstack(
            d.select(
                x.rank("average", descending=True).over("g").alias(name + "_rank"),
                (x - x.median().over("g")).alias(name + "_relative"),
                (x.max().over("g") - x).alias(name + "_gap"),
                x.std().over("g").alias(name + "_std"),
            )
        )

    def norm(name):
        return (
            c(name)
            .fill_null("")
            .str.to_lowercase()
            .str.replace_all("ё", "е")
            .str.replace_all(r"[^a-zа-я0-9]+", " ")
            .str.strip_chars()
        )

    t = d.select(norm("query").alias("q"), norm("title").alias("t"))
    q, title = c("q"), c("t")
    qw, tw = q.str.split(" "), title.str.split(" ")
    nums = lambda s: s.str.extract_all(r"[0-9]+")
    stems = lambda w: w.list.eval(pl.element().str.slice(0, 4))
    text = t.select(
        q.str.len_chars().alias("qlen"),
        title.str.len_chars().alias("tlen"),
        qw.list.len().alias("nq"),
        tw.list.len().alias("nt"),
        title.str.contains(q, literal=True).alias("phrase"),
        (title == q).alias("exact"),
        title.str.starts_with(q).alias("prefix"),
        nums(q).list.set_difference(nums(title)).list.len().alias("missing_numbers"),
        nums(title).list.set_difference(nums(q)).list.len().alias("extra_numbers"),
        qw.list.set_difference(tw).list.len().alias("missing"),
        qw.list.set_intersection(tw).list.len().alias("matches"),
        stems(qw).list.set_difference(stems(tw)).list.len().alias("stem_missing"),
    )
    return out.hstack(text).drop("g", "location_id").cast(pl.Float32)
