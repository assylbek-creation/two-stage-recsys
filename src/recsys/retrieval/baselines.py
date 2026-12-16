"""Non-learned baselines. They are also candidate sources for the ranker later on."""

from __future__ import annotations

from datetime import timedelta

import polars as pl


def popular_items(train: pl.DataFrame, k: int, window_days: int = 7) -> list[int]:
    """Top-k articles by number of purchases in the last `window_days` of `train`."""
    last_day = train["t_dat"].max()
    recent = train.filter(pl.col("t_dat") > last_day - timedelta(days=window_days))
    return (
        recent.group_by("article_id")
        .len()
        .sort(["len", "article_id"], descending=[True, False])
        .head(k)["article_id"]
        .to_list()
    )


def popularity(
    train: pl.DataFrame, users: list[int], k: int, window_days: int = 7
) -> dict[int, list[int]]:
    top = popular_items(train, k, window_days)
    return {u: top for u in users}


def repurchase(
    train: pl.DataFrame,
    users: list[int],
    k: int,
    window_days: int = 7,
    history_days: int | None = 28,
) -> dict[int, list[int]]:
    """Each user's own past purchases (most recent first, then most frequent), filled up to k
    with globally popular items. On H&M repeat purchases are a strong signal."""
    history = train
    if history_days is not None:
        last_day = train["t_dat"].max()
        history = train.filter(pl.col("t_dat") > last_day - timedelta(days=history_days))
    own = (
        history.filter(pl.col("customer_idx").is_in(users))
        .group_by("customer_idx", "article_id")
        .agg(pl.col("t_dat").max().alias("last"), pl.len().alias("n"))
        .sort(["customer_idx", "last", "n", "article_id"], descending=[False, True, True, False])
        .group_by("customer_idx", maintain_order=True)
        .agg(pl.col("article_id").head(k))
    )
    own_map = dict(zip(own["customer_idx"].to_list(), own["article_id"].to_list(), strict=True))
    top = popular_items(train, k, window_days)

    out: dict[int, list[int]] = {}
    for u in users:
        items = own_map.get(u, [])
        seen = set(items)
        out[u] = items + [a for a in top if a not in seen][: k - len(items)]
    return out
