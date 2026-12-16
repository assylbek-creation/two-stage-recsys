from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest


@pytest.fixture
def transactions() -> pl.DataFrame:
    """Synthetic H&M-shaped log: 50 users, 30 articles, 2020-08-01 .. 2020-09-22."""
    rng = np.random.default_rng(0)
    start, days, n = date(2020, 8, 1), 53, 3_000
    article_weights = 1.0 / np.arange(1, 31)  # long tail
    return pl.DataFrame(
        {
            "t_dat": [start + timedelta(days=int(d)) for d in rng.integers(0, days, n)],
            "customer_idx": rng.integers(0, 50, n).astype(np.int64),
            "article_id": rng.choice(
                np.arange(100, 130), n, p=article_weights / article_weights.sum()
            ).astype(np.int32),
            "price": rng.uniform(0.005, 0.1, n).astype(np.float32),
            "sales_channel_id": rng.integers(1, 3, n).astype(np.int8),
        }
    )
