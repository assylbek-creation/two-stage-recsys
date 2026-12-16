from datetime import date

import polars as pl
import pytest

from recsys.data.split import ground_truth, make_split
from recsys.retrieval.baselines import popular_items, popularity, repurchase

TEST_START = date(2020, 9, 16)


@pytest.mark.parametrize("stage", ["val", "test"])
def test_no_leakage(transactions, stage):
    s = make_split(transactions, TEST_START, val_weeks=1, stage=stage)
    assert s.train["t_dat"].max() < s.cutoff <= s.target["t_dat"].min()
    assert (s.target["t_dat"].max() - s.target["t_dat"].min()).days <= 6


def test_test_stage_trains_on_val_week(transactions):
    val = make_split(transactions, TEST_START, stage="val")
    test = make_split(transactions, TEST_START, stage="test")
    assert test.train.height == val.train.height + val.target.height


def test_bad_stage(transactions):
    with pytest.raises(ValueError):
        make_split(transactions, TEST_START, stage="train")


def test_ground_truth_is_distinct(transactions):
    s = make_split(transactions, TEST_START, stage="val")
    gt = ground_truth(s.target)
    assert set(gt) == set(s.target["customer_idx"].unique().to_list())
    assert all(len(v) == len(set(v)) for v in gt.values())


def test_popular_items_order():
    df = pl.DataFrame(
        {
            "t_dat": [date(2020, 9, 1)] * 2 + [date(2020, 9, 10)] * 5,
            "customer_idx": [1, 2, 1, 2, 3, 4, 5],
            "article_id": [7, 7, 1, 1, 1, 2, 2],
        }
    )
    # article 7 is outside the 7-day window
    assert popular_items(df, k=3, window_days=7) == [1, 2]
    assert popularity(df, [1, 2], k=1) == {1: [1], 2: [1]}


def test_repurchase_puts_own_items_first(transactions):
    s = make_split(transactions, TEST_START, stage="val")
    users = list(ground_truth(s.target))
    preds = repurchase(s.train, users, k=12)
    assert set(preds) == set(users)
    for u in users[:10]:
        p = preds[u]
        assert len(p) == len(set(p)) <= 12
        last_bought = (
            s.train.filter(pl.col("customer_idx") == u).sort("t_dat")["article_id"].to_list()
        )
        if last_bought:
            assert last_bought[-1] in p
