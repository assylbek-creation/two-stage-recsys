"""Time-based splits. Every model and feature for a window sees only data strictly before it."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import polars as pl


@dataclass(frozen=True)
class Split:
    train: pl.DataFrame
    target: pl.DataFrame  # the week being predicted
    cutoff: date  # first day of the target week


def load_transactions(processed: Path) -> pl.DataFrame:
    return pl.read_parquet(processed / "transactions" / "*.parquet")


def make_split(tx: pl.DataFrame, test_start: date, val_weeks: int = 1, stage: str = "val") -> Split:
    """stage="val": train < val_start, target = [val_start, test_start).
    stage="test": train < test_start (train + val), target = [test_start, test_start + 7d).
    """
    val_start = test_start - timedelta(days=7 * val_weeks)
    if stage == "val":
        cutoff, end = val_start, test_start
    elif stage == "test":
        cutoff, end = test_start, test_start + timedelta(days=7)
    else:
        raise ValueError(f"unknown stage {stage!r}")
    t = pl.col("t_dat")
    return Split(
        train=tx.filter(t < cutoff),
        target=tx.filter((t >= cutoff) & (t < end)),
        cutoff=cutoff,
    )


def ground_truth(target: pl.DataFrame) -> dict[int, list[int]]:
    """customer -> distinct articles bought in the target window."""
    gt = target.group_by("customer_idx").agg(pl.col("article_id").unique())
    return dict(zip(gt["customer_idx"].to_list(), gt["article_id"].to_list(), strict=True))
