"""CSV -> typed Parquet with PySpark.

The 64-char hex `customer_id` is replaced by a 64-bit hash (`customer_idx`) to keep 31M
transaction rows compact; the mapping is kept in customers.parquet. With ~1.4M customers the
chance of a single xxhash64 collision is ~1e-7, which the ETL checks instead of assuming.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from recsys.config import load_config


def get_spark(app: str = "recsys-etl", driver_memory: str = "8g") -> SparkSession:
    return (
        SparkSession.builder.appName(app)
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "64")
        .getOrCreate()
    )


def _read_csv(spark: SparkSession, path: Path) -> DataFrame:
    # Everything as string first: article_id has leading zeros that type inference would drop
    # inconsistently across files.
    return spark.read.option("header", True).option("inferSchema", False).csv(str(path))


def transform_transactions(tx: DataFrame) -> DataFrame:
    return tx.select(
        F.to_date("t_dat").alias("t_dat"),
        F.xxhash64("customer_id").alias("customer_idx"),
        F.col("article_id").cast("int").alias("article_id"),
        F.col("price").cast("float").alias("price"),
        F.col("sales_channel_id").cast("tinyint").alias("sales_channel_id"),
    )


def transform_customers(customers: DataFrame) -> DataFrame:
    return customers.select(
        F.xxhash64("customer_id").alias("customer_idx"),
        "customer_id",
        F.col("age").cast("smallint").alias("age"),
        F.coalesce(F.col("club_member_status"), F.lit("NONE")).alias("club_member_status"),
        F.coalesce(F.col("fashion_news_frequency"), F.lit("NONE")).alias("fashion_news_frequency"),
        F.col("FN").isNotNull().alias("fn"),
        F.col("Active").isNotNull().alias("active"),
        "postal_code",
    )


def transform_articles(articles: DataFrame) -> DataFrame:
    # *_no / *_id columns and these two codes are numeric; index_code is a letter (A, B, D, ...).
    numeric_codes = {"product_code", "colour_group_code"}
    int_cols = [
        c
        for c in articles.columns
        if c != "article_id" and (c.endswith(("_id", "_no")) or c in numeric_codes)
    ]
    return articles.select(
        F.col("article_id").cast("int").alias("article_id"),
        *[F.col(c).cast("int").alias(c) for c in int_cols],
        *[c for c in articles.columns if c not in int_cols and c != "article_id"],
    )


def run(raw: Path, out: Path, spark: SparkSession) -> None:
    out.mkdir(parents=True, exist_ok=True)

    customers = transform_customers(_read_csv(spark, raw / "customers.csv"))
    n_rows = customers.count()
    n_keys = customers.select("customer_idx").distinct().count()
    if n_rows != n_keys:
        raise RuntimeError(f"customer_idx hash collision: {n_rows} customers, {n_keys} keys")
    customers.write.mode("overwrite").parquet(str(out / "customers"))

    transform_articles(_read_csv(spark, raw / "articles.csv")).write.mode("overwrite").parquet(
        str(out / "articles")
    )
    (
        transform_transactions(_read_csv(spark, raw / "transactions_train.csv"))
        .repartition(16, "t_dat")
        .sortWithinPartitions("t_dat", "customer_idx")
        .write.mode("overwrite")
        .parquet(str(out / "transactions"))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--driver-memory", default="8g")
    args = parser.parse_args()
    cfg = load_config(args.config)
    spark = get_spark(driver_memory=args.driver_memory)
    try:
        run(cfg["paths"]["raw"], cfg["paths"]["processed"], spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
