import subprocess

import polars as pl
import pytest


def java_available() -> bool:
    try:
        return subprocess.run(["java", "-version"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


pytestmark = [
    pytest.mark.spark,
    pytest.mark.skipif(not java_available(), reason="PySpark needs a Java runtime"),
]


def test_etl_roundtrip(tmp_path):
    pytest.importorskip("pyspark")
    from recsys.data.etl import get_spark, run

    raw, out = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    cid = ["a" * 64, "b" * 64]
    (raw / "transactions_train.csv").write_text(
        "t_dat,customer_id,article_id,price,sales_channel_id\n"
        f"2020-09-01,{cid[0]},0663713001,0.0508,2\n"
        f"2020-09-02,{cid[1]},0541518023,0.0305,1\n"
    )
    (raw / "customers.csv").write_text(
        "customer_id,FN,Active,club_member_status,fashion_news_frequency,age,postal_code\n"
        f"{cid[0]},1.0,1.0,ACTIVE,Regularly,49,p1\n"
        f"{cid[1]},,,,,,p2\n"
    )
    (raw / "articles.csv").write_text(
        "article_id,product_code,prod_name,product_type_no,colour_group_code,index_code\n"
        "0663713001,0663713,Atlanta Push Body Harlow,283,9,B\n"
        "0541518023,0541518,Rae Push (Melbourne) 2p,306,10,D\n"
    )

    spark = get_spark(driver_memory="1g")
    try:
        run(raw, out, spark)
    finally:
        spark.stop()

    tx = pl.read_parquet(out / "transactions" / "*.parquet").sort("t_dat")
    customers = pl.read_parquet(out / "customers" / "*.parquet")
    articles = pl.read_parquet(out / "articles" / "*.parquet")

    assert tx["article_id"].to_list() == [663713001, 541518023]
    assert tx.schema["customer_idx"] == pl.Int64
    assert set(tx["customer_idx"]) == set(customers["customer_idx"])
    assert customers.filter(pl.col("customer_id") == cid[1])["club_member_status"].item() == "NONE"
    assert articles.schema["product_type_no"] == pl.Int32
    assert set(articles["index_code"]) == {"B", "D"}
