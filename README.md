# Two-Stage Recommender System

Candidate retrieval with a **two-tower model + FAISS**, re-ranking with **LightGBM LambdaRank**, features in **PySpark**, served by **FastAPI** with measured latency. Trained and evaluated on the [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) dataset (31M purchases, 1.4M customers, 105k articles).

> **Status:** work in progress. Week 1 (data pipeline, evaluation, baselines) is in place; see the [roadmap](docs/ROADMAP.md).

## Results

Held-out week 2020-09-16 – 2020-09-22, every customer who bought something that week (cold users included, scored 0 if no prediction).

| Model | Recall@12 | Recall@100 | NDCG@12 | MAP@12 | p99 latency |
|---|---|---|---|---|---|
| Popularity, last 7 days | — | — | — | — | — |
| Repurchase (28d) + popularity | — | — | — | — | — |
| Two-tower + FAISS | — | — | — | — | — |
| Candidates + LightGBM re-ranker | — | — | — | — | — |

*Numbers are filled in from `reports/*.json` as each stage lands.*

## Architecture

```mermaid
flowchart LR
    A[Kaggle CSVs] -->|PySpark ETL| B[(Parquet)]
    B -->|PySpark| F[User / item / pair features]
    B --> T[Two-tower model<br/>PyTorch]
    T -->|item embeddings| I[FAISS index]
    subgraph Stage 1: retrieval ~200 candidates
        I
        R[Repurchase history]
        P[Popular by age group]
    end
    I --> C[Candidate union]
    R --> C
    P --> C
    C --> L[LightGBM LambdaRank]
    F --> L
    L --> O[Top-12]
    O --> S[FastAPI /recommend]
```

## Evaluation protocol

- **Time-based split, no random shuffling.** Validation = week before the test week; for the test run, models are refit on train + validation.
- **No leakage.** Features and models for a target week use only data strictly before it (`tests/test_split_and_baselines.py::test_no_leakage`).
- **Stage-wise metrics.** Retrieval is judged by Recall@K (the ceiling for the ranker); the ranker by NDCG@12 / MAP@12 on retrieved candidates, against that ceiling.
- **MAP@12** follows the Kaggle definition, so results are comparable with the public leaderboard.

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/), Java 17 for PySpark (`brew install openjdk@17`; the Makefile picks it up automatically), a Kaggle API token with the competition rules accepted.

```bash
make setup       # .venv with Python 3.12
make data        # ~3.5 GB of CSVs into data/raw (images are skipped)
make etl         # PySpark: CSV -> typed parquet in data/processed
make baselines   # metrics on the validation week -> reports/baselines_val.json
make test        # unit tests (Spark ETL test is skipped without Java)
```

## Repository layout

```
configs/default.yaml        split dates, metric cut-offs, paths
src/recsys/data/            download, Spark ETL, time-based split
src/recsys/eval/metrics.py  Recall / Precision / NDCG / MAP @K
src/recsys/retrieval/       baselines; two-tower and FAISS next
src/recsys/pipelines/       end-to-end runs that write reports/
tests/                      metrics on hand-computed cases, leakage, ETL round-trip
```

## Data

The dataset is not included and must not be redistributed; `make data` downloads it under your own Kaggle account.

## License

MIT
