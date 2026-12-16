# Roadmap

## Week 1 — data, evaluation, baselines
- [x] Repo, uv, CI (ruff + pytest)
- [x] Kaggle download script
- [x] PySpark ETL: CSV -> typed parquet, hashed customer ids with collision check
- [x] Time-based split with leakage tests
- [x] Metrics: Recall / Precision / NDCG / MAP@K (Kaggle definition), hand-computed tests
- [x] Baselines: popularity, repurchase + popularity
- [ ] Run baselines on the full data, fill the README table
- [ ] Item-item CF or ALS baseline
- [ ] Two-tower v1: ID + categorical features, in-batch softmax, trained on Apple MPS
- [ ] FAISS `IndexFlatIP` retrieval, Recall@50/100/200 vs baselines

## Week 2 — better retrieval, re-ranking
- [ ] Towers: user history pooling, age, item type / colour / department / price bucket
- [ ] logQ correction for in-batch negatives; hard negatives
- [ ] Candidate union from all sources; per-source and combined recall (ranker ceiling)
- [ ] PySpark features: two-tower score, item popularity 1w/4w, recency, category affinity, price vs user mean, per-source rank
- [ ] LightGBM LambdaRank (label = bought in target week, grouped by user)
- [ ] Ablations and feature importance

## Week 3 — serving and latency
- [ ] FAISS Flat vs IVF (nprobe sweep) vs HNSW vs IVF-PQ: recall@100 vs latency vs memory
- [ ] FastAPI `/recommend/{user_id}` with per-stage timing (features / ANN / ranker)
- [ ] Load test with locust: p50 / p95 / p99, QPS on an M4 Pro
- [ ] Dockerfile
- [ ] README: final results, recall-latency plot, what did not work
- [ ] Optional: Streamlit demo (pick a user, see history and recommendations)
