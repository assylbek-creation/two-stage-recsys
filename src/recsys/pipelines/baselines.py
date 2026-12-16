"""Evaluate the baselines on the validation (or test) week and write a JSON report."""

from __future__ import annotations

import argparse
import json
import time

from recsys.config import load_config
from recsys.data.split import ground_truth, load_transactions, make_split
from recsys.eval.metrics import evaluate
from recsys.retrieval import baselines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--stage", choices=["val", "test"], default="val")
    args = parser.parse_args()
    cfg = load_config(args.config)

    tx = load_transactions(cfg["paths"]["processed"])
    split = make_split(tx, cfg["split"]["test_start"], cfg["split"]["val_weeks"], args.stage)
    gt = ground_truth(split.target)
    users = list(gt)
    k_max = max(cfg["eval"]["recall_ks"])
    window = cfg["baselines"]["popularity_window_days"]
    metrics = {
        "recall": cfg["eval"]["recall_ks"],
        "ndcg": [cfg["eval"]["k"]],
        "map": [cfg["eval"]["k"]],
    }

    print(f"stage={args.stage} cutoff={split.cutoff}")
    print(f"train_rows={split.train.height:,} target_users={len(users):,}")
    models = {
        "popularity_7d": lambda: baselines.popularity(split.train, users, k_max, window),
        "repurchase_28d+popularity": lambda: baselines.repurchase(
            split.train, users, k_max, window
        ),
    }
    report = {}
    for name, fit_predict in models.items():
        start = time.perf_counter()
        preds = fit_predict()
        result = evaluate(gt, preds, metrics)
        result["seconds"] = round(time.perf_counter() - start, 2)
        report[name] = result
        print(name, {key: round(v, 4) for key, v in result.items()})

    out = cfg["paths"]["reports"] / f"baselines_{args.stage}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
