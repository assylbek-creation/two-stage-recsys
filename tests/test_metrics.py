import math

import pytest

from recsys.eval.metrics import ap_at_k, evaluate, ndcg_at_k, precision_at_k, recall_at_k


def test_recall():
    assert recall_at_k([1, 2, 3, 4], [1, 9, 3], k=3) == 0.5
    assert recall_at_k([1, 2], [9, 8, 1], k=2) == 0.0
    assert recall_at_k([], [1], k=1) == 0.0


def test_precision():
    assert precision_at_k([1, 2], [1, 9, 2, 8], k=4) == 0.5


def test_duplicates_count_once():
    assert recall_at_k([1, 2], [1, 1, 1, 2], k=2) == 1.0
    assert ap_at_k([1], [1, 1], k=2) == 1.0


def test_ndcg_hand_computed():
    # hits at ranks 1 and 3; ideal has both at ranks 1 and 2
    dcg = 1 + 1 / math.log2(4)
    idcg = 1 + 1 / math.log2(3)
    assert ndcg_at_k([1, 2], [1, 9, 2], k=3) == pytest.approx(dcg / idcg)
    assert ndcg_at_k([1, 2], [1, 2, 9], k=3) == pytest.approx(1.0)


def test_map_kaggle_definition():
    # hits at 1 and 3 -> (1/1 + 2/3) / min(3, 12)
    assert ap_at_k([1, 2, 5], [1, 9, 2], k=12) == pytest.approx((1 + 2 / 3) / 3)
    # normalisation caps at k
    assert ap_at_k(list(range(20)), list(range(12)), k=12) == pytest.approx(1.0)


def test_evaluate_missing_user_scores_zero():
    gt = {1: [10], 2: [20]}
    preds = {1: [10, 11]}
    res = evaluate(gt, preds, {"recall": [1, 2], "map": [12]})
    assert res == {"recall@1": 0.5, "recall@2": 0.5, "map@12": 0.5}


def test_evaluate_empty_ground_truth():
    with pytest.raises(ValueError):
        evaluate({}, {}, {"recall": [1]})
