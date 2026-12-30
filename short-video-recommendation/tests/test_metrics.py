# -*- coding: utf-8 -*-
import numpy as np, pytest
from sklearn.metrics import roc_auc_score
import metrics as m


def test_recall_ndcg_by_hand():
    # 推荐 a b c d，喜欢 b d x：前 2 命中 1/3；前 4 命中 2/3
    assert m.recall_at_k([1, 2, 3, 4], [2, 4, 9], 2) == pytest.approx(1 / 3)
    assert m.recall_at_k([1, 2, 3, 4], [2, 4, 9], 4) == pytest.approx(2 / 3)
    dcg = 1 / np.log2(3) + 1 / np.log2(5); idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert m.ndcg_at_k([1, 2, 3, 4], [2, 4, 9], 4) == pytest.approx(dcg / idcg)      # 0.4982
    assert round(dcg / idcg, 4) == 0.4982


def test_no_target_is_nan():
    assert np.isnan(m.recall_at_k([1], [], 1)) and np.isnan(m.ndcg_at_k([1], [], 1))


def test_auc_ties_match_sklearn():
    g = np.random.default_rng(0); y = g.integers(0, 2, 500); s = g.integers(0, 7, 500)
    assert m.auc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_gauc_by_hand_and_single_class():
    # 用户0：4 条，AUC=0.75；用户1：2 条，AUC=0；用户2：全正例，不计入 → (0.75*4+0*2)/6=0.5
    u = [0, 0, 0, 0, 1, 1, 2, 2]; y = [1, 0, 1, 0, 1, 0, 1, 1]; s = [.9, .5, .4, .1, .2, .8, .3, .6]
    g, n, cov = m.gauc(u, y, s); assert g == pytest.approx(0.5) and n == 2 and cov == pytest.approx(6 / 8)


def test_boot_is_paired():
    a, lo, hi = m.paired_boot(np.full(50, 0.1), None, 100); assert a == pytest.approx(.1) and lo == pytest.approx(.1) and hi == pytest.approx(.1)
