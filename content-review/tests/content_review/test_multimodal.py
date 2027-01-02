# -*- coding: utf-8 -*-
import sys
from pathlib import Path
import numpy as np, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/content_review"))
pytest.importorskip("torch")
from m1_prepare import image_groups
from m3_eval import fpr_threshold, mlp, rec_at_fpr


def test_image_groups_link_near_and_skip_flat():
    a = 0b1010101010101010101010101010101010101010101010101010101010101010; h = np.array([a, a ^ 0b11, ~a & (2**64 - 1), 0, 0], dtype=object); G = image_groups(h, np.ones(5, bool), 4)
    assert G[0, 1] == 1 and G[0, 2] == 0 and G[3, 4] == 0   # 差 2 位算近重复；相反不算；纯色图不误连


def test_recall_at_fixed_fpr_by_hand():
    # 10 条正常分数 0.0~0.9，误伤 10% 的线在 0.81；有害 0.95、0.85、0.5 → 抓到 2/3
    y = np.r_[np.zeros(10, int), 1, 1, 1]; p = np.r_[np.arange(10) / 10, .95, .85, .5]; assert fpr_threshold(y, p, .1) == pytest.approx(.81) and rec_at_fpr(y, p, .1) == pytest.approx(2 / 3)


def test_fusion_uses_only_fit_and_valid():
    g = np.random.default_rng(0); X = g.normal(size=(300, 4)).astype(np.float32); y = (X[:, 0] > 0).astype(int); P = {"fit": np.arange(150), "valid": np.arange(150, 200)}; y2 = y.copy(); y2[200:] = 0
    assert np.allclose(mlp(X, y, P, 1, 3)(X), mlp(X, y2, P, 1, 3)(X))   # 改掉校准和测试标签，打分不变


def test_forbidden_fields_not_read():
    s = (Path(__file__).resolve().parents[2] / "src/content_review/m1_prepare.py").read_text(encoding="utf-8"); assert 'r["meme_discription"]' not in s and 'r["text_discription"]' not in s
