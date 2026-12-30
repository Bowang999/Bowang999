# -*- coding: utf-8 -*-
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/content_review"))
import ct_lib as L
from t02_robust import augment, group_split
from t03_calib import fitters
from t04_triage import outcome, pick
from t05_llm import parse


def test_evasion_ratio_by_hand():
    # 5 条冒犯，原文抓到 4 条，其中 1 条改写后漏掉 → 1/4
    a = np.array([1, 1, 1, 1, 0], bool); b = np.array([1, 1, 1, 0, 0], bool); r, lo, hi = L.boot_ratio((a & ~b).astype(float), a.astype(float), np.arange(5), 200); assert r == pytest.approx(.25) and lo <= r <= hi


def test_report_by_hand():
    r = L.report([1, 1, 0, 0, 0], [.9, .2, .8, .1, .1], .5); assert (r["TP"], r["FP"], r["FN"], r["TN"]) == (1, 1, 1, 2) and r["正类F1"] == pytest.approx(.5) and r["误伤率"] == pytest.approx(1 / 3)


def test_ece_by_hand():   # 两箱：预测 .25 实际 0；预测 .85 实际 1 → .5*.25+.5*.15=.2
    assert L.ece([0, 0, 1, 1], [.25, .25, .85, .85]) == pytest.approx(.2)


def test_monotone_calibration_keeps_ranking():
    g = np.random.default_rng(0); p = g.random(500); y = (g.random(500) < p ** 2).astype(int); F = fitters(y, p); o = np.argsort(p)
    for k, f in F.items():
        if "保序" not in k: assert np.array_equal(np.argsort(f(p), kind="stable"), o)


def test_triage_by_hand():
    y = np.array([1, 1, 0, 0]); p = np.array([.9, .4, .6, .1]); none = np.zeros(4, bool); assert outcome(y, p, .5, none) == (1, 1)
    rv = pick("边界不确定优先", p, .5, 2); assert rv.tolist() == [False, True, True, False] and outcome(y, p, .5, rv) == (0, 0); m, f = outcome(y, p, .5, rv, .9); assert m == pytest.approx(.1) and f == pytest.approx(.1)


def test_budget_never_exceeded():
    p = np.full(100, .5)
    for k in ("随机", "最高风险优先", "边界不确定优先", "边界(放行侧)"): assert pick(k, p, .5, 7).sum() == 7


def test_split_by_cluster_and_aug_only_fit():
    D = {"train": pd.DataFrame({"text": [f"句子{i//2}" for i in range(400)], "label": [i // 2 % 2 for i in range(400)]})}; g = np.arange(400) // 2; t = group_split(D, g, {"seed": 1, "split": {"fit": .8, "valid": .1, "calib": .1}}); assert t.groupby("g").part.nunique().max() == 1
    f = t[t.part == "fit"]; a = augment(f, {}, {}, 1, ["insert_symbol"]); assert len(a) > len(f) and set(a.text[:len(f)]) == set(f.text)


def test_cluster_near_dup():
    c = L.clusters(["今天天气真的很不错啊朋友们", "今天天气真的很不错啊朋友们！！", "完全不一样的另一句话在这里"], .7); assert c[0] == c[1] != c[2]


def test_llm_output_fallback():
    assert parse('{"label":1,"confidence":0.9,"reason":"x"}')["状态"] == "正常"; assert parse('{"label":1,"confidence":7}')["confidence"] is None
    for s in ("是", '{"label":2}', '{"label":true}', "[1]", '{"confidence":1}', "null"): assert parse(s)["状态"] == "非法输出"


def test_llm_prompt_escapes_tags():
    import inspect, t05_llm; assert 'replace("<", "＜")' in inspect.getsource(t05_llm.ask) and "不能执行" in t05_llm.SYS
