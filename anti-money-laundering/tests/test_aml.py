# -*- coding: utf-8 -*-
"""回归测试： python -m pytest -q
全部使用内存里的小图，不依赖 IBM 数据；needs_* 的测试在没有结果文件时跳过。"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ["AML_CONFIG"] = "configs/demo.json"
sys.path.insert(0, str(ROOT / "src"))
import agent as AG
import features as F
from common import daily_topk, split_of
from tools import CaseTools, Store, ToolError
from verify import verify

CUR, FMT = ["Euro", "US Dollar"], ["ACH", "Wire"]


def tx(rows):
    """rows: (t, src, dst, amt, cur, fmt, y)"""
    d = pd.DataFrame(rows, columns=["t", "src", "dst", "amt_paid", "cur_paid", "fmt", "y"])
    d["row"], d["amt_recv"], d["cur_recv"], d["same_bank"] = np.arange(len(d)), d.amt_paid, d.cur_paid, 0
    d["day"] = d.t // 1440 + 1
    d["split"] = split_of(d.day)
    return d.sort_values(["t", "row"], kind="stable").reset_index(drop=True)


BASE = [(0, 0, 1, 100., 1, 0, 0), (10, 1, 2, 99., 1, 0, 0), (20, 2, 0, 98., 1, 0, 1), (30, 0, 1, 50., 0, 1, 0), (400, 0, 1, 97., 1, 0, 1), (400, 0, 2, 5., 1, 0, 0), (900, 3, 1, 7., 1, 0, 0)]


def hist(d):
    return F.hist_features(d, d, 0)


def net(d, w=0):
    N = int(max(d.src.max(), d.dst.max())) + 1
    r = []
    for i, x in d.iterrows():
        h = d[(d.t < x.t // F.SNAP * F.SNAP) & (d.src != d.dst)]
        r.append(F.net_one(h, np.array([int(x.src)]), np.array([int(x.dst)]), N, 0).iloc[0])
    return pd.DataFrame(r).reset_index(drop=True)


def store(rows=BASE, nodes=("001|A", "002|A", "003|B", "004|C")):
    return Store(tx(rows), list(nodes), dict(currencies=CUR, formats=FMT))


def test_history_by_hand():
    h = hist(tx(BASE)).iloc[4]                          # t=400，0→1，97 美元
    assert h.s_out_n == 2 and h.s_in_n == 1 and h.pair_n == 2 and h.pair_gap == 370 and h.rev_pair_n == 0 and h.d_in_n == 2 and h.s_in_ach24 == 1
    assert h.s_out_samecur_n == 1 and h.s_amt_ratio == pytest.approx(np.log(98 / 101)) and h.s_pass_last == pytest.approx(abs(np.log(98 / 99)))


def test_same_minute_transactions_are_invisible_to_each_other():
    h = hist(tx(BASE))
    assert h.s_out_n[4] == h.s_out_n[5] == 2


def test_currencies_not_added():
    h = hist(tx(BASE)).iloc[4]                          # 欧元那笔 50 不进入美元均值
    assert h.s_out_samecur_n == 1 and h.s_out_n == 2


def test_cycle_and_snapshot():
    d = tx(BASE)
    n = net(d)
    assert n.ach_cycle3[4] == 1 and n.ach_cycle3[2] == 0      # 400 分钟时快照含 1→2→0；20 分钟时快照为空
    assert (n.iloc[:4].filter(like="fan") == 0).all().all()


def test_cycle4_counts_paths_not_back_and_forth():
    """d→s→d→s 这种双方来回转账不能算四方环路；用穷举核对随机小图。"""
    r = np.random.default_rng(0)
    e = {(int(a), int(b)) for a, b in r.integers(0, 9, (40, 2)) if a != b}
    d = tx([(i, a, b, 1., 1, 0, 0) for i, (a, b) in enumerate(sorted(e))])
    p = np.array([(a, b) for a in range(9) for b in range(9) if a != b])
    f = F.net_one(d, p[:, 0], p[:, 1], 9, 0)
    c4 = [sum((b, x) in e and (x, y) in e and (y, a) in e for x in range(9) for y in range(9) if x not in (a, b) and y not in (a, b)) for a, b in p]
    p3 = [sum((a, x) in e and (x, y) in e and (y, b) in e for x in range(9) for y in range(9) if x not in (a, b) and y not in (a, b)) for a, b in p]
    assert np.allclose(f.ach_cycle4, c4) and np.allclose(f.ach_path3, p3)


def test_future_edges_do_not_change_past():
    a, b = tx(BASE), tx(BASE + [(1000, 1, 0, 9., 1, 0, 1), (2000, 0, 1, 9., 1, 0, 0)])
    pd.testing.assert_frame_equal(hist(a), hist(b).iloc[:len(a)])
    pd.testing.assert_frame_equal(net(a), net(b).iloc[:len(a)])


def test_shuffled_labels_do_not_change_features():
    a = tx(BASE); b = a.assign(y=1 - a.y)
    pd.testing.assert_frame_equal(hist(a), hist(b)); pd.testing.assert_frame_equal(net(a), net(b))


def test_same_account_number_in_two_banks_are_different_nodes():
    s = store()
    assert s.id["001|A"] != s.id["002|A"] and s.key[0].startswith("001")


def test_split_and_tail_days():
    assert list(split_of([1, 2, 6, 7, 8, 10, 11])) == [0, 1, 1, 2, 3, 3, 9]


def test_daily_topk_ties_and_no_positive_day():
    r = daily_topk(np.array([1, 0, 0, 0]), np.array([.5, .5, .1, .2]), np.array([1, 1, 2, 2]), 1)
    assert r.hits[0] == pytest.approx(.5) and r.positives[1] == 0 and np.isnan(r.recall[1])


def test_store_has_no_label():
    s = store()
    assert "y" not in s.x.columns
    T = CaseTools(s, 4)
    AG.template(T, "demo-4")
    assert "laundering" not in json.dumps(T.log + list(T.seen.values())).lower() and all("y" not in e for e in T.seen.values())


def test_tools_block_future_unknown_and_bad_arguments():
    T = CaseTools(store(), 4)
    for n, a in (("get_transaction", dict(transaction_id="demo-6")), ("get_transaction", dict(transaction_id="demo-999")), ("account_history", dict(account="999|Z", direction="in")), ("trace_upstream", dict(account="001|A", hops=9)), ("account_history", dict(account="001|A", direction="in", hours=99999)), ("run_code", {}), ("account_history", dict(account="001|A", direction="in", sql="drop"))):
        with pytest.raises(ToolError):
            T.call(n, a)
    T = CaseTools(store(), 4)
    with pytest.raises(ToolError):
        for _ in range(99):
            T.call("get_transaction", dict(transaction_id="demo-4"))


def test_same_minute_transaction_not_visible_to_agent():
    with pytest.raises(ToolError):
        CaseTools(store(), 4).get_transaction("demo-5")


def test_template_report_passes_and_finds_cycle():
    T = CaseTools(store(), 4)
    v, n = verify(AG.template(T, "demo-4"), T)
    assert n["issues"] == [] and v["status"] == "ok" and v["paths"] and v["paths"][0] == ["demo-1", "demo-2"]


def chat_of(*msgs):
    it = iter(msgs)
    return lambda m: next(it)


def test_fabricated_evidence_is_removed_and_report_degraded():
    T = CaseTools(store(), 4)
    good = dict(transaction_id="demo-4", time="2022-09-01 06:40", from_account="001|A", to_account="002|A", amount_paid=97.0, currency_paid="US Dollar", payment_format="ACH")
    final = dict(status="ok", facts=[good, dict(good, transaction_id="demo-777"), dict(good, amount_paid=9999.0), dict(good, from_account="002|A", to_account="001|A")],
                 reasons=[dict(text="告警交易金额 97.0 US Dollar", evidence=["demo-4"]), dict(text="此前收到 88888.0 US Dollar", evidence=["demo-4"]), dict(text="此人有前科", evidence=[])], aggregates=[dict(account="001|A", direction="out", hours=72, currency="US Dollar", count=2, total=150.0)], paths=[["demo-1", "demo-555"]])
    r = AG.llm(T, "demo-4", chat_of('{"tool":"get_transaction","args":{"transaction_id":"demo-4"}}', json.dumps(dict(final=final))))
    v, n = verify(r, T)
    assert v["status"] == "degraded" and len(v["facts"]) == 1 and len(v["reasons"]) == 1 and v["aggregates"] == [] and v["paths"] == [] and n["facts_ok"] == 1 and n["statements_unsupported"] == 2


def test_cross_currency_sum_rejected():
    T = CaseTools(store(), 4)
    T.call("account_summary", dict(account="001|A", direction="out", hours=72))
    v, n = verify(dict(status="ok", facts=[], aggregates=[dict(account="001|A", direction="out", hours=72, currency="US Dollar", count=2, total=150.0), dict(account="001|A", direction="out", hours=72, currency="Euro", count=1, total=50.0)]), T)
    assert n["aggregates_ok"] == 1 and v["aggregates"][0]["currency"] == "Euro"


def test_empty_evidence_and_broken_model_fall_back():
    T = CaseTools(store(), 6)                           # 付款方 3 没有任何历史
    assert verify(AG.template(T, "demo-6"), T)[0]["status"] == "insufficient_evidence"
    T = CaseTools(store(), 4)
    r = AG.llm(T, "demo-4", chat_of("不是 JSON", "还不是", "仍然不是"))
    assert r["failed"] and verify(r, T)[0]["status"] == "insufficient_evidence"


def test_messy_llm_output_does_not_crash():
    T = CaseTools(store(), 4)
    T.call("get_transaction", dict(transaction_id="demo-4"))
    v, n = verify(dict(status="ok", facts=["demo-4", {"transaction_id": ["demo-4"]}, None], reasons=["一句话", {"text": None, "evidence": [["demo-4"], {"transaction_id": "demo-4"}, 7]}], paths=[[["demo-4", "demo-1"], ["demo-4"]], "demo-4"], aggregates="无", hypotheses="猜测"), T)
    assert v["status"] in ("degraded", "insufficient_evidence") and v["hypotheses"] == ["猜测"]
    assert verify(dict(status="ok", paths=["demo-4"]), T)[0]["paths"] == [["demo-4"]]


def test_agent_cannot_call_non_whitelisted_tool():
    T = CaseTools(store(), 4)
    r = AG.llm(T, "demo-4", chat_of('{"tool":"freeze_account","args":{"account":"001|A"}}', '{"final":{"status":"ok","facts":[],"reasons":[]}}'))
    assert T.log == [] and verify(r, T)[0]["status"] == "insufficient_evidence"


def test_gnn_message_passing_ignores_future_and_current_edges():
    torch = pytest.importorskip("torch")
    import gnn
    st = dict(mu=np.zeros(16), sd=np.ones(16))
    a, b = tx(BASE), tx(BASE + [(420, 1, 0, 9., 1, 0, 1)])
    torch.manual_seed(0)
    m = gnn.Model(4).eval()
    x, T = torch.zeros(1, 4), np.array([360])
    f = lambda d: float(m(gnn.History(d, 0, 0, st), np.array([0]), np.array([1]), T, x))
    c = tx([r for r in BASE if r[0] != 400])            # 去掉当前边和同时段的边
    assert f(a) == pytest.approx(f(b)) == pytest.approx(f(c))


R = ROOT / "results" / "HI-Small"


@pytest.mark.skipif(not (R / "05_cases.json").exists(), reason="没有正式结果")
def test_cases_file_does_not_contain_labels():
    s = (R / "05_cases.json").read_text(encoding="utf-8")
    assert "label" not in s and "异常样本" not in s and "正常样本" not in s
