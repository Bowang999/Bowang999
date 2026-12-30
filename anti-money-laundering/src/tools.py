# -*- coding: utf-8 -*-
"""调查助手的只读工具。每个案件绑定一个数据截止时点：只能看到该时刻之前的交易，加上告警交易本身。
标签列从不加载；工具不能写数据、不能执行代码、不能处置账户。参数超限会被拒绝，不会被悄悄放大。"""
import numpy as np
import pandas as pd

from common import *

A = CFG["agent"]


class ToolError(ValueError):
    pass


class Store:
    """交易表（不含标签）。cols 显式列出，保证 y 不会进入内存。"""
    COLS = ["row", "t", "src", "dst", "amt_paid", "amt_recv", "cur_paid", "cur_recv", "fmt"]

    def __init__(s, tx=None, nodes=None, codes=None):
        s.x = (pd.read_parquet(WORK / "tx.parquet", columns=s.COLS) if tx is None else tx[s.COLS]).reset_index(drop=True)
        s.key = (pd.read_parquet(WORK / "nodes.parquet").key if nodes is None else pd.Series(nodes)).to_numpy()
        s.id = {k: i for i, k in enumerate(s.key)}
        c = codes or json.load(open(WORK / "codes.json"))
        s.cur, s.fmt = c["currencies"], c["formats"]
        s.t = s.x.t.to_numpy()
        s.by = {}
        for nm in ("src", "dst"):
            v = s.x[nm].to_numpy(np.int64)
            o = np.argsort(v, kind="stable")                    # 组内仍按时间排序
            s.by[nm] = (v[o], o)
        s.pos = pd.Series(np.arange(len(s.x)), index=s.x.row.to_numpy())

    def rows(s, nm, node, t0, t1):
        v, o = s.by[nm]
        i = o[np.searchsorted(v, node):np.searchsorted(v, node, "right")]
        return i[(s.t[i] >= t0) & (s.t[i] < t1)]


def when(t):
    return (T_START + pd.Timedelta(minutes=int(t))).strftime("%Y-%m-%d %H:%M")


class CaseTools:
    WHITELIST = ("get_transaction", "account_history", "account_summary", "trace_upstream", "find_return_path", "model_explanation")

    def __init__(s, store, alert_row, explanation=None, mask_history=False):
        s.S, s.alert = store, int(store.pos[alert_row])
        s.asof = int(store.t[s.alert])
        s.expl, s.mask = explanation or {}, mask_history
        s.seen, s.log, s.agg = {}, [], []

    # ---- 调度：白名单 + 参数校验 + 调用次数上限
    def call(s, name, args):
        if name not in s.WHITELIST:
            raise ToolError(f"工具 {name} 不在白名单内")
        if len(s.log) >= A["max_calls"]:
            raise ToolError("已达到调用次数上限")
        if not isinstance(args, dict):
            raise ToolError("参数必须是对象")
        entry = dict(tool=name, args=args)
        s.log.append(entry)
        try:
            r = getattr(s, name)(**args)
        except TypeError as e:
            entry["error"] = str(e)
            raise ToolError(f"参数错误：{e}")
        except ToolError as e:
            entry["error"] = str(e)
            raise
        entry["returned"] = len(r.get("transactions", [])) if isinstance(r, dict) else 0
        return r

    def _node(s, k):
        if k not in s.S.id:
            raise ToolError(f"未知账户 {k}")
        return s.S.id[k]

    def _num(s, v, lo, hi, nm):
        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
            raise ToolError(f"{nm} 必须是 {lo}–{hi} 的整数")
        return v

    def _tx(s, i, direction=None):
        r = s.S.x.iloc[int(i)]
        e = dict(transaction_id=f"{NAME}-{int(r.row)}", time=when(r.t), data_as_of=when(s.asof), direction=direction or "alert", from_account=s.S.key[int(r.src)], to_account=s.S.key[int(r.dst)],
                 amount_paid=round(float(r.amt_paid), 2), currency_paid=s.S.cur[int(r.cur_paid)], amount_received=round(float(r.amt_recv), 2), currency_received=s.S.cur[int(r.cur_recv)], payment_format=s.S.fmt[int(r.fmt)])
        s.seen[e["transaction_id"]] = e
        return e

    # ---- 工具
    def get_transaction(s, transaction_id):
        """查一笔交易。只允许告警交易，或截止时点之前的交易。"""
        try:
            i = int(s.S.pos[int(str(transaction_id).split("-")[-1])])
        except (KeyError, ValueError):
            raise ToolError(f"交易 {transaction_id} 不存在")
        if i != s.alert and s.S.t[i] >= s.asof:
            raise ToolError("该交易晚于数据截止时点，不可见")
        return dict(transactions=[s._tx(i)])

    def _hist(s, account, direction, hours):
        if direction not in ("in", "out"):
            raise ToolError("direction 只能是 in 或 out")
        s._num(hours, 1, A["lookback_hours"], "hours")
        n = s._node(account)
        return np.array([], int) if s.mask else s.S.rows("src" if direction == "out" else "dst", n, s.asof - hours * 60, s.asof)

    def account_history(s, account, direction, hours=72, limit=10):
        """账户在截止时点之前若干小时内的转入或转出，最近的在前。"""
        s._num(limit, 1, A["max_rows"], "limit")
        i = s._hist(account, direction, hours)
        return dict(total_in_window=len(i), transactions=[s._tx(k, direction) for k in i[::-1][:limit]])

    def account_summary(s, account, direction, hours=72):
        """程序算好的汇总：笔数、对手数、分币种金额。不同币种不相加。"""
        i = s._hist(account, direction, hours)
        x = s.S.x.iloc[i]
        a, c, o = ("amt_paid", "cur_paid", "dst") if direction == "out" else ("amt_recv", "cur_recv", "src")
        by = [dict(currency=s.S.cur[int(k)], count=int(len(g)), total=round(float(g[a].sum()), 2)) for k, g in x.groupby(c)]
        r = dict(account=account, direction=direction, hours=hours, count=int(len(x)), counterparties=int(x[o].nunique()), by_currency=by, first_seen_in_window=when(x.t.iloc[0]) if len(x) else None)
        s.agg.append(r)
        return r

    def trace_upstream(s, account, hops=2, per_hop=2):
        """从账户往上游追资金：每一跳取更早的最近若干笔转入，时间必须逐跳变早。"""
        s._num(hops, 1, A["max_hops"], "hops"); s._num(per_hop, 1, 3, "per_hop")
        paths, front = [], [([], s._node(account), s.asof)]
        for _ in range(hops):
            nxt = []
            for p, n, t in front:
                i = np.array([], int) if s.mask else s.S.rows("dst", n, s.asof - A["lookback_hours"] * 60, t)
                i = [k for k in i[::-1] if s.S.x.src.iat[k] != n][:per_hop]
                for k in i:
                    q = [k] + p
                    nxt.append((q, int(s.S.x.src.iat[k]), int(s.S.t[k])))
                    paths.append(q)
            front = nxt
        paths = paths[:A["max_rows"] // 2]
        ids = sorted({k for p in paths for k in p})
        return dict(transactions=[s._tx(k, "path") for k in ids], paths=[[f"{NAME}-{int(s.S.x.row.iat[k])}" for k in p] for p in paths])

    def find_return_path(s, hops=3):
        """收款方此前是否有资金路径回到付款方（加上告警交易构成环）。时间不要求递增，只要求都早于截止时点。"""
        s._num(hops, 1, A["max_hops"], "hops")
        a = s.S.x.iloc[s.alert]
        goal, front, vis = int(a.src), {int(a.dst): []}, {int(a.dst)}
        if s.mask or a.src == a.dst:
            return dict(transactions=[], paths=[])
        for _ in range(hops):
            nxt = {}
            for n, p in list(front.items())[:200]:
                i = s.S.rows("src", n, s.asof - A["lookback_hours"] * 60, s.asof)
                for k in i[::-1][:50]:
                    m = int(s.S.x.dst.iat[k])
                    if m == goal:
                        q = p + [k]
                        return dict(transactions=[s._tx(z, "path") for z in q], paths=[[f"{NAME}-{int(s.S.x.row.iat[z])}" for z in q]])
                    if m not in vis:
                        vis.add(m); nxt[m] = p + [k]
            front = nxt
        return dict(transactions=[], paths=[])

    def model_explanation(s):
        """模型分数和主要特征贡献。分数只是风险提示，不是违法认定。"""
        return dict(s.expl)
