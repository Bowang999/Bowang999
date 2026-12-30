# -*- coding: utf-8 -*-
"""数据适配器：IBM AML 交易表 -> 紧凑 parquet。
节点 = 银行标识|账号（字符串拼接，保留前导零；不同银行的同号账户是不同节点）。
event_id = 数据集名-源文件行号，只用于追溯，不作为特征。完全相同的两行无法判断是重复导入还是两笔合法交易，保留并计数。
两个 Account 列同名，按位置读取：第 3 列转出，第 5 列转入。"""
import sys

import numpy as np
import pandas as pd

from common import *

COLS = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amt_recv", "cur_recv", "amt_paid", "cur_paid", "fmt", "y"]
EXPECT = ["Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]


def make_demo(path, n=30000, seed=0):
    """微型合成交易，只用来跑通流程和测试，不能写成 IBM 数据的结论。"""
    r = np.random.default_rng(seed)
    acc = [f"{r.integers(1, 40):03d},{r.integers(16**8):08X}" for _ in range(1500)]
    t = np.sort(r.integers(0, 10 * DAY, n))
    rows = [(int(t[i]), acc[r.integers(1500)], acc[min(1499, int(r.exponential(200)))], round(float(np.exp(r.normal(6, 1.5))), 2), "US Dollar" if r.random() < .6 else "Euro", r.choice(["ACH", "Cheque", "Credit Card", "Wire", "Cash"]), 0) for i in range(n)]
    for g in range(160):                                      # 环形转账：a->b->c->a
        c = r.choice(1500, 3, replace=False)
        s, a = int(r.integers(0, 10 * DAY - 700)), float(np.exp(r.normal(8, .5)))
        rows += [(s + 200 * j, acc[c[j]], acc[c[(j + 1) % 3]], round(a * (1 - .01 * j), 2), "US Dollar", "ACH", 1) for j in range(3)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(EXPECT) + "\n")
        for t, a, b, v, c, m, y in rows:
            f.write(f"{(T_START + pd.Timedelta(minutes=t)).strftime('%Y/%m/%d %H:%M')},{a},{b},{v},{c},{v},{c},{m},{y}\n")


def adapt():
    out = WORK / "tx.parquet"
    if out.exists():
        return
    raw = ROOT / CFG["raw_file"]
    if NAME == "demo" and not raw.exists():
        make_demo(raw)
    if not raw.exists():
        sys.exit(f"找不到 {raw}。请从 Kaggle 数据集 ealtman2019/ibm-transactions-for-anti-money-laundering-aml 下载 {raw.name}，放到 data/raw/。需要登录 Kaggle。")
    head = open(raw, encoding="utf-8").readline().strip().split(",")
    assert head == EXPECT, f"字段与预期不同：{head}"
    cat = ["from_bank", "from_acct", "to_bank", "to_acct", "cur_recv", "cur_paid", "fmt"]
    d = pd.read_csv(raw, header=0, names=COLS, dtype={**{c: "category" for c in cat}, "ts": "string", "y": "int8"}, keep_default_na=False)
    n_dup = int(d.duplicated().sum())
    t = ((pd.to_datetime(d.ts, format="%Y/%m/%d %H:%M") - T_START) // pd.Timedelta(minutes=1)).astype("int32")
    a = d.from_bank.astype(str) + "|" + d.from_acct.astype(str)
    b = d.to_bank.astype(str) + "|" + d.to_acct.astype(str)
    code, nodes = pd.factorize(pd.concat([a, b], ignore_index=True))
    n = len(d)
    del a, b
    cur = sorted(set(d.cur_paid.cat.categories) | set(d.cur_recv.cat.categories))
    fmt = sorted(d.fmt.cat.categories)
    x = pd.DataFrame(dict(row=np.arange(n, dtype="int32"), t=t.to_numpy(), src=code[:n].astype("int32"), dst=code[n:].astype("int32"), amt_paid=d.amt_paid.astype("float64").to_numpy(), amt_recv=d.amt_recv.astype("float64").to_numpy(),
                          cur_paid=d.cur_paid.cat.set_categories(cur).cat.codes.to_numpy(), cur_recv=d.cur_recv.cat.set_categories(cur).cat.codes.to_numpy(), fmt=d.fmt.cat.set_categories(fmt).cat.codes.to_numpy(), y=d.y.to_numpy()))
    assert (x[["cur_paid", "cur_recv", "fmt"]] >= 0).all().all() and (x.amt_paid >= 0).all()
    x = x.sort_values(["t", "row"], kind="stable").reset_index(drop=True)
    x.to_parquet(out, index=False)
    pd.DataFrame(dict(node=np.arange(len(nodes)), key=np.asarray(nodes, dtype=str))).to_parquet(WORK / "nodes.parquet", index=False)
    json.dump(dict(currencies=cur, formats=fmt), open(WORK / "codes.json", "w"))
    day = x.t // DAY + 1
    s = split_of(day)
    acct = pd.Series(nodes).str.split("|").str[1]
    f = x.groupby(["src"]).size()
    info = [("交易笔数", n), ("洗钱标签笔数", int(x.y.sum())), ("洗钱比例", x.y.mean()), ("缺失值", int(d.isna().sum().sum())), ("完全相同的重复行（保留）", n_dup), ("节点数（银行|账号）", len(nodes)), ("只看账号的个数", acct.nunique()),
            ("自转账比例", float((x.src == x.dst).mean())), ("收付币种不同的比例", float((x.cur_paid != x.cur_recv).mean())), ("跨行比例", float((pd.Series(nodes).str.split("|").str[0].to_numpy()[x.src] != pd.Series(nodes).str.split("|").str[0].to_numpy()[x.dst]).mean())),
            ("付款账户的转出笔数中位数", float(f.median())), ("付款账户的转出笔数 99 分位", float(f.quantile(.99))), ("主时段之外的交易（不评估）", int((s == 9).sum())), ("主时段之外的洗钱比例", float(x.y[s == 9].mean()) if (s == 9).any() else 0.0)]
    print(save_csv(pd.DataFrame(info, columns=["item", "value"]), "01_audit.csv").to_string())
    print(save_csv(x.assign(day=day, split=s).groupby(["day", "split"]).y.agg(n="size", positives="sum", rate="mean").reset_index(), "01_by_day.csv").to_string())
    g = x[s <= 3].assign(fmt=lambda z: np.array(fmt)[z.fmt]).groupby("fmt").y.agg(n="size", positives="sum", rate="mean").reset_index()
    print(save_csv(g, "01_by_format.csv").to_string())


if __name__ == "__main__":
    adapt()
