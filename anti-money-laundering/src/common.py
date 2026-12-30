# -*- coding: utf-8 -*-
"""路径、配置、指标。通过环境变量 AML_CONFIG 选择配置；不同实验写到各自的 results/<实验名>。"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CFG = json.load(open(ROOT / os.environ.get("AML_CONFIG", "configs/default.json"), encoding="utf-8"))
NAME = CFG["dataset"]
WORK, RES, FIG = ROOT / "work" / NAME, ROOT / "results" / NAME, ROOT / "figures" / NAME
for _d in (WORK, RES, FIG):
    _d.mkdir(parents=True, exist_ok=True)
DAY = 1440
T_START = pd.Timestamp("2022-09-01")


def save_csv(df, name):
    df.to_csv(RES / name, index=False, encoding="utf-8-sig")
    return df


def split_of(day):
    """day：从 1 开始的日期序号。0=仅作历史，1=训练，2=验证，3=测试，9=主时段之外（不评估）。"""
    d = np.asarray(day)
    s = np.zeros(len(d), "int8")
    for k, v in ((1, "train_days"), (2, "valid_days"), (3, "test_days")):
        s[(d >= CFG[v][0]) & (d <= CFG[v][1])] = k
    s[d > CFG["primary_days"]] = 9
    return s


def daily_topk(y, p, day, k):
    """每天按分数取前 k 笔告警。同分在边界时取期望值；当天没有阳性时，精确率记 0、召回不计入平均。"""
    r = []
    for d in np.unique(day):
        m = day == d
        yy, pp = np.asarray(y)[m].astype(float), np.asarray(p, float)[m]
        kk = min(k, len(pp))
        th = np.partition(pp, -kk)[-kk]
        hi, eq = pp > th, pp == th
        w = hi + eq * ((kk - hi.sum()) / eq.sum())
        tp = float((w * yy).sum())
        r.append(dict(day=int(d), k=kk, positives=int(yy.sum()), hits=tp, false_alerts=kk - tp, precision=tp / kk, recall=tp / yy.sum() if yy.sum() else np.nan, ties_at_cutoff=int(eq.sum())))
    return pd.DataFrame(r)


def evaluate(y, p, day):
    from sklearn.metrics import average_precision_score, roc_auc_score
    r = dict(n=len(y), positives=int(np.sum(y)), ap=float(average_precision_score(y, p)), auc=float(roc_auc_score(y, p)))
    for k in CFG["daily_alerts"]:
        t = daily_topk(y, p, day, k)
        r.update({f"p@{k}/day": t.precision.mean(), f"r@{k}/day": t.hits.sum() / t.positives.sum(), f"false/day@{k}": t.false_alerts.mean()})
    return r
