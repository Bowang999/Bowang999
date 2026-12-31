# -*- coding: utf-8 -*-
"""第 6 步：数据检查，并复核早期版本。只读早期结果；输出到 results/fraud_v2/。
检查：主键与身份表覆盖、A/B/C 三组数字、旧决策用的是哪组分数、uid 代理标识质量、同时间戳与窗口口径、新旧切分。"""
import numpy as np
import pandas as pd

from common import load_json
from config import RESULTS
from fraud_lib import *


def window_gap(df, uid, dev, t):
    # ---- 旧窗口把并列与当前笔都算进去：与严格口径相差多少
    from s04_fraud_lgb import window_stats
    F, U = hist_features(df, uid, dev)
    c_old, _ = window_stats(uid.where(uid.notna(), "nan").to_numpy(), t, df.TransactionAmt.to_numpy(float), 86400)
    m = uid.notna().to_numpy()
    d = c_old[m] - 1 - F.u_n_24h.to_numpy()[m]
    w = save_csv(pd.DataFrame([dict(item="旧 24h 笔数 - 1（去掉当前笔）与严格口径不同的交易比例（同时间戳并列造成）", value=float((d != 0).mean())), dict(item="旧口径把 addr1/D1 缺失的交易并进“nan”用户，受影响交易比例", value=float((~m).mean()))]), "06_window_definition_gap.csv")
    print(w.to_string())


def main():
    df = load_raw()
    y, t = df.isFraud.to_numpy(), df.TransactionDT.to_numpy()
    seg = split_time(t)
    rows = [("交易笔数", len(df)), ("TransactionID 唯一", df.TransactionID.is_unique), ("欺诈率", y.mean()), ("有身份记录的比例", df.has_identity.mean()),
            ("有 DeviceInfo 的比例", df.DeviceInfo.notna().mean()), ("并列时间戳的交易比例", df.duplicated("TransactionDT", keep=False).mean()),
            ("addr1 缺失比例", df.addr1.isna().mean()), ("D1 缺失比例", df.D1.isna().mean())]
    uid, dev = make_keys(df)
    rows += [("没有 uid 的交易比例（addr1 或 D1 缺失）", uid.isna().mean()), ("uid 个数", uid.nunique()), ("只出现一次的 uid 占 uid 比例", (uid.value_counts() == 1).mean())]
    # ---- uid 可能的误合并：同一个 uid 内出现多个 card2/card5/card6/addr2；可能的误拆分：同 card1+addr1+card2+card5 且开卡日相差 1 天
    g = df.assign(uid=uid)[uid.notna()].groupby("uid")
    multi = g.size() > 1
    conf = (g[["card2", "card5", "card6", "addr2"]].nunique() > 1).any(axis=1)
    rows += [("多笔 uid 中，卡字段互相矛盾（疑似误合并）的比例", conf[multi].mean())]
    k = pd.DataFrame({"base": df.card1.astype(str) + "_" + df.addr1.astype(str) + "_" + df.card2.astype(str) + "_" + df.card5.astype(str), "d": np.floor(t / 86400 - df.D1)})[uid.notna()].drop_duplicates().sort_values(["base", "d"])
    near = (k.base == k.base.shift()) & ((k.d - k.d.shift()) == 1)
    rows += [("同卡字段、开卡日只差 1 天的相邻 uid（疑似误拆分）占 uid 比例", near.mean())]
    tr_uid = set(uid[(seg <= 2) & uid.notna()])
    te = (seg == 3)
    seen = uid.isin(tr_uid).to_numpy()
    bad_uid = set(uid[(seg <= 2) & uid.notna() & (y == 1)])
    rows += [("测试段中 uid 在之前出现过的交易比例", seen[te].mean()), ("测试段欺诈中，uid 之前已有欺诈标签的比例", uid[te & (y == 1)].isin(bad_uid).mean()), ("测试段正常交易中，uid 之前已有欺诈标签的比例", uid[te & (y == 0)].isin(bad_uid).mean())]
    A = save_csv(pd.DataFrame(rows, columns=["item", "value"]), "06_data_audit.csv")
    print(A.to_string())
    s = [dict(segment=SEG[i], start_day=t[seg == i].min() / 86400, end_day=t[seg == i].max() / 86400, n=int((seg == i).sum()), fraud=int(y[seg == i].sum()), fraud_rate=y[seg == i].mean(), use=u) for i, u in enumerate(("拟合模型、编码器、归一化", "早停、选 K 与结构、拟合融合权重", "概率校准、选阈值、决定是否采用融合", "最终评估，只用一次"))]
    print(save_csv(pd.DataFrame(s), "06_split.csv").round(4).to_string())
    if SMOKE:
        return
    window_gap(df, uid, dev, t)
    # ---- 旧三组数字与旧决策
    need = [RESULTS / f for f in ("s04_fraud.json", "s05_decision.json", "probs_fraud.npz")]
    if not all(f.exists() for f in need):
        print("没有找到早期版本的逐笔分数，跳过对它的复核。需要时先运行： python run_all.py --only 4 5")
        return
    old, dec = load_json(RESULTS / "s04_fraud.json"), load_json(RESULTS / "s05_decision.json")["fraud"]
    z = np.load(RESULTS / "probs_fraud.npz")
    te_y, te_p = z["test_y"].astype(int), z["test"]
    r = []
    from common import binary_report, recall_at_alert_rate
    now, nk = binary_report(te_y, te_p), recall_at_alert_rate(te_y, te_p)["top1%"]
    for nme, v in old["ablation"].items():
        x, k1 = v["test"], v["test_recall_at_alert"]["top1%"]
        r.append(dict(group=nme, features=v["n_features"], auc=x["auc"], ap=x["pr_auc"], p_at_1pct=k1["precision"], r_at_1pct=k1["recall"], source="results/s04_fraud.json", matches_probs_fraud_npz=abs(x["auc"] - now["auc"]) < 1e-9 and abs(k1["precision"] - nk["precision"]) < 1e-9))
    r = save_csv(pd.DataFrame(r), "06_old_groups.csv")
    print(r.round(4).to_string())
    e = dec["recalibrated_on_half_test"]["eval_half"]
    n = len(df); old_te = np.arange(int(n * .8), n)
    j = dict(probs_fraud来自="C 组（+设备关联），由 AUC 与 Top1% 精确率逐位一致确认", 旧决策自动拦截占比=e["auto_share"], 旧决策送审占比=e["review_share"], 旧决策覆盖欺诈=e["final_recall"], 性质="历史诊断：在测试期随机一半重新定阈值，且假定人审全对，不能作为上线估计",
             旧标签与按时间排序后的标签一致=bool((np.sort(te_y) == np.sort(y[old_te])).all() and te_y.sum() == y[old_te].sum()))
    print(j)
    save_csv(pd.DataFrame([dict(item=k, value=v) for k, v in j.items()]), "06_old_decision.csv")


if __name__ == "__main__":
    main()
