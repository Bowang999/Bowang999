# -*- coding: utf-8 -*-
"""A/B/C 三层表格模型。早停和图窗口只看验证日（第 7 天）；测试日只在 evaluate.py 汇总时使用。"""
import logging
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil

from common import *

T0 = time.time()
_l = logging.getLogger("lgb"); _l.setLevel(logging.ERROR); lgb.register_logger(_l)
CATS = ["cur_paid", "cur_recv", "fmt"]


def batches(files, cols, size=250000):
    """多个行序一致的 parquet 并排分批读取，避免把全部特征放进内存。"""
    import pyarrow.parquet as pq
    k = 0
    for z in zip(*[pq.ParquetFile(f).iter_batches(batch_size=size, columns=c) for f, c in zip(files, cols)]):
        n = {b.num_rows for b in z}
        assert len(n) == 1, "两个特征文件的分批行数不一致"
        yield k, np.column_stack([v.to_numpy(zero_copy_only=False).astype("float32") for b in z for v in b.columns])
        k += n.pop()


def fit_lgb(name, files, cols, q, budget):
    f = WORK / f"pred_{name}.npy"
    if f.exists():
        return
    if time.time() - T0 > budget:
        print("PAUSE", name); sys.exit(3)
    t, names, sp = time.time(), [c for x in cols for c in x], q.split.to_numpy()
    use = sp <= 2
    X, j = np.empty((use.sum(), len(names)), "float32"), 0
    for k, b in batches(files, cols):
        m = use[k:k + len(b)]
        X[j:j + m.sum()] = b[m]; j += int(m.sum())
    tr, va, y, w = sp[use] == 1, sp[use] == 2, q.y.to_numpy()[use], q.w.to_numpy()[use]
    P = dict(objective="binary", metric="average_precision", learning_rate=.03, num_leaves=63, min_child_samples=50, feature_fraction=.6, bagging_fraction=.8, bagging_freq=1, lambda_l2=5.0, max_cat_to_onehot=20, seed=CFG["seed"], deterministic=True, force_row_wise=True, num_threads=4, verbose=-1)
    a = lgb.Dataset(X[tr], y[tr], weight=w[tr], feature_name=names, categorical_feature=CATS, params=P).construct()
    b = lgb.Dataset(X[va], y[va], reference=a, feature_name=names, categorical_feature=CATS, params=P).construct()
    del X
    m = lgb.train(P, a, 1500, valid_sets=[b], callbacks=[lgb.early_stopping(100, verbose=False)])
    s, p = time.time(), np.full(len(q), np.nan, "float32")
    for k, b in batches(files, cols):
        p[k:k + len(b)] = m.predict(b, num_iteration=m.best_iteration)
    p[sp == 1] = np.nan
    np.save(f, p)
    m.save_model(str(WORK / f"model_{name}.txt"), num_iteration=m.best_iteration)
    imp = pd.Series(m.feature_importance("gain"), index=m.feature_name()).sort_values(ascending=False)
    json.dump(dict(model=name, features=len(names), best_iter=m.best_iteration, train_seconds=round(s - t, 1), infer_us_per_row=round((time.time() - s) / len(q) * 1e6, 2), peak_rss_mb=round(psutil.Process().memory_info().rss / 1e6), top_features=(imp / imp.sum()).head(15).round(4).to_dict()), open(WORK / f"meta_{name}.json", "w"), indent=1)
    from sklearn.metrics import average_precision_score
    print(f"[{name}] 特征 {len(names)} 轮数 {m.best_iteration} 验证 AP {average_precision_score(q.y[sp == 2], p[sp == 2]):.4f} {time.time()-t:.0f}s", flush=True)


def main(budget=1e9):
    q = pd.read_parquet(WORK / "q.parquet", columns=["y", "w", "split", "day"])
    AB = WORK / "feat_AB.parquet"
    cols = json.load(open(WORK / "cols_AB.json"))
    A, B = cols["A"], cols["B"]
    if not (WORK / "pred_A_LR.npy").exists():
        from sklearn.compose import make_column_transformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        t, X = time.time(), pd.read_parquet(AB, columns=A)
        tr = (q.split == 1).to_numpy()
        ev = ~tr
        m = make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown="ignore"), CATS + ["hour"]), (StandardScaler(), ["amt_log", "cross_cur", "is_self", "same_bank", "amt_round"])), LogisticRegression(C=1., max_iter=300))
        m.fit(X.loc[tr, A], q.y[tr], logisticregression__sample_weight=q.w[tr])
        p = np.full(len(q), np.nan, "float32")
        p[ev] = m.predict_proba(X.loc[ev, A])[:, 1]
        np.save(WORK / "pred_A_LR.npy", p)
        json.dump(dict(model="A_LR", features=len(A), train_seconds=round(time.time() - t, 1)), open(WORK / "meta_A_LR.json", "w"))
        print("[A_LR] 完成", round(time.time() - t), flush=True)
    fit_lgb("A_LGB", [AB], [A], q, budget)
    fit_lgb("B_LGB", [AB], [A + B], q, budget)
    import pyarrow.parquet as pq
    best = {}
    for w in CFG["graph_windows_hours"]:
        f = WORK / f"feat_C_{w}h.parquet"
        fit_lgb(f"C_LGB_{w}h", [AB, f], [A + B, pq.ParquetFile(f).schema.names], q, budget)
        from sklearn.metrics import average_precision_score
        va = (q.split == 2).to_numpy()
        best[w] = float(average_precision_score(q.y[va], np.load(WORK / f"pred_C_LGB_{w}h.npy")[va]))
    if not (WORK / "window.json").exists():
        json.dump(dict(window=max(best, key=best.get), rule="验证日 AP 较高的窗口；GraphSAGE 使用同一窗口", valid_ap=best), open(WORK / "window.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1e9)
