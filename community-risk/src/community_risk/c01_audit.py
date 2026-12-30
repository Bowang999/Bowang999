# -*- coding: utf-8 -*-
"""图数据审计：规模、关系、度数、标签与特征，切分清单与校验值。"""
import hashlib, sys, time
import numpy as np, scipy.sparse as sp, pandas as pd
from cm_lib import *


def main(cfg):
    t0 = time.time(); c = Ctx(cfg); X, y, A, path = load(); n = len(y); u, exact = users(A["rur"]); rows = []
    for r, M in A.items():
        d = np.diff(M.indptr); nb, _ = nbr_mean(M, y[:, None].astype(np.float32)); ok = d > 0; T = sp.triu(M, 1).tocoo()
        rows.append({"关系": CN[r], "无向边": M.nnz // 2, "自环": int((M.diagonal() != 0).sum()), "不对称项": int((M != M.T).nnz), "重复或非1权重": int((M.data != 1).sum()), "孤立节点": int((d == 0).sum()), "度P25": np.quantile(d, .25), "度中位": np.median(d), "度P75": np.quantile(d, .75), "度P90": np.quantile(d, .9), "度P99": np.quantile(d, .99), "度最大": d.max(),
                     "边两端标签相同比例": float((y[T.row] == y[T.col]).mean()), "正例的邻居正例率": float(nb[(y == 1) & ok].mean()), "负例的邻居正例率": float(nb[(y == 0) & ok].mean())})
    c.csv("01_relations.csv", rows); s = np.bincount(u); g = pd.DataFrame({"u": u, "y": y}).groupby("u").y.agg(["size", "mean"]); m = g[g["size"] > 1]
    c.save("01_audit.json", {"文件": path.name, "字节": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "节点(评论)": n, "特征数": X.shape[1], "特征缺失": int(np.isnan(X).sum()), "特征取值范围": [float(X.min()), float(X.max())], "完全重复的特征行": int(n - len(np.unique(X, axis=0))), "标签编码": "1=被平台过滤 0=被推荐", "正例": int(y.sum()), "正例率": y.mean(),
        "同用户分量数": int(u.max() + 1), "每个同用户分量都是完全图": exact, "只有一条评论的用户": int((s == 1).sum()), "单条用户正例率": float(y[s[u] == 1].mean()), "多条用户正例率": float(y[s[u] > 1].mean()), "多条用户内标签完全一致比例": float(m["mean"].isin([0, 1]).mean())})
    sp_ = []
    for seed in c.cfg["split_seeds"]:
        for nm, gr in (("随机", None), ("用户隔离", u)):
            p = split(y, c.cfg["ratio"], seed, gr); np.save(c.cache / f"split_{nm}_{seed}.npy", p); tr = set(u[p == 0]); te = u[p == 2]
            sp_.append({"切分": nm, "种子": seed, "训练": int((p == 0).sum()), "开发": int((p == 1).sum()), "测试": int((p == 2).sum()), "测试正例": int(y[p == 2].sum()), "测试评论的用户也在训练集比例": float(np.mean([a in tr for a in te])), "sha256前12位": hashlib.sha256(p.astype(np.int8).tobytes()).hexdigest()[:12]})
    c.csv("01_splits.csv", sp_); print(pd.DataFrame(rows).T.to_string()); print(pd.DataFrame(sp_).to_string()); c.time("c01 审计", t0)


if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "configs/community_risk/main.json")
