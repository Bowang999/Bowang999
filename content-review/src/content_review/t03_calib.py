# -*- coding: utf-8 -*-
"""概率校准：温度缩放、Platt、保序回归。校准只改概率刻度；前两种单调，不改变排序。"""
import time
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from ct_lib import *

lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); sg = lambda z: 1 / (1 + np.exp(-z)); nll = lambda y, p: -np.mean(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))


def fitters(y, p):
    T = minimize_scalar(lambda t: nll(y, sg(lg(p) / t)), bounds=(.05, 20), method="bounded").x; m = LogisticRegression(C=1e6).fit(lg(p)[:, None], y); i = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
    return {"未校准": lambda q: q, f"温度缩放(T={T:.2f})": lambda q: sg(lg(q) / T), "Platt": lambda q: m.predict_proba(lg(q)[:, None])[:, 1], "保序回归": i.predict}


def sources(c):
    """校准数据与评估数据分开。RoBERTa 旧模型只有 dev/test 分数：dev 随机对半，一半拟合校准、一半检查；TF-IDF 用自己留出的校准集。"""
    D = {}; r = np.random.default_rng(c.cfg["seed"])
    for t in ("raw", "robust"):
        z = np.load(ROOT / f"results/probs_bert_{t}.npz"); k = r.permutation(len(z["dev"])); a, b = k[:len(k) // 2], k[len(k) // 2:]; D[f"RoBERTa {t}(旧模型)"] = dict(cal=(z["dev_y"][a], z["dev"][a]), hold=(z["dev_y"][b], z["dev"][b]), test=(z["test_y"], z["test"]))
    for t in ("原始", "归一化+增强"): z = np.load(c.cache / f"tfidf_{t}.npz"); D[f"TF-IDF {t}"] = dict(cal=(z["calib_y"], z["calib"]), hold=(z["valid_y"], z["valid"]), test=(z["test_y"], z["test"]))
    for v, nm in (("raw", "原始"), ("aug", "仅增强"), ("both", "归一化+增强")):   # 新训练的 RoBERTa（显卡部分产出），有独立校准集；没有就跳过
        f = c.cache / f"bert_{v}.npz"
        if f.exists(): z = np.load(f); D[f"RoBERTa {nm}(新)"] = dict(cal=(z["calib_y"], z["calib"]), hold=(z["valid_y"], z["valid"]), test=(z["test_y"], z["test"]))
    return D


def main():
    from sklearn.metrics import average_precision_score as ap
    t0 = time.time(); c = Ctx(); R, B = [], []
    for nm, d in sources(c).items():
        for k, f in fitters(*d["cal"]).items():
            for s in ("hold", "test"):
                y, p = d[s]; q = f(p); R.append({"模型": nm, "校准": k, "评估集": "同源留出" if s == "hold" else "官方测试集", "Brier": np.mean((q - y) ** 2), "ECE": ece(y, q), "LogLoss": nll(y, q), "AP": ap(y, q), "预测均值": q.mean(), "实际冒犯率": y.mean()})
                b = np.minimum((q * 10).astype(int), 9); B += [{"模型": nm, "校准": k.split("(")[0], "评估集": s, "箱": i, "预测": q[b == i].mean(), "实际": y[b == i].mean(), "条数": int((b == i).sum())} for i in range(10) if (b == i).any()]
    T = c.csv("03_calibration.csv", R); c.csv("03_reliability.csv", B); print(T.round(4).to_string()); c.time("t03 校准", t0)


if __name__ == "__main__": main()
