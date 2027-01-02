# -*- coding: utf-8 -*-
"""图文第 3 步：同一批样本比较 单文字 / 单图片 / 融合，看图片有没有独立增量。
fit 训练，valid 早停与选参，calib 拟合后期融合的两个权重和阈值，test 只报告。
主比较（事先定好）：RoBERTa 文字 对 RoBERTa 文字+CLIP 图片（后期融合），看宏 F1 和固定误伤率 10% 下的召回。"""
import json, time
import torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP, f1_score
from ct_lib import *
from m1_prepare import CFG

lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
TY = {1: "针对性有害", 2: "性暗示", 3: "一般冒犯", 4: "消极文化"}


def linear(X, y, P, C):
    """冻结向量上的逻辑回归，正则强度在 valid 上选。返回对任意输入打分的函数。"""
    b = max(((AP(y[P["valid"]], (m := LogisticRegression(C=k, max_iter=3000).fit(X[P["fit"]], y[P["fit"]])).predict_proba(X[P["valid"]])[:, 1]), k, m) for k in C), key=lambda z: z[0]); return (lambda Z: b[2].predict_proba(Z)[:, 1]), b[1]


def mlp(X, y, P, seed, ep):
    """拼接向量上的小网络（早期融合），能学图文交互。valid 早停。"""
    torch.manual_seed(seed); t = lambda a: torch.from_numpy(np.asarray(a, np.float32)); n = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(.4), nn.Linear(256, 1)); o = torch.optim.AdamW(n.parameters(), lr=1e-3, weight_decay=.05); g = np.random.default_rng(seed); best = (-1, None); f = lambda Z: (n.eval(), torch.sigmoid(n(t(Z)).squeeze(1)).detach().numpy())[1]
    for _ in range(ep):
        n.train(); pm = g.permutation(P["fit"])
        for s in range(0, len(pm), 128): j = pm[s:s + 128]; l = nn.functional.binary_cross_entropy_with_logits(n(t(X[j])).squeeze(1), t(y[j])); o.zero_grad(); l.backward(); o.step()
        a = AP(y[P["valid"]], f(X[P["valid"]]))
        if a > best[0]: best = (a, {k: v.clone() for k, v in n.state_dict().items()})
    n.load_state_dict(best[1]); return f


def fpr_threshold(y, p, r):
    """正常样本里得分最高的 r 比例之上为阈值。"""
    return float(np.quantile(p[y == 0], 1 - r))


def rec_at_fpr(y, p, r): return float((p[y == 1] > fpr_threshold(y, p, r)).mean())


def main():
    t0 = time.time(); c = Ctx(CFG); cfg = c.cfg; d = pd.read_csv(c.cache / "samples.csv", keep_default_na=False, dtype={"text": str}); y = d.label.to_numpy().astype(int); P = {k: np.flatnonzero(d.part == k) for k in ("fit", "valid", "calib", "test")}; F = np.load(c.cache / "clip.npz"); I, K, T = F["img"], F["img_masked"], F["txt"]; te, ca = P["test"], P["calib"]; S = {}; notes = {}
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True); v.fit(d.text.iloc[P["fit"]]); X = v.transform(d.text); f, k = linear(X, y, P, [.3, 1., 3., 10.]); S["文字：TF-IDF"] = [f(X)]
    ft, k1 = linear(T, y, P, cfg["lr_C"]); fi, k2 = linear(I, y, P, cfg["lr_C"]); fm, k3 = linear(K, y, P, cfg["lr_C"]); S["文字：CLIP文字向量"] = [ft(T)]; S["图片：CLIP原图"] = [fi(I)]; S["图片：CLIP去字图"] = [fm(K)]; notes["正则C"] = dict(文字=k1, 原图=k2, 去字图=k3); B = [np.load(c.cache / f"bert_text_{s}.npz") for s in cfg["seeds"]]; S["文字：RoBERTa微调"] = [b["p"] for b in B]; notes["RoBERTa最佳轮"] = [int(b["epoch"]) for b in B]
    def late(ps, q):
        o, W = [], []
        for p in ps: Z = np.column_stack([lg(p), lg(q)]); m = LogisticRegression(C=1e3).fit(Z[ca], y[ca]); W.append(m); o.append(m.predict_proba(Z)[:, 1])
        return o, W
    S["融合：RoBERTa+原图"], W1 = late(S["文字：RoBERTa微调"], S["图片：CLIP原图"][0]); S["融合：RoBERTa+去字图"], W2 = late(S["文字：RoBERTa微调"], S["图片：CLIP去字图"][0]); notes["后期融合权重(文字,图片)"] = [m.coef_[0].round(3).tolist() for m in W1]; notes["后期融合权重_去字图"] = [m.coef_[0].round(3).tolist() for m in W2]
    E1 = [mlp(np.hstack([T, I]), y, P, s, cfg["mlp_epochs"]) for s in cfg["seeds"]]; E2 = [mlp(np.hstack([T, K]), y, P, s, cfg["mlp_epochs"]) for s in cfg["seeds"]]; S["融合：CLIP拼接(文字+原图)"] = [f(np.hstack([T, I])) for f in E1]; S["融合：CLIP拼接(文字+去字图)"] = [f(np.hstack([T, K])) for f in E2]; S["对照：CLIP拼接(只有文字)"] = [mlp(T, y, P, s, cfg["mlp_epochs"])(T) for s in cfg["seeds"]]
    keep = te[~(d.dup_with_train.astype(str) == "True").to_numpy()[te]]; rows, dd = [], []
    def ev(p, ix, th, tf): r = report(y[ix], p[ix], th); return {"宏F1": r["宏F1"], "有害F1": r["正类F1"], "精确率": r["精确率"], "召回": r["召回"], "误伤率": r["误伤率"], "AP": r["AP"], "AUC": r["AUC"], "召回@误伤10%(测试集排序)": rec_at_fpr(y[ix], p[ix], cfg["fpr"]), "冻结10%误伤线_实际误伤": float((p[ix][y[ix] == 0] > tf).mean()), "冻结10%误伤线_召回": float((p[ix][y[ix] == 1] > tf).mean())}
    def mth(p):   # 宏 F1 最优阈值，只看 calib
        g = np.linspace(.05, .95, 91); return float(g[np.argmax([f1_score(y[ca], p[ca] >= t, average="macro") for t in g])])
    TH = {}
    for n, ps in S.items():
        for i, p in enumerate(ps): th, tf = mth(p), fpr_threshold(y[ca], p[ca], cfg["fpr"]); TH[n, i] = th; rows.append({"模型": n, "种子序号": i, "阈值": th, **ev(p, te, th, tf)}); dd.append({"模型": n, "种子序号": i, **ev(p, keep, th, tf)})
    R = c.csv("03_all.csv", rows); num = [k for k in R.columns if k not in ("模型", "种子序号")]; A = R.groupby("模型", sort=False)[num].mean(); A["宏F1_标准差"] = R.groupby("模型", sort=False).宏F1.std(); c.csv("03_summary.csv", A.reset_index()); print(A.round(4).to_string()); c.csv("03_summary_dedup.csv", pd.DataFrame(dd).groupby("模型", sort=False).mean(numeric_only=True).drop(columns="种子序号").assign(条数=len(keep)).reset_index())
    M = {n: np.mean(ps, 0) for n, ps in S.items()}; g = d.group.to_numpy()[te]; u, inv = np.unique(g, return_inverse=True); ix = [np.flatnonzero(inv == i) for i in range(len(u))]; rg = np.random.default_rng(0); yt = y[te]; J = [np.concatenate([ix[i] for i in rg.integers(0, len(u), len(u))]) for _ in range(cfg["bootstrap"])]; bt = []
    for a, b in (("融合：RoBERTa+原图", "文字：RoBERTa微调"), ("融合：RoBERTa+去字图", "文字：RoBERTa微调"), ("融合：RoBERTa+去字图", "融合：RoBERTa+原图"), ("融合：CLIP拼接(文字+原图)", "对照：CLIP拼接(只有文字)"), ("融合：CLIP拼接(文字+去字图)", "对照：CLIP拼接(只有文字)"), ("图片：CLIP去字图", "图片：CLIP原图")):
        pa, pb = M[a][te], M[b][te]; ta, tb = mth(M[a]), mth(M[b])
        for k, f in (("宏F1", lambda j, p, t: f1_score(yt[j], p[j] >= t, average="macro")), ("AP", lambda j, p, t: AP(yt[j], p[j])), ("召回@误伤10%", lambda j, p, t: rec_at_fpr(yt[j], p[j], cfg["fpr"]))): al = np.arange(len(te)); z = [f(j, pa, ta) - f(j, pb, tb) for j in J]; bt.append({"方案": a, "对照": b, "指标": k, "差": f(al, pa, ta) - f(al, pb, tb), "95%下": np.quantile(z, .025), "95%上": np.quantile(z, .975)})
    print(c.csv("03_bootstrap.csv", bt).round(4).to_string())
    # 图片在哪类样本上有用：按“有害来自哪里”和有害类型看召回（各模型统一到测试集误伤 10%）
    q = []; tm, im, ty = (d[k].to_numpy().astype(int)[te] for k in ("text_modal", "image_modal", "type"))
    for nm, m in [("需图文结合", (yt == 1) & (tm == 0) & (im == 0)), ("仅文字有害", (yt == 1) & (tm == 1) & (im == 0)), ("仅图片有害", (yt == 1) & (tm == 0) & (im == 1)), ("图文都有害", (yt == 1) & (tm == 1) & (im == 1))] + [(v, (yt == 1) & (ty == k)) for k, v in TY.items()]: q.append({"有害来源/类型": nm, "条数": int(m.sum()), **{n: float((M[n][te][m] > fpr_threshold(yt, M[n][te], cfg["fpr"])).mean()) for n in ("文字：RoBERTa微调", "图片：CLIP原图", "图片：CLIP去字图", "融合：RoBERTa+原图", "融合：RoBERTa+去字图")}})
    print(c.csv("03_by_source.csv", q).round(3).to_string())
    # 缺失与冲突：模型不变，只改测试输入
    pr, pi = np.random.default_rng(3).permutation(te), S["图片：CLIP原图"][0]; em = float(np.mean([b["empty"][0] for b in B])); mi = I[P["fit"]].mean(0, keepdims=True); mi = mi / np.linalg.norm(mi); ei = float(fi(mi)[0]); st = []
    def late_in(tp, ip): return np.mean([m.predict_proba(np.column_stack([lg(a), lg(ip)]))[:, 1] for m, a in zip(W1, tp)], 0)
    tx = [b["p"][te] for b in B]; one = np.ones(len(te)); C0 = lambda A, Z: np.mean([f(np.hstack([A, Z])) for f in E1], 0); rT = np.repeat(F["txt_empty"], len(te), 0); rI = np.repeat(mi, len(te), 0)
    for nm, a, b in (("正常输入", late_in(tx, pi[te]), C0(T[te], I[te])), ("文字缺失", late_in([one * float(b_["empty"][0]) for b_ in B], pi[te]), C0(rT, I[te])), ("图片缺失(用平均向量)", late_in(tx, one * ei), C0(T[te], rI)), ("图片张冠李戴(随机换图)", late_in(tx, pi[pr]), C0(T[te], I[pr])), ("文字张冠李戴(随机换字)", late_in([b_["p"][pr] for b_ in B], pi[te]), C0(T[pr], I[te]))):
        for k, p, t in (("后期融合", a, mth(M["融合：RoBERTa+原图"])), ("CLIP拼接", b, mth(M["融合：CLIP拼接(文字+原图)"]))): st.append({"测试输入": nm, "模型": k, "宏F1": f1_score(yt, p >= t, average="macro"), "AP": AP(yt, p), "召回@误伤10%": rec_at_fpr(yt, p, cfg["fpr"]), "判有害比例": float((p >= t).mean())})
    print(c.csv("03_stress.csv", st).round(4).to_string()); c.save("03_notes.json", {**notes, "测试有害率": yt.mean(), "测试条数": len(te), "去重后测试条数": len(keep)}); np.savez(c.cache / "pred.npz", te=te, y=yt, **{f"m{i}": M[n][te] for i, n in enumerate(M)}); c.save("03_pred_index.json", list(M))
    # 图
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"], "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12}); o = c.res / "figures"; o.mkdir(exist_ok=True); col = lambda n: {"文": "#257de0", "图": "#f2a600", "融": "#f47230", "对": "#c9c9c9"}[n[0]]
    f, a = plt.subplots(figsize=(8, 4.2)); z = np.arange(len(A))[::-1]; a.barh(z, A.宏F1, height=.6, color=[col(n) for n in A.index]); a.set_yticks(z, A.index); a.set_xticks([]); a.spines["bottom"].set_visible(False); a.tick_params(length=0); a.set_xlim(0, 1); [a.text(v + .01, i, f"{v:.3f}", va="center", fontsize=9) for i, v in zip(z, A.宏F1)]; a.set_title("图文审核：宏 F1（测试集）"); plt.tight_layout(); plt.savefig(o / "1_图文宏F1.png"); plt.close()
    Q = pd.DataFrame(q)[:4]; f, a = plt.subplots(figsize=(8, 3.8)); a.grid(axis="y", color="#ececec"); a.set_axisbelow(True); L = ["文字：RoBERTa微调", "图片：CLIP原图", "融合：RoBERTa+原图"]
    for i, n in enumerate(L): x = np.arange(4) + (i - 1) * .27; a.bar(x, Q[n] * 100, .25, color=col(n), label=n); [a.text(p, v + 1, f"{v:.0f}", ha="center", fontsize=8) for p, v in zip(x, Q[n] * 100)]
    a.set_xticks(range(4), [f"{s}\n（{k} 条）" for s, k in zip(Q["有害来源/类型"], Q.条数)]); a.set_ylabel("召回（%）"); a.set_ylim(0, 110); a.legend(frameon=False, ncol=3, fontsize=9); a.set_title("误伤率固定 10% 时，各类有害内容抓到多少"); plt.tight_layout(); plt.savefig(o / "2_按有害来源.png"); plt.close(); c.time("m3 评估", t0)


if __name__ == "__main__": main()
