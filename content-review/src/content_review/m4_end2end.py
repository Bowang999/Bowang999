# -*- coding: utf-8 -*-
"""第二轮图文审核：RoBERTa 与中文 CLIP 图像编码器一起微调（第一轮的图像编码器是冻结的）。
只看文字、图文一起 两类各做同样多组随机搜索，只用 valid 的 AP 选；选定后 3 个种子。
对照：只看图片、去字图（把图里文字涂掉再和文字一起用）、第一轮式的后期融合。数据切分与第一轮完全相同。"""
import argparse, gc
from concurrent.futures import ThreadPoolExecutor
import torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP, f1_score
from r2_lib import *

lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


class Net(nn.Module):
    def __init__(self, cfg, hp, mode):
        super().__init__(); from transformers import AutoModel, ChineseCLIPModel
        self.mode = mode; self.hp = hp; self.t = AutoModel.from_pretrained(cfg["bert"]) if mode != "img" else None; self.v = ChineseCLIPModel.from_pretrained(cfg["clip"]).vision_model if mode != "text" else None; dt = self.t.config.hidden_size if self.t else 0; dv = self.v.config.hidden_size if self.v else 0; h = 256
        if self.v:   # 只解冻图像编码器最后 k 层
            L = self.v.encoder.layers; [p.requires_grad_(False) for p in self.v.parameters()]; [p.requires_grad_(True) for l in L[len(L) - min(hp["unfreeze"], len(L)):] for p in l.parameters()]; [p.requires_grad_(True) for p in self.v.post_layernorm.parameters()]; self.pv = nn.Linear(dv, h)
        if self.t: self.pt = nn.Linear(dt, h)
        self.x = nn.MultiheadAttention(h, 4, dropout=.1, batch_first=True) if mode == "both" and hp["fuse"] == "交叉注意力" else None; self.o = nn.Sequential(nn.Dropout(hp["drop"]), nn.Linear(h * (3 if mode == "both" else 1), h), nn.GELU(), nn.Dropout(hp["drop"]), nn.Linear(h, 1)); self.register_buffer("mu", torch.tensor([.48145466, .4578275, .40821073]).view(1, 3, 1, 1)); self.register_buffer("sd", torch.tensor([.26862954, .26130258, .27577711]).view(1, 3, 1, 1))
    def forward(self, e, im):
        a = b = None
        if self.t: H = self.pt(self.t(**e)[0]); a = H[:, 0]
        if self.v: V = self.pv(self.v.post_layernorm(self.v(pixel_values=(im.permute(0, 3, 1, 2).float() / 255 - self.mu) / self.sd)[0])); b = V[:, 0]
        if a is not None and b is not None:
            if self.training and self.hp["mdrop"]:   # 随机遮掉一种模态，避免只依赖文字
                r = torch.rand(len(a), 1, device=a.device); a = a * (r >= self.hp["mdrop"] / 2); b = b * (r < 1 - self.hp["mdrop"] / 2)
            if self.x: b = b + self.x(a[:, None], V, V, need_weights=False)[0][:, 0]
            z = torch.cat([a, b, a * b], 1)
        else: z = a if a is not None else b
        return self.o(z).squeeze(1)


def main(cfgp):
    from PIL import Image; from transformers import AutoTokenizer
    t0 = time.time(); c = Ctx(cfgp); cfg = c.cfg; B1 = c.cache.parent / cfg["base_run"]; d = pd.read_csv(B1 / "samples.csv", keep_default_na=False, dtype={"text": str}); d["row"] = np.arange(len(d))
    if cfg["limit"]: d = d.groupby("part", group_keys=False).head(cfg["limit"]).reset_index(drop=True)
    y = d.label.to_numpy().astype(int); P = {k: np.flatnonzero(d.part == k) for k in ("fit", "valid", "calib", "test")}; T = d.text.to_numpy(object); ok = d.ok.astype(str).to_numpy() == "True"; idir = next((ROOT / p for p in cfg["img_dirs"] if (ROOT / p).exists()), None)
    if idir is None: raise SystemExit("找不到图片缓存 img224，请看 先看这个.md")
    cur = {"k": None, "a": None}
    def imgs(pre):   # 内存里只留一种图（原图 o / 去字图 m），约 1.8GB
        if cur["k"] != pre:
            cur["a"] = None; a = np.full((len(d), 224, 224, 3), 128, np.uint8)
            def rd(i): a[i] = np.asarray(Image.open(idir / f"{pre}_{d.row[i]}.jpg").convert("RGB"))
            with ThreadPoolExecutor(8) as ex: list(ex.map(rd, np.flatnonzero(ok)))
            cur.update(k=pre, a=a)
        return cur["a"]
    tk = AutoTokenizer.from_pretrained(cfg["bert"]); enc = lambda x: tk(list(x), truncation=True, max_length=cfg["bert_len"], padding=True, return_tensors="pt").to(DEV); fdt = {"原图": "o", "去字图": "m"}
    def fit(hp, mode, pre, seed):
        torch.manual_seed(seed); I = imgs(fdt[pre]) if mode != "text" else None; net = Net(cfg, hp, mode).to(DEV); tr = P["fit"]; Y = torch.from_numpy(y.astype(np.float32)).to(DEV); inp = lambda j: (enc(T[j]) if mode != "img" else None, torch.from_numpy(I[j]).to(DEV, non_blocking=True) if I is not None else None)
        @torch.no_grad()
        def pred(ix):
            net.eval(); o = []
            for s in range(0, len(ix), 128):
                with torch.autocast(DEV, enabled=DEV == "cuda"): z = net(*inp(ix[s:s + 128]))
                o.append(torch.sigmoid(z.float()).cpu().numpy())
            return np.concatenate(o)
        def step(b): j = tr[b]; return F.binary_cross_entropy_with_logits(net(*inp(j)).float(), Y[torch.from_numpy(j).to(DEV)] * (1 - hp["ls"]) + hp["ls"] / 2)
        G = {"t": [], "v": [], "o": []}; [G[n[0] if n.split(".")[0] in ("t", "v") else "o"].append(p) for n, p in net.named_parameters() if p.requires_grad]; r = loop(net, [{"params": G[k], "lr": l, "weight_decay": hp["wd"]} for k, l in (("t", hp["lr"]), ("v", hp["lr"] * hp["vlr"]), ("o", hp["lr"] * hp["head"])) if G[k]], step, lambda: AP(y[P["valid"]], pred(P["valid"])), len(tr), hp["bs"], seed, cfg["max_epochs"]); return net, pred, r
    sp = lambda r: {"lr": float(10 ** r.uniform(-5.1, -4.2)), "vlr": float(r.choice([.1, .3, 1.])), "head": float(r.choice([5., 20., 50.])), "wd": float(r.choice([.01, .05])), "drop": float(r.choice([.1, .3, .5])), "bs": int(r.choice([16, 32])), "unfreeze": int(r.choice([0, 2, 4, 8])), "fuse": str(r.choice(["拼接", "交叉注意力"])), "mdrop": float(r.choice([0., .2, .4])), "ls": float(r.choice([0., .05]))}
    Tr = Trials(c, "m4_trials"); nm = ("验证AP", "轮", "碰到轮数上限")
    def one(mode):
        def f(hp): net, _, r = fit(hp, mode, "原图", 0); del net, _; gc.collect(); return dict(zip(nm, r))
        return f
    H = {"text": Tr.run("只看文字", cfg["trials"], sp, one("text")), "both": Tr.run("图文一起", cfg["trials"], sp, one("both")), "img": Tr.run("只看图片", max(2, cfg["trials"] // 2), sp, one("img"))}; c.csv("m4_tuning.csv", Tr.summary()); c.save("m4_chosen.json", H); print("选定", H, flush=True)
    V = {"只看文字": ("text", "原图"), "只看图片": ("img", "原图"), "图文一起(端到端)": ("both", "原图"), "图文一起(去字图)": ("both", "去字图")}
    for i, (n, (mode, pre)) in enumerate(V.items()):
        for sd in cfg["seeds"]:
            o = c.cache / f"m4_{i}_{sd}.npz"
            if o.exists(): continue
            net, pred, r = fit(H[mode], mode, pre, sd); np.savez(o, p=pred(np.arange(len(d))), info=r); del net, pred; gc.collect(); print("  最终", n, sd, "验证AP", round(r[0], 4), f"{time.time()-t0:.0f}s", flush=True)
    # ---- 统一评测试集 ----
    te, ca = P["test"], P["calib"]; yt = y[te]; S = {n: [np.load(c.cache / f"m4_{i}_{sd}.npz")["p"] for sd in cfg["seeds"]] for i, n in enumerate(V)}; info = {n: [np.load(c.cache / f"m4_{i}_{sd}.npz")["info"] for sd in cfg["seeds"]] for i, n in enumerate(V)}
    def late(a, b): Z = np.column_stack([lg(a), lg(b)]); return LogisticRegression(C=1e3).fit(Z[ca], y[ca]).predict_proba(Z)[:, 1]
    S["后期融合(文字+图片)"] = [late(a, b) for a, b in zip(S["只看文字"], S["只看图片"])]; S["文字与端到端再融合"] = [late(a, b) for a, b in zip(S["只看文字"], S["图文一起(端到端)"])]
    G = np.linspace(.05, .95, 91); mth = lambda p: float(G[np.argmax([f1_score(y[ca], p[ca] >= t, average="macro") for t in G])]); raf = lambda yy, p: float((p[yy == 1] > np.quantile(p[yy == 0], 1 - cfg["fpr"])).mean()); K = "召回@误伤10%"
    def ev(p, t): r = report(yt, p[te], t); return {"宏F1": r["宏F1"], "有害F1": r["正类F1"], "AP": r["AP"], K: raf(yt, p[te])}
    R = [{"模型": n, "种子": sd, **ev(p, mth(p)), **({"最佳轮": info[n][i][1], "碰到轮数上限": info[n][i][2]} if n in info else {})} for n, ps in S.items() for i, (sd, p) in enumerate(zip(cfg["seeds"], ps))]; R = c.csv("m4_all.csv", R); A = R.groupby("模型", sort=False)[["宏F1", "有害F1", "AP", K]].agg(["mean", "std"]); A.columns = [f"{a}_{'均值' if b == 'mean' else '标准差'}" for a, b in A.columns]; print(c.csv("m4_summary.csv", A.reset_index()).round(4).to_string())
    M = {n: np.mean(ps, 0) for n, ps in S.items()}; inv = np.unique(d.group.to_numpy()[te], return_inverse=True)[1]; ix = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]; rg = np.random.default_rng(0); J = [np.concatenate([ix[i] for i in rg.integers(0, len(ix), len(ix))]) for _ in range(cfg["bootstrap"])]; bt = []
    for a, b in (("图文一起(端到端)", "只看文字"), ("图文一起(去字图)", "只看文字"), ("图文一起(端到端)", "图文一起(去字图)"), ("后期融合(文字+图片)", "只看文字"), ("图文一起(端到端)", "后期融合(文字+图片)"), ("文字与端到端再融合", "只看文字")):
        pa, pb = M[a][te], M[b][te]; ta, tb = mth(M[a]), mth(M[b])
        for k, f in (("宏F1", lambda j, p, t: f1_score(yt[j], p[j] >= t, average="macro")), ("AP", lambda j, p, t: AP(yt[j], p[j])), (K, lambda j, p, t: raf(yt[j], p[j]))): al = np.arange(len(te)); z = [f(j, pa, ta) - f(j, pb, tb) for j in J]; lo, hi = np.quantile(z, .025), np.quantile(z, .975); s = R[R.模型 == a][k].to_numpy() - R[R.模型 == b][k].to_numpy(); bt.append({"方案": a, "对照": b, "指标": k, "差": f(al, pa, ta) - f(al, pb, tb), "95%下": lo, "95%上": hi, "更好的种子数": int((s > 0).sum()), "种子数": len(s), "结论": "可靠更好" if lo > 0 and (s > 0).all() else "可靠更差" if hi < 0 and (s < 0).all() else "分不出"})
    print(c.csv("m4_bootstrap.csv", bt).round(4).to_string()); finish(c, "m4 图文端到端", t0)


if __name__ == "__main__": ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/content_review/multimodal2.json"); main(ap.parse_args().config)
