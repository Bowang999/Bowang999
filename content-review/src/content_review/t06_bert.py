# -*- coding: utf-8 -*-
"""RoBERTa 鲁棒性 2×2（需要显卡，约 4×10 分钟）。用训练集内部按近重复簇切出的 拟合/验证/校准，
官方 dev 不参与训练和选轮；缓存干净与改写样本的逐条分数，弥补旧实验没存改写分数的缺口。
用法：python src/content_review/t06_bert.py --variant raw|norm|aug|both"""
import argparse, copy, time
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from ct_lib import *
from perturb import METHODS, build_homophone_table, normalize
from s01_text_baseline import fit_tfidf_lr
from t02_robust import augment, group_split


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", required=True, choices=["raw", "norm", "aug", "both"]); ap.add_argument("--model", default="hfl/chinese-roberta-wwm-ext"); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--limit", type=int, default=0, help="试跑用"); a = ap.parse_args(); c = Ctx(); out = c.cache / f"bert_{a.variant}{'_smoke' if a.limit else ''}.npz"
    if out.exists(): print("已有", out.name, "跳过"); return
    t0 = time.time(); torch.manual_seed(c.cfg["seed"]); dev = "cuda" if torch.cuda.is_available() else "cpu"; D = old_data(); g = np.load(c.cache / "clusters.npy"); tr = group_split(D, g, c.cfg); fit, va, ca = (tr[tr.part == p] for p in ("fit", "valid", "calib")); f = normalize if a.variant in ("norm", "both") else (lambda s: s); v, m = fit_tfidf_lr(fit.text, fit.label); cw = {t: float(m.coef_[0][j]) for t, j in v.vocabulary_.items() if len(t) == 1 and "一" <= t <= "鿿"}
    T = augment(fit, cw, build_homophone_table(fit.text.tolist()), c.cfg["aug_seeds"][0], METHODS) if a.variant in ("aug", "both") else fit[["text", "label"]]; T = T.sample(frac=1, random_state=0)
    if a.limit: T = T[:a.limit]; va = va[:200]; ca = ca[:200]
    tok = AutoTokenizer.from_pretrained(a.model); net = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).to(dev); X, Y = [f(t) for t in T.text], T.label.to_numpy(); bs = 32; opt = torch.optim.AdamW(net.parameters(), lr=2e-5, weight_decay=.01); n = (len(X) + bs - 1) // bs * a.epochs; sch = get_linear_schedule_with_warmup(opt, int(.06 * n), n); sc = torch.amp.GradScaler(dev, enabled=dev == "cuda"); enc = lambda x: tok(x, truncation=True, max_length=128, padding=True, return_tensors="pt").to(dev)
    @torch.no_grad()
    def pred(tx):
        net.eval(); o = []
        for i in range(0, len(tx), 128):
            with torch.autocast(dev, enabled=dev == "cuda"): z = net(**enc([f(t) for t in tx[i:i + 128]])).logits
            o.append(torch.softmax(z.float(), -1)[:, 1].cpu().numpy())
        return np.concatenate(o)
    best = None; rg = np.random.default_rng(0)
    for ep in range(a.epochs):
        net.train(); pm = rg.permutation(len(X))
        for s in range(0, len(X), bs):
            j = pm[s:s + bs]
            with torch.autocast(dev, enabled=dev == "cuda"): l = net(**enc([X[i] for i in j]), labels=torch.tensor(Y[j]).to(dev)).loss
            opt.zero_grad(); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); sc.step(opt); sc.update(); sch.step()
        r = report(va.label, pred(va.text.tolist()), .5); print(a.variant, "轮", ep + 1, "验证AP", round(r["AP"], 4), f"{time.time()-t0:.0f}s", flush=True)
        if best is None or r["AP"] > best[0]: best = (r["AP"], copy.deepcopy(net.state_dict()), ep + 1)
    net.load_state_dict(best[1]); adv = pd.read_csv(ROOT / "data/adv_test.csv", dtype={"text_orig": str, "text_adv": str}).fillna(""); adv = adv[:400] if a.limit else adv; te = D["test"]
    np.savez(out, valid=pred(va.text.tolist()), valid_y=va.label, calib=pred(ca.text.tolist()), calib_y=ca.label, dev=pred(D["dev"].text.tolist()), dev_y=D["dev"].label, test=pred(te.text.tolist()), test_y=te.label, adv_orig=pred(adv.text_orig.tolist()), adv_adv=pred(adv.text_adv.tolist()), best_epoch=best[2]); c.time(f"t06 {a.variant} {dev}", t0); print("已保存", out)


if __name__ == "__main__": main()
