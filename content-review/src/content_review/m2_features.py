# -*- coding: utf-8 -*-
"""图文第 2 步：冻结的中文 CLIP 提取图片向量（原图、去字图）和文字向量；微调 RoBERTa 作为强文本基线。"""
import copy, time
import torch
from ct_lib import *
from m1_prepare import CFG

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def clip_features(c, d):
    f = c.cache / "clip.npz"
    if f.exists(): return
    from PIL import Image
    from transformers import AutoTokenizer, ChineseCLIPModel
    m = ChineseCLIPModel.from_pretrained(c.cfg["clip"]).to(DEV).eval(); tk = AutoTokenizer.from_pretrained(c.cfg["clip"]); mu, sd = (torch.tensor(v, device=DEV).view(3, 1, 1) for v in ([.48145466, .4578275, .40821073], [.26862954, .26130258, .27577711])); O = {}
    def img(paths):
        o = []
        for s in range(0, len(paths), 128): x = torch.from_numpy(np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths[s:s + 128]])).to(DEV).permute(0, 3, 1, 2).float() / 255; o.append(m.visual_projection(m.vision_model(pixel_values=(x - mu) / sd)[1]).float().cpu().numpy())
        return np.concatenate(o)
    def txt(T):
        o = []
        for s in range(0, len(T), 256): e = tk(list(T[s:s + 256]), padding=True, truncation=True, max_length=c.cfg["bert_len"], return_tensors="pt").to(DEV); o.append(m.text_projection(m.text_model(input_ids=e["input_ids"], attention_mask=e["attention_mask"])[0][:, 0]).float().cpu().numpy())
        return np.concatenate(o)
    ok = d.ok.to_numpy(); ix = np.flatnonzero(ok); k = c.cache / "img224"
    for n, pre in (("img", "o"), ("img_masked", "m")): v = img([k / f"{pre}_{i}.jpg" for i in ix]); a = np.zeros((len(d), v.shape[1]), np.float32); a[ix] = v / np.linalg.norm(v, axis=1, keepdims=True); O[n] = a
    v = txt(d.text.tolist()); O["txt"] = v / np.linalg.norm(v, axis=1, keepdims=True); v = txt([""]); O["txt_empty"] = v / np.linalg.norm(v); np.savez(f, **O); print("CLIP 向量", {k: v.shape for k, v in O.items()}, DEV, flush=True)


def bert_text(c, d, seed):
    from sklearn.metrics import average_precision_score as ap
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    f = c.cache / f"bert_text_{seed}.npz"
    if f.exists(): return
    cfg = c.cfg; torch.manual_seed(seed); np.random.seed(seed); tk = AutoTokenizer.from_pretrained(cfg["bert"]); net = AutoModelForSequenceClassification.from_pretrained(cfg["bert"], num_labels=2).to(DEV); T = d.text.to_numpy(); y = d.label.to_numpy(); tr, va = (np.flatnonzero(d.part == p) for p in ("fit", "valid")); bs = 32; n = (len(tr) + bs - 1) // bs * cfg["bert_epochs"]; opt = torch.optim.AdamW(net.parameters(), lr=cfg["bert_lr"], weight_decay=.01); sch = get_linear_schedule_with_warmup(opt, int(.06 * n), n); sc = torch.amp.GradScaler(DEV, enabled=DEV == "cuda"); enc = lambda x: tk(list(x), truncation=True, max_length=cfg["bert_len"], padding=True, return_tensors="pt").to(DEV)
    @torch.no_grad()
    def pred(x):
        net.eval(); o = []
        for s in range(0, len(x), 256):
            with torch.autocast(DEV, enabled=DEV == "cuda"): z = net(**enc(x[s:s + 256])).logits
            o.append(torch.softmax(z.float(), -1)[:, 1].cpu().numpy())
        return np.concatenate(o)
    best = None; r = np.random.default_rng(seed); t = time.time()
    for ep in range(cfg["bert_epochs"]):
        net.train(); pm = r.permutation(tr)
        for s in range(0, len(pm), bs):
            j = pm[s:s + bs]
            with torch.autocast(DEV, enabled=DEV == "cuda"): l = net(**enc(T[j]), labels=torch.tensor(y[j]).to(DEV)).loss
            opt.zero_grad(); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); sc.step(opt); sc.update(); sch.step()
        a = ap(y[va], pred(T[va])); print(f"RoBERTa 种子{seed} 轮{ep+1} 验证AP {a:.4f} {time.time()-t:.0f}s", flush=True)
        if best is None or a > best[0]: best = (a, copy.deepcopy(net.state_dict()), ep + 1)
    net.load_state_dict(best[1]); np.savez(f, p=pred(T), empty=pred(np.array([""])), epoch=best[2], valid_ap=best[0])


if __name__ == "__main__":
    t0 = time.time(); c = Ctx(CFG); d = pd.read_csv(c.cache / "samples.csv", keep_default_na=False, na_values=[], dtype={"text": str}); d["ok"] = d.ok.astype(str) == "True"; clip_features(c, d); c.time(f"m2 CLIP {DEV}", t0)
    for s in c.cfg["seeds"]: t = time.time(); bert_text(c, d, s); c.time(f"m2 RoBERTa 种子{s} {DEV}", t)
