# -*- coding: utf-8 -*-
"""图文数据读取与校验（未做多模态实验）。拿到授权数据后放到 data/multimodal/<名称>/，含 labels.csv(id,text,label,split) 与 images/。
检查：图片能否打开、图文标签是否一一对应、感知哈希近重复是否跨集。"""
import sys
from ct_lib import *


def dhash(p):
    from PIL import Image
    a = np.asarray(Image.open(p).convert("L").resize((9, 8)), int); return "".join("1" if x else "0" for x in (a[:, 1:] > a[:, :-1]).ravel())


def check(root):
    d = pd.read_csv(root / "labels.csv", dtype={"id": str}); need = {"id", "text", "label", "split"}
    if not need <= set(d.columns): raise ValueError(f"labels.csv 缺列 {need - set(d.columns)}")
    fs = {p.stem: p for p in (root / "images").iterdir()}; miss = [i for i in d.id if i not in fs]; h = {}
    for i in d.id:
        if i in fs:
            try: h[i] = dhash(fs[i])
            except Exception: miss.append(i)
    d["hash"] = d.id.map(h); g = d.dropna(subset=["hash"]).groupby("hash"); return {"条数": len(d), "重复id": int(d.id.duplicated().sum()), "图片缺失或损坏": len(miss), "多余图片": len(set(fs) - set(d.id)), "标签取值": sorted(map(str, d.label.unique())), "感知哈希相同却跨集的组": int((g.split.nunique() > 1).sum()), "感知哈希相同但标签冲突的组": int((g.label.nunique() > 1).sum())}


if __name__ == "__main__":
    R = ROOT / "data/multimodal"; ds = [p for p in R.iterdir() if p.is_dir()] if R.exists() else []
    if not ds: sys.exit("data/multimodal/ 下没有数据：图文实验未运行，见 docs/content_review/图文数据缺口.md")
    for p in ds: print(p.name, check(p))
