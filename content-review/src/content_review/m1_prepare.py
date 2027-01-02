# -*- coding: utf-8 -*-
"""图文第 1 步：核对图片与标签一一对应、感知哈希近重复、按重复组切分、检测图上文字并涂掉。
数据：ToxiCN_MM 2.0 标签（作者 GitHub）+ 作者邮件提供的 meme.zip。禁止再分发，只在本机处理。
不使用标签文件里 GPT-4V 生成的 meme_discription / text_discription：那是带解释的描述，会泄漏答案。"""
import hashlib, json, os, time
from concurrent.futures import ProcessPoolExecutor
from ct_lib import *

CFG = "configs/content_review/multimodal.json"; D = ROOT / "data/multimodal/ToxiCN_MM"


def index_images():
    fs = [p for p in D.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif") and "__MACOSX" not in p.parts]; m = {}
    for p in fs: m.setdefault(p.name, []).append(p)
    return m, fs


def boxes(e, x):
    """只做文字检测，不识别。兼容 rapidocr 1.2 / 1.4 两种属性名。"""
    f = getattr(e, "text_det", None) or getattr(e, "text_detector"); b = f(x[:, :, ::-1].copy())[0]; return [] if b is None else [np.asarray(q, np.float32).reshape(-1, 2) for q in b]


def hanzi(e, x):
    r = e(x[:, :, ::-1].copy())[0] or []; return sum("一" <= ch <= "鿿" for q in r for ch in str(q[1]) if float(q[2]) >= .5)


_E = None
def work(a):
    """读图→记录尺寸与感知哈希→检测文字框→涂掉→原图和去字图各存一份 224 小图。"""
    global _E
    i, p, out = a; import cv2; from PIL import Image
    try: im = Image.open(p); im.seek(0) if getattr(im, "is_animated", False) else None; im = im.convert("RGB"); w, h = im.size
    except Exception as e: return {"i": i, "ok": False, "err": type(e).__name__}
    g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), int); bits = (g[:, 1:] > g[:, :-1]).ravel(); hs = int("".join("1" if b else "0" for b in bits), 2)
    s = min(1.0, 640 / max(w, h)); x = np.asarray(im.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR))
    if _E is None:
        cv2.setNumThreads(1); import onnxruntime as ort; C0 = ort.InferenceSession
        class One(C0):   # 每个进程只用 1 个线程，否则多进程互相抢 CPU
            def __init__(self, path, sess_options=None, **k): o = sess_options or ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; super().__init__(path, sess_options=o, **k)
        ort.InferenceSession = One; from rapidocr_onnxruntime import RapidOCR; _E = RapidOCR()
    b = boxes(_E, x)
    mk = np.zeros(x.shape[:2], np.uint8)
    for q in b: cv2.fillPoly(mk, [q.round().astype(np.int32)], 255)
    y = x
    if b:   # 按字高向外扩一圈，再用周围像素的中位色填平（修补算法会留下字影，不用）
        hh = float(np.median([min(np.linalg.norm(q[0] - q[-1]), np.linalg.norm(q[0] - q[1])) for q in b])); k = int(max(5, .4 * hh)) | 1; mk = cv2.dilate(mk, np.ones((k, k), np.uint8)); y = x.copy(); n, lab = cv2.connectedComponents(mk)
        for j in range(1, n): t = lab == j; ring = (cv2.dilate(t.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (mk == 0); y[t] = np.median(x[ring], 0) if ring.any() else x.mean((0, 1))
    chk = i % 20 == 0; n0 = hanzi(_E, x) if chk else -1; n1 = hanzi(_E, y) if chk else -1   # 抽 5%，看涂抹前后还能认出几个汉字
    im.resize((224, 224), Image.BICUBIC).save(f"{out}/o_{i}.jpg", quality=95); Image.fromarray(y).resize((224, 224), Image.BICUBIC).save(f"{out}/m_{i}.jpg", quality=95)
    return {"i": i, "ok": True, "w": w, "h": h, "hash": hs, "boxes": len(b), "text_area": float((mk > 0).mean()), "checked": chk, "zi0": n0, "zi1": n1}


def image_groups(h, ok, thr):
    """汉明距离 ≤ thr 连边。纯色图的哈希为 0，不参与，避免误连。"""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    ix = np.flatnonzero(ok); B = np.array([[(v >> k) & 1 for k in range(64)] for v in h[ix]], np.float32); s = B.sum(1); good = (s >= 6) & (s <= 58); r, c = [], []
    for a in range(0, len(ix), 2000): Q = B[a:a + 2000]; dist = Q.sum(1)[:, None] + s[None] - 2 * Q @ B.T; i, j = np.nonzero(dist <= thr); i = i + a; m = (i < j) & good[i] & good[j]; r.append(ix[i[m]]); c.append(ix[j[m]])
    r, c = np.concatenate(r), np.concatenate(c); return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(h),) * 2)


def main():
    from scipy.sparse.csgraph import connected_components
    import scipy.sparse as sp
    t0 = time.time(); c = Ctx(CFG); cfg = c.cfg; L = []
    for s in ("train", "test"):
        for r in json.loads((D / f"labels/{s}_data_discription_2.0.json").read_text(encoding="utf-8")): L.append({"split0": s, "path": r["path"], "text": r["text"], "label": r["label"], "type": r["type"], "text_modal": r["text_modal"], "image_modal": r["image_modal"]})
    d = pd.DataFrame(L); M, fs = index_images(); dup = {k: v for k, v in M.items() if len(v) > 1}; d["file"] = [str(M[p][0]) if p in M else "" for p in d.path]; print(f"标签 {len(d)} 图片 {len(fs)} 对不上 {int((d.file == '').sum())}", flush=True)
    if (d.file == "").mean() > .05: raise SystemExit("超过 5% 的标签找不到图片，请先检查解压目录")
    out = c.cache / "img224"; out.mkdir(exist_ok=True); f = c.cache / "images.csv"
    if not f.exists():
        pf = c.cache / "images_partial.jsonl"; R = [json.loads(l) for l in pf.open(encoding="utf-8")] if pf.exists() else []; done = {r["i"] for r in R}; n = max(1, min(14, (os.cpu_count() or 4) // 2)); jobs = [(i, p, str(out)) for i, p in enumerate(d.file) if p and i not in done]; w = pf.open("a", encoding="utf-8"); print(f"  已完成 {len(done)}，剩 {len(jobs)}，{n} 个进程", flush=True)
        with ProcessPoolExecutor(n) as ex:
            for k, r in enumerate(ex.map(work, jobs, chunksize=16)):
                R.append(r); w.write(json.dumps(r) + "\n"); k % 1000 or print(f"  图片 {k}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
        w.close(); pd.DataFrame(R).to_csv(f, index=False)
    I = pd.read_csv(f, dtype={"hash": str}).set_index("i").reindex(range(len(d))); d["ok"] = I.ok.fillna(False).astype(bool); h = np.array([int(float(x)) if isinstance(x, str) and "e" in x.lower() else int(x.split(".")[0]) if isinstance(x, str) else 0 for x in I.hash], dtype=object)
    for k in ("w", "h", "boxes", "text_area"): d[k] = I[k]
    G1 = image_groups(h, d.ok.to_numpy(), cfg["image_dup_hamming"]); ct = clusters(d.text, cfg["text_dup_jaccard"]); a = pd.Series(range(len(d))).groupby(ct).agg(list); r, q = [], []
    for v in a: r += v[:-1]; q += v[1:]
    A = G1 + sp.csr_matrix((np.ones(len(r)), (r, q)), shape=G1.shape); d["group"] = connected_components(A, directed=False)[1]; gi = connected_components(G1, directed=False)[1]; d["img_group"] = gi
    te = set(d.group[d.split0 == "test"]); tr = d[d.split0 == "train"]; g = np.random.default_rng(cfg["seed"]); u = g.permutation(tr.group.unique()); s = cfg["split"]; x, y = int(len(u) * s["fit"]), int(len(u) * (s["fit"] + s["valid"])); part = {**dict.fromkeys(u[:x], "fit"), **dict.fromkeys(u[x:y], "valid"), **dict.fromkeys(u[y:], "calib")}
    d["part"] = np.where(d.split0 == "test", "test", d.group.map(part)); d["dup_with_train"] = (d.split0 == "test") & d.group.isin(set(tr.group)); d.loc[~d.ok, "part"] = "坏图"; d.drop(columns=["file"]).to_csv(c.cache / "samples.csv", index=False, encoding="utf-8-sig")
    e = d[d.ok]; ig = e.groupby("img_group"); z = [p for p in (D / "raw").glob("*.zip")]
    c.csv("01_split.csv", [{"部分": p, "条数": int((d.part == p).sum()), "重复组": d.group[d.part == p].nunique(), "有害率": d.label[d.part == p].mean(), **{f"有害_{n}": int(((d.part == p) & (d.label == 1) & (d.text_modal == a) & (d.image_modal == b)).sum()) for n, a, b in (("需图文结合", 0, 0), ("仅文字有害", 1, 0), ("仅图片有害", 0, 1), ("图文都有害", 1, 1))}} for p in ("fit", "valid", "calib", "test")])
    ck = I[I.checked == True]; c.save("01_audit.json", {"标签条数": len(d), "图片文件数": len(fs), "标签找不到图片": int((d.path.map(lambda p: p not in M)).sum()), "同名多份图片": len(dup), "没有标签的图片": len(set(M) - set(d.path)), "损坏图片": int((~d.ok).sum()), "近重复图片组(≥2张)": int((ig.size() > 1).sum()), "近重复图片跨官方训练/测试的组": int((ig.split0.nunique() > 1).sum()), "近重复图片但标签冲突的组": int((ig.label.nunique() > 1).sum()), "测试集与训练集图或文近重复条数": int(d.dup_with_train.sum()),
        "检测到图上文字的比例": float((e.boxes > 0).mean()), "文字占图面积中位": float(e.text_area.median()), "涂抹后抽查": {"张数": len(ck), "涂抹前认出汉字": int(ck.zi0.sum()), "涂抹后认出汉字": int(ck.zi1.sum()), "涂抹后仍能认出汉字的张数": int((ck.zi1 > 0).sum())}, "压缩包sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in z}, "标签文件sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (D / "labels").glob("*.json")}})
    c.time("m1 准备", t0); print((c.res / "01_audit.json").read_text(encoding="utf-8"))


if __name__ == "__main__": main()
