# -*- coding: utf-8 -*-
"""第 1 步：校验、分块读取 KuaiRand，转紧凑数组，并做数据审计。"""
import hashlib, sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pc
from common import Ctx, Step, parse

LOGCOL = ["user_id", "video_id", "date", "hourmin", "time_ms", "is_click", "is_like", "is_hate", "long_view",
          "play_time_ms", "duration_ms", "is_rand", "tab"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def find(ctx, name):
    for ext in ("", ".gz"):
        h = sorted(ctx.raw.rglob(name + ext))
        if h: return h[0]
    raise FileNotFoundError(f"缺少 {name}，请按 README 下载并解压到 data/raw/")


def read(path, cols, types=None):
    t = pc.read_csv(path, read_options=pc.ReadOptions(block_size=1 << 24),
                    convert_options=pc.ConvertOptions(include_columns=cols, column_types=types or {}))
    return t


def main(ctx):
    c, s = ctx.cfg, ctx.cfg["suffix"]
    files = {"std1": f"log_standard_4_08_to_4_21_{s}.csv", "std2": f"log_standard_4_22_to_5_08_{s}.csv",
             "rand": f"log_random_4_22_to_5_08_{s}.csv", "video": f"video_features_basic_{s}.csv"}
    paths = {k: find(ctx, v) for k, v in files.items()}
    man = [{"文件": p.name, "字节": p.stat().st_size, "md5": md5(p)} for p in paths.values()]
    ctx.csv("01_data_manifest.csv", man)
    # ---- 视频静态信息（发布时间、作者、标签、时长）；不读全周期统计文件，因为它跨越测试期 ----
    t = read(paths["video"], ["video_id", "author_id", "video_type", "upload_dt", "video_duration", "tag", "music_type"],
             {"tag": pa.string(), "upload_dt": pa.string(), "video_type": pa.string(), "video_duration": pa.float64(), "music_type": pa.float64()})
    vid = t["video_id"].to_numpy(); o = np.argsort(vid, kind="stable"); vid = vid[o]
    dup = int((vid[1:] == vid[:-1]).sum())
    keep = np.r_[True, vid[1:] != vid[:-1]]; o = o[keep]; vid = vid[keep]
    au = t["author_id"].fill_null(-1).to_numpy()[o]; aid, author = np.unique(au, return_inverse=True)
    ty = t["video_type"].dictionary_encode().combine_chunks(); names = ty.dictionary.to_pylist()
    ad = (ty.indices.fill_null(0).to_numpy()[o] == (names.index("AD") if "AD" in names else -9)).astype(np.int8)
    tg = t["tag"].fill_null("").dictionary_encode().combine_chunks(); td = tg.dictionary.to_pylist()
    first = np.array([int(x.split(",")[0]) + 1 if x and x.split(",")[0].strip().isdigit() else 0 for x in td])
    tag = first[tg.indices.to_numpy()[o]].astype(np.int32)
    ud = t["upload_dt"].fill_null("").dictionary_encode().combine_chunks()
    day0 = pd.Timestamp(c["day0"])
    rel = pd.to_datetime(pd.Series(ud.dictionary.to_pylist()), errors="coerce")
    rel = ((rel - day0).dt.days).fillna(-9999).to_numpy().astype(np.int32)
    upload = rel[ud.indices.to_numpy()[o]]
    dur = np.nan_to_num(t["video_duration"].fill_null(0).to_numpy()[o]).astype(np.float32)
    np.savez(ctx.cache / "video.npz", vid=vid, author=author.astype(np.int32), author_id=aid, tag=tag, ad=ad, upload=upload, dur=dur)
    del t
    # ---- 日志 ----
    parts, audit = [], []
    uids = None
    for k in ("std1", "std2", "rand"):
        t = read(paths[k], LOGCOL)
        d = {x: t[x].to_numpy() for x in LOGCOL}; del t
        day = ((pd.to_datetime(pd.Series(np.unique(d["date"])).astype(str)) - day0).dt.days).to_numpy()
        day = day[np.unique(d["date"], return_inverse=True)[1]].astype(np.int8)
        local = pd.to_datetime(d["time_ms"][:: max(1, len(day) // 200000)] + 8 * 3600 * 1000, unit="ms")
        tz_ok = float(np.mean(local.strftime("%Y%m%d").astype(int).to_numpy() == d["date"][:: max(1, len(day) // 200000)]))
        idx = np.searchsorted(vid, d["video_id"]); idx[idx >= len(vid)] = 0
        miss = vid[idx] != d["video_id"]
        audit.append({"日志": k, "行数": len(day), "用户数": len(np.unique(d["user_id"])), "视频数": len(np.unique(d["video_id"])),
                      "首日": int(d["date"].min()), "末日": int(d["date"].max()), "正反馈率": d["is_click"].mean(),
                      "点赞率": d["is_like"].mean(), "is_rand=1行数": int(d["is_rand"].sum()),
                      "视频特征缺失行": int(miss.sum()), "date与time_ms(UTC+8)一致比例": tz_ok,
                      "同用户同毫秒并列行": int(len(day) - len(np.unique(d["user_id"].astype(np.int64) * (1 << 41) + (d["time_ms"] - 1640995200000))))})
        parts.append({"uid": d["user_id"], "v": idx.astype(np.int32), "miss": miss, "day": day, "hour": (d["hourmin"] // 100).astype(np.int8),
                      "t": d["time_ms"], "y": d["is_click"].astype(np.int8), "like": d["is_like"].astype(np.int8),
                      "rand": d["is_rand"].astype(np.int8), "tab": d["tab"].astype(np.int8),
                      "src": np.full(len(day), {"std1": 0, "std2": 1, "rand": 2}[k], np.int8)})
        del d
    L = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}; del parts
    L = {k: x[~L["miss"]] for k, x in L.items() if k != "miss"} if L["miss"].any() else {k: x for k, x in L.items() if k != "miss"}
    uids, L["u"] = np.unique(L.pop("uid"), return_inverse=True); L["u"] = L["u"].astype(np.int32)
    o = np.lexsort((L["v"], L["t"])); L = {k: x[o] for k, x in L.items()}
    # 随机日志与标准日志是否重叠：同一用户、视频、毫秒
    std = L["src"] < 2
    key = L["u"].astype(np.int64) * len(vid) + L["v"]
    kt = pd.DataFrame({"k": key, "t": L["t"], "s": std})
    ov = len(kt[~kt.s][["k", "t"]].drop_duplicates().merge(kt[kt.s][["k", "t"]].drop_duplicates(), on=["k", "t"])); del kt
    dup_std = int(std.sum() - len(np.unique(key[std])))
    np.savez(ctx.cache / "log.npz", **L); np.save(ctx.cache / "uids.npy", uids)
    ctx.csv("01_log_audit.csv", audit)
    rows = []
    for name in ("train_days", "valid_days", "test_days"):
        a, b = c[name]; m = std & (L["day"] >= a) & (L["day"] <= b); r = (~std) & (L["day"] >= a) & (L["day"] <= b)
        rows.append({"切分": name, "日期": f"{(day0 + pd.Timedelta(days=a)).date()}~{(day0 + pd.Timedelta(days=b)).date()}",
                     "标准曝光": int(m.sum()), "正反馈率": float(L["y"][m].mean()) if m.any() else None, "用户": len(np.unique(L["u"][m])),
                     "视频": len(np.unique(L["v"][m])), "作者": len(np.unique(author[L["v"][m]])), "随机曝光": int(r.sum()),
                     "随机正反馈率": float(L["y"][r].mean()) if r.any() else None})
    ctx.csv("01_split.csv", rows)
    d = pd.DataFrame({"day": L["day"][std], "y": L["y"][std], "u": L["u"][std], "v": L["v"][std]}).groupby("day").agg(曝光=("y", "size"), 正反馈率=("y", "mean"), 用户=("u", "nunique"), 视频=("v", "nunique")).reset_index()
    d.insert(1, "日期", [(day0 + pd.Timedelta(days=int(x))).date().isoformat() for x in d.day]); ctx.csv("01_daily.csv", d)
    tb = pd.DataFrame({"tab": L["tab"], "y": L["y"], "std": std}).groupby(["std", "tab"]).y.agg(["size", "mean"]).reset_index(); ctx.csv("01_tab.csv", tb)
    vc = np.bincount(L["v"][std], minlength=len(vid)); vc = vc[vc > 0]
    fut = float((upload[L["v"][std]] > L["day"][std]).mean())
    ctx.save("01_audit.json", {"视频特征表行数": len(vid), "视频特征重复ID": dup, "作者数": len(aid), "标签为空的视频占比": float((tag == 0).mean()),
        "发布日缺失占比": float((upload < -9000).mean()), "发布日晚于曝光日的曝光占比": fut, "随机与标准日志重叠行": ov,
        "标准日志同用户同视频重复曝光行": dup_std, "标准日志同用户同视频重复曝光占比": dup_std / int(std.sum()),
        "只被曝光过1次的视频占比": float((vc == 1).mean()), "视频曝光次数中位数": float(np.median(vc)),
        "排除字段": {"video_features_statistic": "一个月内的平均统计，覆盖测试期", "user_features": "快照日期未知",
                 "visible_status": "“现在”的状态，事后信息", "play_time/like/hate/long_view(当条)": "曝光后才产生，只作标签或历史"}})
    print(pd.DataFrame(rows).to_string())


def load(ctx):
    z = np.load(ctx.cache / "log.npz"); L = {k: z[k] for k in z.files}
    z = np.load(ctx.cache / "video.npz"); V = {k: z[k] for k in z.files}
    std = L["src"] < 2
    S = {k: x[std] for k, x in L.items()}; R = {k: x[~std] for k, x in L.items()}
    return S, R, V, int(L["u"].max()) + 1


if __name__ == "__main__":
    ctx = Ctx(parse().config)
    with Step(ctx, "01 数据准备与审计"): main(ctx)
