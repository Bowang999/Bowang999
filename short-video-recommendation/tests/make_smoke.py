# -*- coding: utf-8 -*-
"""生成与 KuaiRand 同字段的小样本，只用于贯通测试，不产生任何可引用的指标。"""
import json
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent.parent; D = R / "data" / "raw" / "smoke"; D.mkdir(parents=True, exist_ok=True); g = np.random.default_rng(0)
nu, nv, na = 60, 3000, 300; au = g.integers(0, na, nv); tag = g.integers(0, 20, nv); fav = g.integers(0, 20, (nu, 3)); up = g.integers(-200, 28, nv); t0 = pd.Timestamp("2022-04-08")
def log(days, n, rand):
    d = np.sort(g.integers(days[0], days[1] + 1, n)); u = g.integers(0, nu, n); v = (g.random(n) ** 2 * nv).astype(int); sec = g.integers(0, 86400, n); y = (g.random(n) < np.where((tag[v][:, None] == fav[u]).any(1), 0.75, 0.25)).astype(int); dt = t0 + pd.to_timedelta(d, "D")
    return pd.DataFrame({"user_id": u * 7, "video_id": v * 3, "date": dt.strftime("%Y%m%d").astype(int), "hourmin": sec // 3600 * 100, "time_ms": (dt.as_unit("ms").asi8 - 8 * 3600000 + sec * 1000), "is_click": y, "is_like": (g.random(n) < .02).astype(int), "is_follow": 0, "is_comment": 0, "is_forward": 0, "is_hate": 0, "long_view": y, "play_time_ms": y * 9000, "duration_ms": 20000, "profile_stay_time": 0, "comment_stay_time": 0, "is_profile_enter": 0, "is_rand": rand, "tab": g.integers(0, 3, n)}).sort_values("time_ms")
log((0, 13), 30000, 0).to_csv(D / "log_standard_4_08_to_4_21_smoke.csv", index=False); log((14, 30), 35000, 0).to_csv(D / "log_standard_4_22_to_5_08_smoke.csv", index=False); log((14, 30), 1500, 1).to_csv(D / "log_random_4_22_to_5_08_smoke.csv", index=False)
pd.DataFrame({"video_id": np.arange(nv) * 3, "author_id": au * 11, "video_type": np.where(g.random(nv) < .02, "AD", "NORMAL"), "upload_dt": (t0 + pd.to_timedelta(up, "D")).strftime("%Y-%m-%d"), "upload_type": "x", "visible_status": 1, "video_duration": g.integers(5000, 90000, nv).astype(float), "server_width": 720, "server_height": 1280, "music_id": 1, "music_type": 4.0, "tag": [f"{t},{t+20}" if t else "" for t in tag]}).to_csv(D / "video_features_basic_smoke.csv", index=False)
c = json.loads((R / "configs/main.json").read_text(encoding="utf-8")); c.update(run_id="smoke", suffix="smoke", bootstrap=50); c["tower"].update(epochs=1, batch=256); c["rank"]["lgb_rounds"] = 30; c["rank"]["din"].update(epochs=1, batch=1024)
(R / "configs/smoke.json").write_text(json.dumps(c, ensure_ascii=False, indent=2), encoding="utf-8")
