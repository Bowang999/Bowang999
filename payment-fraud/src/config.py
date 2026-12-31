# -*- coding: utf-8 -*-
"""全局配置：数据、缓存、结果的位置，随机种子，早期三档决策的目标。

位置按下面的顺序决定，先找到的优先：
  1. 环境变量 FRAUD_DATA_DIR、FRAUD_CACHE_DIR、FRAUD_RESULTS_DIR
  2. configs/local.json（照 configs/local.example.json 写；只留在本机，不提交）
  3. 默认：本文件夹下的 data/ieee-fraud、cache、results
相对路径从本文件夹算起。
"""
from pathlib import Path
import json
import os
import random

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_f = ROOT / "configs" / "local.json"
_LOCAL = json.loads(_f.read_text(encoding="utf-8")) if _f.exists() else {}


def _place(env, key, default):
    v = os.environ.get(env) or _LOCAL.get(key) or default
    return (ROOT / Path(v).expanduser()).resolve()      # v 是绝对路径时，ROOT 自动失效


IEEE_DIR = _place("FRAUD_DATA_DIR", "data_dir", "data/ieee-fraud")
CACHE_ROOT = _place("FRAUD_CACHE_DIR", "cache_dir", "cache")
RESULTS = _place("FRAUD_RESULTS_DIR", "results_dir", "results")
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42

# 早期三档决策的目标：自动拦截精确率 >= 80%，拦截加送审覆盖 >= 80% 的欺诈
DECISION_TARGETS = {"fraud": {"auto_precision": 0.80, "pass_recall": 0.80}}


def find_csv(name):
    """在数据文件夹里找 train_transaction.csv 或 train_identity.csv，允许多套一层子文件夹。"""
    hit = next(IEEE_DIR.rglob(name), None) if IEEE_DIR.exists() else None
    if hit is None:
        raise FileNotFoundError(f"在 {IEEE_DIR} 里找不到 {name}。请按 README 的“数据”一节下载，或用 FRAUD_DATA_DIR 指定位置。")
    return hit


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
