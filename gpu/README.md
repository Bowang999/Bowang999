# GPU 加速的因子打乱检验（C++ / CUDA）

[查看结果网页 →](https://bowang999.github.io/Bowang999/gpu/)

把每只股票的收益随机换给别的股票，重算 100 个 A 股因子 14 年的每日 RankIC，重复 1,000 次，判断真实因子是否强过运气。共 4.15 万亿次配对计算。

| 版本 | 速度（十亿对/秒） | 整个任务 |
|---|---|---|
| C++ 单线程直接写 | 0.60 | 约 1.9 小时（推算） |
| C++ AVX2 + 缓存分块，单线程 | 6.35 | 约 10.9 分钟（推算） |
| 再加 OpenMP | 37 | 112 秒 |
| CUDA 直接写 | 91 | 约 45 秒（推算） |
| CUDA 共享内存分块 | 182 | 22.7 秒 |
| CUDA 寄存器分块 | 314 | 13.2 秒 |

i9-14900HX，RTX 5060 笔记本版 8 GB。显卡取多次运行里较慢的一次，CPU 取最快的一次；显卡时间包含数据传输。

## 代码

- `src/kernels.cu`：三个 CUDA 核函数（直接写、共享内存分块、寄存器分块）和显存内累加
- `src/common.h`：分层打乱、CPU 单线程版、AVX2 + OpenMP 版、64 位整数参考版
- `src/cuda_api.h`：动态加载显卡驱动里的 CUDA Driver API
- `src/main.cpp`：核对、计时、全量运行；双数据流分批传输
- `src/numpy_bench.py`：NumPy 对照
- `build.sh`：Linux 上交叉编译 Windows 程序（NVRTC 生成 PTX，MinGW-w64 编译主程序）

```
gpu_ic check           # 和整数精确结果核对
gpu_ic bench           # 各版本计时
gpu_ic full 1000       # 1,000 次打乱，显卡
gpu_ic full 1000 cpu   # 同上，CPU
```

因子和收益数据受授权限制，不在仓库里。程序读取 `meta.json`（T、N、cut）、`f000.i16`—`f099.i16`、`label1.i16`、`label5.i16`，均为“天 × 股票”的 int16 排名分数，−32768 表示缺失。
