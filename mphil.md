# 剑桥大学 · 科学计算硕士（高性能计算方向）

**MPhil in Scientific Computing (HPC Stream), University of Cambridge** · 2026.10 –

一句话介绍：学习怎样把数学模型变成**算得准、算得快**的程序，重点是 C++、数值方法，以及多核 CPU、集群和 GPU 上的并行计算。

[← 本科阶段课程 Undergraduate Study](undergraduate.md)

---

## 笔试课程 Examined Modules

| 课程 | 主要内容 |
|---|---|
| **科学计算的数学方法**<br>Mathematical Methods for Scientific Computing | 向量与张量分析、多元微积分、矩阵（特征值、对角化、LU 分解）、偏微分方程、数值离散与误差分析 |
| **高性能并行计算**<br>Parallelisation for High Performance Computing | 并行硬件与并行方式、强扩展与弱扩展、MPI 点对点与集合通信、性能优化 |
| **可压缩流体的数值方法**<br>Numerical Methods for Compressible Fluid Dynamics | 双曲守恒律、有限体积法、稳定性与 CFL 条件、Godunov 方法、高分辨率格式、黎曼求解器 |

## 编程与计算课程 Programming & Computing

| 课程 | 主要内容 |
|---|---|
| **C++ 科学编程**<br>Scientific Programming in C++ | 指针与内存、面向对象、运算符重载、STL、模板 |
| **科研计算**<br>Research Computing | Linux、Shell 脚本、编译与 Makefile、版本控制 |
| **OpenMP**<br>*（后续修读）* | 共享内存多线程：并行区域、任务分配、同步、性能 |
| **GPU 编程**<br>Programming with GPUs / CUDA<br>*（后续修读）* | 用 CUDA 编写 GPU 并行程序 |
| **高级科研计算**<br>Advanced Research Computing<br>*（后续修读）* | 性能分析、调试、大型软件项目管理 |

## 课程项目 Written Assignments

两个课程项目，各写一篇 3,000–5,000 词的论文式报告，并提交源代码。**以下为意向题目，最终以课程分配为准。**

| 意向题目 | 要做什么 |
|---|---|
| **稠密与稀疏矩阵系统的线性代数计算性能**<br>Computational Performance for Linear Algebra of Dense and Sparse Matrix Systems | 实现稠密与稀疏线性方程组的计算，并分析性能 |
| **用 CUDA 加速流体计算**<br>Acceleration of CFD using CUDA | 分别在 CPU 和 GPU 上求解二维可压缩 Euler 方程（至少二阶精度），比较两者速度 |

## 研究项目 Research Project

独立完成的研究项目，提交两份各 7,500 词的报告。题目待定。

---

## 和量化研究的联系

- **线性代数与数值方法**：协方差估计、回归和组合优化，底层都是矩阵计算。
- **并行与 GPU 计算**：大规模因子计算、回测和模拟，瓶颈常常在速度。
- **误差与稳定性分析**：判断一个计算结果能不能信，而不只是跑出一个数。
