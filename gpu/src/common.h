// 公共部分：数据、随机打乱、CPU 三个版本、统计量
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <immintrin.h>
#include <omp.h>

constexpr int16_t MISS = -32768;
constexpr float SCALE = 1.f / 30000.f;
constexpr int NPAD = 32;                       // 股票数补齐到 32 的倍数
using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Data {
    int T = 0, N = 0, NP = 0, K = 0, H = 0, cut = 0;
    int16_t* X = nullptr;                      // [天][因子][股票]，放在锁页内存里，方便传给显卡
    int16_t* R = nullptr;                      // [天][期限][股票]
};
// 每个（时间段，期限×打乱，因子）累加三个数：有效天数、IC 之和、IC 平方和
struct Acc { double n = 0, s = 0, ss = 0; };

// 分层打乱：股票已按上市先后排好，只在相邻 BLOCK 只之间互换，避免老股票总配到没上市的股票
struct Rng { uint64_t s; uint64_t next() { s += 0x9E3779B97F4A7C15ull; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); } };
inline std::vector<uint16_t> make_perms(int P, int N, int NP, int block, uint64_t seed) {
    std::vector<uint16_t> a((size_t)P * NP);
    #pragma omp parallel for
    for (int p = 0; p < P; ++p) {
        uint16_t* q = &a[(size_t)p * NP];
        for (int i = 0; i < NP; ++i) q[i] = (uint16_t)i;
        if (p == 0) continue;                  // 第 0 个不打乱，就是真实因子
        Rng g{seed * 1000003ull + p};
        for (int b = 0; b < N; b += block) {
            int m = std::min(block, N - b);
            for (int i = m - 1; i > 0; --i) std::swap(q[b + i], q[b + (int)(g.next() % (uint64_t)(i + 1))]);
        }
    }
    return a;
}
template <class F> inline F ic_from(F n, F sx, F sy, F sxx, F syy, F sxy) {
    F a = n * sxy - sx * sy, b = n * sxx - sx * sx, c = n * syy - sy * sy;
    return (n >= F(50) && b > 0 && c > 0) ? a / std::sqrt(b * c) : F(NAN);
}
inline void add(Acc& a, double v) { if (v == v) { a.n += 1; a.s += v; a.ss += v * v; } }

// ---- 版本 1：最直接的单线程写法 -------------------------------------------------
inline void cpu_naive(const Data& d, const std::vector<uint16_t>& pm, int P, int t0, int t1, std::vector<Acc>& out) {
    for (int t = t0; t < t1; ++t) for (int h = 0; h < d.H; ++h) for (int p = 0; p < P; ++p) for (int k = 0; k < d.K; ++k) {
        const int16_t *x = &d.X[((size_t)t * d.K + k) * d.NP], *r = &d.R[((size_t)t * d.H + h) * d.NP];
        const uint16_t* q = &pm[(size_t)p * d.NP];
        float n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
        for (int i = 0; i < d.N; ++i) {
            int16_t a = x[i], b = r[q[i]];
            if (a == MISS || b == MISS) continue;
            float u = a * SCALE, v = b * SCALE;
            n += 1; sx += u; sy += v; sxx += u * u; syy += v * v; sxy += u * v;
        }
        add(out[(((size_t)(t >= d.cut) * d.H + h) * P + p) * d.K + k], ic_from(n, sx, sy, sxx, syy, sxy));
    }
}
// ---- 版本 2 / 3：先把打乱后的收益取好，AVX2 每次 8 只股票，按缓存分块；版本 3 再加 OpenMP ------
inline float hsum(__m256 v) { __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); a = _mm_add_ps(a, _mm_movehl_ps(a, a)); return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a))); }
struct Work { std::vector<float> x, mx, y, my, c; };
inline void day_avx2(const Data& d, const std::vector<uint16_t>& pm, int P, int t, Work& w, float* ic) {
    const int NP = d.NP, K = d.K, PB = 16, NB = 1024;    // 16 个打乱 × 1024 只股票为一块
    w.x.resize((size_t)K * NP); w.mx.resize((size_t)K * NP); w.y.resize((size_t)PB * NP); w.my.resize((size_t)PB * NP); w.c.resize((size_t)PB * K * 6);
    const int16_t* X = &d.X[(size_t)t * K * NP];
    for (size_t i = 0; i < (size_t)K * NP; ++i) { bool m = X[i] != MISS; w.mx[i] = m; w.x[i] = m ? X[i] * SCALE : 0.f; }
    for (int h = 0; h < d.H; ++h) {
        float ry[8192], rm[8192]; const int16_t* r = &d.R[((size_t)t * d.H + h) * NP];
        for (int i = 0; i < NP; ++i) { bool m = r[i] != MISS; rm[i] = m; ry[i] = m ? r[i] * SCALE : 0.f; }
        for (int p0 = 0; p0 < P; p0 += PB) {
            int pn = std::min(PB, P - p0);
            for (int j = 0; j < pn; ++j) { const uint16_t* q = &pm[(size_t)(p0 + j) * NP]; float *y = &w.y[(size_t)j * NP], *m = &w.my[(size_t)j * NP]; for (int i = 0; i < NP; ++i) { y[i] = ry[q[i]]; m[i] = rm[q[i]]; } }
            std::fill(w.c.begin(), w.c.end(), 0.f);
            for (int b = 0; b < NP; b += NB) {
                int e = std::min(b + NB, NP);
                for (int k = 0; k < K; ++k) {
                    const float *x = &w.x[(size_t)k * NP], *mx = &w.mx[(size_t)k * NP];
                    for (int j = 0; j < pn; ++j) {
                        const float *y = &w.y[(size_t)j * NP], *my = &w.my[(size_t)j * NP];
                        __m256 n = _mm256_setzero_ps(), sx = n, sy = n, sxx = n, syy = n, sxy = n, n2 = n, sx2 = n, sy2 = n, sxx2 = n, syy2 = n, sxy2 = n;
                        for (int i = b; i < e; i += 16) {
                            __m256 u = _mm256_loadu_ps(x + i), a = _mm256_loadu_ps(mx + i), v = _mm256_loadu_ps(y + i), c = _mm256_loadu_ps(my + i);
                            __m256 uc = _mm256_mul_ps(u, c), va = _mm256_mul_ps(v, a);
                            n = _mm256_fmadd_ps(a, c, n); sx = _mm256_add_ps(sx, uc); sy = _mm256_add_ps(sy, va); sxx = _mm256_fmadd_ps(uc, u, sxx); syy = _mm256_fmadd_ps(va, v, syy); sxy = _mm256_fmadd_ps(u, v, sxy);
                            u = _mm256_loadu_ps(x + i + 8); a = _mm256_loadu_ps(mx + i + 8); v = _mm256_loadu_ps(y + i + 8); c = _mm256_loadu_ps(my + i + 8); uc = _mm256_mul_ps(u, c); va = _mm256_mul_ps(v, a);
                            n2 = _mm256_fmadd_ps(a, c, n2); sx2 = _mm256_add_ps(sx2, uc); sy2 = _mm256_add_ps(sy2, va); sxx2 = _mm256_fmadd_ps(uc, u, sxx2); syy2 = _mm256_fmadd_ps(va, v, syy2); sxy2 = _mm256_fmadd_ps(u, v, sxy2);
                        }
                        float* c = &w.c[((size_t)j * K + k) * 6];
                        c[0] += hsum(_mm256_add_ps(n, n2)); c[1] += hsum(_mm256_add_ps(sx, sx2)); c[2] += hsum(_mm256_add_ps(sy, sy2)); c[3] += hsum(_mm256_add_ps(sxx, sxx2)); c[4] += hsum(_mm256_add_ps(syy, syy2)); c[5] += hsum(_mm256_add_ps(sxy, sxy2));
                    }
                }
            }
            for (int j = 0; j < pn; ++j) for (int k = 0; k < K; ++k) { const float* c = &w.c[((size_t)j * K + k) * 6]; ic[((size_t)h * P + p0 + j) * K + k] = ic_from(c[0], c[1], c[2], c[3], c[4], c[5]); }
        }
    }
}
inline void cpu_avx2(const Data& d, const std::vector<uint16_t>& pm, int P, int t0, int t1, int threads, std::vector<Acc>& out) {
    const size_t M = (size_t)d.H * P * d.K;
    #pragma omp parallel num_threads(threads)
    {
        Work w; std::vector<float> ic(M); std::vector<Acc> loc(2 * M);
        #pragma omp for schedule(dynamic, 1)
        for (int t = t0; t < t1; ++t) { day_avx2(d, pm, P, t, w, ic.data()); Acc* a = &loc[(t >= d.cut) * M]; for (size_t i = 0; i < M; ++i) add(a[i], ic[i]); }
        #pragma omp critical
        for (size_t i = 0; i < 2 * M; ++i) { out[i].n += loc[i].n; out[i].s += loc[i].s; out[i].ss += loc[i].ss; }
    }
}
// 双精度参考答案，只用来核对
inline void reference(const Data& d, const std::vector<uint16_t>& pm, int P, int t0, int t1, std::vector<double>& ic) {
    #pragma omp parallel for collapse(2) schedule(dynamic, 8)
    for (int t = t0; t < t1; ++t) for (int p = 0; p < P; ++p) for (int h = 0; h < d.H; ++h) for (int k = 0; k < d.K; ++k) {
        const int16_t *x = &d.X[((size_t)t * d.K + k) * d.NP], *r = &d.R[((size_t)t * d.H + h) * d.NP]; const uint16_t* q = &pm[(size_t)p * d.NP];
        int64_t n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;    // 整数累加，没有舍入误差
        for (int i = 0; i < d.N; ++i) { int64_t a = x[i], b = r[q[i]]; if (a == MISS || b == MISS) continue; ++n; sx += a; sy += b; sxx += a * a; syy += b * b; sxy += a * b; }
        double A = (double)n * sxy - (double)sx * sy, B = (double)n * sxx - (double)sx * sx, C = (double)n * syy - (double)sy * sy;
        ic[(((size_t)(t - t0) * d.H + h) * P + p) * d.K + k] = n >= 50 && B > 0 && C > 0 ? A / std::sqrt(B * C) : NAN;
    }
}
