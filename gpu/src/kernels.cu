// CUDA 核函数。X: [天][因子][股票] int16；R: [天][期限][股票] int16；perm: [打乱][股票] uint16
// 结果 IC: [天][期限×打乱][因子] float
#define MISS (-32768)
#define SCALE (1.f / 30000.f)

__device__ __forceinline__ float ic_from(float n, float sx, float sy, float sxx, float syy, float sxy) {
    float a = n * sxy - sx * sy, b = n * sxx - sx * sx, c = n * syy - sy * sy;
    return (n >= 50.f && b > 0.f && c > 0.f) ? a * rsqrtf(b) * rsqrtf(c) : nanf("");
}

// ---- 版本 A：一个线程算一个（因子，打乱）对，从头扫到尾 ----
extern "C" __global__ void ic_simple(const short* X, const short* R, const unsigned short* perm, float* IC,
                                     int days, int K, int H, int P, int N, int NP) {
    long id = (long)blockIdx.x * blockDim.x + threadIdx.x, total = (long)days * H * P * K;
    if (id >= total) return;
    int k = id % K; long u = id / K; int p = u % P; u /= P; int h = u % H, t = u / H;
    const short* x = X + ((long)t * K + k) * NP; const short* r = R + ((long)t * H + h) * NP; const unsigned short* q = perm + (long)p * NP;
    float n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    for (int i = 0; i < N; ++i) {
        int a = x[i], b = r[q[i]];
        if (a == MISS || b == MISS) continue;
        float u = a * SCALE, v = b * SCALE;
        n += 1.f; sx += u; sy += v; sxx += u * u; syy += v * v; sxy += u * v;
    }
    IC[id] = ic_from(n, sx, sy, sxx, syy, sxy);
}

// ---- 版本 B：当成矩阵乘法做分块。每个线程块负责 16 个因子 × 16 个打乱，
//      每次把 32 只股票的数据装进共享内存，256 个线程一起用，显存读取量降到 1/16 ----
#define TK 16
#define TP 16
#define TN 32
extern "C" __global__ void ic_tiled(const short* X, const short* R, const unsigned short* perm, float* IC,
                                    int days, int K, int H, int P, int N, int NP) {
    // 网格：x = 因子块，y = 期限×打乱块，z = 天
    __shared__ float sx_[TK][TN], sy_[TP][TN];
    const int pblocks = (P + TP - 1) / TP;
    const int kb = blockIdx.x * TK, pb = (blockIdx.y % pblocks) * TP, h = blockIdx.y / pblocks, t = blockIdx.z;
    const int lk = threadIdx.x % TK, lp = threadIdx.x / TK;             // 256 个线程 = 16 × 16
    const int k = kb + lk, p = pb + lp;
    const short* x0 = X + ((long)t * K) * NP; const short* r = R + ((long)t * H + h) * NP;
    const int row = threadIdx.x / TN, col = threadIdx.x % TN;           // 装载时：8 行 × 32 列
    float n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    const float BAD = 4.f;                                             // 合法值在 [-1,1]，4 表示缺失
    for (int b = 0; b < NP; b += TN) {
        for (int j = 0; j < 2; ++j) {
            int a = row + 8 * j, kk = kb + a, pp = pb + a;
            float u = BAD, v = BAD;
            if (kk < K) { int z = x0[(long)kk * NP + b + col]; if (z != MISS) u = z * SCALE; }
            if (pp < P) { int z = r[perm[(long)pp * NP + b + col]]; if (z != MISS) v = z * SCALE; }
            sx_[a][col] = u; sy_[a][col] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < TN; ++i) {
            float u = sx_[lk][i], v = sy_[lp][i];
            float m = (u < 2.f && v < 2.f) ? 1.f : 0.f;
            u *= m; v *= m;
            n += m; sx += u; sy += v; sxx = fmaf(u, u, sxx); syy = fmaf(v, v, syy); sxy = fmaf(u, v, sxy);
        }
        __syncthreads();
    }
    if (k < K && p < P) IC[(((long)t * H + h) * P + p) * K + k] = ic_from(n, sx, sy, sxx, syy, sxy);
}

// ---- 把每天的 IC 累加成 天数、和、平方和（双精度），省得把几十亿字节传回来 ----
extern "C" __global__ void accumulate(const float* IC, double* acc, int days, long M, int day0, int cut) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    double a[2][3] = {{0, 0, 0}, {0, 0, 0}};
    for (int t = 0; t < days; ++t) {
        float v = IC[(long)t * M + i];
        if (v == v) { double* q = a[day0 + t >= cut]; q[0] += 1; q[1] += v; q[2] += (double)v * v; }
    }
    for (int g = 0; g < 2; ++g) for (int c = 0; c < 3; ++c) acc[(g * M + i) * 3 + c] += a[g][c];
}

// ---- 版本 C：在 B 的基础上再加一层寄存器分块。每个线程同时算 4 个因子 × 4 个打乱，
//      一个线程块覆盖 100 个因子 × 20 个打乱：
//      · 读进寄存器的一个数给 4 个组合用，共享内存读取量再降到 1/4
//      · 缺失值处理成 0，六个累加量各自只要一条乘加指令 ----
#define GK 25                 // 线程排成 25 × 5，最后 3 个线程只帮忙装数据
#define GP 5
#define CK (GK * 4)
#define CP (GP * 4)
#define CT 128
extern "C" __global__ void ic_register(const short* X, const short* R, const unsigned short* perm, float* IC,
                                       int days, int K, int H, int P, int N, int NP) {
    const int kblocks = (K + CK - 1) / CK, pblocks = (P + CP - 1) / CP;
    const int kb = (blockIdx.x % kblocks) * CK, pb = (blockIdx.y % pblocks) * CP, h = blockIdx.y / pblocks, t = blockIdx.z;
    __shared__ float xs[CK][TN], ys[CP][TN];
    const int id = threadIdx.x, lk = (id % GK) * 4, lp = (id / GK) * 4; const bool work = id < GK * GP;
    const short* x0 = X + ((long)t * K) * NP; const short* r = R + ((long)t * H + h) * NP;
    const float BAD = 4.f;
    float n[4][4], sx[4][4], sy[4][4], sxx[4][4], syy[4][4], sxy[4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b) n[a][b] = sx[a][b] = sy[a][b] = sxx[a][b] = syy[a][b] = sxy[a][b] = 0.f;
    for (int c = 0; c < NP; c += TN) {
        for (int j = id; j < CK * TN; j += CT) {                       // 装载：128 个线程分摊
            int a = j / TN, i = j % TN, z = MISS;
            if (kb + a < K) z = x0[(long)(kb + a) * NP + c + i];
            xs[a][i] = z == MISS ? BAD : z * SCALE;
        }
        for (int j = id; j < CP * TN; j += CT) {
            int a = j / TN, i = j % TN, z = MISS;
            if (pb + a < P) z = r[perm[(long)(pb + a) * NP + c + i]];
            ys[a][i] = z == MISS ? BAD : z * SCALE;
        }
        __syncthreads();
        if (work) {
            #pragma unroll 4
            for (int i = 0; i < TN; ++i) {
                float x[4], mx[4], xx[4], y[4], my[4], yy[4];
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    float u = xs[lk + a][i], v = ys[lp + a][i];
                    mx[a] = u < 2.f ? 1.f : 0.f; x[a] = u < 2.f ? u : 0.f; xx[a] = x[a] * x[a];
                    my[a] = v < 2.f ? 1.f : 0.f; y[a] = v < 2.f ? v : 0.f; yy[a] = y[a] * y[a];
                }
                #pragma unroll
                for (int a = 0; a < 4; ++a)
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        n[a][b] = fmaf(mx[a], my[b], n[a][b]);
                        sx[a][b] = fmaf(x[a], my[b], sx[a][b]);
                        sy[a][b] = fmaf(mx[a], y[b], sy[a][b]);
                        sxx[a][b] = fmaf(xx[a], my[b], sxx[a][b]);
                        syy[a][b] = fmaf(mx[a], yy[b], syy[a][b]);
                        sxy[a][b] = fmaf(x[a], y[b], sxy[a][b]);
                    }
            }
        }
        __syncthreads();
    }
    if (work)
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                int k = kb + lk + a, p = pb + lp + b;
                if (k < K && p < P) IC[(((long)t * H + h) * P + p) * K + k] = ic_from(n[a][b], sx[a][b], sy[a][b], sxx[a][b], syy[a][b], sxy[a][b]);
            }
}
