// GPU 因子检验：把股票身份打乱上千次，每次重算 100 个因子 3500 多天的 RankIC。
// 用法： gpu_ic check | bench | full <打乱次数> [cpu]
#include "common.h"
#include "cuda_api.h"
#include "kernels_ptx.h"
#include <cstring>
#include <fstream>
#include <sstream>
#include <iostream>
static std::string DIR, ODIR;
static Cuda cu; static bool gpu_ok = false;

static std::vector<char> slurp(const std::string& f) { std::ifstream s(f, std::ios::binary); if (!s) throw std::runtime_error("打不开 " + f); s.seekg(0, std::ios::end); std::vector<char> b((size_t)s.tellg()); s.seekg(0); s.read(b.data(), b.size()); return b; }
static int jint(const std::string& j, const std::string& k) { size_t p = j.find("\"" + k + "\""); return std::stoi(j.substr(j.find(':', p) + 1)); }
static Data load() {
    Data d; auto m = slurp(DIR + "meta.json"); std::string j(m.begin(), m.end()); d.T = jint(j, "T"); d.N = jint(j, "N"); d.cut = jint(j, "cut"); d.K = 100; d.H = 2; d.NP = (d.N + NPAD - 1) / NPAD * NPAD;
    size_t nx = (size_t)d.T * d.K * d.NP * 2, nr = (size_t)d.T * d.H * d.NP * 2;
    if (gpu_ok) { cu.ck(cu.MemAllocHost((void**)&d.X, nx), "锁页内存"); cu.ck(cu.MemAllocHost((void**)&d.R, nr), "锁页内存"); } else { d.X = (int16_t*)malloc(nx); d.R = (int16_t*)malloc(nr); }
    #pragma omp parallel for num_threads(8) schedule(dynamic, 1)
    for (int k = 0; k < d.K + d.H; ++k) {
        char f[32]; if (k < d.K) snprintf(f, 32, "f%03d.i16", k); else snprintf(f, 32, "label%d.i16", k == d.K ? 1 : 5);
        std::vector<char> b; try { b = slurp(DIR + f); } catch (std::exception& e) { fprintf(stderr, "%s\n", e.what()); exit(1); }
        if (b.size() != (size_t)d.T * d.N * 2) { fprintf(stderr, "%s 大小不对\n", f); exit(1); }
        const int16_t* s = (const int16_t*)b.data();
        for (int t = 0; t < d.T; ++t) { int16_t* q = k < d.K ? d.X + ((size_t)t * d.K + k) * d.NP : d.R + ((size_t)t * d.H + k - d.K) * d.NP; memcpy(q, s + (size_t)t * d.N, d.N * 2); for (int i = d.N; i < d.NP; ++i) q[i] = MISS; }
    }
    return d;
}
struct Timing { double total = 0, copy = 0, kernel = 0, acc = 0; };
// profile=true 时每一步都等显卡做完，用来拆时间；false 时两路交替，一路传数据、一路计算
static Timing gpu_run(const Data& d, const std::vector<uint16_t>& pm, int P, int t0, int t1, int ver, bool profile, int batch, std::vector<Acc>& out, std::vector<float>* keep = nullptr) {
    const long long M = (long long)d.H * P * d.K; const size_t bx = (size_t)d.K * d.NP * 2, br = (size_t)d.H * d.NP * 2; auto T0 = Clock::now(); Timing tm;
    struct Slot { CUdeviceptr X, R, IC, A; CUstream s; } S[2]; CUdeviceptr PM = cu.alloc((size_t)P * d.NP * 2); cu.ck(cu.MemcpyHtoD(PM, pm.data(), (size_t)P * d.NP * 2), "perm");
    for (auto& s : S) { s.X = cu.alloc(bx * batch); s.R = cu.alloc(br * batch); s.IC = cu.alloc((size_t)M * batch * 4); s.A = cu.alloc((size_t)M * 6 * 8); cu.ck(cu.MemsetD8(s.A, 0, (size_t)M * 48), "清零"); cu.ck(cu.StreamCreate(&s.s, 0), "stream"); }
    int b = 0;
    for (int t = t0; t < t1; t += batch, ++b) {
        Slot& s = S[b & 1]; int n = std::min(batch, t1 - t), K = d.K, H = d.H, N = d.N, NP = d.NP, cut = d.cut; auto c = Clock::now();
        cu.ck(cu.MemcpyHtoDAsync(s.X, d.X + (size_t)t * d.K * d.NP, bx * n, s.s), "copy"); cu.ck(cu.MemcpyHtoDAsync(s.R, d.R + (size_t)t * d.H * d.NP, br * n, s.s), "copy");
        if (profile) { cu.StreamSynchronize(s.s); tm.copy += since(c); c = Clock::now(); }
        void* a[] = {&s.X, &s.R, &PM, &s.IC, &n, &K, &H, &P, &N, &NP};
        if (ver == 2) cu.ck(cu.LaunchKernel(cu.reg, (K + 99) / 100, H * ((P + 19) / 20), n, 128, 1, 1, 0, s.s, a, nullptr), "ic_register");
        else if (ver == 1) cu.ck(cu.LaunchKernel(cu.tiled, (K + 15) / 16, H * ((P + 15) / 16), n, 256, 1, 1, 0, s.s, a, nullptr), "ic_tiled");
        else cu.ck(cu.LaunchKernel(cu.simple, (unsigned)((M * n + 255) / 256), 1, 1, 256, 1, 1, 0, s.s, a, nullptr), "ic_simple");
        if (profile || keep) { cu.ck(cu.StreamSynchronize(s.s), "核函数运行"); tm.kernel += since(c); c = Clock::now(); }
        if (keep) cu.ck(cu.MemcpyDtoH(keep->data() + (size_t)(t - t0) * M, s.IC, (size_t)M * n * 4), "取回");
        void* q[] = {&s.IC, &s.A, &n, (void*)&M, &t, &cut};
        cu.ck(cu.LaunchKernel(cu.accum, (unsigned)((M + 255) / 256), 1, 1, 256, 1, 1, 0, s.s, q, nullptr), "accumulate");
        if (profile) { cu.StreamSynchronize(s.s); tm.acc += since(c); }
    }
    cu.ck(cu.CtxSynchronize(), "等待");
    std::vector<double> h((size_t)M * 6);
    for (auto& s : S) { cu.ck(cu.MemcpyDtoH(h.data(), s.A, h.size() * 8), "取回"); for (size_t i = 0; i < out.size(); ++i) { out[i].n += h[i * 3]; out[i].s += h[i * 3 + 1]; out[i].ss += h[i * 3 + 2]; } }
    tm.total = since(T0); for (auto& s : S) { cu.MemFree(s.X); cu.MemFree(s.R); cu.MemFree(s.IC); cu.MemFree(s.A); } cu.MemFree(PM); return tm;
}
static std::vector<Acc> blank(const Data& d, int P) { return std::vector<Acc>((size_t)2 * d.H * P * d.K); }
static double pairs(const Data& d, int P, int days) { return (double)d.K * d.H * P * days * d.N; }
static int batch_for(int P) { return std::max(2, std::min(32, 32000 / P)); }

static void check(const Data& d) {
    const int P = 40, t0 = 1700, days = 12; auto pm = make_perms(P, d.N, d.NP, 512, 7); size_t M = (size_t)d.H * P * d.K; std::vector<double> ref(M * days); reference(d, pm, P, t0, t0 + days, ref);
    std::ofstream f(ODIR + "check.txt"); auto cmp = [&](const char* nm, auto get) { double m = 0; size_t bad = 0, cnt = 0; for (size_t i = 0; i < ref.size(); ++i) { double v = get(i); if ((v == v) != (ref[i] == ref[i])) ++bad; else if (v == v) { m = std::max(m, std::fabs(v - ref[i])); ++cnt; } } char b[256]; snprintf(b, 256, "%s：%zu 个 IC，和整数精确结果的最大差 %.2e，缺失不一致 %zu 个", nm, cnt, m, bad); f << b << "\n"; std::cout << b << std::endl; };
    std::vector<float> ic(M * days); for (int t = 0; t < days; ++t) { Work w; day_avx2(d, pm, P, t0 + t, w, &ic[t * M]); } cmp("CPU AVX2", [&](size_t i) { return (double)ic[i]; });
    if (gpu_ok) for (int v = 0; v < 3; ++v) { auto o = blank(d, P); std::fill(ic.begin(), ic.end(), 9.f); gpu_run(d, pm, P, t0, t0 + days, v, false, 5, o, &ic); cmp(v == 2 ? "CUDA 寄存器分块" : v ? "CUDA 共享内存分块" : "CUDA 直接", [&](size_t i) { return (double)ic[i]; }); }
    auto a = blank(d, P), b = blank(d, P), c = blank(d, P); int s = d.cut - 6; cpu_naive(d, pm, P, s, s + days, a); cpu_avx2(d, pm, P, s, s + days, 8, b); double m1 = 0, m2 = 0; for (size_t i = 0; i < a.size(); ++i) m1 = std::max(m1, std::fabs(a[i].s - b[i].s));
    if (gpu_ok) { gpu_run(d, pm, P, s, s + days, 2, false, 5, c); for (size_t i = 0; i < a.size(); ++i) m2 = std::max(m2, std::fabs(a[i].s - c[i].s) + std::fabs(a[i].n - c[i].n)); }
    f << "累加值（跨分界日）：单线程对 AVX2 最大差 " << m1 << "，对 CUDA " << m2 << "\n"; std::cout << "累加差 " << m1 << " " << m2 << std::endl;
}
template <class Fn> static std::vector<double> rep(int n, Fn fn) { std::vector<double> v; for (int i = 0; i < n; ++i) v.push_back(fn()); std::sort(v.begin(), v.end()); return v; }
static void bench(const Data& d) {
    std::ofstream f(ODIR + "bench.csv"); f << "version,threads,P,days,pairs,median_s,min_s,max_s,gpairs_per_s,copy_s,kernel_s,acc_s\n";
    auto put = [&](const std::string& v, int th, int P, int days, std::vector<double> s, Timing t = {}) { double m = s[s.size() / 2]; f << v << "," << th << "," << P << "," << days << "," << pairs(d, P, days) << "," << m << "," << s.front() << "," << s.back() << "," << pairs(d, P, days) / m / 1e9 << "," << t.copy << "," << t.kernel << "," << t.acc << std::endl; printf("%-14s 线程 %2d 打乱 %5d 天数 %4d 中位 %8.3f 秒  %8.2f 十亿对/秒\n", v.c_str(), th, P, days, m, pairs(d, P, days) / m / 1e9); fflush(stdout); };
    const int t0 = 2400;                                   // 中段的日子，股票数接近全样本平均
    { int P = 8, n = 6; auto pm = make_perms(P, d.N, d.NP, 512, 7); put("cpu_naive", 1, P, n, rep(5, [&] { auto o = blank(d, P); auto c = Clock::now(); cpu_naive(d, pm, P, t0, t0 + n, o); return since(c); })); }
    { int P = 64; auto pm = make_perms(P, d.N, d.NP, 512, 7); int mx = omp_get_max_threads(); for (int th : {1, 2, 4, 8, 12, 16, 24, 32}) { if (th > mx) break; int n = std::min(400, 24 * th); put("cpu_avx2", th, P, n, rep(5, [&] { auto o = blank(d, P); auto c = Clock::now(); cpu_avx2(d, pm, P, t0, t0 + n, th, o); return since(c); })); } }
    if (!gpu_ok) return;
    { int P = 64; auto pm = make_perms(P, d.N, d.NP, 512, 7); auto o = blank(d, P); gpu_run(d, pm, P, t0, t0 + 64, 0, false, 8, o); put("cuda_simple", 0, P, 256, rep(5, [&] { auto o = blank(d, P); return gpu_run(d, pm, P, t0, t0 + 256, 0, false, 8, o).total; })); }
    for (int ver : {1, 2})
    for (int P : {1, 4, 20, 100, 400, 1000, 4000}) {
        auto pm = make_perms(P, d.N, d.NP, 512, 7); int n = P >= 4000 ? 256 : 1024, B = batch_for(P); auto o = blank(d, P); gpu_run(d, pm, P, t0, t0 + 64, ver, false, B, o);
        auto v = rep(5, [&] { auto o = blank(d, P); return gpu_run(d, pm, P, t0, t0 + n, ver, false, B, o).total; }); auto o2 = blank(d, P); Timing t = gpu_run(d, pm, P, t0, t0 + n, ver, true, B, o2); put(ver == 2 ? "cuda_register" : "cuda_tiled", 0, P, n, v, t);
    }
}
static void dump(const std::string& f, const std::vector<Acc>& a) { std::ofstream s(f, std::ios::binary); s.write((const char*)a.data(), a.size() * sizeof(Acc)); }
int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(65001);
#endif
    try {
        std::string mode = argc > 1 ? argv[1] : "check"; DIR = argc > 3 && mode != "full" ? argv[2] : "data/"; ODIR = "out/"; if (getenv("GPU_IC_DATA")) DIR = getenv("GPU_IC_DATA"); if (getenv("GPU_IC_OUT")) ODIR = getenv("GPU_IC_OUT");
        try { cu.open(KERNELS_PTX); gpu_ok = true; printf("显卡 %s，显存 %.1f GB，驱动 CUDA %d.%d\n", cu.name.c_str(), cu.mem / 1073741824., cu.driver / 1000, cu.driver / 10 % 100); } catch (std::exception& e) { printf("没有用显卡：%s\n", e.what()); }
        auto c = Clock::now(); Data d = load(); printf("读入 %d 天 × %d 因子 × %d 只股票，%.1f 秒\n", d.T, d.K, d.N, since(c)); fflush(stdout);
        if (mode == "check") check(d);
        else if (mode == "bench") bench(d);
        else {
            int P = atoi(argv[2]) + 1; auto pm = make_perms(P, d.N, d.NP, 512, 20261230); std::ofstream f(ODIR + "full.csv", std::ios::app);
            bool cpu = argc > 3 && std::string(argv[3]) == "cpu"; int th = argc > 4 ? atoi(argv[4]) : omp_get_max_threads(); auto o = blank(d, P); double s;
            if (cpu) { auto t = Clock::now(); cpu_avx2(d, pm, P, 0, d.T, th, o); s = since(t); } else { auto w = blank(d, 16); auto q = make_perms(16, d.N, d.NP, 512, 1); gpu_run(d, q, 16, 0, 64, 2, false, 32, w); s = gpu_run(d, pm, P, 0, d.T, 2, false, batch_for(P), o).total; }
            f << (cpu ? "cpu_avx2" : "cuda_register") << "," << P << "," << pairs(d, P, d.T) << "," << s << std::endl; printf("%s：%d 次打乱，%.3g 对，%.2f 秒\n", cpu ? "CPU" : "显卡", P - 1, pairs(d, P, d.T), s); dump(ODIR + (cpu ? "acc_cpu_" : "acc_gpu_") + std::to_string(P - 1) + ".bin", o);
        }
    } catch (std::exception& e) { fprintf(stderr, "出错：%s\n", e.what()); return 1; }
    return 0;
}
