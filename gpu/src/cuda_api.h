// 直接调用显卡驱动自带的 CUDA Driver API，不需要安装 CUDA Toolkit
#pragma once
#include <cuda.h>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define SYM(n) (void*)GetProcAddress((HMODULE)lib, n)
#else
#include <dlfcn.h>
#define SYM(n) dlsym(lib, n)
#endif
#undef cuDeviceTotalMem
#undef cuCtxCreate
#undef cuMemAlloc
#undef cuMemFree
#undef cuMemcpyHtoDAsync
#undef cuMemcpyHtoD
#undef cuMemcpyDtoH
#undef cuMemsetD8
#undef cuStreamDestroy
#undef cuMemAllocHost
#undef cuMemsetD32
struct Cuda {
    void* lib = nullptr;
#define F(ret, name, ...) ret (CUDAAPI* name)(__VA_ARGS__) = nullptr;
    F(CUresult, Init, unsigned) F(CUresult, DeviceGet, CUdevice*, int) F(CUresult, DeviceGetName, char*, int, CUdevice) F(CUresult, DeviceGetAttribute, int*, CUdevice_attribute, CUdevice)
    F(CUresult, DriverGetVersion, int*) F(CUresult, DeviceTotalMem, size_t*, CUdevice) F(CUresult, CtxCreate, CUcontext*, unsigned, CUdevice) F(CUresult, CtxSynchronize)
    F(CUresult, ModuleLoadDataEx, CUmodule*, const void*, unsigned, CUjit_option*, void**) F(CUresult, ModuleGetFunction, CUfunction*, CUmodule, const char*)
    F(CUresult, MemAlloc, CUdeviceptr*, size_t) F(CUresult, MemFree, CUdeviceptr) F(CUresult, MemAllocHost, void**, size_t) F(CUresult, MemFreeHost, void*)
    F(CUresult, MemcpyHtoDAsync, CUdeviceptr, const void*, size_t, CUstream) F(CUresult, MemcpyHtoD, CUdeviceptr, const void*, size_t) F(CUresult, MemcpyDtoH, void*, CUdeviceptr, size_t) F(CUresult, MemsetD8, CUdeviceptr, unsigned char, size_t)
    F(CUresult, StreamCreate, CUstream*, unsigned) F(CUresult, StreamSynchronize, CUstream)
    F(CUresult, LaunchKernel, CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**)
    F(CUresult, GetErrorName, CUresult, const char**)
#undef F
    CUdevice dev{}; CUcontext ctx{}; CUmodule mod{}; CUfunction simple{}, tiled{}, reg{}, accum{}; std::string name; int driver = 0; size_t mem = 0;
    void ck(CUresult r, const char* w) { if (r != CUDA_SUCCESS) { const char* s = "?"; if (GetErrorName) GetErrorName(r, &s); throw std::runtime_error(std::string(w) + ": " + s); } }
    void open(const char* ptx) {
#ifdef _WIN32
        lib = (void*)LoadLibraryA("nvcuda.dll");
#else
        lib = dlopen("libcuda.so.1", RTLD_NOW);
#endif
        if (!lib) throw std::runtime_error("找不到 NVIDIA 驱动");
#define G(f, s) f = (decltype(f))SYM(s); if (!f) throw std::runtime_error(std::string("驱动缺少 ") + s);
        G(Init, "cuInit") G(DeviceGet, "cuDeviceGet") G(DeviceGetName, "cuDeviceGetName") G(DeviceGetAttribute, "cuDeviceGetAttribute") G(DriverGetVersion, "cuDriverGetVersion") G(DeviceTotalMem, "cuDeviceTotalMem_v2") G(CtxCreate, "cuCtxCreate_v2") G(CtxSynchronize, "cuCtxSynchronize")
        G(ModuleLoadDataEx, "cuModuleLoadDataEx") G(ModuleGetFunction, "cuModuleGetFunction") G(MemAlloc, "cuMemAlloc_v2") G(MemFree, "cuMemFree_v2") G(MemAllocHost, "cuMemAllocHost_v2") G(MemFreeHost, "cuMemFreeHost") G(MemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2") G(MemcpyHtoD, "cuMemcpyHtoD_v2") G(MemcpyDtoH, "cuMemcpyDtoH_v2") G(MemsetD8, "cuMemsetD8_v2") G(StreamCreate, "cuStreamCreate") G(StreamSynchronize, "cuStreamSynchronize") G(LaunchKernel, "cuLaunchKernel") G(GetErrorName, "cuGetErrorName")
#undef G
        ck(Init(0), "cuInit"); ck(DeviceGet(&dev, 0), "cuDeviceGet"); char b[256]; ck(DeviceGetName(b, 256, dev), "name"); name = b; DriverGetVersion(&driver); DeviceTotalMem(&mem, dev);
        ck(CtxCreate(&ctx, CU_CTX_SCHED_BLOCKING_SYNC, dev), "cuCtxCreate");
        static char log[16384]; CUjit_option o[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES}; void* v[2] = {log, (void*)(size_t)sizeof(log)};
        CUresult r = ModuleLoadDataEx(&mod, ptx, 2, o, v); if (r != CUDA_SUCCESS) throw std::runtime_error(std::string("核函数加载失败: ") + log);
        ck(ModuleGetFunction(&simple, mod, "ic_simple"), "ic_simple"); ck(ModuleGetFunction(&tiled, mod, "ic_tiled"), "ic_tiled"); ck(ModuleGetFunction(&reg, mod, "ic_register"), "ic_register"); ck(ModuleGetFunction(&accum, mod, "accumulate"), "accumulate");
    }
    CUdeviceptr alloc(size_t n) { CUdeviceptr p; ck(MemAlloc(&p, n), "显存分配"); return p; }
};
