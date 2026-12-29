#!/bin/bash
# 交叉编译：NVRTC 把 kernels.cu 编成 PTX，嵌进 exe；g++ 编主程序
set -e; cd "$(dirname "$0")/src"
python3 - <<'P'
import ctypes,glob
L=ctypes.CDLL(glob.glob('/usr/local/lib/python3*/dist-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12')[0]);s=open('kernels.cu','rb').read();H=ctypes.c_void_p();L.nvrtcCreateProgram(ctypes.byref(H),s,b'kernels.cu',0,None,None)
o=[b'--gpu-architecture=compute_89',b'-std=c++17'];r=L.nvrtcCompileProgram(H,2,(ctypes.c_char_p*2)(*o));n=ctypes.c_size_t();L.nvrtcGetProgramLogSize(H,ctypes.byref(n));b=ctypes.create_string_buffer(n.value);L.nvrtcGetProgramLog(H,b);print('nvrtc',r,b.value.decode())
assert r==0;L.nvrtcGetPTXSize(H,ctypes.byref(n));b=ctypes.create_string_buffer(n.value);L.nvrtcGetPTX(H,b)
d=b.value+b'\0';open('kernels_ptx.h','w').write('static const char KERNELS_PTX[] = {'+','.join(str(c) for c in d)+'};\n')
P
I=$(ls -d /usr/local/lib/python3*/dist-packages/nvidia/cuda_runtime/include)
g++ -O3 -march=haswell -std=c++17 -fopenmp -I$I main.cpp -ldl -o ../gpu_ic_linux
x86_64-w64-mingw32-g++-posix -O3 -march=haswell -std=c++17 -fopenmp -Wa,-muse-unaligned-vector-move -I$I main.cpp -static -o ../gpu_ic.exe
ls -la ../gpu_ic*
