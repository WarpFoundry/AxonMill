// Driver-only launch shim. The caller owns the CUDA context, tensors and stream.
#include <cuda.h>
#include <cstdint>
extern "C" int am_load(const char* file, const char* symbol, CUmodule* mod, CUfunction* fn) {
    auto status=cuModuleLoad(mod,file);
    if (status != CUDA_SUCCESS) return status;
    status=cuModuleGetFunction(fn,*mod,symbol);
    if (status != CUDA_SUCCESS) cuModuleUnload(*mod);
    return status;
}
extern "C" int am_swiglu(CUfunction fn, CUdeviceptr a, CUdeviceptr b, CUdeviceptr c,
                         int n, int block, int threads, int shared, CUstream stream) {
    void* args[]={&a,&b,&c,&n};
    return cuLaunchKernel(fn,(n+block-1)/block,1,1,threads,1,1,shared,stream,args,nullptr);
}
