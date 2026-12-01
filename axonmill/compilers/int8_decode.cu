#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ float warp_max(float x) {
    for (int delta = 16; delta; delta /= 2) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, delta));
    }
    return x;
}

__global__ void quant_input(const __nv_bfloat16* input, int8_t* out, float* scales, int width) {
    const int row = blockIdx.x;
    input += row * width;
    out += row * width;
    float peak = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        peak = fmaxf(peak, fabsf(__bfloat162float(input[i])));
    }
    __shared__ float maxima[8];
    __shared__ float scale;
    peak = warp_max(peak);
    if ((threadIdx.x & 31) == 0) maxima[threadIdx.x / 32] = peak;
    __syncthreads();
    if (threadIdx.x < 32) {
        peak = warp_max(threadIdx.x < 8 ? maxima[threadIdx.x] : 0.f);
        if (threadIdx.x == 0) {
            scale = fmaxf(peak, 1.e-12f) / 127.f;
            scales[row] = scale;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        out[i] = static_cast<int8_t>(__float2int_rn(__bfloat162float(input[i]) / scale));
    }
}

template<int Rows>
__global__ void matvec(const int* activations, const int* weights, const float* x_scale,
                       const float* w_scale, __nv_bfloat16* out, int width, int channels) {
    const int lane = threadIdx.x & 31;
    const int channel = blockIdx.x * 8 + threadIdx.x / 32;
    if (channel >= channels) return;
    const int packed_width = width / 4;
    const int* row_weights = weights + channel * packed_width;
    int sums[Rows] = {};
    for (int i = lane; i < packed_width; i += 32) {
        const int w = row_weights[i];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            sums[r] = __dp4a(w, activations[r * packed_width + i], sums[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        for (int delta = 16; delta; delta /= 2) sums[r] += __shfl_down_sync(0xffffffff, sums[r], delta);
        if (lane == 0) out[r * channels + channel] = __float2bfloat16(sums[r] * w_scale[channel] * x_scale[r]);
    }
}

extern "C" int int8_project(const __nv_bfloat16* x, const int* w, const float* ws,
                            int8_t* scratch, float* scales, __nv_bfloat16* out,
                            int rows, int width, int channels, cudaStream_t stream) {
    if ((rows != 1 && rows != 4) || width % 4 || width > 65536) return cudaErrorInvalidValue;
    quant_input<<<rows, 256, 0, stream>>>(x, scratch, scales, width);
    const int* a = reinterpret_cast<const int*>(scratch);
    if (rows == 1) matvec<1><<<(channels+7)/8, 256, 0, stream>>>(a,w,scales,ws,out,width,channels);
    else matvec<4><<<(channels+7)/8, 256, 0, stream>>>(a,w,scales,ws,out,width,channels);
    return cudaGetLastError();
}

// Four low nibbles encode the first four signed weights, the high nibbles
// encode the next four. One warp streams four group scales per 256 inputs.
template<int Rows>
__global__ void matvec4(const int* activations, const unsigned* weights,
                        const float* xscale, const float* wscale,
                        __nv_bfloat16* out, int width, int channels) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + threadIdx.x / 32;
    if (n >= channels) return;
    const int groups = width / 64;
    const int words = width / 8;
    float sums[Rows] = {};
    for (int j = lane; j < words; j += 32) {
        const unsigned word = weights[n * words + j];
        const int lo = static_cast<int>(__vsub4(word & 0x0f0f0f0fu, 0x08080808u));
        const int hi = static_cast<int>(__vsub4((word >> 4) & 0x0f0f0f0fu, 0x08080808u));
        const float scale = wscale[n * groups + j / 8];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int* x = activations + r * (width / 4) + 2 * j;
            const int dot = __dp4a(hi, x[1], __dp4a(lo, x[0], 0));
            sums[r] = fmaf(static_cast<float>(dot), scale, sums[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        for (int delta=16; delta; delta/=2) sums[r] += __shfl_down_sync(0xffffffff, sums[r], delta);
        if (lane == 0) out[r*channels+n] = __float2bfloat16(sums[r] * xscale[r]);
    }
}

extern "C" int int4_project(const __nv_bfloat16* x, const unsigned* w, const float* ws,
                            int8_t* scratch, float* scales, __nv_bfloat16* out,
                            int rows, int width, int channels, cudaStream_t stream) {
    if ((rows != 1 && rows != 4) || width % 64 || width > 65536) return cudaErrorInvalidValue;
    quant_input<<<rows, 256, 0, stream>>>(x, scratch, scales, width);
    const int* a = reinterpret_cast<const int*>(scratch);
    if (rows == 1) matvec4<1><<<(channels+7)/8,256,0,stream>>>(a,w,scales,ws,out,width,channels);
    else matvec4<4><<<(channels+7)/8,256,0,stream>>>(a,w,scales,ws,out,width,channels);
    return cudaGetLastError();
}
