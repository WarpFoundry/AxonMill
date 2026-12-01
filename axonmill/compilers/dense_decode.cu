// One cooperative launch advances every decoder layer and produces the next logits.
// Dimensions are specialized by the package builder. Each warp owns one matrix row.
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace cg = cooperative_groups;
using bf = __nv_bfloat16;
constexpr int threads = 128, Q = HEADS * DIM, K = KV_HEADS * DIM;

__device__ float rounded(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ float warp_sum(float v) {
    for (int offset = 16; offset; offset /= 2)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}
__device__ float dot(const bf* a, const bf* b, int n) {
    float v = 0;
    for (int j = threadIdx.x % 32; j < n; j += 32)
        v = fmaf(float(a[j]), float(b[j]), v);
    return warp_sum(v);
}
struct Layer {
    const bf *input_norm, *q, *k, *v, *q_norm, *k_norm, *o, *post_norm,
             *gate, *up, *down;
};
__device__ void linear(const bf* weight, const bf* x, bf* y, int in, int out,
                       bool residual = false, const bf* up = nullptr) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    for (int i = warp; i < out; i += gridDim.x * blockDim.x / 32) {
        float a = rounded(dot(weight + size_t(i) * in, x, in));
        if (up) {
            float b = rounded(dot(up + size_t(i) * in, x, in));
            a = rounded(a / (1.f + expf(-a))) * b;
        }
        if (threadIdx.x % 32 == 0)
            y[i] = residual ? float(y[i]) + a : a;
    }
}
__device__ void normalize(const bf* x, const bf* scale, bf* out, int n, float eps) {
    // Each warp recomputes the scalar to avoid a separate grid barrier.
    float sum = dot(x, x, n);
    float factor = rsqrtf(__shfl_sync(0xffffffff, sum, 0) / n + eps);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x)
        out[i] = rounded(float(x[i]) * factor) * float(scale[i]);
}
__device__ void rotate(const bf* src, bf* dst, const bf* gamma, const float* inv,
                       int pos, float eps) {
    float sum = dot(src, src, DIM);
    float factor = rsqrtf(__shfl_sync(0xffffffff, sum, 0) / DIM + eps);
    for (int j = threadIdx.x % 32; j < DIM/2; j += 32) {
        float s, c;
        sincosf(pos * inv[j], &s, &c);
        float a = rounded(rounded(float(src[j]) * factor) * float(gamma[j]));
        float b = rounded(rounded(float(src[j+DIM/2]) * factor) * float(gamma[j+DIM/2]));
        dst[j] = rounded(a * rounded(c)) - rounded(b * rounded(s));
        dst[j+DIM/2] = rounded(b * rounded(c)) + rounded(a * rounded(s));
    }
}
__global__ void decode(const Layer* layers, const bf* embed, const bf* norm,
                       const bf* head, const float* inv, const int64_t* token,
                       bf* cache, bf* work, float* scores, bf* logits,
                       int pos, int cap, float eps) {
    auto grid = cg::this_grid();
    int tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    int warp = tid / 32, warps = stride / 32, lane = tid % 32;
    bf *x = work, *z = x+HIDDEN, *q = z+HIDDEN, *k = q+Q, *v = k+K,
       *qr = v+K, *ctx = qr+Q, *mlp = ctx+Q;
    for (int i = tid; i < HIDDEN; i += stride) x[i] = embed[size_t(*token)*HIDDEN+i];
    grid.sync();
    size_t layer_stride = size_t(cap) * K;
    for (int l = 0; l < LAYERS; ++l) {
        Layer w = layers[l];
        bf *keys = cache + 2*l*layer_stride, *values = keys + layer_stride;
        normalize(x, w.input_norm, z, HIDDEN, eps);
        grid.sync();
        linear(w.q, z, q, HIDDEN, Q);
        linear(w.k, z, k, HIDDEN, K);
        linear(w.v, z, v, HIDDEN, K);
        grid.sync();
        for (int h = warp; h < HEADS; h += warps)
            rotate(q+h*DIM, qr+h*DIM, w.q_norm, inv, pos, eps);
        for (int h = warp; h < KV_HEADS; h += warps) {
            size_t offset = (size_t(h)*cap + pos)*DIM;
            rotate(k+h*DIM, keys+offset, w.k_norm, inv, pos, eps);
            for (int j = lane; j < DIM; j += 32) values[offset+j] = v[h*DIM+j];
        }
        grid.sync();
        for (int i = warp; i < HEADS*(pos+1); i += warps) {
            int h = i/(pos+1), t = i%(pos+1), group = h/(HEADS/KV_HEADS);
            float value = dot(qr+h*DIM, keys+(size_t(group)*cap+t)*DIM, DIM);
            if (lane == 0) scores[size_t(h)*cap+t] = rounded(rounded(value)*rsqrtf(float(DIM)));
        }
        grid.sync();
        // One warp per head computes a stable softmax over the live cache.
        for (int h = warp; h < HEADS; h += warps) {
            float* row = scores + size_t(h)*cap;
            float peak = -INFINITY;
            for (int t = lane; t <= pos; t += 32) peak = fmaxf(peak, row[t]);
            for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
            float sum = 0;
            for (int t = lane; t <= pos; t += 32) sum += expf(row[t]-peak);
            sum = warp_sum(sum);
            sum = __shfl_sync(0xffffffff, sum, 0);
            for (int t = lane; t <= pos; t += 32) row[t] = rounded(expf(row[t]-peak)/sum);
        }
        grid.sync();
        for (int i = tid; i < Q; i += stride) {
            int h = i/DIM, group = h/(HEADS/KV_HEADS);
            float sum = 0;
            for (int t = 0; t <= pos; ++t)
                sum = fmaf(scores[size_t(h)*cap+t], float(values[(size_t(group)*cap+t)*DIM+i%DIM]), sum);
            ctx[i] = sum;
        }
        grid.sync();
        linear(w.o, ctx, x, Q, HIDDEN, true);
        grid.sync();
        normalize(x, w.post_norm, z, HIDDEN, eps);
        grid.sync();
        linear(w.gate, z, mlp, HIDDEN, INTERMEDIATE, false, w.up);
        grid.sync();
        linear(w.down, mlp, x, INTERMEDIATE, HIDDEN, true);
        grid.sync();
    }
    normalize(x, norm, z, HIDDEN, eps);
    grid.sync();
    linear(head, z, logits, HIDDEN, VOCAB);
}
extern "C" int grid_size(int* blocks) {
    int per_sm, device;
    cudaDeviceProp props;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    if ((err = cudaGetDeviceProperties(&props, device)) != cudaSuccess) return err;
    if (!props.cooperativeLaunch) return cudaErrorNotSupported;
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, decode, threads, 0)) != cudaSuccess) return err;
    *blocks = props.multiProcessorCount * per_sm;
    return cudaSuccess;
}
extern "C" int advance(void** args, int blocks, cudaStream_t stream) {
    return cudaLaunchCooperativeKernel((void*)decode, blocks, threads, args, 0, stream);
}
