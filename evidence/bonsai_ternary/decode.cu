// Host adapter to Prism's unmodified group-128 CUDA matvec template.
#include "ggml-cuda/mmvq-pq2_0.cuh"

__global__ void pack_activations(const half *input, char *output, int width) {
    const int row = blockIdx.y;
    const int group = blockIdx.x;
    const int lane = threadIdx.x;
    const float x = __half2float(input[row * width + group * 32 + lane]);
    float magnitude = fabsf(x);
    for (int i = 16; i; i >>= 1) {
        magnitude = fmaxf(magnitude, __shfl_xor_sync(0xffffffff, magnitude, i));
    }
    const float scale = magnitude / 127.f;
    const int code = magnitude == 0 ? 0 : (int)roundf(x / scale);
    char *col = output + row * (width * 9 / 8);
    col[group * 32 + (lane / 16) * 16 + (lane % 4) * 4 + (lane % 16) / 4] = (int8_t)code;
    int sum = code;
    for (int i = 16; i; i >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, i);
    }
    if (lane == 0) {
        reinterpret_cast<half2 *>(col + width)[group] =
            __halves2half2(__float2half(scale), __short_as_half((short)sum));
    }
}

template<int M>
void multiply(const void *weight, const void *activation, float *output,
              int n, int k, cudaStream_t stream) {
    mul_mat_vec_pq2_0_mc<M, false, false><<<(n+15)/16, 128, 0, stream>>>(
        weight, activation, output, k, n, k/128, k/32, n,
        nullptr, nullptr, nullptr, GGML_GLU_OP_SWIGLU, 0.f);
}

extern "C" int project(const void *weight, const half *input, char *scratch, float *output,
                       int m, int n, int k, cudaStream_t stream) {
    if ((m != 1 && m != 4) || k % 128 || n <= 0) return cudaErrorInvalidValue;
    pack_activations<<<dim3(k/32, m), 32, 0, stream>>>(input, scratch, k);
    if (m == 1) multiply<1>(weight, scratch, output, n, k, stream);
    else multiply<4>(weight, scratch, output, n, k, stream);
    return cudaGetLastError();
}

#include "ggml-cuda/mmq.cuh"

// MMQ reads 128-value activation groups in [K/128, padded_rows] order.
__global__ void pack_prompt(const half *x, block_q8_1_mmq *y, int m, int k) {
    int group = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    float v = row < m ? __half2float(x[row*k + group*128 + lane]) : 0.f;
    float amax = fabsf(v);
    for (int step=16; step; step >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, step));
    auto &block = y[group * gridDim.y + row];
    float inv = amax == 0 ? 0 : 127.f/amax;
    block.qs[lane] = (int8_t)roundf(v*inv);
    if ((lane & 31) == 0) block.d4[lane / 32] = inv == 0 ? 0 : 1.f/inv;
}

extern "C" int prompt(const void *weight, const half *input, void *scratch, float *output,
                      int m, int n, int k, cudaStream_t stream) {
    if (n % 128 || k % 256 || m < 1) return cudaErrorInvalidValue;
    const int tiles = (m+127)/128, padded = tiles*128;
    auto kernel = mul_mat_q_pq2_j128<true,false,false,false,false,GGML_TYPE_PQ2_0>;
    constexpr int smem = ggml_cuda_pq2_j128_smem();
    static thread_local bool configured = false;
    if (!configured) {
        auto rc = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (rc != cudaSuccess) return rc;
        configured = true;
    }
    pack_prompt<<<dim3(k/128,padded),128,0,stream>>>(input,(block_q8_1_mmq *)scratch,m,k);
    kernel<<<2 * (n/128) * tiles, dim3(32,8), smem, stream>>>(
        (const char *)weight, (const int *)scratch, output, nullptr, n, k/128,
        k/128, padded, n, m, tiles, nullptr, nullptr);
    return cudaGetLastError();
}
