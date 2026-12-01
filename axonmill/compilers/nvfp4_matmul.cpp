#include <cublasLt.h>
#include <memory>

// PyTorch stores A and W in row-major order. cuBLASLt computes Y^T = W A^T
// using column-major descriptors and the original 128x4-swizzled scale buffers.
struct Plan {
    cublasLtMatmulDesc_t operation{};
    cublasLtMatrixLayout_t weight{}, activation{}, output{};
    cublasLtMatmulPreference_t preference{};
    cublasLtMatmulAlgo_t algorithm{};
    ~Plan() {
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        if (output) cublasLtMatrixLayoutDestroy(output);
        if (activation) cublasLtMatrixLayoutDestroy(activation);
        if (weight) cublasLtMatrixLayoutDestroy(weight);
        if (operation) cublasLtMatmulDescDestroy(operation);
    }
};

#define CHECK_LT(call) do { const auto rc = (call); if (rc != CUBLAS_STATUS_SUCCESS) return rc; } while (0)

extern "C" int create_handle(cublasLtHandle_t* handle) { return cublasLtCreate(handle); }
extern "C" void release_handle(cublasLtHandle_t handle) { cublasLtDestroy(handle); }
extern "C" void release_plan(Plan* plan) { delete plan; }

static cublasStatus_t set_scales(Plan& plan, void* activation, void* weight) {
    CHECK_LT(cublasLtMatmulDescSetAttribute(
        plan.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &weight, sizeof(weight)));
    return cublasLtMatmulDescSetAttribute(
        plan.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &activation, sizeof(activation));
}

extern "C" int create_plan(cublasLtHandle_t handle, int rows, int channels, int width,
                           void* activation_scales, void* weight_scales,
                           size_t workspace_bytes, Plan** result) {
    auto plan = std::make_unique<Plan>();
    CHECK_LT(cublasLtMatmulDescCreate(&plan->operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t transpose = CUBLAS_OP_T;
    CHECK_LT(cublasLtMatmulDescSetAttribute(
        plan->operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
#ifdef AXONMILL_MXFP8
    const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const auto element_type = CUDA_R_8F_E4M3;
#else
    const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    const auto element_type = CUDA_R_4F_E2M1;
#endif
    CHECK_LT(cublasLtMatmulDescSetAttribute(
        plan->operation, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
    CHECK_LT(cublasLtMatmulDescSetAttribute(
        plan->operation, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
    CHECK_LT(set_scales(*plan, activation_scales, weight_scales));
    CHECK_LT(cublasLtMatrixLayoutCreate(&plan->weight, element_type, width, channels, width));
    CHECK_LT(cublasLtMatrixLayoutCreate(&plan->activation, element_type, width, rows, width));
    CHECK_LT(cublasLtMatrixLayoutCreate(&plan->output, CUDA_R_16BF, channels, rows, channels));
    CHECK_LT(cublasLtMatmulPreferenceCreate(&plan->preference));
    CHECK_LT(cublasLtMatmulPreferenceSetAttribute(
        plan->preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)));
    cublasLtMatmulHeuristicResult_t best{};
    int count = 0;
    CHECK_LT(cublasLtMatmulAlgoGetHeuristic(
        handle, plan->operation, plan->weight, plan->activation, plan->output, plan->output,
        plan->preference, 1, &best, &count));
    if (!count) return CUBLAS_STATUS_NOT_SUPPORTED;
    plan->algorithm = best.algo;
    *result = plan.release();
    return CUBLAS_STATUS_SUCCESS;
}

extern "C" int run_plan(cublasLtHandle_t handle, Plan* plan, void* x, void* weights,
                        void* x_scales, void* w_scales, float alpha, void* output,
                        void* workspace, size_t bytes, cudaStream_t stream) {
    CHECK_LT(set_scales(*plan, x_scales, w_scales));
    const float zero = 0.f;
    return cublasLtMatmul(
        handle, plan->operation, &alpha, weights, plan->weight, x, plan->activation,
        &zero, output, plan->output, output, plan->output, &plan->algorithm, workspace, bytes, stream);
}
