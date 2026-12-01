// Inspect alternative cuBLASLt kernels using the same descriptors as the release.
#define AXONMILL_MXFP8
#include "../../axonmill/compilers/nvfp4_matmul.cpp"

extern "C" int choose_algorithm(cublasLtHandle_t handle, Plan* plan, int ordinal, int* count) {
    cublasLtMatmulHeuristicResult_t choices[32]{};
    CHECK_LT(cublasLtMatmulAlgoGetHeuristic(
        handle, plan->operation, plan->weight, plan->activation, plan->output, plan->output,
        plan->preference, 32, choices, count));
    if (ordinal < 0 || ordinal >= *count) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (choices[ordinal].state != CUBLAS_STATUS_SUCCESS) return choices[ordinal].state;
    plan->algorithm = choices[ordinal].algo;
    return CUBLAS_STATUS_SUCCESS;
}
