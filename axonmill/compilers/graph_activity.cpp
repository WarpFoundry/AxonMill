// Optional CUDA 13 CUPTI activity collector for a single isolated child process.
#include <cupti.h>
#include <cxxabi.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace {
std::mutex output_mutex;

void CUPTIAPI request(uint8_t** buffer, size_t* size, size_t* limit) {
    *size = 4 << 20;
    *limit = 0;
    *buffer = static_cast<uint8_t*>(std::malloc(*size));
    if (!*buffer) std::abort();
}

void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t* data, size_t, size_t size) {
    std::lock_guard<std::mutex> guard(output_mutex);
    auto* out = std::fopen(std::getenv("AXONMILL_ACTIVITY"), "a");
    if (!out) std::abort();
    CUpti_Activity* record = nullptr;
    CUptiResult result;
    while ((result = cuptiActivityGetNextRecord(data, size, &record)) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            const auto* copy = reinterpret_cast<const CUpti_ActivityMemcpy6*>(record);
            std::fprintf(out, "%llu %llu copy %u %llu\n", static_cast<unsigned long long>(copy->start),
                         static_cast<unsigned long long>(copy->end), unsigned(copy->copyKind),
                         static_cast<unsigned long long>(copy->bytes));
            continue;
        }
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const auto* kernel = reinterpret_cast<const CUpti_ActivityKernel10*>(record);
        int status;
        auto* symbol = abi::__cxa_demangle(kernel->name, nullptr, nullptr, &status);
        std::string name = symbol ? symbol : kernel->name;
        std::free(symbol);
        std::fprintf(out, "%llu %llu %s\n", static_cast<unsigned long long>(kernel->start),
                     static_cast<unsigned long long>(kernel->end), name.c_str());
    }
    size_t dropped = 0;
    if (result != CUPTI_ERROR_MAX_LIMIT_REACHED ||
        cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped) != CUPTI_SUCCESS || dropped)
        std::fputs("incomplete\n", out);
    std::fclose(out);
    std::free(data);
}
}

extern "C" int InitializeInjection() {
    if (!std::getenv("AXONMILL_ACTIVITY")) return 0;
    if (cuptiActivityRegisterCallbacks(request, complete) != CUPTI_SUCCESS ||
        cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != CUPTI_SUCCESS) std::abort();
    if (std::getenv("AXONMILL_TRACE_COPIES")) {
        if (cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY) != CUPTI_SUCCESS) std::abort();
        std::lock_guard<std::mutex> guard(output_mutex);
        auto* out = std::fopen(std::getenv("AXONMILL_ACTIVITY"), "a");
        if (!out) std::abort();
        std::fputs("memcpy-v1\n", out);
        std::fclose(out);
    }
    std::atexit([] { cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED); });
    return 1;
}
