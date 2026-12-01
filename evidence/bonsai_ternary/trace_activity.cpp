// Record device activities in a single synchronized MuxRT worker.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>

namespace {
FILE *output;
size_t dropped;

void CUPTIAPI allocate(uint8_t **buffer, size_t *size, size_t *max_records) {
    *size = 4 << 20;
    *buffer = static_cast<uint8_t *>(std::malloc(*size));
    *max_records = 0;
}

void CUPTIAPI collect(CUcontext context, uint32_t stream, uint8_t *buffer,
                      size_t, size_t valid) {
    CUpti_Activity *event = nullptr;
    while (cuptiActivityGetNextRecord(buffer, valid, &event) == CUPTI_SUCCESS) {
        uint64_t start, end;
        const char *name;
        if (event->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto *k = reinterpret_cast<CUpti_ActivityKernel9 *>(event);
            start = k->start;
            end = k->end;
            name = k->name;
        } else if (event->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto *m = reinterpret_cast<CUpti_ActivityMemcpy6 *>(event);
            start = m->start;
            end = m->end;
            name = "memcpy";
        } else if (event->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
            auto *m = reinterpret_cast<CUpti_ActivityMemset4 *>(event);
            start = m->start;
            end = m->end;
            name = "memset";
        } else {
            continue;
        }
        std::fprintf(output, "%llu\t%llu\t%s\n",
                     static_cast<unsigned long long>(start),
                     static_cast<unsigned long long>(end), name);
    }
    size_t count = 0;
    cuptiActivityGetNumDroppedRecords(context, stream, &count);
    dropped += count;
    std::free(buffer);
}

const CUpti_ActivityKind kinds[] = {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                                    CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET};
}

extern "C" int begin_trace(const char *path) {
    static auto init = cuptiActivityRegisterCallbacks(allocate, collect);
    if (init != CUPTI_SUCCESS) return init;
    output = std::fopen(path, "w");
    if (!output) return -1;
    dropped = 0;
    for (auto kind : kinds) {
        auto rc = cuptiActivityEnable(kind);
        if (rc != CUPTI_SUCCESS) return rc;
    }
    return 0;
}

extern "C" int end_trace() {
    for (auto kind : kinds) {
        auto rc = cuptiActivityDisable(kind);
        if (rc != CUPTI_SUCCESS) return rc;
    }
    auto rc = cuptiActivityFlushAll(0);
    std::fclose(output);
    return dropped ? -2 : rc;
}
