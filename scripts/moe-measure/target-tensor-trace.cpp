#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <unistd.h>

namespace {

bool selected(const ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32 || !t->buffer || !ggml_is_contiguous(t) || ggml_nelements(t) == 0) {
        return false;
    }

    if (std::strcmp(t->name, "model.input_embed") == 0 || std::strcmp(t->name, "ple_embd") == 0 ||
            std::strcmp(t->name, "result_norm") == 0 || std::strcmp(t->name, "result_output") == 0) {
        return true;
    }
    if (std::strncmp(t->name, "l_last-", 7) == 0) {
        return true;
    }

    const char * sep = std::strrchr(t->name, '-');
    if (!sep || sep[1] < '0' || sep[1] > '3' || sep[2] != '\0') {
        return false;
    }
    // Sample stage outputs, keeping the SSM conv, router and expert fusions
    // together wherever they are inside the same scheduler split.
    static constexpr const char * stages[] = {
        "hc_norm", "hc_mixed", "conv_output_silu", "linear_attn_out", "hc_combine",
        "ffn_out", "ple_conv_out", "ple_gated_value", "kqv_out", "attn_output",
    };
    const size_t len = sep - t->name;
    for (const char * name : stages) {
        if (std::strlen(name) == len && std::strncmp(t->name, name, len) == 0) {
            return true;
        }
    }
    static const bool extended = std::getenv("LLAMA_TARGET_TRACE_EXTENDED") != nullptr;
    if (extended) {
        static constexpr const char * recurrence[] = {
            "hc_gate", "linear_attn_qkv_mixed", "z", "conv_output_raw", "final_output",
        };
        for (const char * name : recurrence) {
            if (std::strlen(name) == len && std::strncmp(t->name, name, len) == 0) {
                return true;
            }
        }
    }
    return false;
}

bool capture(ggml_tensor * t, bool ask, void * context) {
    if (ask) {
        return selected(t);
    }
    auto * trace = static_cast<std::FILE *>(context);
    constexpr int64_t limit = 128;
    uint32_t samples[2 * limit];
    const int64_t count = ggml_nelements(t);
    const int64_t head  = std::min(count, limit);
    const int64_t tail  = std::min(count - head, limit);
    ggml_backend_tensor_get(t, samples, 0, head * sizeof(uint32_t));
    if (tail) {
        ggml_backend_tensor_get(t, samples + head, (count - tail) * sizeof(uint32_t), tail * sizeof(uint32_t));
    }
    const char * backend = ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer));
    std::fprintf(trace, "%s\t%s\t%s\t%s\t%lld,%lld,%lld,%lld",
            t->name, ggml_op_name(t->op), backend, ggml_type_name(t->type),
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
    for (int64_t i = 0; i < head + tail; ++i) {
        std::fprintf(trace, "\t%08x", samples[i]);
    }
    std::fputc('\n', trace);
    return true;
}

} // namespace

// Use the scheduler callback after graph construction so the model keeps its
// original layer placement and MoE cache graph.
extern "C" ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, ggml_cgraph * graph) {
    using compute_fn = decltype(&ggml_backend_sched_graph_compute_async);
    static auto compute = reinterpret_cast<compute_fn>(dlsym(RTLD_NEXT, "ggml_backend_sched_graph_compute_async"));
    if (!compute) {
        std::fputs("target tensor trace: cannot resolve scheduler entry point\n", stderr);
        std::abort();
    }
    static int calls = 0;
    const char * output = std::getenv("LLAMA_TARGET_TRACE_FILE");
    const char * ready  = std::getenv("LLAMA_TARGET_TRACE_READY");
    const ggml_tensor * layer = ggml_graph_get_tensor(graph, "l_last-0");
    if (!output || !ready || calls == 8 || !layer || access(ready, F_OK) != 0) {
        return compute(sched, graph);
    }

    std::FILE * trace = std::fopen(output, "a");
    if (!trace) {
        std::perror("target tensor trace");
        std::abort();
    }
    std::fprintf(trace, "graph\t%d\t%lld\n", calls++, (long long) layer->ne[2]);
    ggml_backend_sched_set_eval_callback(sched, capture, trace);
    const auto status = compute(sched, graph);
    ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
    std::fclose(trace);
    return status;
}
