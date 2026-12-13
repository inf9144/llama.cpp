#include "ggml-backend.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <unistd.h>

namespace {

template<typename Fn>
Fn original(const char * name) {
    auto fn = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
    if (!fn) {
        std::fprintf(stderr, "spec target paths: cannot resolve %s\n", name);
        std::abort();
    }
    return fn;
}

bool is_ple_weight(const ggml_tensor * weight) {
    while (weight->view_src) {
        weight = weight->view_src;
    }
    return std::strncmp(weight->name, "blk.", 4) == 0 &&
            std::strstr(weight->name, ".ple_conv1d.weight") != nullptr;
}

constexpr const char * legacy_ple = "spec_legacy_ple_conv";

} // namespace

extern "C" ggml_tensor * ggml_conv_2d_dw_direct(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b,
        int s0, int s1, int p0, int p1, int d0, int d1) {
    static const auto direct = original<decltype(&ggml_conv_2d_dw_direct)>("ggml_conv_2d_dw_direct");
    if (!std::getenv("LLAMA_SPEC_LEGACY_PLE") || !is_ple_weight(a)) {
        return direct(ctx, a, b, s0, s1, p0, p1, d0, d1);
    }

    const int64_t channels = b->ne[2];
    const int64_t width = b->ne[0] - (a->ne[0] - 1)*d0;
    if (s0 != 1 || s1 != 1 || p0 != 0 || p1 != 0 || d0 < 1 || d1 != 1 ||
            width < 1 || a->ne[1] != 1 || a->ne[2] != 1 || a->ne[3] != channels ||
            b->ne[1] != 1 || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) || !ggml_is_contiguous(b)) {
        std::fputs("spec target paths: unsupported PLE convolution layout\n", stderr);
        std::abort();
    }

    // Same tap order and F32 multiply/add operations as the original PLE graph.
    ggml_tensor * sum = nullptr;
    for (int64_t tap = 0; tap < a->ne[0]; ++tap) {
        auto * shifted = ggml_view_3d(ctx, b, width, channels, b->ne[3],
                b->nb[2], b->nb[3], tap*d0*b->nb[0]);
        shifted = ggml_cont(ctx, ggml_transpose(ctx, shifted));
        auto * weight = ggml_cont(ctx, ggml_view_2d(ctx, a, 1, channels, a->nb[3], tap*a->nb[0]));
        weight = ggml_reshape_1d(ctx, weight, channels);
        if (weight->type != GGML_TYPE_F32) {
            weight = ggml_cast(ctx, weight, GGML_TYPE_F32);
        }
        auto * term = ggml_mul(ctx, shifted, weight);
        sum = sum ? ggml_add(ctx, sum, term) : term;
    }
    auto * transposed = ggml_cont(ctx, ggml_transpose(ctx, sum));
    ggml_set_name(transposed, legacy_ple);
    return ggml_reshape_4d(ctx, transposed, width, 1, channels, b->ne[3]);
}

extern "C" ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, ggml_cgraph * graph) {
    static const auto compute = original<decltype(&ggml_backend_sched_graph_compute_async)>(
            "ggml_backend_sched_graph_compute_async");
    const char * ready = std::getenv("LLAMA_SPEC_VERIFY_TRACE");
    if (ready && access(ready, F_OK) == 0 && ggml_graph_get_tensor(graph, "l_last-0")) {
        int qsa_rows = 0;
        int ple_direct = 0;
        int ple_original = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const auto * node = ggml_graph_node(graph, i);
            qsa_rows += std::strncmp(node->name, "indexer_sel_rows-", 17) == 0;
            ple_direct += node->op == GGML_OP_CONV_2D_DW && is_ple_weight(node->src[0]);
            ple_original += std::strcmp(node->name, legacy_ple) == 0;
        }
        std::fprintf(stderr, "spec target paths: qsa_rows=%d ple_direct=%d ple_original=%d\n",
                qsa_rows, ple_direct, ple_original);
    }
    return compute(sched, graph);
}
