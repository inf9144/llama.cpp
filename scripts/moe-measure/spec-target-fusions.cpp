#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string_view>
#include <unistd.h>

namespace {

bool matches(std::string_view mode, const ggml_op * ops, int count) {
    if (mode == "gdn-conv") {
        const auto contains = [ops, count](ggml_op op) {
            return std::find(ops, ops + count, op) != ops + count;
        };
        return (contains(GGML_OP_GATED_DELTA_NET) && contains(GGML_OP_RMS_NORM)) ||
               (contains(GGML_OP_SSM_CONV) && contains(GGML_OP_CPY));
    }
    return mode == "hc-post" && count == 3 &&
           ops[0] == GGML_OP_UNARY && ops[1] == GGML_OP_SCALE && ops[2] == GGML_OP_DSV4_HC_POST;
}

bool hc_norm(const ggml_tensor * tensor) {
    if (tensor->op != GGML_OP_RMS_NORM || tensor->ne[1] != 4 ||
            std::strncmp(tensor->name, "norm-", 5) != 0) {
        return false;
    }
    const auto * residual = tensor->src[0];
    const auto * ple = residual->src[1];
    return std::strncmp(residual->name, "hc_init", 7) == 0 ||
           std::strncmp(residual->name, "hc_combine-", 11) == 0 ||
           std::strncmp(residual->name, "l_last-", 7) == 0 ||
           (residual->op == GGML_OP_ADD && ple && ple->op == GGML_OP_ADD &&
            std::strncmp(ple->src[1]->name, "ple_conv_out-", 13) == 0);
}

} // namespace

extern "C" bool ggml_can_fuse_subgraph_ext(const ggml_cgraph * graph, const int * nodes, int count,
        const ggml_op * ops, const int * outputs, int output_count) {
    static const auto original = reinterpret_cast<decltype(&ggml_can_fuse_subgraph_ext)>(
            dlsym(RTLD_NEXT, "ggml_can_fuse_subgraph_ext"));
    if (!original) {
        std::fputs("spec target fusions: cannot resolve the fusion check\n", stderr);
        std::abort();
    }
    const bool eligible = original(graph, nodes, count, ops, outputs, output_count);
    static const char * mode = std::getenv("LLAMA_SPEC_TARGET_FUSION");
    static const char * ready = std::getenv("LLAMA_SPEC_VERIFY_TRACE");
    if (!eligible || !mode || !matches(mode, ops, count) || !ready || access(ready, F_OK) != 0) {
        return eligible;
    }
    std::fprintf(stderr, "spec target fusions: bypassed %s\n", mode);
    return false;
}

extern "C" void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, ggml_tensor * tensor,
        ggml_backend_t backend) {
    static const auto original = reinterpret_cast<decltype(&ggml_backend_sched_set_tensor_backend)>(
            dlsym(RTLD_NEXT, "ggml_backend_sched_set_tensor_backend"));
    if (!original) {
        std::fputs("spec target fusions: cannot resolve scheduler placement\n", stderr);
        std::abort();
    }
    static const char * mode = std::getenv("LLAMA_SPEC_TARGET_FUSION");
    if (mode && std::strcmp(mode, "hc-norm-placement") == 0 && hc_norm(tensor)) {
        std::fputs("spec target fusions: bypassed hc-norm-placement\n", stderr);
        return;
    }
    original(sched, tensor, backend);
}
