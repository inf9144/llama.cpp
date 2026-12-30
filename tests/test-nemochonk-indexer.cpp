#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "../src/llama-nemochonk-indexer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static ggml_context_ptr make_context() {
    return ggml_context_ptr(ggml_init({2*1024*1024, nullptr, true}));
}

struct indexer_graph {
    ggml_context_ptr ctx = make_context();
    ggml_gallocr_ptr alloc;
    ggml_cgraph * graph;
    ggml_tensor * ids;

    indexer_graph(ggml_backend_t backend, ggml_tensor * q, ggml_tensor * keys,
            ggml_tensor * w, ggml_tensor * mask, int64_t k, int64_t tile, bool build_mask = false) {
        ids = tile ? llama_nemochonk_indexer_top_k_tiled(ctx.get(), q, keys, w, mask, k, tile) :
            ggml_top_k(ctx.get(), ggml_lightning_indexer(ctx.get(), q, keys, w, mask), k);
        graph = ggml_new_graph_custom(ctx.get(), 512, false);
        ggml_tensor * out = ids;
        if (build_mask) {
            // Reserve the downstream dense attention mask too, not just the
            // selection. An indexer tile optimizes only the score intermediate.
            GGML_ASSERT(mask->ne[3] == ids->ne[3]);
            out = ggml_top_k_mask(ctx.get(), mask, ids, nullptr, nullptr, nullptr);
        }
        ggml_build_forward_expand(graph, out);
        alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    }
};

static void set_random(ggml_tensor * t, std::mt19937 & rng) {
    std::vector<float> data(ggml_nelements(t));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto & v : data) {
        v = dist(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<uint8_t> quant(ggml_nbytes(t));
        size_t bytes = ggml_quantize_chunk(t->type, data.data(), quant.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
        GGML_ASSERT(bytes == quant.size());
        ggml_backend_tensor_set(t, quant.data(), 0, bytes);
    }
}

static std::vector<int32_t> evaluate(ggml_backend_t backend, indexer_graph & branch) {
    GGML_ASSERT(ggml_gallocr_alloc_graph(branch.alloc.get(), branch.graph));
    GGML_ASSERT(ggml_backend_graph_compute(backend, branch.graph) == GGML_STATUS_SUCCESS);
    std::vector<int32_t> ids(ggml_nelements(branch.ids));
    ggml_backend_tensor_get(branch.ids, ids.data(), 0, ggml_nbytes(branch.ids));
    const auto k = branch.ids->ne[0];
    // TOP_K promises the set of indices, not the output order (ROCm radix
    // emits greater-than-threshold indices in atomic scheduling order).
    for (size_t i = 0; i < ids.size(); i += k) {
        std::sort(ids.begin() + i, ids.begin() + i + k);
        GGML_ASSERT(std::adjacent_find(ids.begin() + i, ids.begin() + i + k) == ids.begin() + i + k);
    }
    return ids;
}

static void check_case(ggml_backend_t backend, ggml_type key_type, int64_t n_kv, int64_t tokens,
        int64_t streams, int64_t mask_streams, bool ties) {
    auto inputs = make_context();
    auto * q = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_F32, 128, 4, tokens, streams);
    auto * keys = ggml_new_tensor_4d(inputs.get(), key_type, 128, 1, n_kv, streams);
    auto * w = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_F32, 4, tokens, 1, streams);
    auto * mask = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_F16, n_kv, tokens, 1, mask_streams);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(inputs.get(), backend));
    GGML_ASSERT(buf);
    std::mt19937 rng(42);
    set_random(q, rng);
    set_random(keys, rng);
    set_random(w, rng);
    if (ties) {
        std::vector<float> zero(ggml_nelements(w), 0.0f);
        ggml_backend_tensor_set(w, zero.data(), 0, ggml_nbytes(w));
    }
    std::vector<ggml_fp16_t> m(ggml_nelements(mask));
    for (int64_t s = 0; s < mask_streams; ++s) {
        for (int64_t t = 0; t < tokens; ++t) {
            for (int64_t i = 0; i < n_kv; ++i) {
                // Both rows with fewer than K visible cells and rows with >K.
                const bool valid = i < n_kv/3 + 32*t + 5*s && i % 23 != 0;
                m[(s*tokens + t)*n_kv + i] = ggml_fp32_to_fp16(valid ? 0.0f : -std::numeric_limits<float>::infinity());
            }
        }
    }
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    constexpr int64_t top_k = 2048;
    indexer_graph baseline(backend, q, keys, w, mask, top_k, 0);
    const auto expected = evaluate(backend, baseline);
    for (const int64_t tile : {16, 32, 64, 128}) {
        indexer_graph candidate(backend, q, keys, w, mask, top_k, tile);
        const auto actual = evaluate(backend, candidate);
        GGML_ASSERT(expected.size() == actual.size());
        if (expected != actual) {
            const auto it = std::mismatch(expected.begin(), expected.end(), actual.begin());
            fprintf(stderr, "mismatch: %s kv=%lld tokens=%lld streams=%lld tile=%lld at row=%lld\n",
                    ggml_type_name(key_type), (long long)n_kv, (long long)tokens, (long long)streams,
                    (long long)tile, (long long)((it.first - expected.begin())/top_k));
            GGML_ABORT("tiled indexer changed the selected cells");
        }
    }
    printf("PASS %s kv=%lld tokens=%lld streams=%lld mask_streams=%lld ties=%d\n",
            ggml_type_name(key_type), (long long)n_kv, (long long)tokens, (long long)streams, (long long)mask_streams, ties);
}

static void check_reserve(ggml_backend_t backend, int64_t tokens) {
    constexpr int64_t n_kv = 500224; // padded 500k context, no actual allocation
    auto inputs = make_context();
    auto * q = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_F32, 128, 4, tokens, 1);
    auto * keys = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_Q8_0, 128, 1, n_kv, 1);
    auto * w = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_F32, 4, tokens, 1, 1);
    auto * mask = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_F16, n_kv, tokens, 1, 1);
    for (auto * t : {q, keys, w, mask}) {
        ggml_set_input(t);
    }
    for (bool with_mask : {false, true}) {
        size_t bytes[2] = {};
        for (int i = 0; i < 2; ++i) {
            indexer_graph b(backend, q, keys, w, mask, 2048, i ? 32 : 0, with_mask);
            ggml_gallocr_reserve_n_size(b.alloc.get(), b.graph, nullptr, nullptr, &bytes[i]);
            if (i) {
                for (int j = 0; j < ggml_graph_n_nodes(b.graph); ++j) {
                    const auto * node = ggml_graph_node(b.graph, j);
                    if (node->op == GGML_OP_LIGHTNING_INDEXER) {
                        GGML_ASSERT(node->ne[1] <= 32);
                    }
                }
            }
        }
        printf("reserve-only kv=%lld tokens=%lld downstream_mask=%d: dense=%.2f tiled=%.2f saved=%.2f MiB (includes inputs)\n",
                (long long)n_kv, (long long)tokens, with_mask, bytes[0]/1048576.0,
                bytes[1]/1048576.0, ((double)bytes[0] - bytes[1])/1048576.0);
        GGML_ASSERT(bytes[1] < bytes[0]);
    }
}

int main(int argc, char ** argv) {
    const char * name = "CPU";
    if (argc == 3 && strcmp(argv[1], "--backend") == 0) {
        name = argv[2];
    } else if (argc != 1) {
        fprintf(stderr, "usage: %s [--backend CPU|ROCm0|ROCm1]\n", argv[0]);
        return 1;
    }
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name(name, nullptr));
    GGML_ASSERT(backend);
    const bool cpu = ggml_backend_is_cpu(backend.get());
    if (cpu) {
        ggml_backend_cpu_set_n_threads(backend.get(), 4);
    }
    printf("backend=%s\n", ggml_backend_name(backend.get()));
    check_case(backend.get(), GGML_TYPE_Q8_0, 4096, 3, 1, 1, false);
    check_case(backend.get(), GGML_TYPE_Q8_0, 4096, 33, 1, 1, false);
    check_case(backend.get(), GGML_TYPE_Q8_0, 4096, 65, 2, 1, false);
    check_case(backend.get(), GGML_TYPE_F16, 4096, 40, 2, 2, true);
    if (!cpu) {
        check_case(backend.get(), GGML_TYPE_Q8_0, 32768, 129, 1, 1, false);
    }
    check_reserve(backend.get(), 128);
    check_reserve(backend.get(), 1024);
    return 0;
}
