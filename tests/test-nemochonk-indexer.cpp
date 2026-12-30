#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-nemochonk-indexer.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static ggml_context_ptr make_context() {
    return ggml_context_ptr(ggml_init({2*1024*1024, nullptr, true}));
}

// Exercise the common backend allocation guard even on a CPU-only build.
// Simulate exactly the HIP scratch reservation; the normal CPU backend uses
// the reference implementation and does not request this extra space.
static void check_backend_scratch_contract() {
    auto ctx = make_context();
    auto * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 128, 4, 33, 1);
    auto * k = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_Q8_0, 128, 1, 4096, 1);
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 33);
    auto * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 4096, 33);
    auto * ids = llama_nemochonk_indexer_top_k_backend(ctx.get(), q, k, w, mask, 2048, 32);
    ggml_backend_buffer_type mock = {};
    mock.iface.get_alloc_size = [](ggml_backend_buffer_type_t, const ggml_tensor * t) -> size_t {
        return (ggml_nbytes(t) + 127)/128*128 +
               size_t(t->src[1]->ne[2])*t->op_params[GGML_INTERNAL_OP_PARAMS]*sizeof(float);
    };
    GGML_ASSERT(!ggml_op_alloc_size_may_expand(GGML_OP_CUSTOM));
    const size_t expected = ggml_nbytes(ids) + 4096*32*sizeof(float);
    GGML_ASSERT(ggml_backend_buft_get_alloc_size(&mock, ids) == expected);
    printf("PASS backend-local allocation scratch contract: logical=%zu allocated=%zu\n",
            ggml_nbytes(ids), expected);
}

struct indexer_graph {
    ggml_context_ptr ctx = make_context();
    ggml_gallocr_ptr alloc;
    ggml_cgraph * graph;
    ggml_tensor * ids;

    indexer_graph(ggml_backend_t backend, ggml_tensor * q, ggml_tensor * keys,
            ggml_tensor * w, ggml_tensor * mask, int64_t k, int64_t tile, bool build_mask = false, bool backend_tile = false) {
        ids = backend_tile ? llama_nemochonk_indexer_top_k_backend(ctx.get(), q, keys, w, mask, k, tile) : tile ? llama_nemochonk_indexer_top_k_tiled(ctx.get(), q, keys, w, mask, k, tile) :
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
    if (key_type == GGML_TYPE_Q8_0 && streams == 1) {
        for (const int64_t tile : {16, 32, 64, 128}) {
            if (tokens <= tile) {
                continue;
            }
            indexer_graph fused(backend, q, keys, w, mask, top_k, tile, false, true);
            GGML_ASSERT(ggml_backend_supports_op(backend, fused.ids));
            GGML_ASSERT(expected == evaluate(backend, fused));
            printf("PASS backend-local kv=%lld tokens=%lld tile=%lld ties=%d\n",
                    (long long)n_kv, (long long)tokens, (long long)tile, ties);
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
        size_t bytes[3] = {};
        for (int i = 0; i < 3; ++i) {
            indexer_graph b(backend, q, keys, w, mask, 2048, i ? 32 : 0, with_mask, i == 2);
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
        printf("reserve-only backend-local kv=%lld tokens=%lld mask=%d: %.2f MiB (includes inputs), saved=%.2f MiB\n",
                (long long)n_kv, (long long)tokens, with_mask, bytes[2]/1048576.0,
                ((double)bytes[0] - bytes[2])/1048576.0);
        GGML_ASSERT(bytes[2] < bytes[0]);
    }
}

static double median_us(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size()/2];
}

static double sample_us(ggml_backend_t backend, ggml_cgraph * graph) {
    const auto start = std::chrono::steady_clock::now();
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
}

// Alternate paths after graph warmup. Keep timing free of host transfers and
// separate from numerical validation, which reads the results afterwards.
static std::pair<double, double> compare_us(ggml_backend_t backend, ggml_cgraph * left,
        ggml_cgraph * right = nullptr) {
    for (int i = 0; i < 2; ++i) {
        sample_us(backend, left);
        if (right) {
            sample_us(backend, right);
        }
    }
    std::vector<double> a, b;
    for (int i = 0; i < 5; ++i) {
        if (right && i % 2) {
            b.push_back(sample_us(backend, right));
        }
        a.push_back(sample_us(backend, left));
        if (right && i % 2 == 0) {
            b.push_back(sample_us(backend, right));
        }
    }
    return {median_us(a), right ? median_us(b) : 0.0};
}

// Large KV fixtures are filled in row chunks. This avoids holding an extra
// full-precision 500k x 256 array in host RAM during test data generation.
static void set_random_chunked(ggml_tensor * t, uint32_t seed) {
    constexpr int64_t chunk_rows = 4096;
    std::vector<float> data(chunk_rows*t->ne[0]);
    std::vector<uint8_t> quant(chunk_rows*ggml_row_size(t->type, t->ne[0]));
    for (int64_t start = 0; start < ggml_nrows(t); start += chunk_rows) {
        const int64_t count = std::min(chunk_rows, ggml_nrows(t) - start);
        for (int64_t i = 0; i < count*t->ne[0]; ++i) {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            data[i] = float(seed & 0x00ffffff)*(2.0f/16777216.0f) - 1.0f;
        }
        size_t bytes = count*ggml_row_size(t->type, t->ne[0]);
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, data.data(), start*t->nb[1], bytes);
        } else {
            // Tensors in this fixture are contiguous (one row stride).
            GGML_ASSERT(bytes == ggml_quantize_chunk(t->type, data.data(), quant.data(), 0, count, t->ne[0], nullptr));
            ggml_backend_tensor_set(t, quant.data(), start*t->nb[1], bytes);
        }
    }
}

struct attention_graph {
    ggml_context_ptr ctx = make_context();
    ggml_gallocr_ptr alloc;
    ggml_cgraph * graph;
    ggml_tensor * out;
    ggml_tensor * mask = nullptr;
    ggml_tensor * selection = nullptr;

    attention_graph(ggml_backend_t backend, ggml_tensor * q, ggml_tensor * k,
            ggml_tensor * v, ggml_tensor * raw_mask, ggml_tensor * indices, bool sparse,
            ggml_tensor * iq = nullptr, ggml_tensor * ik = nullptr, ggml_tensor * w = nullptr) {
        // Distinct first node per graph to avoid sharing the HIP graph-cache key.
        GGML_ASSERT(q->view_src);
        q = ggml_view_4d(ctx.get(), q->view_src, q->ne[0], q->ne[1], q->ne[2], q->ne[3],
                q->nb[1], q->nb[2], q->nb[3], q->view_offs);
        // A combined graph uses the actual indexer output directly rather
        // than reading selected cells to host and uploading them again.
        if (iq) {
            GGML_ASSERT(ik && w && !indices);
            indices = sparse && iq->ne[2] > 32 ?
                llama_nemochonk_indexer_top_k_backend(ctx.get(), iq, ik, w, raw_mask, 2048, 32) :
                ggml_top_k(ctx.get(), ggml_lightning_indexer(ctx.get(), iq, ik, w, raw_mask), 2048);
        }
        if (sparse) {
            selection = llama_nemochonk_sparse_ids(ctx.get(), indices, raw_mask);
            out = ggml_flash_attn_sparse(ctx.get(), q, k, v, selection, 1.0f/16.0f);
        } else {
            mask = ggml_top_k_mask(ctx.get(), raw_mask, indices, nullptr, nullptr, nullptr);
            out = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, 1.0f/16.0f, 0.0f, 0.0f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
        }
        graph = ggml_new_graph_custom(ctx.get(), 64, false);
        ggml_build_forward_expand(graph, out);
        alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    }
};

static void bench_case(ggml_backend_t backend, int64_t kv, int64_t width, bool short_visible = false) {
    auto inputs = make_context();
    auto * iq = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_F32, 128, 4, width, 1);
    auto * ik = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_Q8_0, 128, 1, kv, 1);
    auto * w = ggml_new_tensor_2d(inputs.get(), GGML_TYPE_F32, 4, width);
    auto * mask = ggml_new_tensor_2d(inputs.get(), GGML_TYPE_F16, kv, width);
    auto * qr = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_F32, 256, 16, width, 1);
    auto * kr = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_Q8_0, 256, 1, kv, 1);
    auto * vr = ggml_dup_tensor(inputs.get(), kr);
    auto * raw_ids = ggml_new_tensor_2d(inputs.get(), GGML_TYPE_I32, 2048, width);
    auto * q = ggml_permute(inputs.get(), qr, 0, 2, 1, 3);
    auto * k = ggml_permute(inputs.get(), kr, 0, 2, 1, 3);
    auto * v = ggml_permute(inputs.get(), vr, 0, 2, 1, 3);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(inputs.get(), backend));
    GGML_ASSERT(buf);
    uint32_t seed = 0x4e454d4f;
    for (auto * t : {iq, ik, w, qr, kr, vr}) {
        set_random_chunked(t, seed++);
    }
    std::vector<ggml_fp16_t> m(kv*width);
    for (int64_t t = 0; t < width; ++t) {
        int64_t limit = short_visible ? 1200 + t : kv - width + t + 1;
        for (int64_t i = 0; i < kv; ++i) {
            // Future/padded cells and holes; only original mask visibility counts.
            m[t*kv + i] = ggml_fp32_to_fp16(i < limit && i % 127 != 0 ? 0.0f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    indexer_graph base(backend, iq, ik, w, mask, 2048, 0);
    const auto ids = evaluate(backend, base);
    if (width > 32) {
        indexer_graph fused(backend, iq, ik, w, mask, 2048, 32, false, true);
        GGML_ASSERT(ggml_backend_supports_op(backend, fused.ids));
        GGML_ASSERT(ids == evaluate(backend, fused));
        const auto times = compare_us(backend, base.graph, fused.graph);
        GGML_ASSERT(ids == evaluate(backend, fused));
        printf("INDEXER kv=%lld width=%lld base_us=%.3f backend32_us=%.3f speedup=%.3f base_mib=%.2f backend32_mib=%.2f exact=1\n",
                (long long)kv, (long long)width, times.first, times.second, times.first/times.second,
                ggml_gallocr_get_buffer_size(base.alloc.get(), 0)/1048576.0,
                ggml_gallocr_get_buffer_size(fused.alloc.get(), 0)/1048576.0);
    } else {
        const auto times = compare_us(backend, base.graph);
        printf("INDEXER kv=%lld width=%lld base_us=%.3f base_mib=%.2f (decode/verify; no tiling)\n",
                (long long)kv, (long long)width, times.first, ggml_gallocr_get_buffer_size(base.alloc.get(), 0)/1048576.0);
    }

    // Actual TOP_K ordering (possibly unordered), not the sorted vector
    // returned by evaluate(). The reference compact list is sorted on CPU;
    // the timed candidate computes the same list entirely on the backend.
    std::vector<int32_t> raw(ggml_nelements(base.ids));
    ggml_backend_tensor_get(base.ids, raw.data(), 0, ggml_nbytes(base.ids));
    std::vector<int32_t> compact = ids;
    int64_t invalid = 0;
    for (int64_t t = 0; t < width; ++t) {
        for (int64_t i = 0; i < 2048; ++i) {
            auto & id = compact[t*2048 + i];
            GGML_ASSERT(id >= 0 && id < kv);
            if (!std::isfinite(ggml_fp16_to_fp32(m[t*kv + id]))) {
                id = -1;
                ++invalid;
            }
        }
        std::sort(compact.begin() + t*2048, compact.begin() + (t+1)*2048,
                [](int32_t a, int32_t b) {
                    return (a < 0 ? INT32_MAX : a) < (b < 0 ? INT32_MAX : b);
                });
    }
    ggml_backend_tensor_set(raw_ids, raw.data(), 0, ggml_nbytes(raw_ids));
    attention_graph dense(backend, q, k, v, mask, raw_ids, false);
    attention_graph sparse(backend, q, k, v, mask, raw_ids, true);
    GGML_ASSERT(ggml_backend_supports_op(backend, dense.out));
    GGML_ASSERT(ggml_backend_supports_op(backend, sparse.out));
    GGML_ASSERT(ggml_backend_supports_op(backend, sparse.selection));
    GGML_ASSERT(ggml_gallocr_alloc_graph(dense.alloc.get(), dense.graph));
    GGML_ASSERT(ggml_gallocr_alloc_graph(sparse.alloc.get(), sparse.graph));
    const auto times = compare_us(backend, dense.graph, sparse.graph);
    std::vector<int32_t> selected(compact.size());
    ggml_backend_tensor_get(sparse.selection, selected.data(), 0, ggml_nbytes(sparse.selection));
    GGML_ASSERT(selected == compact);
    std::vector<float> a(ggml_nelements(dense.out)), b(a.size());
    ggml_backend_tensor_get(dense.out, a.data(), 0, ggml_nbytes(dense.out));
    ggml_backend_tensor_get(sparse.out, b.data(), 0, ggml_nbytes(sparse.out));
    double err = 0.0, energy = 0.0, max_abs = 0.0;
    bool finite = true;
    for (size_t i = 0; i < a.size(); ++i) {
        finite = finite && std::isfinite(a[i]) && std::isfinite(b[i]);
        const double diff = double(a[i]) - b[i];
        err += diff*diff;
        energy += double(a[i])*a[i];
        max_abs = std::max(max_abs, std::abs(diff));
    }
    const double nmse = err/std::max(energy, 1e-30);
    const bool parity = finite && nmse <= 5e-4;
    printf("ATTENTION kv=%lld width=%lld invalid=%lld dense_mask_fa_us=%.3f sparse_filter_fa_us=%.3f speedup=%.3f dense_mib=%.2f sparse_mib=%.2f exact_ids=1 nmse=%.9g max_abs=%.9g parity=%d\n",
            (long long)kv, (long long)width, (long long)invalid, times.first, times.second, times.first/times.second,
            ggml_gallocr_get_buffer_size(dense.alloc.get(), 0)/1048576.0,
            ggml_gallocr_get_buffer_size(sparse.alloc.get(), 0)/1048576.0, nmse, max_abs, parity);
    // Combined graph at target depth (all indexer, selection, FA nodes on
    // one backend). This measures actual allocator lifetimes rather than
    // adding the two isolated reservation figures together.
    if ((kv == 500224 && width >= 128) || (kv == 4096 && width == 33)) {
        attention_graph full_dense(backend, q, k, v, mask, nullptr, false, iq, ik, w);
        attention_graph full_sparse(backend, q, k, v, mask, nullptr, true, iq, ik, w);
        GGML_ASSERT(ggml_gallocr_alloc_graph(full_dense.alloc.get(), full_dense.graph));
        GGML_ASSERT(ggml_gallocr_alloc_graph(full_sparse.alloc.get(), full_sparse.graph));
        const auto whole_times = compare_us(backend, full_dense.graph, full_sparse.graph);
        ggml_backend_tensor_get(full_sparse.selection, selected.data(), 0, ggml_nbytes(full_sparse.selection));
        GGML_ASSERT(selected == compact);
        ggml_backend_tensor_get(full_dense.out, a.data(), 0, ggml_nbytes(full_dense.out));
        ggml_backend_tensor_get(full_sparse.out, b.data(), 0, ggml_nbytes(full_sparse.out));
        double full_err = 0.0, full_energy = 0.0;
        bool full_finite = true;
        for (size_t i = 0; i < a.size(); ++i) {
            full_finite = full_finite && std::isfinite(a[i]) && std::isfinite(b[i]);
            const double diff = double(a[i]) - b[i];
            full_err += diff*diff;
            full_energy += double(a[i])*a[i];
        }
        const double full_nmse = full_err/std::max(full_energy, 1e-30);
        printf("COMBINED kv=%lld width=%lld dense_us=%.3f sparse_us=%.3f speedup=%.3f dense_mib=%.2f sparse_mib=%.2f exact_ids=1 nmse=%.9g parity=%d\n",
                (long long)kv, (long long)width, whole_times.first, whole_times.second,
                whole_times.first/whole_times.second,
                ggml_gallocr_get_buffer_size(full_dense.alloc.get(), 0)/1048576.0,
                ggml_gallocr_get_buffer_size(full_sparse.alloc.get(), 0)/1048576.0,
                full_nmse, full_finite && full_nmse <= 5e-4);
    }
    fflush(stdout);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char * name = "CPU";
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            name = argv[++i];
        } else if (strcmp(argv[i], "--bench") == 0) {
            bench = true;
        } else {
            fprintf(stderr, "usage: %s [--backend CPU|ROCm0|ROCm1] [--bench]\n", argv[0]);
            return 1;
        }
    }
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name(name, nullptr));
    GGML_ASSERT(backend);
    const bool cpu = ggml_backend_is_cpu(backend.get());
    if (cpu) {
        ggml_backend_cpu_set_n_threads(backend.get(), 4);
    }
    printf("backend=%s\n", ggml_backend_name(backend.get()));
    // Auto selection avoids small score allocations and never tiles decode.
    GGML_ASSERT(llama_nemochonk_indexer_auto_tile(500224, 1) == 0);
    GGML_ASSERT(llama_nemochonk_indexer_auto_tile(500224, 4) == 0);
    GGML_ASSERT(llama_nemochonk_indexer_auto_tile(16384, 128) == 0);
    GGML_ASSERT(llama_nemochonk_indexer_auto_tile(32768, 128) == 0);
    GGML_ASSERT(llama_nemochonk_indexer_auto_tile(131072, 128) == 32);
    GGML_ASSERT(llama_nemochonk_indexer_auto_tile(500224, 1024) == 32);
    check_backend_scratch_contract();
    check_case(backend.get(), GGML_TYPE_Q8_0, 4096, 3, 1, 1, false);
    check_case(backend.get(), GGML_TYPE_Q8_0, 4096, 33, 1, 1, false);
    check_case(backend.get(), GGML_TYPE_Q8_0, 4096, 33, 1, 1, true);
    check_case(backend.get(), GGML_TYPE_Q8_0, 4096, 65, 2, 1, false);
    check_case(backend.get(), GGML_TYPE_F16, 4096, 40, 2, 2, true);
    if (!cpu) {
        check_case(backend.get(), GGML_TYPE_Q8_0, 32768, 129, 1, 1, false);
    }
    check_reserve(backend.get(), 128);
    check_reserve(backend.get(), 1024);
    if (bench) {
        printf("Nemo shapes: indexer 128D x 4, attention 256D x 16:1, top_k=2048, Q8_0 KV\n");
        printf("Sparse includes the actual backend filter/sort; target-depth combined graphs include the indexer too.\n");
        bench_case(backend.get(), 4096, 4, true);
        if (cpu) {
            // Validate the combined graph with the CPU reference too, so this
            // catches composition/allocator errors without an AMD device.
            bench_case(backend.get(), 4096, 33, true);
        } else {
            for (int64_t kv : {16384, 131072, 500224}) {
                for (int64_t width : {1, 4, 128}) {
                    bench_case(backend.get(), kv, width);
                }
            }
            // One target-depth, full-size ubatch; do not run a full matrix
            // of expensive 1024-query cases.
            bench_case(backend.get(), 500224, 1024);
        }
    }
    return 0;
}
