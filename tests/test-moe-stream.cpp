#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-moe.h"
#include "../src/llama-moe-cache-policy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <numeric>
#include <random>
#include <vector>

// The physical bank deliberately has fewer slots than the logical expert space.
// Both kernels read exactly the same quantized matrices. All activation values
// are exactly representable in BF16 and Q8, isolating address/routing correctness.
struct fixture {
    static constexpr int experts = 67, slots = 24, used = 4;
    int m = 128;
    int k = 256;
    ggml_backend_t backend;
    ggml_tensor * weights, * bank, * stage, * addresses, * active;
    std::vector<uint8_t> host;
    std::vector<uint8_t> poison;
    std::vector<int32_t> counts;
    std::vector<std::vector<int32_t>> packets;
    std::vector<std::vector<uint64_t>> maps;
    int stage_width;
    bool all_temporary;
    ggml_moe_pipeline pipeline = {};
    size_t stage_span = 0;

    static bool prepare(void * userdata, int32_t p, ggml_moe_packet * out) {
        return static_cast<fixture *>(userdata)->prepare(p, out);
    }
    bool prepare(int32_t p, ggml_moe_packet * out) {
        if (size_t(p) == packets.size()) return false;
        auto & map = maps[p];
        const auto & selected = packets[p];
        const int lane = pipeline.context ? p%2 : 0;
        auto upload = [&](ggml_tensor * dst, const void * src, size_t offset, size_t bytes) {
            if (pipeline.context) pipeline.upload(pipeline.context, dst, src, offset, bytes);
            else ggml_backend_tensor_set_async(backend, dst, src, offset, bytes);
        };
        if (pipeline.context) pipeline.packet_begin(pipeline.context, lane);
        std::fill(map.begin(), map.end(), 0);
        int max_tokens = 0, rows = 0;
        if (p > 0) {
            // Model reuse of a larger / differently quantized matrix. 0xff is
            // a NaN half scale in the native down formats, not neutral padding.
            upload(stage, poison.data(), lane*stage_span, poison.size());
        }
        for (size_t i = 0; i < selected.size(); ++i) {
            const int e = selected[i];
            if (p == 0) {
                map[e] = uintptr_t(bank->data) + size_t(slots - 1 - e/3)*bank->nb[2];
            } else {
                upload(stage, host.data() + size_t(e)*weights->nb[2], lane*stage_span + i*weights->nb[2], weights->nb[2]);
                map[e] = uintptr_t(stage->data) + lane*stage_span + i*weights->nb[2];
            }
            max_tokens = std::max(max_tokens, counts[e]); rows += counts[e];
        }
        upload(addresses, map.data(), lane*experts*sizeof(uint64_t), map.size()*sizeof(uint64_t));
        if (!selected.empty()) upload(active, selected.data(), lane*experts*sizeof(int32_t), selected.size()*sizeof(int32_t));
        *out = {(const uint64_t *) addresses->data + lane*experts, (const int32_t *) active->data + lane*experts, int32_t(selected.size()), max_tokens, rows,
                p > 0 ? (char *) stage->data + lane*stage_span + selected.size()*weights->nb[2] : nullptr,
                p > 0 ? weights->nb[2] : 0, nullptr, nullptr};
        if (pipeline.context) pipeline.packet_end(pipeline.context, lane, out);
        return true;
    }

    void run(ggml_type type, int tokens, bool broadcast, int packet_width, bool temporary, size_t seed, int columns = 256, int output_rows = 128) {
        k = columns; m = output_rows;
        const bool verify = tokens <= 8;
        stage_width = packet_width; all_temporary = temporary;
        ggml_context_ptr ctx(ggml_init({64*ggml_tensor_overhead() + 3*ggml_graph_overhead(), nullptr, true}));
        weights = ggml_new_tensor_3d(ctx.get(), type, k, m, experts);
        const int lanes = pipeline.context ? 2 : 1;
        stage_span = (stage_width + 1)*weights->nb[2];
        stage = temporary ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, lanes*stage_span) :
            ggml_new_tensor_3d(ctx.get(), type, k, m, lanes*(stage_width + 1));
        bank = ggml_new_tensor_3d(ctx.get(), type, k, m, temporary ? used : slots);
        if (temporary) {
            // Remote-owner execution uses only a typed view of bounded scratch.
            // No full working bank is allocated or passed to the scheduler.
            bank->view_src = stage;
        }
        addresses = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, lanes*experts);
        active = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, lanes*experts);
        auto * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, broadcast ? 1 : used, tokens);
        auto * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, used, tokens);
        auto * ticket = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
        auto * reference = ggml_mul_mat_id(ctx.get(), weights, x, ids);
        auto * actual = ggml_mul_mat_id_stream(ctx.get(), bank, x, ids, ticket, {&fixture::prepare, this, experts});
        ggml_tensor * decode = nullptr;
        if (verify) {
            for (int t = 0; t < tokens; ++t) {
                auto * xi = ggml_view_3d(ctx.get(), x, k, x->ne[1], 1, x->nb[1], x->nb[2], t*x->nb[2]);
                auto * ii = ggml_view_2d(ctx.get(), ids, used, 1, ids->nb[1], t*ids->nb[1]);
                auto * yi = ggml_mul_mat_id(ctx.get(), weights, xi, ii);
                decode = decode ? ggml_concat(ctx.get(), decode, yi, 2) : yi;
            }
        }
        GGML_ASSERT(ggml_moe_stream_weight_supported(weights) && ggml_moe_stream_weight_supported(bank));
        GGML_ASSERT(ggml_backend_supports_op(backend, actual));
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        GGML_ASSERT(buffer);
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_clear(buffer.get(), 0);
        if (temporary) GGML_ASSERT(bank->data == stage->data && bank->buffer == stage->buffer);
        poison.assign(stage_span, 0xff);

        std::mt19937 gen(seed);
        std::vector<float> wf(ggml_nelements(weights)), importance(k, 1.0f);
        for (auto & v : wf) v = (int(gen() % 255) - 127) / 128.0f;
        host.resize(ggml_nbytes(weights));
        ggml_quantize_chunk(type, wf.data(), host.data(), 0, m*experts, k, importance.data());
        ggml_backend_tensor_set(weights, host.data(), 0, host.size());
        for (int e = 0; e < experts; e += 3) {
            if (!temporary) ggml_backend_tensor_set(bank, host.data() + size_t(e)*weights->nb[2], size_t(slots - 1 - e/3)*bank->nb[2], bank->nb[2]);
        }
        std::vector<float> input(ggml_nelements(x));
        for (size_t i = 0; i < input.size(); ++i) input[i] = i % 32 == 0 ? 127.0f/16 : (int(gen() % 255) - 127)/16.0f;
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
        std::vector<int32_t> routing(ggml_nelements(ids));
        counts.assign(experts, 0);
        for (int t = 0; t < tokens; ++t) for (int u = 0; u < used; ++u) {
            const int e = (t*37 + (used-u)*11) % experts;
            routing[t*used + u] = e; ++counts[e];
        }
        ggml_backend_tensor_set(ids, routing.data(), 0, ggml_nbytes(ids));
        packets.assign(1, {});
        std::vector<int32_t> misses;
        for (int e = experts-1; e >= 0; --e) {
            if (!counts[e]) continue;
            if (e % 3 == 0 && !all_temporary) packets[0].push_back(e);
            else misses.push_back(e);
        }
        for (size_t first = 0; first < misses.size(); first += stage_width) {
            packets.emplace_back(misses.begin() + first, misses.begin() + std::min(first + stage_width, misses.size()));
        }
        maps.assign(packets.size(), std::vector<uint64_t>(experts));
        for (auto * out : {reference, actual, decode}) {
            if (!out) continue;
            ggml_cgraph * graph = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(graph, out);
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
        }
        // Check the final partial packet as well as kernel finiteness. The CPU
        // oracle checks the same contract even though it reads only logical K.
        std::vector<uint8_t> guard(weights->nb[2], 0xff);
        const int last_lane = pipeline.context ? (packets.size() - 1)%2 : 0;
        ggml_backend_tensor_get(stage, guard.data(), last_lane*stage_span + packets.back().size()*weights->nb[2], guard.size());
        GGML_ASSERT(std::all_of(guard.begin(), guard.end(), [](uint8_t value) { return value == 0; }));
        std::vector<float> a(ggml_nelements(actual)), r(a.size());
        ggml_backend_tensor_get(actual, a.data(), 0, ggml_nbytes(actual));
        ggml_backend_tensor_get(reference, r.data(), 0, ggml_nbytes(reference));
        double error = 0, energy = 0, max_error = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            GGML_ASSERT(std::isfinite(a[i]) && std::isfinite(r[i]));
            const double d = double(a[i]) - r[i]; error += d*d; energy += double(r[i])*r[i]; max_error = std::max(max_error, std::abs(d));
        }
        const double nmse = error / std::max(energy, 1e-30);
        printf("%s %s K=%d tokens=%d broadcast=%d packet=%d all_stage=%d packets=%zu NMSE=%.9g max_abs=%.9g\n",
            ggml_backend_name(backend), ggml_type_name(type), k, tokens, broadcast, stage_width, all_temporary, packets.size(), nmse, max_error);
        fflush(stdout);
        if (verify) {
            // Neither GPU result is an oracle: decode all quantized weights on
            // CPU, then accumulate each routed dot product in double precision.
            std::vector<float> d(a.size()), row_weights(k);
            ggml_backend_tensor_get(decode, d.data(), 0, ggml_nbytes(decode));
            double error_verify = 0, error_stream = 0, error_decode = 0, error_consistency = 0, oracle_energy = 0;
            for (int t = 0; t < tokens; ++t) for (int u = 0; u < used; ++u) for (int row = 0; row < m; ++row) {
                const size_t offset = size_t(routing[t*used + u])*weights->nb[2] + row*weights->nb[1];
                ggml_get_type_traits(type)->to_float(host.data() + offset, row_weights.data(), k);
                const auto * values = input.data() + (t*x->ne[1] + (broadcast ? 0 : u))*k;
                double expected = 0;
                for (int col = 0; col < k; ++col) expected += double(row_weights[col])*values[col];
                const int i = (t*used + u)*m + row;
                const double v = double(r[i]) - expected, s = double(a[i]) - expected, dc = double(d[i]) - expected;
                const double consistent = double(r[i]) - d[i];
                GGML_ASSERT(std::isfinite(d[i]));
                error_verify += v*v; error_stream += s*s; error_decode += dc*dc; error_consistency += consistent*consistent;
                oracle_energy += expected*expected;
            }
            const double norm = std::max(oracle_energy, 1e-30);
            printf("%s %s verify oracle: verify=%.9g stream=%.9g decode=%.9g decode_vs_verify=%.9g (NMSE)\n",
                ggml_backend_name(backend), ggml_type_name(type), error_verify/norm, error_stream/norm, error_decode/norm, error_consistency/norm);
            fflush(stdout);
            GGML_ASSERT(error_verify/norm < 1e-10 && error_stream/norm < 1e-10 && error_decode/norm < 1e-10 && error_consistency/norm < 1e-10);
        }
        GGML_ASSERT(nmse < 1e-10);
    }
};

struct lookup_fixture {
    static constexpr int experts = 13, slots = 8, k = 256, m = 128, used = 2;
    int tokens = 4;
    ggml_backend_t backend;
    ggml_moe_pipeline pipeline = {};
    ggml_tensor * map;
    ggml_tensor * updates;
    ggml_tensor * bank;
    moe_cache_policy policy;
    std::vector<int32_t> maps = std::vector<int32_t>(2*experts, -1);
    std::vector<uint8_t> weights;
    uint64_t clock = 0;
    int hits = 0, misses = 0, cross_layer_evictions = 0;
    bool sparse_updates = false;
    bool split_lookup = false;
    std::vector<int32_t> update_data;

    void progress(const char * phase, int step = -1) const {
        printf("%s lookup progress: tokens=%d sparse_updates=%d split=%d step=%d phase=%s\n",
            ggml_backend_name(backend), tokens, sparse_updates, split_lookup, step, phase);
    }

    static void resolve(void * userdata, int32_t il, const int32_t * ids, int32_t count, bool miss) {
        auto & f = *(lookup_fixture *) userdata;
        std::vector<moe_cache_policy::fill> fills;
        size_t n_hit;
        const auto before = f.maps;
        GGML_ASSERT(f.policy.plan(il, ids, count, fills, n_hit, f.clock, true, f.clock, miss));
        if (!miss) { ++f.hits; return; }
        ++f.misses;
        for (int e = 0; e < experts; ++e) {
            const int index = (1 - il)*experts + e;
            f.cross_layer_evictions += before[index] >= 0 && f.maps[index] < 0;
        }
        std::vector<ggml_moe_upload> uploads;
        auto upload = [&](ggml_tensor * dst, const void * src, size_t offset, size_t bytes) {
            if (f.sparse_updates) uploads.push_back({dst, src, offset, bytes});
            else f.pipeline.upload(f.pipeline.context, dst, src, offset, bytes);
        };
        for (auto fill : fills) {
            upload(f.bank,
                f.weights.data() + (il*experts + fill.expert)*f.bank->nb[2], fill.slot*f.bank->nb[2], f.bank->nb[2]);
        }
        if (f.sparse_updates) {
            f.update_data.assign(1 + 2*f.policy.changed.size(), 0);
            f.update_data[0] = int32_t(f.policy.changed.size());
            for (size_t i = 0; i < f.policy.changed.size(); ++i) {
                const int32_t index = f.policy.changed[i];
                f.update_data[1 + 2*i] = index;
                f.update_data[2 + 2*i] = f.maps[index];
            }
            upload(f.updates, f.update_data.data(), 0, f.update_data.size()*sizeof(int32_t));
        } else {
            upload(f.map, f.maps.data(), 0, ggml_nbytes(f.map));
        }
        if (f.sparse_updates) f.pipeline.upload_batch(f.pipeline.context, uploads.data(), uploads.size());
    }

    void run(ggml_moe_pipeline_init_t init) {
        progress("pipeline-init");
        if (!init(backend, 2, &resolve, this, &pipeline)) return;
        if (!pipeline.device_lookup) {
            printf("%s device lookup tests SKIPPED: stream-signal graph support unavailable\n", ggml_backend_name(backend));
            pipeline.destroy(pipeline.context);
            return;
        }
        progress("fixture-setup");
        ggml_context_ptr ctx(ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
        map = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, 2*experts);
        updates = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1 + 4*GGML_MOE_LOOKUP_MAX_SELECTED);
        bank = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, k, m, slots + 1);
        auto * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, used, tokens);
        ggml_tensor * ids[2], * out[2];
        auto * graph = ggml_new_graph(ctx.get());
        for (int il = 0; il < 2; ++il) {
            ids[il] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, used*tokens);
            auto * view = ggml_view_2d(ctx.get(), map, 1, experts, sizeof(int32_t), il*experts*sizeof(int32_t));
            auto * selected = ggml_moe_cache_lookup(ctx.get(), view, ids[il], pipeline.lookup_job(pipeline.context, il), sparse_updates ? updates : nullptr);
            auto * input = x;
            if (split_lookup) {
                ggml_moe_set_lookup_stage(selected, GGML_MOE_LOOKUP_PUBLISH);
                ggml_build_forward_expand(graph, selected);
                input = ggml_scale(ctx.get(), x, 0.5f);
                ggml_build_forward_expand(graph, input);
                selected = ggml_moe_cache_finish(ctx.get(), selected, input);
            }
            out[il] = ggml_mul_mat_id(ctx.get(), bank, input, ggml_reshape_2d(ctx.get(), selected, used, tokens));
            ggml_set_output(out[il]);
            ggml_build_forward_expand(graph, out[il]);
        }
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        GGML_ASSERT(buffer);
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_clear(buffer.get(), 0);
        ggml_backend_tensor_set(map, maps.data(), 0, ggml_nbytes(map));
        policy.init(2, experts, slots);
        for (int il = 0; il < 2; ++il) policy.slot_map[il] = maps.data() + il*experts;
        std::vector<float> source(2*experts*k*m), input(k*used*tokens);
        for (size_t i = 0; i < source.size(); ++i) source[i] = (int(i%251) - 125)/128.0f;
        for (size_t i = 0; i < input.size(); ++i) input[i] = i%32 == 0 ? 127.0f/16 : (int(i%127) - 63)/16.0f;
        weights.resize(2*experts*bank->nb[2]);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, source.data(), weights.data(), 0, 2*experts*m, k, nullptr);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(weights.data(), source.data(), source.size());
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
        double worst = 0;
        for (int step = 0; step < 12; ++step) {
            clock = (step + 1)*32;
            std::vector<int32_t> routing[2];
            for (int il = 0; il < 2; ++il) {
                routing[il].resize(used*tokens);
                const int period = il == 0 && step >= 4 ? 3 : 2;
                for (int t = 0; t < tokens; ++t) for (int u = 0; u < used; ++u) routing[il][t*used + u] = (3*(step/2) + 2*(t%period) + u)%experts;
                ggml_backend_tensor_set(ids[il], routing[il].data(), 0, ggml_nbytes(ids[il]));
            }
            pipeline.begin(pipeline.context);
            progress("graph-compute", step);
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            progress("pipeline-flush", step);
            pipeline.flush(pipeline.context);
            progress("readback", step);
            std::vector<int32_t> actual_map(maps.size());
            ggml_backend_tensor_get(map, actual_map.data(), 0, ggml_nbytes(map));
            GGML_ASSERT(actual_map == maps);
            for (int il = 0; il < 2; ++il) {
                std::vector<float> actual(m*used*tokens);
                ggml_backend_tensor_get(out[il], actual.data(), 0, ggml_nbytes(out[il]));
                double error = 0, energy = 0;
                for (int t = 0; t < tokens; ++t) for (int u = 0; u < used; ++u) for (int row = 0; row < m; ++row) {
                    double expected = 0;
                    const int e = il*experts + routing[il][t*used + u];
                    for (int col = 0; col < k; ++col) expected += double(source[(e*m + row)*k + col])*input[(t*used + u)*k + col];
                    if (split_lookup) expected *= 0.5;
                    const double value = actual[(t*used + u)*m + row];
                    GGML_ASSERT(std::isfinite(value));
                    error += (value - expected)*(value - expected); energy += expected*expected;
                }
                worst = std::max(worst, error/std::max(energy, 1e-30));
            }
        }
        GGML_ASSERT(hits > 0 && misses > 0 && hits + misses == 24 && (tokens == 1 || cross_layer_evictions > 0) && worst < 1e-10);
        printf("%s device lookup: tokens=%d sparse_updates=%d split=%d hits=%d misses=%d cross-layer-evictions=%d, cold/admission and 12 graph calls with capture/replay, NMSE=%g\n",
            ggml_backend_name(backend), tokens, sparse_updates, split_lookup, hits, misses, cross_layer_evictions, worst);
        progress("pipeline-destroy");
        pipeline.destroy(pipeline.context);
    }
};

// One repeatable Verify-width layer using the real service, cache policy,
// pinned stage pool and split lookup. No model, router or server is required.
struct handoff_fixture {
    static constexpr int experts = 512, slots = 28, used = 10, tokens = 4, repeats = 64;
    static constexpr int hidden = 2560, ff = 640, max_misses = 8;
    static constexpr int expert_stride = 13; // Keep source ranges disjoint, as with scattered production misses.
    static constexpr int miss_counts[] = {1, 3, max_misses};
    struct step {
        int swapped;
        int misses;
        bool compact;
        bool timed;
        bool check;
    };
    struct record {
        ggml_moe_handoff_sample service = {};
        int misses = 0;
        int64_t plan_begin = 0, plan_end = 0, upload_begin = 0, upload_end = 0;
        size_t bytes = 0;
        size_t ranges = 0;
        size_t h2d_bytes = 0;
    };
    ggml_moe_pipeline pipeline = {};
    moe_cache_policy policy;
    std::vector<int32_t> map = std::vector<int32_t>(experts, -1);
    ggml_tensor * bank[3];
    ggml_tensor * updates;
    ggml_tensor * scratch = nullptr;
    std::vector<uint8_t> weights[3];
    std::vector<moe_cache_policy::fill> fills;
    std::vector<int32_t> patch;
    std::vector<ggml_moe_upload> uploads;
    std::vector<record> records;
    std::vector<step> steps;

    static void resolve(void * userdata, int32_t layer, const int32_t * ids, int32_t count, bool miss) {
        auto & f = *(handoff_fixture *) userdata;
        GGML_ASSERT(layer == 0 && count == used*tokens && miss);
        const size_t round = f.records.size();
        GGML_ASSERT(round < f.steps.size());
        const auto & step = f.steps[round];
        auto & r = f.records.emplace_back();
        r.misses = step.misses;
        size_t hits;
        if (!f.scratch) r.plan_begin = ggml_time_us();
        GGML_ASSERT(f.policy.plan(layer, ids, count, f.fills, hits, round*tokens, true, round*tokens));
        if (!f.scratch) r.plan_end = ggml_time_us();
        GGML_ASSERT(f.fills.size() == size_t(r.misses) && hits + f.fills.size() == slots);
        f.uploads.clear();
        for (int i = 0; i < 3; ++i) {
            const size_t bytes = f.bank[i]->nb[2];
            for (auto fill : f.fills) {
                const int expert = fill.expert/expert_stride;
                GGML_ASSERT(fill.expert % expert_stride == 0 && expert < slots + max_misses);
                f.uploads.push_back({f.bank[i], f.weights[i].data() + expert*bytes, fill.slot*bytes, bytes});
                r.bytes += bytes;
            }
        }
        f.patch.clear();
        f.patch.push_back(int32_t(f.policy.changed.size()));
        for (int32_t index : f.policy.changed) {
            f.patch.push_back(index);
            f.patch.push_back(f.map[index]);
        }
        const size_t patch_bytes = f.patch.size()*sizeof(int32_t);
        f.uploads.push_back({f.updates, f.patch.data(), 0, patch_bytes});
        r.bytes += patch_bytes;
        r.ranges = f.uploads.size();
        if (!f.scratch) r.upload_begin = ggml_time_us();
        if (step.compact) {
            r.h2d_bytes = f.pipeline.upload_compact(f.pipeline.context, f.scratch, f.uploads.data(), f.uploads.size());
        } else {
            f.pipeline.upload_batch(f.pipeline.context, f.uploads.data(), f.uploads.size());
            r.h2d_bytes = r.bytes;
        }
        if (!f.scratch) r.upload_end = ggml_time_us();
    }

    void run(ggml_backend_t backend, ggml_moe_pipeline_init_t init, bool bench) {
        GGML_ASSERT(init(backend, 1, resolve, this, &pipeline) && pipeline.device_lookup);
        GGML_ASSERT(pipeline.set_handoff_observer && "--handoff-trace requires LLAMA_MOE_MEASURE=ON");
        GGML_ASSERT(!bench || pipeline.upload_compact);
        steps.push_back({0, slots, false, false, false});
        auto add_block = [&](int misses, int count, bool compact, bool timed, bool check) {
            // Each even-length block ends on the original expert set.
            for (int i = 0; i < count; ++i) {
                steps.push_back({i % 2 == 0 ? misses : 0, misses, compact, timed, check && i == 0});
            }
        };
        for (int misses : miss_counts) {
            if (bench) {
                constexpr int block = 8;
                add_block(misses, block, false, false, true);
                add_block(misses, block, true, false, true);
                for (int i = 0; i < repeats/block; ++i) {
                    const bool compact_first = i % 2 != 0;
                    add_block(misses, block, compact_first, true, false);
                    add_block(misses, block, !compact_first, true, false);
                }
            } else {
                add_block(misses, repeats, false, false, false);
            }
        }
        policy.init(1, experts, slots);
        policy.slot_map[0] = map.data();
        fills.reserve(slots);
        patch.reserve(1 + 4*slots);
        uploads.reserve(3*slots + 1);
        records.reserve(steps.size());
        if (!bench) {
            pipeline.set_handoff_observer(pipeline.context, [](void * userdata, const ggml_moe_handoff_sample * s) {
                auto & records = ((handoff_fixture *) userdata)->records;
                GGML_ASSERT(s->layer == 0 && s->version == records.size());
                records.back().service = *s;
            });
        }

        ggml_context_ptr ctx(ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
        auto * c = ctx.get();
        auto * device_map = ggml_new_tensor_2d(c, GGML_TYPE_I32, 1, experts);
        auto * ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, used*tokens);
        auto * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, hidden, tokens);
        updates = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1 + 4*GGML_MOE_LOOKUP_MAX_SELECTED);
        bank[0] = ggml_new_tensor_3d(c, GGML_TYPE_IQ3_S, hidden, ff, slots);
        bank[1] = ggml_dup_tensor(c, bank[0]);
        bank[2] = ggml_new_tensor_3d(c, GGML_TYPE_IQ4_NL, ff, hidden, slots);
        if (bench) {
            const size_t payload = max_misses*(bank[0]->nb[2] + bank[1]->nb[2] + bank[2]->nb[2]);
            // The map patch, range descriptors and alignment fit in this tail.
            scratch = ggml_new_tensor_1d(c, GGML_TYPE_I8, payload + 4096);
        }

        auto * graph = ggml_new_graph(c);
        auto * pub = ggml_moe_cache_lookup(c, device_map, ids, pipeline.lookup_job(pipeline.context, 0), updates);
        ggml_moe_set_lookup_stage(pub, GGML_MOE_LOOKUP_PUBLISH);
        ggml_build_forward_expand(graph, pub);
        auto * shared_gate = ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, hidden, ff), x);
        auto * shared_up = ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, hidden, ff), x);
        auto * shared = ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, ff, hidden),
                ggml_swiglu_split(c, shared_gate, shared_up));
        // A single scalar scale marks the end of independent work even on
        // profiler versions that omit stream-wait nodes from the kernel CSV.
        auto * marker = ggml_scale(c, ggml_view_1d(c, shared, 1, 0), 1.0f);
        auto * physical = ggml_reshape_2d(c, ggml_moe_cache_finish(c, pub, marker), used, tokens);
        auto * input = ggml_reshape_3d(c, x, hidden, 1, tokens);
        auto * gate = ggml_mul_mat_id(c, bank[0], input, physical);
        auto * up = ggml_mul_mat_id(c, bank[1], input, physical);
        auto * out = ggml_mul_mat_id(c, bank[2], ggml_swiglu_split(c, gate, up), physical);
        ggml_build_forward_expand(graph, out);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(c, backend));
        GGML_ASSERT(buffer);
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_clear(buffer.get(), 0);
        ggml_backend_tensor_set(device_map, map.data(), 0, ggml_nbytes(device_map));
        for (int i = 0; i < 3; ++i) {
            const size_t size = bank[i]->nb[2];
            weights[i].resize((slots + max_misses)*size);
            if (bench) {
                const size_t block = ggml_type_size(bank[i]->type);
                for (int expert = 0; expert < slots + max_misses; ++expert) {
                    auto * data = weights[i].data() + expert*size;
                    // Distinct valid block payloads with zero scales.
                    for (size_t offset = 0; offset < size; offset += block) {
                        data[offset + 2] = 1 + expert + 37*i;
                        data[offset + block - 1] = (offset/block + expert) % 251;
                    }
                }
            }
        }

        std::vector<int64_t> graph_us(steps.size());
        pipeline.begin(pipeline.context);
        for (size_t round = 0; round < steps.size(); ++round) {
            const auto & step = steps[round];
            int32_t routing[used*tokens];
            for (int i = 0; i < used*tokens; ++i) {
                const int e = i % slots;
                routing[i] = expert_stride*(e < slots - step.swapped ? e : e + step.swapped);
            }
            ggml_backend_tensor_set(ids, routing, 0, sizeof(routing));
            const int64_t start = step.timed ? ggml_time_us() : 0;
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            if (step.timed) graph_us[round] = ggml_time_us() - start;
            if (step.check) {
                pipeline.flush(pipeline.context);
                int32_t selected[used*tokens];
                ggml_backend_tensor_get(physical, selected, 0, sizeof(selected));
                for (int i = 0; i < used*tokens; ++i) {
                    GGML_ASSERT(selected[i] == map[routing[i]] && selected[i] >= 0);
                }
                std::vector<int32_t> readback(experts);
                ggml_backend_tensor_get(device_map, readback.data(), 0, ggml_nbytes(device_map));
                GGML_ASSERT(readback == map);
                for (int i = 0; i < 3; ++i) {
                    const size_t bytes = bank[i]->nb[2];
                    std::vector<uint8_t> actual(ggml_nbytes(bank[i]));
                    ggml_backend_tensor_get(bank[i], actual.data(), 0, actual.size());
                    for (int e = 0; e < slots + max_misses; ++e) {
                        const int slot = map[e*expert_stride];
                        if (slot >= 0) {
                            GGML_ASSERT(std::memcmp(actual.data() + slot*bytes, weights[i].data() + e*bytes, bytes) == 0);
                        }
                    }
                }
                pipeline.begin(pipeline.context);
            }
        }
        pipeline.flush(pipeline.context);
        std::vector<int32_t> readback(experts);
        ggml_backend_tensor_get(device_map, readback.data(), 0, ggml_nbytes(device_map));
        GGML_ASSERT(readback == map && records.size() == steps.size());
        for (size_t round = 0; round < records.size(); ++round) {
            const auto & r = records[round];
            const auto & step = steps[round];
            if (bench) {
                if (step.timed) {
                    printf("upload_ab {\"mode\":\"%s\",\"misses\":%d,\"graph_us\":%lld,"
                           "\"bytes\":%zu,\"h2d_bytes\":%zu,\"copies\":%zu}\n",
                           step.compact ? "compact" : "separate", r.misses, (long long) graph_us[round],
                           r.bytes, r.h2d_bytes, step.compact ? size_t(1) : r.ranges);
                }
                continue;
            }
            const auto & s = r.service;
            GGML_ASSERT(s.version && s.staged_bytes == r.bytes);
            printf("handoff {\"version\":%u,\"misses\":%d,\"bytes\":%zu,\"ranges\":%zu,"
                   "\"pinned_bytes\":%zu,\"staged_copies\":%zu,\"observed_us\":%lld,"
                   "\"plan_begin_us\":%lld,\"plan_end_us\":%lld,\"upload_begin_us\":%lld,\"upload_end_us\":%lld,"
                   "\"pool_acquire_us\":%lld,\"pool_wait_us\":%lld,\"staging_us\":%lld,"
                   "\"ready_begin_us\":%lld,\"ready_end_us\":%lld}\n",
                s.version, r.misses, r.bytes, r.ranges, s.pinned_bytes, s.staged_copies, (long long) s.observed_us,
                (long long) r.plan_begin, (long long) r.plan_end, (long long) r.upload_begin, (long long) r.upload_end,
                (long long) s.pool_acquire_us, (long long) s.pool_wait_us, (long long) s.staging_us,
                (long long) s.ready_begin_us, (long long) s.ready_end_us);
        }
        pipeline.destroy(pipeline.context);
    }
};

static void test_lookup_updates(ggml_backend_t backend, ggml_moe_pipeline_init_t init) {
    struct state {
        ggml_moe_pipeline pipeline = {};
        ggml_tensor * updates;
        std::vector<int32_t> map = std::vector<int32_t>(1024, -1);
        std::vector<int32_t> patch;
        int max_changes = 0;
        static void resolve(void * userdata, int32_t il, const int32_t * ids, int32_t count, bool miss) {
            auto & s = *(state *) userdata;
            GGML_ASSERT(il == 0 && count == GGML_MOE_LOOKUP_MAX_SELECTED);
            if (!miss) return;
            std::vector<bool> selected(s.map.size(), false), occupied(count, false);
            for (int i = 0; i < count; ++i) selected[512 + ids[i]] = true;
            s.patch.assign(1, 0);
            for (size_t i = 0; i < s.map.size(); ++i) {
                if (s.map[i] < 0) continue;
                if (selected[i]) occupied[s.map[i]] = true;
                else { s.map[i] = -1; s.patch.push_back(i); s.patch.push_back(-1); }
            }
            int free = 0;
            for (int i = 0; i < count; ++i) {
                const int index = 512 + ids[i];
                if (s.map[index] >= 0) continue;
                while (free < count && occupied[free]) ++free;
                GGML_ASSERT(free < count);
                s.map[index] = free; occupied[free] = true;
                s.patch.push_back(index); s.patch.push_back(free);
            }
            s.patch[0] = (s.patch.size() - 1)/2;
            s.max_changes = std::max(s.max_changes, s.patch[0]);
            s.pipeline.upload(s.pipeline.context, s.updates, s.patch.data(), 0, s.patch.size()*sizeof(int32_t));
        }
    } s;
    if (!init(backend, 1, state::resolve, &s, &s.pipeline)) return;
    if (!s.pipeline.device_lookup) { s.pipeline.destroy(s.pipeline.context); return; }
    ggml_context_ptr ctx(ggml_init({8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
    auto * map = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, s.map.size());
    auto * view = ggml_view_2d(ctx.get(), map, 1, 512, sizeof(int32_t), 512*sizeof(int32_t));
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, GGML_MOE_LOOKUP_MAX_SELECTED);
    s.updates = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1 + 4*GGML_MOE_LOOKUP_MAX_SELECTED);
    auto * slots = ggml_moe_cache_lookup(ctx.get(), view, ids, s.pipeline.lookup_job(s.pipeline.context, 0), s.updates);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, slots);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buffer);
    for (int i = 0; i < GGML_MOE_LOOKUP_MAX_SELECTED; ++i) s.map[i] = i;
    ggml_backend_tensor_set(map, s.map.data(), 0, ggml_nbytes(map));
    for (int step = 0; step < 4; ++step) {
        std::vector<int32_t> selected(GGML_MOE_LOOKUP_MAX_SELECTED), actual(selected.size()), actual_map(s.map.size());
        for (int i = 0; i < int(selected.size()); ++i) selected[i] = step == 0 ? i : step == 1 ? 255 - i : step == 2 ? (i < 128 ? i : i + 256) : i + 256;
        ggml_backend_tensor_set(ids, selected.data(), 0, ggml_nbytes(ids));
        // A hit must ignore stale update storage, including a destructive patch.
        if (step == 1) {
            const int32_t poison[] = {1, 512, -1};
            ggml_backend_tensor_set(s.updates, poison, 0, sizeof(poison));
        }
        s.pipeline.begin(s.pipeline.context);
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        s.pipeline.flush(s.pipeline.context);
        ggml_backend_tensor_get(map, actual_map.data(), 0, ggml_nbytes(map));
        ggml_backend_tensor_get(slots, actual.data(), 0, ggml_nbytes(slots));
        GGML_ASSERT(actual_map == s.map);
        for (int i = 0; i < int(selected.size()); ++i) GGML_ASSERT(actual[i] == s.map[512 + selected[i]] && actual[i] >= 0);
    }
    GGML_ASSERT(s.max_changes == 2*GGML_MOE_LOOKUP_MAX_SELECTED);
    printf("%s sparse map updates: 512 changes, nonzero map offset, mixed hits/misses, last map cell and stale-buffer hit passed\n", ggml_backend_name(backend));
    s.pipeline.destroy(s.pipeline.context);
}

static void test_upload_batch(ggml_backend_t backend, ggml_moe_pipeline_init_t init, bool bench) {
    ggml_moe_pipeline pipeline = {};
    GGML_ASSERT(init(backend, 1, [](void *, int32_t, const int32_t *, int32_t, bool) {}, nullptr, &pipeline));
    GGML_ASSERT(pipeline.upload_batch);
    ggml_context_ptr ctx(ggml_init({8*ggml_tensor_overhead(), nullptr, true}));
    constexpr size_t bank_bytes = 10*1024*1024;
    ggml_tensor * banks[3];
    for (int i = 0; i < 3; ++i) banks[i] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, bank_bytes);
    auto * view = ggml_view_1d(ctx.get(), banks[1], bank_bytes - 19, 19);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buffer);
    std::vector<uint8_t> source(3*bank_bytes), actual(bank_bytes);
    std::vector<std::vector<uint8_t>> expected(3, std::vector<uint8_t>(bank_bytes));
    const char * filter = getenv("GGML_ROCM_MALLOC_STAGE_POOL_TENSOR"), * enabled = getenv("GGML_ROCM_MALLOC_STAGE_POOL");
    const bool owned = (!filter || !filter[0]) && (!enabled || !strcmp(enabled, "1"));
    pipeline.upload_batch(pipeline.context, nullptr, 0);
    for (int step = 0; step < 8; ++step) {
        for (size_t i = 0; i < source.size(); ++i) source[i] = uint8_t((i*13 + step*31) % 251);
        std::vector<ggml_moe_upload> uploads;
        for (int bank = 0; bank < 3; ++bank) {
            std::fill(expected[bank].begin(), expected[bank].end(), 0xa5);
            ggml_backend_tensor_set(banks[bank], expected[bank].data(), 0, bank_bytes);
            size_t offset = 37;
            for (size_t bytes : {size_t(0), size_t(17), size_t(65535), size_t(65536), size_t(65537), size_t(2*1024*1024 + 3)}) {
                uploads.push_back({bank == 1 ? view : banks[bank], source.data() + bank*bank_bytes + offset, offset, bytes});
                std::memcpy(expected[bank].data() + offset + (bank == 1 ? 19 : 0), uploads.back().src, bytes);
                offset += bytes + 29;
            }
        }
        // Overlapping writes retain list order; the view also tests byte offsets.
        uploads.push_back({banks[0], source.data() + 500, 40, 31});
        std::memcpy(expected[0].data() + 40, source.data() + 500, 31);
        if (step%2) pipeline.upload_batch(pipeline.context, uploads.data(), uploads.size());
        else for (const auto & u : uploads) if (u.bytes) pipeline.upload(pipeline.context, u.dst, u.src, u.offset, u.bytes);
        if (owned) std::fill(source.begin(), source.end(), 0xff);
        pipeline.flush(pipeline.context);
        for (int bank = 0; bank < 3; ++bank) {
            ggml_backend_tensor_get(banks[bank], actual.data(), 0, bank_bytes);
            GGML_ASSERT(actual == expected[bank]);
        }
    }
    printf("%s upload batch: byte equality, guards, views, overlapping writes, source lifetime and pool reuse passed\n", ggml_backend_name(backend));
    if (bench) for (int experts : {1, 4, 16}) {
        std::vector<ggml_moe_upload> uploads;
        for (int bank = 0; bank < 3; ++bank) for (int e = 0; e < experts; ++e) {
            const size_t bytes = (bank == 1 ? 256 : 128)*1024;
            uploads.push_back({banks[bank], source.data() + bank*bank_bytes + e*bytes, size_t(e)*bytes, bytes});
        }
        std::vector<double> host[2], wall[2];
        for (int round = 0; round < 9; ++round) for (int order = 0; order < 2; ++order) {
            const int batch = (round + order)%2;
            pipeline.flush(pipeline.context);
            int64_t enqueue = 0;
            const int64_t start = ggml_time_us();
            for (int iteration = 0; iteration < 8; ++iteration) {
                const int64_t before = ggml_time_us();
                if (batch) pipeline.upload_batch(pipeline.context, uploads.data(), uploads.size());
                else for (const auto & u : uploads) pipeline.upload(pipeline.context, u.dst, u.src, u.offset, u.bytes);
                enqueue += ggml_time_us() - before;
                pipeline.flush(pipeline.context);
            }
            if (round > 0) {
                host[batch].push_back(enqueue/8.0);
                wall[batch].push_back((ggml_time_us() - start)/8.0);
            }
        }
        for (int i = 0; i < 2; ++i) { std::sort(host[i].begin(), host[i].end()); std::sort(wall[i].begin(), wall[i].end()); }
        printf("%s upload batch experts=%d copies=%zu host_us=%.3f -> %.3f complete_us=%.3f -> %.3f (separate -> batch; alternating medians, includes staging and completion)\n",
            ggml_backend_name(backend), experts, uploads.size(), host[0][4], host[1][4], wall[0][4], wall[1][4]);
    }
    pipeline.destroy(pipeline.context);
}

// Reproduce the poisoned-tail failure without requiring a GPU: a tiled read
// dequantizes the next block, then multiplies it by zero activation padding.
static void test_quantized_padding() {
    ggml_context_ptr init(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    GGML_ASSERT(init);
    constexpr int logical_k = 640, tiled_k = 768;
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_0}) {
        const size_t payload = ggml_row_size(type, logical_k), padded = ggml_row_size(type, tiled_k);
        std::vector<float> weights(logical_k, 0.25f), dequantized(tiled_k);
        std::vector<uint8_t> bytes(padded, 0xff);
        ggml_quantize_chunk(type, weights.data(), bytes.data(), 0, 1, logical_k, nullptr);
        const auto to_float = ggml_get_type_traits(type)->to_float;
        to_float(bytes.data(), dequantized.data(), tiled_k);
        volatile float zero = 0.0f;
        float tail = 0;
        for (int i = logical_k; i < tiled_k; ++i) tail += zero*dequantized[i];
        GGML_ASSERT(std::isnan(tail));
        memset(bytes.data() + payload, 0, padded - payload);
        to_float(bytes.data(), dequantized.data(), tiled_k);
        tail = 0;
        for (int i = logical_k; i < tiled_k; ++i) tail += zero*dequantized[i];
        GGML_ASSERT(std::isfinite(tail) && tail == 0);
    }
    printf("Quantized K=640 padding: poisoned scales reproduce NaNs; zero guards restore finite tails in 3 formats\n");
}

int main(int argc, char ** argv) {
    // Keep the last completed test phase when a redirected process dies by signal.
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char * filter = nullptr;
    bool lookup_only = false;
    bool overlap_only = false;
    bool handoff_trace = false;
    bool compact_ab = false;
    bool upload_only = false, upload_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) filter = argv[++i];
        else if (strcmp(argv[i], "--lookup-only") == 0) lookup_only = true;
        else if (strcmp(argv[i], "--overlap-only") == 0) overlap_only = true;
        else if (strcmp(argv[i], "--handoff-trace") == 0) handoff_trace = true;
        else if (strcmp(argv[i], "--compact-ab") == 0) handoff_trace = compact_ab = true;
        else if (strcmp(argv[i], "--upload-only") == 0) upload_only = true;
        else if (strcmp(argv[i], "--upload-bench") == 0) upload_only = upload_bench = true;
        else GGML_ABORT("usage: test-moe-stream [--backend NAME] [--lookup-only | --overlap-only | --upload-only | --upload-bench | --handoff-trace | --compact-ab]");
    }
    GGML_ASSERT(!handoff_trace || (filter && !lookup_only && !overlap_only && !upload_only));
    ggml_backend_load_all();
    if (!handoff_trace) test_quantized_padding();
    int tested = 0, gpu = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (filter && strcmp(filter, ggml_backend_dev_name(dev))) continue;
        auto reg = ggml_backend_dev_backend_reg(dev);
        using supports_fn = bool (*)(ggml_backend_dev_t);
        auto supports = reg ? (supports_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_hip_moe_cache_supports_prefill") : nullptr;
        const bool hip = supports && supports(dev);
        if (!hip && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) continue;
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr)); GGML_ASSERT(backend);
        if (ggml_backend_is_cpu(backend.get())) ggml_backend_cpu_set_n_threads(backend.get(), 2);
        auto init = reg ? (ggml_moe_pipeline_init_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_hip_moe_pipeline_init") : nullptr;
        if (handoff_trace) {
            GGML_ASSERT(hip && init && "--handoff-trace requires an RDNA3 HIP backend");
            handoff_fixture().run(backend.get(), init, compact_ab);
            return 0;
        }
        if (upload_only) {
            if (hip && init) test_upload_batch(backend.get(), init, upload_bench);
            ++tested; gpu += hip;
            continue;
        }
        if (lookup_only || overlap_only) {
            if (hip && init) {
                for (int width : {1, 4, 8}) for (bool sparse : {false, true}) {
                    lookup_fixture lookup; lookup.backend = backend.get(); lookup.tokens = width; lookup.sparse_updates = sparse;
                    lookup.split_lookup = overlap_only; lookup.run(init);
                }
                if (!overlap_only) test_lookup_updates(backend.get(), init);
            }
            ++tested; gpu += hip;
            continue;
        }
        fixture f; f.backend = backend.get();
        if (hip && init) init(backend.get(), 1, [](void *, int32_t, const int32_t *, int32_t, bool) {}, nullptr, &f.pipeline);
        for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_0}) {
            f.run(type, 64, true, 8, false, 42); // MMQ, repeated packets and tail
            f.run(type, 512, true, 32, false, 43); // MMB prefill / up
            f.run(type, 512, false, 16, true, 44); // MMB down, empty resident packet
        }
        // Real model FFN width: a partial 256-column iteration is valid MMQ
        // input. MMB must decline it without disabling the layer's stream plan.
        for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_0}) {
            f.run(type, 64, false, 8, false, 45, 640);
            f.run(type, 512, false, 32, true, 46, 640);
        }
        if (hip) {
            for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_0}) {
                for (int width : {5, 8}) f.run(type, width, true, 8, false, 47, 2560, 640);
            }
            for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_0}) {
                for (int width : {5, 8}) f.run(type, width, false, 8, true, 48, 640, 2560);
            }
        }
        if (f.pipeline.context) f.pipeline.destroy(f.pipeline.context);
        if (hip && init) {
            for (int width : {1, 4, 8}) for (bool sparse : {false, true}) {
                lookup_fixture lookup; lookup.backend = backend.get(); lookup.tokens = width; lookup.sparse_updates = sparse; lookup.run(init);
            }
            test_lookup_updates(backend.get(), init);
        }
        ++tested; gpu += hip;
    }
    if (!gpu) printf("RDNA3 HIP devices unavailable: GPU kernel tests SKIPPED\n");
    GGML_ASSERT(tested > 0);
    ggml_quantize_free();
}
