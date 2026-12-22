#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string_view>
#include <vector>
#include <dlfcn.h>
#include <unistd.h>

const std::vector<int32_t> & spec_verify_prefix();

namespace {

[[noreturn]] void fail(const char * detail) {
    std::fprintf(stderr, "spec draft features: %s\n", detail);
    std::abort();
}

struct feature_chunk {
    ggml_tensor * features;
    const ggml_tensor * positions;
    std::FILE * stream;
    bool replay;
    bool handled = false;
    bool match_prefix = false;
    bool different_input = false;
    int compare_layers = 0;
    std::string_view layer_mask;
    const char * phase = nullptr;
    bool replace = true;
};

void keep_unselected_layers(std::vector<float> & reference, const std::vector<float> & native,
                            size_t rows, std::string_view mask) {
    const size_t width = reference.size() / rows / mask.size();
    for (size_t row = 0; row < rows; ++row) {
        for (size_t layer = 0; layer < mask.size(); ++layer) {
            if (mask[layer] == '0') {
                const size_t offset = (row * mask.size() + layer) * width;
                std::copy_n(native.data() + offset, width, reference.data() + offset);
            }
        }
    }
}

void compare_features(const std::vector<float> & reference, const std::vector<float> & actual,
                      size_t rows, int layers) {
    if (rows == 0 || reference.size() % (rows * layers) != 0) {
        fail("feature width is not divisible by the number of target layers");
    }
    const size_t width = reference.size() / rows / layers;
    for (int layer = 0; layer < layers; ++layer) {
        double error = 0.0, norm = 0.0, peak = 0.0;
        size_t changed = 0;
        for (size_t row = 0; row < rows; ++row) {
            const size_t start = (row * layers + layer) * width;
            for (size_t i = start; i < start + width; ++i) {
                const double a = reference[i], b = actual[i];
                if (!std::isfinite(a) || !std::isfinite(b)) {
                    fail("non-finite target feature");
                }
                const double diff = a - b;
                error += diff * diff;
                norm += a * a;
                peak = std::max(peak, std::fabs(diff));
                changed += a != b;
            }
        }
        std::fprintf(stderr, "spec target features: %d %zu %zu %.15g %.15g %.9g\n", layer, rows, changed, error, norm, peak);
    }
}

bool transfer_prefix(std::FILE * stream, bool replay) {
    const auto & prefix = spec_verify_prefix();
    const size_t count = prefix.size();
    if (!replay) {
        if (std::fwrite(&count, sizeof(count), 1, stream) != 1 ||
                (count && std::fwrite(prefix.data(), sizeof(int32_t), count, stream) != count)) {
            fail("cannot write the prefix to the baseline snapshot");
        }
        return true;
    }

    size_t saved_count;
    if (std::fread(&saved_count, sizeof(saved_count), 1, stream) != 1) {
        fail("cannot read the prefix length from the baseline snapshot");
    }
    if (saved_count != count) {
        return false;
    }
    std::vector<int32_t> saved(count);
    if (count && std::fread(saved.data(), sizeof(saved[0]), count, stream) != count) {
        fail("cannot read the prefix from the baseline snapshot");
    }
    return prefix == saved;
}

void transfer(feature_chunk & chunk) {
    const auto * features = chunk.features;
    const auto * positions = chunk.positions;
    if (!positions || !ggml_is_contiguous(positions) || ggml_element_size(positions) != sizeof(int32_t) ||
            !ggml_is_contiguous(features) || ggml_element_size(features) != sizeof(float)) {
        fail("unexpected feature or position tensor layout");
    }
    const std::array<int64_t, 3> shape = { ggml_nrows(features), ggml_nelements(features), ggml_nelements(positions) };
    std::vector<int32_t> pos(shape[2]);
    std::vector<float> values(shape[1]);
    ggml_backend_tensor_get(positions, pos.data(), 0, pos.size() * sizeof(pos[0]));
    ggml_backend_tensor_get(features, values.data(), 0, values.size() * sizeof(values[0]));

    if (chunk.replay) {
        std::array<int64_t, 3> saved_shape;
        std::vector<int32_t> saved_pos(pos.size());
        std::vector<float> saved_values(values.size());
        const auto shape_read = std::fread(saved_shape.data(), sizeof(saved_shape[0]), saved_shape.size(), chunk.stream);
        if (shape_read != saved_shape.size() ||
                saved_shape != shape ||
                std::fread(saved_pos.data(), sizeof(saved_pos[0]), saved_pos.size(), chunk.stream) != saved_pos.size() ||
                saved_pos != pos ||
                (chunk.match_prefix && !transfer_prefix(chunk.stream, true))) {
            if (!chunk.match_prefix || std::ferror(chunk.stream)) {
                fail("baseline snapshot does not match the candidate input positions, shape or prefix");
            }
            chunk.handled = true;
            chunk.different_input = true;
            return;
        }
        if (std::fread(saved_values.data(), sizeof(saved_values[0]), saved_values.size(), chunk.stream) != saved_values.size()) {
            fail("cannot read features from the baseline snapshot");
        }
        if (chunk.compare_layers > 0) {
            compare_features(saved_values, values, shape[0], chunk.compare_layers);
        } else if (chunk.replace) {
            if (!chunk.layer_mask.empty() && chunk.layer_mask.find('0') != std::string_view::npos) {
                keep_unselected_layers(saved_values, values, shape[0], chunk.layer_mask);
            }
            float delta = 0.0f;
            for (size_t i = 0; i < values.size(); ++i) {
                delta = std::max(delta, std::fabs(values[i] - saved_values[i]));
            }
            ggml_backend_tensor_set(chunk.features, saved_values.data(), 0, saved_values.size() * sizeof(saved_values[0]));
            std::fprintf(stderr, "spec draft features: replayed %lld rows, max input delta %.9g\n", (long long) shape[0], delta);
        }
        if (chunk.phase) {
            std::fprintf(stderr, "spec draft feature selection: %s %lld %d %.*s\n", chunk.phase,
                    (long long) shape[0], int(chunk.replace), int(chunk.layer_mask.size()), chunk.layer_mask.data());
        }
    } else if (std::fwrite(shape.data(), sizeof(shape[0]), shape.size(), chunk.stream) != shape.size() ||
               std::fwrite(pos.data(), sizeof(pos[0]), pos.size(), chunk.stream) != pos.size() ||
               (chunk.match_prefix && !transfer_prefix(chunk.stream, false)) ||
               std::fwrite(values.data(), sizeof(values[0]), values.size(), chunk.stream) != values.size()) {
        fail("cannot write the baseline snapshot");
    }
    chunk.handled = true;
}

bool is_stage(const ggml_tensor * tensor, bool injecting) {
    if (tensor->type != GGML_TYPE_F32 || !tensor->buffer || !ggml_is_contiguous(tensor) || ggml_nelements(tensor) == 0) {
        return false;
    }
    const std::string_view name(tensor->name);
    const auto separator = name.rfind('-');
    if (separator != std::string_view::npos && name.find_first_not_of("0123456789", separator + 1) != std::string_view::npos) {
        return false;
    }
    const auto stage = name.substr(0, separator);
    if (injecting) {
        return stage == "inp_g_embeddings" || stage == "Kcur_injected" || stage == "Vcur_injected";
    }
    static constexpr std::string_view stages[] = {
        "inp_noise_embd", "noise_norm", "attn_conv_in", "Qcur", "Kcur", "Vcur", "kqv_out",
        "attn_conv_out", "ffn_inp", "ffn_norm", "ffn_conv_in", "ffn_out", "ffn_conv_out",
        "l_out", "result_norm", "result_output",
    };
    return std::find(std::begin(stages), std::end(stages), stage) != std::end(stages);
}

void transfer_injected_kv(ggml_tensor * tensor, std::FILE * stream, bool replay) {
    const std::string_view name(tensor->name);
    std::array<char, GGML_MAX_NAME> label{};
    std::array<int64_t, GGML_MAX_DIMS> shape{};
    std::copy(name.begin(), name.end(), label.begin());
    std::copy(std::begin(tensor->ne), std::end(tensor->ne), shape.begin());
    std::vector<float> values(ggml_nelements(tensor));
    if (replay) {
        std::array<char, GGML_MAX_NAME> saved_label;
        std::array<int64_t, GGML_MAX_DIMS> saved_shape;
        if (std::fread(saved_label.data(), 1, saved_label.size(), stream) != saved_label.size() ||
                saved_label != label ||
                std::fread(saved_shape.data(), sizeof(int64_t), saved_shape.size(), stream) != saved_shape.size() ||
                saved_shape != shape ||
                std::fread(values.data(), sizeof(float), values.size(), stream) != values.size()) {
            std::fprintf(stderr, "spec draft features: unexpected injected K/V tensor %s\n", tensor->name);
            fail("injected K/V order or shape differs from the baseline");
        }
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    } else {
        ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
        if (std::fwrite(label.data(), 1, label.size(), stream) != label.size() ||
                std::fwrite(shape.data(), sizeof(int64_t), shape.size(), stream) != shape.size() ||
                std::fwrite(values.data(), sizeof(float), values.size(), stream) != values.size()) {
            fail("cannot write injected K/V");
        }
    }
}

void sample_stage(std::FILE * trace, const ggml_tensor * tensor, int64_t tokens) {
    const int64_t count = ggml_nelements(tensor);
    if (count % tokens != 0) {
        fail("stage shape does not match the number of tokens");
    }
    const int64_t width = count / tokens;
    constexpr int64_t limit = 128;
    const int64_t head = std::min(width, limit);
    const int64_t tail = std::min(width - head, limit);
    const auto * backend = ggml_backend_buft_name(ggml_backend_buffer_get_type(tensor->buffer));
    std::fprintf(trace, "%s\t%s\t%s\t%s\t%lld,%lld,%lld,%lld",
            tensor->name, ggml_op_name(tensor->op), backend, ggml_type_name(tensor->type),
            (long long) tensor->ne[0], (long long) tensor->ne[1], (long long) tensor->ne[2], (long long) tensor->ne[3]);
    // Sample all noise positions and the ends of each larger injection batch.
    const int64_t step = tokens <= 8 ? 1 : tokens - 1;
    for (int64_t row = 0; row < tokens; row += step) {
        uint32_t values[2 * limit];
        ggml_backend_tensor_get(tensor, values, row * width * sizeof(uint32_t), head * sizeof(uint32_t));
        if (tail) {
            ggml_backend_tensor_get(tensor, values + head, ((row + 1) * width - tail) * sizeof(uint32_t), tail * sizeof(uint32_t));
        }
        for (int64_t i = 0; i < head + tail; ++i) {
            std::fprintf(trace, "\t%08x", values[i]);
        }
    }
    std::fputc('\n', trace);
}

float max_delta(const std::vector<float> & a, const std::vector<float> & b) {
    float delta = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            fail("non-finite draft projection value");
        }
        delta = std::max(delta, std::fabs(a[i] - b[i]));
    }
    return delta;
}

std::array<size_t, 2> reference_q8_1_changes(const std::vector<float> & a, const std::vector<float> & b) {
    constexpr size_t block = 32;
    std::array<size_t, 2> changes{};
    for (size_t i = 0; i < a.size(); i += block) {
        const auto scale = [i](const std::vector<float> & values) {
            float amax = 0.0f;
            for (size_t j = i; j < i + block; ++j) {
                amax = std::max(amax, std::fabs(values[j]));
            }
            return amax / 127.0f;
        };
        const float da = scale(a);
        const float db = scale(b);
        changes[1] += ggml_fp32_to_fp16(da) != ggml_fp32_to_fp16(db);
        for (size_t j = i; j < i + block; ++j) {
            const float qa = da == 0.0f ? 0.0f : std::round(a[j] / da);
            const float qb = db == 0.0f ? 0.0f : std::round(b[j] / db);
            changes[0] += qa != qb;
        }
    }
    return changes;
}

void probe_projection(ggml_backend_t backend, const ggml_tensor * node, const char * path, bool replay) {
    const auto * weights = node->src[0];
    const auto * input = node->src[1];
    if (!backend || input->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
            !ggml_is_matrix(input) || !ggml_is_matrix(node) ||
            !ggml_is_contiguous(input) || !ggml_is_contiguous(node)) {
        fail("unsupported projection layout");
    }
    const std::array<int64_t, 4> shape = { weights->type, input->ne[0], input->ne[1], node->ne[0] };
    std::vector<float> x(ggml_nelements(input)), y(ggml_nelements(node));
    ggml_backend_tensor_get(input, x.data(), 0, ggml_nbytes(input));
    ggml_backend_tensor_get(node, y.data(), 0, ggml_nbytes(node));
    std::unique_ptr<std::FILE, int (*)(std::FILE *)> file(std::fopen(path, replay ? "rb" : "wb"), &std::fclose);
    if (!file) {
        fail("cannot open the projection snapshot");
    }
    if (!replay) {
        if (std::fwrite(shape.data(), sizeof(shape[0]), shape.size(), file.get()) != shape.size() ||
                std::fwrite(x.data(), sizeof(float), x.size(), file.get()) != x.size() ||
                std::fwrite(y.data(), sizeof(float), y.size(), file.get()) != y.size() ||
                std::fflush(file.get()) != 0) {
            fail("cannot write the projection snapshot");
        }
        return;
    }
    std::array<int64_t, 4> saved_shape;
    std::vector<float> x_baseline(x.size()), y_baseline(y.size());
    if (std::fread(saved_shape.data(), sizeof(saved_shape[0]), saved_shape.size(), file.get()) != saved_shape.size() ||
            saved_shape != shape ||
            std::fread(x_baseline.data(), sizeof(float), x.size(), file.get()) != x.size() ||
            std::fread(y_baseline.data(), sizeof(float), y.size(), file.get()) != y.size() ||
            std::fgetc(file.get()) != EOF || std::ferror(file.get())) {
        fail("projection snapshot does not match the candidate");
    }

    // Reuse the live weights and the selected backend with separate input and output buffers.
    constexpr size_t graph_size = 8;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({ 2 * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true }), &ggml_free);
    if (!ctx) {
        fail("cannot create the projection graph");
    }
    auto * replay_x = ggml_dup_tensor(ctx.get(), input);
    auto * replay_y = ggml_dup_tensor(ctx.get(), node);
    replay_y->op = node->op;
    replay_y->flags |= GGML_TENSOR_FLAG_COMPUTE;
    std::memcpy(replay_y->op_params, node->op_params, sizeof(node->op_params));
    std::copy(std::begin(node->src), std::end(node->src), std::begin(replay_y->src));
    replay_y->src[1] = replay_x;
    auto * graph = ggml_new_graph_custom(ctx.get(), graph_size, false);
    ggml_graph_add_node(graph, replay_y);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(ctx.get(), backend), &ggml_backend_buffer_free);
    if (!buffer) {
        fail("cannot allocate projection buffers");
    }
    std::vector<float> result(y.size());
    const auto compute = [&](const std::vector<float> & values) {
        ggml_backend_tensor_set(replay_x, values.data(), 0, ggml_nbytes(replay_x));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            fail("projection replay failed");
        }
        ggml_backend_tensor_get(replay_y, result.data(), 0, ggml_nbytes(replay_y));
    };
    compute(x);
    const float replay_delta = max_delta(y, result);
    compute(x_baseline);
    const float input_delta = max_delta(x_baseline, x);
    const float native_delta = max_delta(y_baseline, y);
    const float frozen_delta = max_delta(y_baseline, result);
    std::array<size_t, 2> q8_changes{};
    if (weights->type == GGML_TYPE_Q8_0 && input->ne[0] % 32 == 0) {
        q8_changes = reference_q8_1_changes(x_baseline, x);
    }
    std::fprintf(stderr, "spec draft projection: {\"weight_type\":\"%s\",\"input_delta\":%.9g,"
            "\"native_output_delta\":%.9g,\"replay_control_delta\":%.9g,\"frozen_output_delta\":%.9g,"
            "\"reference_q8_1_code_changes\":%zu,\"reference_q8_1_scale_changes\":%zu}\n",
            ggml_type_name(weights->type), input_delta, native_delta, replay_delta, frozen_delta, q8_changes[0], q8_changes[1]);
}

struct draft_probe {
    feature_chunk * chunk;
    std::FILE * trace;
    int64_t tokens;
    ggml_tensor * projection;
    ggml_backend_sched_t sched;
    const char * projection_path;
    bool replay;
    std::FILE * injected_kv;
    bool replay_kv;
    int * kv_tensors;
    bool projection_handled = false;
};

bool probe_stage(ggml_tensor * tensor, bool ask, void * context) {
    auto & probe = *static_cast<draft_probe *>(context);
    if (probe.chunk && !probe.chunk->handled && tensor == probe.chunk->features) {
        if (!ask) {
            transfer(*probe.chunk);
        }
        return true;
    }
    if (tensor == probe.projection) {
        if (!ask) {
            probe_projection(ggml_backend_sched_get_tensor_backend(probe.sched, tensor), tensor, probe.projection_path, probe.replay);
            probe.projection_handled = true;
        }
        return true;
    }
    if (!(probe.trace || probe.injected_kv) || !is_stage(tensor, probe.chunk != nullptr)) {
        return false;
    }
    const bool kv = probe.injected_kv && probe.chunk && std::strcmp(tensor->name, "inp_g_embeddings") != 0;
    if (!ask) {
        if (kv) {
            transfer_injected_kv(tensor, probe.injected_kv, probe.replay_kv);
            ++*probe.kv_tensors;
        }
        if (probe.trace) {
            sample_stage(probe.trace, tensor, probe.tokens);
        }
    }
    return kv || probe.trace;
}

using compute_fn = decltype(&ggml_backend_sched_graph_compute_async);

ggml_status compute_with_probe(compute_fn compute, ggml_backend_sched_t sched, ggml_cgraph * graph,
        feature_chunk * chunk, const char * stages, int stage_graph, int64_t tokens,
        const char * projection_path = nullptr, bool replay = false,
        std::FILE * injected_kv = nullptr, bool replay_kv = false, int * kv_tensors = nullptr) {
    std::unique_ptr<std::FILE, int (*)(std::FILE *)> trace(nullptr, &std::fclose);
    if (stages) {
        trace.reset(std::fopen(stages, "a"));
        if (!trace) {
            fail("cannot open the draft stage trace");
        }
        std::fprintf(trace.get(), "graph\t%d\t%lld\n", stage_graph, (long long) tokens);
    }

    ggml_tensor * projection = nullptr;
    if (projection_path) {
        auto ** nodes = ggml_graph_nodes(graph);
        auto ** end = nodes + ggml_graph_n_nodes(graph);
        auto ** match = std::find_if(nodes, end, [](const ggml_tensor * node) {
            return node->op == GGML_OP_MUL_MAT && std::strcmp(node->src[0]->name, "blk.0.attn_conv_proj.weight") == 0;
        });
        if (match == end) {
            fail("draft has no layer-zero attention convolution projection");
        }
        projection = *match;
    }
    draft_probe probe = { chunk, trace.get(), tokens, projection, sched, projection_path, replay,
        injected_kv, replay_kv, kv_tensors };
    ggml_backend_sched_set_eval_callback(sched, probe_stage, &probe);
    const auto status = compute(sched, graph);
    ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
    if (chunk && !chunk->handled && status == GGML_STATUS_SUCCESS) {
        fail("scheduler did not reach the gathered features");
    }
    if (projection && !probe.projection_handled && status == GGML_STATUS_SUCCESS) {
        fail("scheduler did not reach the draft projection");
    }
    return status;
}

int trace_round_limit() {
    const char * value = std::getenv("LLAMA_SPEC_DRAFT_ROUNDS");
    if (!value) {
        return 1;
    }
    char * end = nullptr;
    const long count = std::strtol(value, &end, 10);
    if (*end || count < 1 || count > 128) {
        fail("invalid number of draft rounds");
    }
    return int(count);
}

} // namespace

extern "C" ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, ggml_cgraph * graph) {
    static auto compute = reinterpret_cast<compute_fn>(dlsym(RTLD_NEXT, "ggml_backend_sched_graph_compute_async"));
    if (!compute) {
        fail("cannot resolve the scheduler entry point");
    }
    const char * record = std::getenv("LLAMA_SPEC_DRAFT_FEATURES_RECORD");
    const char * replay = std::getenv("LLAMA_SPEC_DRAFT_FEATURES_REPLAY");
    const char * ready = std::getenv("LLAMA_SPEC_VERIFY_TRACE");
    static bool done = false;
    static int chunks = 0;
    static int drafts = 0;
    static int kv_tensors = 0;
    static std::unique_ptr<std::FILE, int (*)(std::FILE *)> snapshot(nullptr, &std::fclose);
    static std::unique_ptr<std::FILE, int (*)(std::FILE *)> injected_kv(nullptr, &std::fclose);
    if (done || (!record && !replay) || !ready || access(ready, F_OK) != 0) {
        return compute(sched, graph);
    }
    const char * stages = std::getenv("LLAMA_SPEC_DRAFT_STAGE_TRACE");
    const char * kv_record = std::getenv("LLAMA_SPEC_DRAFT_KV_RECORD");
    const char * kv_replay = std::getenv("LLAMA_SPEC_DRAFT_KV_REPLAY");
    const bool match_prefix = std::getenv("LLAMA_SPEC_DRAFT_MATCH_PREFIX") != nullptr;
    const char * compare_layers = std::getenv("LLAMA_SPEC_DRAFT_COMPARE_LAYERS");
    static const int limit = trace_round_limit();
    if (const auto * lattice = ggml_graph_get_tensor(graph, "dflash2_lattice")) {
        ++drafts;
        if (drafts < limit) {
            if (drafts == 1 && stages && std::getenv("LLAMA_SPEC_DRAFT_STAGE_EARLY")) {
                // Negative graph indices keep the early draft separate from feature chunks.
                return compute_with_probe(compute, sched, graph, nullptr, stages, -1, ggml_nrows(lattice));
            }
            return compute(sched, graph);
        }
        if (chunks == 0) {
            fail("incomplete feature snapshot at the requested draft");
        }
        const bool tape_remaining = replay && std::fgetc(snapshot.get()) != EOF;
        if (std::ferror(snapshot.get()) || (tape_remaining && !match_prefix)) {
            fail("incomplete feature snapshot at the requested draft");
        }
        if (std::fclose(snapshot.release()) != 0) {
            fail("cannot close the feature snapshot");
        }
        if (tape_remaining) {
            std::fprintf(stderr, "spec draft features: stopped after %d chunks before draft round %d\n", chunks, drafts);
            done = true;
            return compute(sched, graph);
        }
        if (injected_kv) {
            if (kv_tensors == 0 || (kv_replay && (std::fgetc(injected_kv.get()) != EOF || std::ferror(injected_kv.get())))) {
                fail("incomplete injected K/V snapshot at the requested draft");
            }
            if (std::fclose(injected_kv.release()) != 0) {
                fail("cannot close the injected K/V snapshot");
            }
            std::fprintf(stderr, "spec draft features: finished %d injected K/V tensors\n", kv_tensors);
        }
        if (limit == 1) {
            std::fprintf(stderr, "spec draft features: finished %d chunks before the first draft\n", chunks);
        } else {
            std::fprintf(stderr, "spec draft features: finished %d chunks before draft round %d\n", chunks, drafts);
        }
        done = true;
        if (stages) {
            return compute_with_probe(compute, sched, graph, nullptr, stages, chunks, ggml_nrows(lattice),
                    std::getenv("LLAMA_SPEC_DRAFT_PROJECTION"), replay != nullptr);
        }
    } else if (auto * features = ggml_graph_get_tensor(graph, "inp_target_features")) {
        if (!snapshot) {
            snapshot.reset(std::fopen(replay ? replay : record, replay ? "rb" : "wb"));
            if (!snapshot) {
                fail("cannot open the feature snapshot");
            }
            if (kv_record || kv_replay) {
                injected_kv.reset(std::fopen(kv_replay ? kv_replay : kv_record, kv_replay ? "rb" : "wb"));
                if (!injected_kv) {
                    fail("cannot open the injected K/V snapshot");
                }
            }
        }
        feature_chunk chunk = { features, ggml_graph_get_tensor(graph, "inp_pos"), snapshot.get(), replay != nullptr };
        chunk.match_prefix = match_prefix;
        chunk.compare_layers = compare_layers ? std::atoi(compare_layers) : 0;
        if (compare_layers && (!replay || chunk.compare_layers <= 0)) {
            fail("invalid target feature comparison");
        }
        if (const char * scope = std::getenv("LLAMA_SPEC_DRAFT_FEATURE_SCOPE")) {
            const char * mask = std::getenv("LLAMA_SPEC_DRAFT_FEATURE_MASK");
            const std::string_view selection(scope);
            if (!replay || !match_prefix || compare_layers || kv_replay || !mask || !*mask ||
                    (selection != "all" && selection != "prefill" && selection != "verify")) {
                fail("invalid scoped feature replay");
            }
            chunk.phase = drafts == 0 ? "prefill" : "verify";
            chunk.layer_mask = mask;
            if (chunk.layer_mask.find_first_not_of("01") != std::string_view::npos ||
                    ggml_nrows(features) <= 0 || size_t(features->ne[0]) % chunk.layer_mask.size() != 0) {
                fail("feature mask does not match the flattened target layers");
            }
            chunk.replace = (selection == "all" || selection == chunk.phase) &&
                    chunk.layer_mask.find('1') != std::string_view::npos;
        }
        ++chunks;
        if (features->op == GGML_OP_NONE) {
            transfer(chunk);
        }
        const auto status = (!chunk.handled || stages || injected_kv)
            ? compute_with_probe(compute, sched, graph, &chunk, stages, chunks - 1, ggml_nrows(features),
                    nullptr, false, injected_kv.get(), kv_replay != nullptr, &kv_tensors)
            : compute(sched, graph);
        if (chunk.different_input) {
            std::fprintf(stderr, "spec draft features: stopped after %d chunks before draft round %d\n", chunks - 1, drafts + 1);
            snapshot.reset();
            done = true;
        }
        return status;
    }
    return compute(sched, graph);
}
