#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <vector>
#include <dlfcn.h>
#include <unistd.h>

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
};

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
        if (std::fread(saved_shape.data(), sizeof(saved_shape[0]), saved_shape.size(), chunk.stream) != saved_shape.size() ||
                saved_shape != shape ||
                std::fread(saved_pos.data(), sizeof(saved_pos[0]), saved_pos.size(), chunk.stream) != saved_pos.size() ||
                saved_pos != pos ||
                std::fread(saved_values.data(), sizeof(saved_values[0]), saved_values.size(), chunk.stream) != saved_values.size()) {
            fail("baseline snapshot does not match the candidate input positions and shape");
        }
        float delta = 0.0f;
        for (size_t i = 0; i < values.size(); ++i) {
            delta = std::max(delta, std::fabs(values[i] - saved_values[i]));
        }
        ggml_backend_tensor_set(chunk.features, saved_values.data(), 0, saved_values.size() * sizeof(saved_values[0]));
        std::fprintf(stderr, "spec draft features: replayed %lld rows, max input delta %.9g\n", (long long) shape[0], delta);
    } else if (std::fwrite(shape.data(), sizeof(shape[0]), shape.size(), chunk.stream) != shape.size() ||
               std::fwrite(pos.data(), sizeof(pos[0]), pos.size(), chunk.stream) != pos.size() ||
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

struct draft_probe {
    feature_chunk * chunk;
    std::FILE * trace;
    int64_t tokens;
};

bool probe_stage(ggml_tensor * tensor, bool ask, void * context) {
    const auto & probe = *static_cast<draft_probe *>(context);
    if (probe.chunk && !probe.chunk->handled && tensor == probe.chunk->features) {
        if (!ask) {
            transfer(*probe.chunk);
        }
        return true;
    }
    const bool selected = probe.trace && is_stage(tensor, probe.chunk != nullptr);
    if (!ask && selected) {
        sample_stage(probe.trace, tensor, probe.tokens);
    }
    return selected;
}

using compute_fn = decltype(&ggml_backend_sched_graph_compute_async);

ggml_status compute_with_probe(compute_fn compute, ggml_backend_sched_t sched, ggml_cgraph * graph,
        feature_chunk * chunk, const char * stages, int stage_graph, int64_t tokens) {
    std::unique_ptr<std::FILE, int (*)(std::FILE *)> trace(nullptr, &std::fclose);
    if (stages) {
        trace.reset(std::fopen(stages, "a"));
        if (!trace) {
            fail("cannot open the draft stage trace");
        }
        std::fprintf(trace.get(), "graph\t%d\t%lld\n", stage_graph, (long long) tokens);
    }

    draft_probe probe = { chunk, trace.get(), tokens };
    ggml_backend_sched_set_eval_callback(sched, probe_stage, &probe);
    const auto status = compute(sched, graph);
    ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
    if (chunk && !chunk->handled && status == GGML_STATUS_SUCCESS) {
        fail("scheduler did not reach the gathered features");
    }
    return status;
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
    static std::unique_ptr<std::FILE, int (*)(std::FILE *)> snapshot(nullptr, &std::fclose);
    if (done || (!record && !replay) || !ready || access(ready, F_OK) != 0) {
        return compute(sched, graph);
    }
    const char * stages = std::getenv("LLAMA_SPEC_DRAFT_STAGE_TRACE");
    if (const auto * lattice = ggml_graph_get_tensor(graph, "dflash2_lattice")) {
        if (chunks == 0 || (replay && (std::fgetc(snapshot.get()) != EOF || std::ferror(snapshot.get())))) {
            fail("incomplete feature snapshot at the first draft");
        }
        if (std::fclose(snapshot.release()) != 0) {
            fail("cannot close the feature snapshot");
        }
        std::fprintf(stderr, "spec draft features: finished %d chunks before the first draft\n", chunks);
        done = true;
        if (stages) {
            return compute_with_probe(compute, sched, graph, nullptr, stages, chunks, ggml_nrows(lattice));
        }
    } else if (auto * features = ggml_graph_get_tensor(graph, "inp_target_features")) {
        if (!snapshot) {
            snapshot.reset(std::fopen(replay ? replay : record, replay ? "rb" : "wb"));
            if (!snapshot) {
                fail("cannot open the feature snapshot");
            }
        }
        feature_chunk chunk = { features, ggml_graph_get_tensor(graph, "inp_pos"), snapshot.get(), replay != nullptr };
        ++chunks;
        if (features->op == GGML_OP_NONE) {
            transfer(chunk);
        }
        if (!chunk.handled || stages) {
            return compute_with_probe(compute, sched, graph, &chunk, stages, chunks - 1, ggml_nrows(features));
        }
    }
    return compute(sched, graph);
}
