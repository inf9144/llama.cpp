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

bool transfer_at_gather(ggml_tensor * tensor, bool ask, void * context) {
    auto & chunk = *static_cast<feature_chunk *>(context);
    if (ask) {
        return tensor == chunk.features;
    }
    transfer(chunk);
    return true;
}

} // namespace

extern "C" ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, ggml_cgraph * graph) {
    using compute_fn = decltype(&ggml_backend_sched_graph_compute_async);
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
    if (ggml_graph_get_tensor(graph, "dflash2_lattice")) {
        if (chunks == 0 || (replay && (std::fgetc(snapshot.get()) != EOF || std::ferror(snapshot.get())))) {
            fail("incomplete feature snapshot at the first draft");
        }
        if (std::fclose(snapshot.release()) != 0) {
            fail("cannot close the feature snapshot");
        }
        std::fprintf(stderr, "spec draft features: finished %d chunks before the first draft\n", chunks);
        done = true;
    } else if (auto * features = ggml_graph_get_tensor(graph, "inp_target_features")) {
        if (!snapshot) {
            snapshot.reset(std::fopen(replay ? replay : record, replay ? "rb" : "wb"));
            if (!snapshot) {
                fail("cannot open the feature snapshot");
            }
        }
        feature_chunk chunk = { features, ggml_graph_get_tensor(graph, "inp_pos"), snapshot.get(), replay != nullptr };
        ++chunks;
        if (std::strcmp(ggml_op_desc(features), "NONE") == 0) {
            transfer(chunk);
        } else {
            // Stop after the gathered tensor is written and before its projection reads it.
            ggml_backend_sched_set_eval_callback(sched, transfer_at_gather, &chunk);
            const auto status = compute(sched, graph);
            ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
            if (!chunk.handled && status == GGML_STATUS_SUCCESS) {
                fail("scheduler did not reach the gathered features");
            }
            return status;
        }
    }
    return compute(sched, graph);
}
