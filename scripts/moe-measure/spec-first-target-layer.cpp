#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_set>
#include <unistd.h>
#include <vector>

namespace {

[[noreturn]] void fail(const char * detail) {
    std::fprintf(stderr, "spec first layer: %s\n", detail);
    std::abort();
}

struct point {
    const char * name;
    ggml_tensor * operand;
    ggml_tensor * storage;
    bool input;
    bool seen = false;
};

struct probe {
    const char * tape;
    bool record;
    bool replay;
    std::vector<point> points;
};

struct split_trace {
    std::FILE * file;
    int count = 0;
};

thread_local split_trace * active_splits = nullptr;

void record_split(ggml_backend_t backend, ggml_cgraph * graph) {
    auto ** nodes = ggml_graph_nodes(graph);
    const int count = ggml_graph_n_nodes(graph);
    const int split = active_splits->count++;
    auto * file = active_splits->file;
    std::fprintf(file, "split\t%d\t%s\t%d\n", split, ggml_backend_name(backend), count);
    const std::unordered_set<const ggml_tensor *> local(nodes, nodes + count);
    std::unordered_set<const ggml_tensor *> seen;
    for (int i = 0; i < count; ++i) {
        const auto * node = nodes[i];
        std::fprintf(file, "node\t%d\t%s\t%s\n", split, ggml_op_name(node->op), node->name);
        for (const auto * src : node->src) {
            if (src && !local.count(src) && seen.insert(src).second) {
                auto * buffer = src->view_src ? src->view_src->buffer : src->buffer;
                std::fprintf(file, "input\t%d\t%s\t%zu\t%s\n", split,
                        buffer ? ggml_backend_buffer_name(buffer) : "-", ggml_nbytes(src), src->name);
            }
        }
    }
}

void add_point(probe & scan, const char * name, ggml_tensor * tensor, bool input) {
    auto * storage = tensor;
    if (storage && !ggml_is_contiguous(storage)) {
        storage = storage->view_src;
    }
    if (!storage || storage->type != GGML_TYPE_F32 || !ggml_is_contiguous(storage) ||
            storage->op == GGML_OP_NONE || ggml_nelements(storage) == 0) {
        fail(name);
    }
    scan.points.push_back({name, tensor, storage, input});
}

void observe(probe & scan, point & step) {
    auto * t = step.storage;
    const size_t count = ggml_nelements(t);
    std::vector<float> data(count);
    ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
    const std::string path = std::string(scan.tape) + "/" + step.name;
    std::unique_ptr<std::FILE, int(*)(std::FILE *)> file(std::fopen(path.c_str(), scan.record ? "wb" : "rb"), &std::fclose);
    if (!file) {
        fail(step.name);
    }
    const auto * a = step.operand;
    const std::array<uint64_t, 13> shape = {
        uint64_t(t->ne[0]), uint64_t(t->ne[1]), uint64_t(t->ne[2]), uint64_t(t->ne[3]),
        uint64_t(a->ne[0]), uint64_t(a->ne[1]), uint64_t(a->ne[2]), uint64_t(a->ne[3]),
        a->ne[0] > 1 ? a->nb[0] : 0, a->ne[1] > 1 ? a->nb[1] : 0,
        a->ne[2] > 1 ? a->nb[2] : 0, a->ne[3] > 1 ? a->nb[3] : 0,
        a == t ? 0 : a->view_offs,
    };
    if (scan.record) {
        if (std::fwrite(shape.data(), sizeof(shape[0]), shape.size(), file.get()) != shape.size() ||
                std::fwrite(data.data(), sizeof(float), count, file.get()) != count) {
            fail(step.name);
        }
        return;
    }
    std::array<uint64_t, 13> recorded_shape;
    std::vector<float> reference(count);
    if (std::fread(recorded_shape.data(), sizeof(recorded_shape[0]), recorded_shape.size(), file.get()) != recorded_shape.size() ||
            recorded_shape != shape || std::fread(reference.data(), sizeof(float), count, file.get()) != count ||
            std::fgetc(file.get()) != EOF || std::ferror(file.get())) {
        fail(step.name);
    }
    double difference = 0.0, norm = 0.0, peak = 0.0;
    size_t changed = 0;
    for (size_t i = 0; i < count; ++i) {
        const double x = reference[i], y = data[i];
        if (!std::isfinite(x) || !std::isfinite(y)) {
            fail(step.name);
        }
        const double delta = x - y;
        difference += delta * delta;
        norm += x * x;
        peak = std::max(peak, std::fabs(delta));
        changed += x != y;
    }
    const bool restored = scan.replay && step.input;
    if (restored) {
        ggml_backend_tensor_set(t, reference.data(), 0, ggml_nbytes(t));
    }
    std::fprintf(stderr, "spec first layer tensor: %s %zu %zu %.15g %.15g %.9g %d\n",
                 step.name, count, changed, difference, norm, peak, int(restored));
}

bool capture(ggml_tensor * t, bool ask, void * context) {
    auto & scan = *static_cast<probe *>(context);
    bool selected = false;
    for (auto & step : scan.points) {
        if (step.storage == t && !step.seen) {
            selected = true;
            if (!ask) {
                observe(scan, step);
                step.seen = true;
            }
        }
    }
    return selected;
}

ggml_status compute_boundary(decltype(&ggml_backend_sched_graph_compute_async) compute,
        ggml_backend_sched_t sched, ggml_cgraph * graph, const char * tape, const char * ready) {
    static int64_t tokens = 0;
    static int batch = 0;
    if (!ready || access(ready, F_OK) != 0) {
        return compute(sched, graph);
    }
    const char * expected = std::getenv("LLAMA_SPEC_BOUNDARY_PROMPT_TOKENS");
    const char * mode = std::getenv("LLAMA_SPEC_BOUNDARY_MODE");
    char * end = nullptr;
    const int64_t limit = expected ? std::strtoll(expected, &end, 10) : 0;
    if (limit <= 0 || *end || !mode) {
        fail("invalid target boundary configuration");
    }
    const bool record = std::strcmp(mode, "record") == 0;
    const bool replay = std::strcmp(mode, "replay") == 0;
    if (!record && !replay && std::strcmp(mode, "compare") != 0) {
        fail("invalid target boundary mode");
    }
    if (tokens == limit) {
        return compute(sched, graph);
    }
    constexpr const char * names[] = {"l_last-29", "l_last-30", "l_last-36", "l_last-46"};
    auto * cut = ggml_graph_get_tensor(graph, names[0]);
    if (!cut) {
        return compute(sched, graph);
    }
    const int64_t rows = cut->ne[2];
    if (rows <= 0 || rows > limit - tokens) {
        fail("target boundary batches do not match the recorded prompt length");
    }

    const std::string folder = (std::filesystem::path(tape) / std::to_string(batch)).string();
    if (record) {
        std::error_code error;
        if (!std::filesystem::create_directory(folder, error)) {
            fail("cannot create the target boundary snapshot");
        }
    }
    probe scan = {folder.c_str(), record, replay, {}};
    for (const char * name : names) {
        auto * tensor = ggml_graph_get_tensor(graph, name);
        if (!tensor || !ggml_is_contiguous(tensor) || tensor->ne[2] != rows) {
            fail(name);
        }
        add_point(scan, name, tensor, tensor == cut);
    }

    std::fprintf(stderr, "spec target boundary: batch=%d tokens=%lld\n", batch, (long long) rows);
    ggml_backend_sched_set_eval_callback(sched, capture, &scan);
    const auto status = compute(sched, graph);
    ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
    if (status == GGML_STATUS_SUCCESS) {
        if (std::any_of(scan.points.begin(), scan.points.end(), [](const point & p) { return !p.seen; })) {
            fail("the scheduler did not expose all target boundary tensors");
        }
        tokens += rows;
        ++batch;
        if (tokens == limit) {
            std::fprintf(stderr, "spec target boundary: completed %d batches for %lld tokens\n", batch, (long long) tokens);
        }
    }
    return status;
}

} // namespace

extern "C" ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, ggml_cgraph * graph) {
    static const auto compute = reinterpret_cast<decltype(&ggml_backend_graph_compute_async)>(
            dlsym(RTLD_NEXT, "ggml_backend_graph_compute_async"));
    if (!compute) {
        fail("cannot resolve the backend compute entry point");
    }
    if (active_splits) {
        record_split(backend, graph);
    }
    return compute(backend, graph);
}

extern "C" ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, ggml_cgraph * graph) {
    static const auto compute = reinterpret_cast<decltype(&ggml_backend_sched_graph_compute_async)>(
            dlsym(RTLD_NEXT, "ggml_backend_sched_graph_compute_async"));
    if (!compute) {
        fail("cannot resolve the scheduler");
    }
    const auto * ready = std::getenv("LLAMA_SPEC_VERIFY_TRACE");
    if (const auto * boundary = std::getenv("LLAMA_SPEC_BOUNDARY_TAPE")) {
        return compute_boundary(compute, sched, graph, boundary, ready);
    }
    const auto * tape = std::getenv("LLAMA_SPEC_FIRST_LAYER_TAPE");
    const auto * placement = std::getenv("LLAMA_SPEC_PREFILL_PLACEMENT");
    static int64_t first_batch = 0;
    static bool placement_done = false;
    if (!tape || !ready || (first_batch && (!placement || placement_done)) || access(ready, F_OK) != 0) {
        return compute(sched, graph);
    }
    auto * output = ggml_graph_get_tensor(graph, "linear_attn_out-0");
    auto * attention = ggml_graph_get_tensor(graph, "attn_output-0");
    if (!output || !attention || output->ne[1] < 2) {
        return compute(sched, graph);
    }
    if (first_batch) {
        // The numerical probe cuts the first graph at the selected outputs. Record an uncut batch.
        if (output->ne[1] != first_batch) {
            return compute(sched, graph);
        }
        std::unique_ptr<std::FILE, int(*)(std::FILE *)> file(std::fopen(placement, "w"), &std::fclose);
        if (!file) {
            fail("cannot open the prefill placement trace");
        }
        placement_done = true;
        split_trace trace = {file.get()};
        std::fprintf(file.get(), "batch\t%lld\n", (long long) first_batch);
        active_splits = &trace;
        const auto status = compute(sched, graph);
        active_splits = nullptr;
        std::fprintf(file.get(), "scheduled\t%d\n", ggml_backend_sched_get_n_splits(sched));
        return status;
    }
    auto * gdn = attention->view_src;
    auto * project = output->op == GGML_OP_MUL ? output->src[0] : output;
    if (!gdn || gdn->op != GGML_OP_GATED_DELTA_NET || gdn->src[6] || project->op != GGML_OP_MUL_MAT) {
        fail("expected a direct recurrent prefill and its output projection");
    }
    const auto * mode = std::getenv("LLAMA_SPEC_FIRST_LAYER_MODE");
    probe scan = {tape, mode && std::strcmp(mode, "record") == 0, mode && std::strcmp(mode, "replay") == 0, {}};
    const char * inputs[] = {"q", "k", "v", "gate", "beta", "state"};
    for (size_t i = 0; i < std::size(inputs); ++i) {
        add_point(scan, inputs[i], gdn->src[i], true);
    }
    add_point(scan, "gdn-output", attention, false);
    add_point(scan, "projection-input", project->src[1], true);
    add_point(scan, "projection-output", output, false);
    std::fprintf(stderr, "spec first layer: prompt batch=%lld weight=%s type=%s\n",
                 (long long) output->ne[1], project->src[0]->name, ggml_type_name(project->src[0]->type));
    ggml_backend_sched_set_eval_callback(sched, capture, &scan);
    const auto status = compute(sched, graph);
    ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
    if (status == GGML_STATUS_SUCCESS) {
        if (std::any_of(scan.points.begin(), scan.points.end(), [](const point & p) { return !p.seen; })) {
            fail("the scheduler did not expose all first-layer operands");
        }
        std::fputs("spec first layer: completed first prompt batch\n", stderr);
    }
    first_batch = output->ne[1];
    return status;
}
