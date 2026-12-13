#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <unistd.h>
#include <vector>

struct common_sampler;
llama_token_data_array * common_sampler_get_candidates(common_sampler *, bool);

namespace {

using tokens = std::vector<llama_token>;
using probabilities = std::vector<std::vector<llama_token_data>>;

thread_local std::FILE * verify_trace = nullptr;
thread_local common_sampler * target_sampler = nullptr;
thread_local tokens committed;
thread_local size_t before_verify = 0;
thread_local bool can_rewind = false;

bool track_prefix() {
    static const bool enabled = std::getenv("LLAMA_SPEC_DRAFT_MATCH_PREFIX") != nullptr;
    return enabled;
}

struct verify_scope {
    std::FILE * trace;

    explicit verify_scope(std::FILE * file) : trace(file) { verify_trace = trace; }
    ~verify_scope() {
        verify_trace = nullptr;
        std::fclose(trace);
    }
};

template <typename F>
F resolve(const char * name) {
    auto f = reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
    if (!f) {
        std::fprintf(stderr, "spec verify trace: cannot resolve %s\n", name);
        std::abort();
    }
    return f;
}

std::FILE * open_trace() {
    const char * path = std::getenv("LLAMA_SPEC_VERIFY_TRACE");
    if (!path || access(path, F_OK) != 0) {
        return nullptr;
    }
    if (auto * trace = std::fopen(path, "a")) {
        return trace;
    }
    std::perror("spec verify trace");
    std::abort();
}

void write_tokens(std::FILE * trace, const tokens & ids) {
    std::fputc('[', trace);
    for (size_t i = 0; i < ids.size(); ++i) {
        std::fprintf(trace, "%s%d", i ? "," : "", ids[i]);
    }
    std::fputc(']', trace);
}

void write_probabilities(std::FILE * trace, const llama_token_data * data, size_t count) {
    std::fputc('[', trace);
    bool first = true;
    for (size_t i = 0; i < count; ++i) {
        if (data[i].p > 0.0f && std::isfinite(data[i].p)) {
            std::fprintf(trace, "%s[%d,%.9g]", first ? "" : ",", data[i].id, data[i].p);
            first = false;
        }
    }
    std::fputc(']', trace);
}

void write_sample(std::FILE * trace, const char * kind, common_sampler * sampler, llama_token id) {
    const auto * candidates = common_sampler_get_candidates(sampler, false);
    std::fprintf(trace, "{\"event\":\"%s\",\"token\":%d,\"p\":", kind, id);
    write_probabilities(trace, candidates->data, candidates->size);
    std::fputs("}\n", trace);
}

} // namespace

const std::vector<llama_token> & spec_verify_prefix() {
    return committed;
}

llama_token common_sampler_sample(common_sampler * sampler, llama_context * ctx, int idx, bool grammar_first) {
    static const auto sample = resolve<decltype(&common_sampler_sample)>("_Z21common_sampler_sampleP14common_samplerP13llama_contextib");
    const llama_token id = sample(sampler, ctx, idx, grammar_first);
    if (verify_trace) {
        write_sample(verify_trace, "target", sampler, id);
    } else if (!target_sampler) {
        if (auto * trace = open_trace()) {
            write_sample(trace, "anchor", sampler, id);
            std::fclose(trace);
            target_sampler = sampler;
        }
    }
    return id;
}

void common_sampler_accept(common_sampler * sampler, llama_token id, bool generated) {
    static const auto accept = resolve<decltype(&common_sampler_accept)>("_Z21common_sampler_acceptP14common_samplerib");
    accept(sampler, id, generated);
    if (generated && target_sampler && target_sampler == sampler && !verify_trace) {
        if (auto * trace = open_trace()) {
            if (track_prefix()) {
                committed.push_back(id);
                can_rewind = false;
            }
            std::fprintf(trace, "{\"event\":\"token\",\"token\":%d}\n", id);
            std::fclose(trace);
        }
    }
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    static const auto copy = resolve<decltype(&common_sampler_copy)>("_Z19common_sampler_copyPK14common_samplerPS_");
    copy(src, dst);
    if (target_sampler && target_sampler == dst && !verify_trace) {
        if (auto * trace = open_trace()) {
            if (track_prefix() && can_rewind) {
                committed.resize(before_verify);
                can_rewind = false;
            }
            std::fputs("{\"event\":\"rewind\"}\n", trace);
            std::fclose(trace);
        }
    }
}

tokens common_sampler_sample_and_accept_n_rejection(common_sampler * sampler, llama_context * ctx,
        const std::vector<int> & idxs, const tokens & draft, const probabilities & draft_q, bool grammar_first) {
    using verify_fn = decltype(&common_sampler_sample_and_accept_n_rejection);
    static const auto verify = resolve<verify_fn>(
        "_Z44common_sampler_sample_and_accept_n_rejectionP14common_samplerP13llama_contextRKSt6vectorIiSaIiEES7_RKS3_IS3_I16llama_token_dataSaIS8_EESaISA_EEb");
    auto * trace = open_trace();
    if (!trace) {
        return verify(sampler, ctx, idxs, draft, draft_q, grammar_first);
    }
    const verify_scope scope(trace);

    std::fputs("{\"event\":\"draft\",\"tokens\":", trace);
    write_tokens(trace, draft);
    std::fputs(",\"q\":[", trace);
    for (size_t i = 0; i < draft_q.size(); ++i) {
        if (i) {
            std::fputc(',', trace);
        }
        write_probabilities(trace, draft_q[i].data(), draft_q[i].size());
    }
    std::fputs("]}\n", trace);

    const auto accepted = verify(sampler, ctx, idxs, draft, draft_q, grammar_first);

    if (track_prefix()) {
        before_verify = committed.size();
        committed.insert(committed.end(), accepted.begin(), accepted.end());
        can_rewind = true;
    }
    std::fputs("{\"event\":\"accepted\",\"tokens\":", trace);
    write_tokens(trace, accepted);
    std::fputs("}\n", trace);
    return accepted;
}
