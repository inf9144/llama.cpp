#include "speculative.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <unistd.h>

const std::vector<llama_token> & spec_verify_prefix();

namespace {

[[noreturn]] void fail(const char * detail) {
    std::fprintf(stderr, "spec draft history: %s\n", detail);
    std::abort();
}

template<typename T>
T read(std::istream & input) {
    T value;
    if (!(input >> value)) {
        fail("could not read the recorded draft");
    }
    return value;
}

} // namespace

void common_speculative_draft(common_speculative * spec) {
    static const auto draft = reinterpret_cast<decltype(&common_speculative_draft)>(
            dlsym(RTLD_NEXT, "_Z24common_speculative_draftP18common_speculative"));
    if (!draft) {
        fail("cannot resolve the draft generator");
    }
    // Let the drafter run and advance its RNG before replacing its result.
    draft(spec);

    const char * history = std::getenv("LLAMA_SPEC_DRAFT_HISTORY");
    const char * trace = std::getenv("LLAMA_SPEC_VERIFY_TRACE");
    if (!history || !trace || access(trace, F_OK) != 0) {
        return;
    }
    static std::ifstream input(history);
    static const int limit = read<int>(input);
    static int replayed = 0;
    if (replayed == limit) {
        return;
    }

    const auto & prefix = spec_verify_prefix();
    if (read<size_t>(input) != prefix.size()) {
        fail("generated prefix length differs from the original");
    }
    for (const auto token : prefix) {
        if (read<llama_token>(input) != token) {
            fail("generated prefix differs from the original");
        }
    }

    auto & params = common_speculative_get_draft_params(spec, 0);
    const auto n = read<size_t>(input);
    if (!params.result || !params.result_q || params.result->size() != n || params.result_q->size() != n) {
        fail("recorded proposal count differs from the current draft");
    }
    for (size_t i = 0; i < n; ++i) {
        auto & token = (*params.result)[i];
        auto & q = (*params.result_q)[i];
        token = read<llama_token>(input);
        const auto count = read<size_t>(input);
        if (!count || count > q.size()) {
            fail("recorded distribution exceeds the draft's candidate count");
        }
        q.resize(count);
        bool contains_token = false;
        for (auto & sample : q) {
            const auto id = read<llama_token>(input);
            const auto p = read<float>(input);
            if (!std::isfinite(p) || p <= 0.0f || p > 1.0f) {
                fail("invalid recorded probability");
            }
            sample = { id, 0.0f, p };
            contains_token |= id == token;
        }
        if (!contains_token) {
            fail("recorded proposal is missing from its distribution");
        }
    }
    if (++replayed == limit) {
        std::fprintf(stderr, "spec draft history: replayed %d rounds\n", replayed);
    }
}
