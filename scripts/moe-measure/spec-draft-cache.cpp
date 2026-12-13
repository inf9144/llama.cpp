#include "llama.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <unistd.h>
#include <vector>

namespace {

llama_context * draft_ctx = nullptr;

[[noreturn]] void fail(const char * detail) {
    std::fprintf(stderr, "spec draft cache: %s\n", detail);
    std::abort();
}

template<typename Fn>
Fn original(const char * name) {
    auto fn = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
    if (!fn) {
        fail(name);
    }
    return fn;
}

void snapshot(llama_context * ctx, const char * mode, int round) {
    const char * path = std::getenv("LLAMA_SPEC_DRAFT_CACHE_FILE");
    const auto mem = llama_get_memory(ctx);
    const std::array<llama_pos, 2> positions = { llama_memory_seq_pos_min(mem, 0), llama_memory_seq_pos_max(mem, 0) };
    // Sequence snapshots omit SWA-masked cells. Keep the whole draft context
    // so the restore retains every cached position.
    const size_t size = llama_state_get_size(ctx);
    if (!path || positions[0] < 0 || size == 0) {
        fail("missing snapshot path or empty draft cache");
    }
    std::vector<uint8_t> data(size);
    const bool record = std::strcmp(mode, "record") == 0;
    const bool from_ref = std::strcmp(mode, "reference") == 0;
    if (from_ref) {
        std::FILE * file = std::fopen(path, "rb");
        std::array<llama_pos, 2> saved;
        if (!file || std::fread(saved.data(), sizeof(llama_pos), saved.size(), file) != saved.size() ||
                saved != positions || std::fread(data.data(), 1, size, file) != size ||
                std::fgetc(file) != EOF || std::ferror(file) || std::fclose(file) != 0) {
            fail("baseline cache positions or serialized size differ");
        }
    } else if (llama_state_get_data(ctx, data.data(), size) != size) {
        fail("could not read draft cache");
    }

    if (record) {
        std::FILE * file = std::fopen(path, "wb");
        if (!file || std::fwrite(positions.data(), sizeof(llama_pos), positions.size(), file) != positions.size() ||
                std::fwrite(data.data(), 1, size, file) != size || std::fclose(file) != 0) {
            fail("could not write draft cache snapshot");
        }
    } else {
        const size_t restored = llama_state_set_data(ctx, data.data(), size);
        const std::array<llama_pos, 2> after = { llama_memory_seq_pos_min(mem, 0), llama_memory_seq_pos_max(mem, 0) };
        if (restored != size || after != positions) {
            std::fprintf(stderr, "spec draft cache: restored %zu/%zu bytes, positions %d..%d expected %d..%d\n",
                    restored, size, after[0], after[1], positions[0], positions[1]);
            fail("could not restore the draft cache with identical positions");
        }
    }
    std::fprintf(stderr, "spec draft cache: round=%d mode=%s positions=%d..%d bytes=%zu\n",
            round, mode, positions[0], positions[1], size);
}

} // namespace

bool llama_dflash_init_device_inputs(llama_context * draft, llama_context * target) {
    static const auto init = original<decltype(&llama_dflash_init_device_inputs)>(
            "_Z31llama_dflash_init_device_inputsP13llama_contextS0_");
    const bool enabled = init(draft, target);
    if (enabled) {
        draft_ctx = draft;
    }
    return enabled;
}

extern "C" int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    static const auto process = original<decltype(&llama_process)>("llama_process");
    static int drafts = 0;
    const char * mode = std::getenv("LLAMA_SPEC_DRAFT_CACHE_MODE");
    const char * ready = std::getenv("LLAMA_SPEC_VERIFY_TRACE");
    if (mode && ready && ctx == draft_ctx && type == LLAMA_PROCESS_TYPE_DECODE && access(ready, F_OK) == 0) {
        const char * limit = std::getenv("LLAMA_SPEC_DRAFT_ROUNDS");
        const int round = limit ? std::atoi(limit) : 0;
        if (round < 1 || (std::strcmp(mode, "record") && std::strcmp(mode, "self") && std::strcmp(mode, "reference"))) {
            fail("invalid snapshot round or mode");
        }
        if (++drafts == round) {
            snapshot(ctx, mode, round);
        }
    }
    return process(ctx, type, batch);
}
