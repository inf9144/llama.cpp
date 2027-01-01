#include "server-prompt-cache-ssd.h"

#include "common.h"
#include "llama.h"
#include "../../src/llama-ext.h"
#include "../../src/llama-io.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace {
constexpr uint32_t SSD_MAGIC   = 0x5343504c;  // "LPCS"
// bumped to 2 after the upstream merge: the serialized sequence-state layout is
// not covered by the fingerprint, so snapshots written by the previous build are
// invalidated instead of being silently reinterpreted
constexpr uint32_t SSD_VERSION = 2;
constexpr uint32_t SSD_VERSION_LAYOUT = 3;
// v2 remains byte-for-byte unchanged. v3 appends two layout IDs to its
// fingerprint; its header version prevents old binaries from reading it.
constexpr size_t SSD_FP_V2_SIZE = offsetof(server_prompt_cache_ssd_fingerprint, state_layout_tgt);

static bool has_layout(const server_prompt_cache_ssd_fingerprint & fp) {
    return fp.state_layout_tgt != 0 || fp.state_layout_dft != 0;
}

static size_t fingerprint_size(uint32_t version) {
    return version == SSD_VERSION_LAYOUT ? sizeof(server_prompt_cache_ssd_fingerprint) : SSD_FP_V2_SIZE;
}

template<class Read>
static bool read_fingerprint(Read && read, uint32_t version, server_prompt_cache_ssd_fingerprint & fp) {
    fp = {};
    if (!read(&fp, fingerprint_size(version))) {
        return false;
    }
    return version != SSD_VERSION_LAYOUT || has_layout(fp);
}
constexpr const char * SSD_EXT = ".lsc";
constexpr const char * SSD_TMP_EXT = ".lsc.tmp";
constexpr size_t SSD_IO_BUFFER_SIZE = 64*1024*1024;

// Process-wide IDs also distinguish snapshots from different cache instances.
std::atomic<uint64_t> next_snapshot_id{1};

class ssd_io_write : public llama_io_write_i {
public:
    ssd_io_write(std::ostream & stream, size_t size, size_t buffer_size) : stream(stream), remaining(size), buffer_size(buffer_size) {}

    void write(const void * src, size_t size) override {
        if (size > remaining) {
            throw std::runtime_error("SSD state write exceeds blob size");
        }
        stream.write(static_cast<const char *>(src), size);
        if (!stream.good()) {
            throw std::runtime_error("SSD state write failed");
        }
        remaining -= size;
        written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > remaining) {
            throw std::runtime_error("SSD tensor write exceeds blob size");
        }
        // Reserve once so vector growth cannot exceed the transfer limit.
        buffer.reserve(buffer_size);
        buffer.resize(std::min(size, buffer_size));
        while (size > 0) {
            const size_t chunk = std::min(size, buffer.size());
            ggml_backend_tensor_get(tensor, buffer.data(), offset, chunk);
            write(buffer.data(), chunk);
            offset += chunk;
            size -= chunk;
        }
    }

    size_t n_bytes() override { return written; }

private:
    std::ostream & stream;
    size_t remaining;
    size_t written = 0;
    size_t buffer_size;
    std::vector<uint8_t> buffer;
};

class ssd_io_read : public llama_io_read_i {
public:
    ssd_io_read(std::istream & stream, size_t size, size_t buffer_size) : stream(stream), remaining(size), buffer_size(buffer_size) {}

    void read(void * dst, size_t size) override {
        if (size > remaining) {
            fail_invalid_data();
            throw std::runtime_error("SSD state read exceeds blob size");
        }
        stream.read(static_cast<char *>(dst), size);
        if (!stream.good()) {
            if (stream.eof()) {
                fail_invalid_data();
            }
            throw std::runtime_error("SSD state read failed");
        }
        remaining -= size;
        read_size += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > remaining) {
            fail_invalid_data();
            throw std::runtime_error("SSD tensor read exceeds blob size");
        }
        buffer.reserve(buffer_size);
        buffer.resize(std::min(size, buffer_size));
        while (size > 0) {
            const size_t chunk = std::min(size, buffer.size());
            read(buffer.data(), chunk);
            ggml_backend_tensor_set(tensor, buffer.data(), offset, chunk);
            offset += chunk;
            size -= chunk;
        }
    }

    size_t n_bytes() override { return read_size; }

private:
    std::istream & stream;
    size_t remaining;
    size_t read_size = 0;
    size_t buffer_size;
    std::vector<uint8_t> buffer;
};

class ssd_io_read_buffer : public llama_io_read_i {
public:
    ssd_io_read_buffer(const common_state_data & data) : data(data) {}

    void read(void * dst, size_t size) override {
        memcpy(dst, take(size), size);
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        ggml_backend_tensor_set(tensor, take(size), offset, size);
    }

    size_t n_bytes() override { return read_size; }

private:
    const uint8_t * take(size_t size) {
        if (size > data.size() - read_size) {
            fail_invalid_data();
            throw std::runtime_error("SSD state read exceeds buffer size");
        }
        const auto * result = data.data() + read_size;
        read_size += size;
        return result;
    }

    const common_state_data & data;
    size_t read_size = 0;
};

// persistent timestamp, the monotonic clock resets on reboot and would break the LRU order
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
} // namespace

server_prompt_cache_ssd::server_prompt_cache_ssd(std::string dir, size_t limit_size, bool streaming, size_t io_buffer_size)
    : dir(std::move(dir)), limit_size(limit_size), streaming(streaming), io_buffer_size(io_buffer_size) {
    if (io_buffer_size == 0 || io_buffer_size > SSD_IO_BUFFER_SIZE) {
        throw std::invalid_argument("SSD I/O buffer must be between 1 byte and 64 MiB");
    }
}

server_prompt_cache_ssd::~server_prompt_cache_ssd() = default;

std::string server_prompt_cache_ssd::make_key(const server_tokens & tokens) {
    const std::vector<char> packed = tokens.serialize();
    uint64_t hash = 14695981039346656037ULL;  // FNV-1a offset basis
    for (char c : packed) {
        hash ^= static_cast<uint8_t>(c);
        hash *= 1099511628211ULL;  // FNV-1a prime
    }
    char buf[17];
    snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(hash));
    return std::string(buf);
}

uint64_t server_prompt_cache_ssd::fp_hash() const {
    uint64_t hash = 14695981039346656037ULL;  // FNV-1a offset basis
    // hash the fields individually, the struct has padding that must not affect the hash
    auto mix = [&](const void * data, size_t size) {
        const auto * bytes = reinterpret_cast<const uint8_t *>(data);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;  // FNV-1a prime
        }
    };
    mix(&fp.n_layer,         sizeof(fp.n_layer));
    mix(&fp.n_embd,          sizeof(fp.n_embd));
    mix(&fp.n_head,          sizeof(fp.n_head));
    mix(&fp.n_head_kv,       sizeof(fp.n_head_kv));
    mix(&fp.n_ctx_train,     sizeof(fp.n_ctx_train));
    mix(&fp.n_swa,           sizeof(fp.n_swa));
    mix(&fp.n_layer_nextn,   sizeof(fp.n_layer_nextn));
    mix(&fp.ftype,           sizeof(fp.ftype));
    mix(&fp.n_params,        sizeof(fp.n_params));
    mix(&fp.model_size,      sizeof(fp.model_size));
    mix(&fp.file_size,       sizeof(fp.file_size));
    mix(&fp.file_mtime,      sizeof(fp.file_mtime));
    mix(&fp.dft_present,     sizeof(fp.dft_present));
    mix(&fp.dft_n_layer,     sizeof(fp.dft_n_layer));
    mix(&fp.dft_n_embd,      sizeof(fp.dft_n_embd));
    mix(&fp.dft_n_head,      sizeof(fp.dft_n_head));
    mix(&fp.dft_n_head_kv,   sizeof(fp.dft_n_head_kv));
    mix(&fp.dft_ftype,       sizeof(fp.dft_ftype));
    mix(&fp.dft_n_params,    sizeof(fp.dft_n_params));
    mix(&fp.dft_model_size,  sizeof(fp.dft_model_size));
    mix(&fp.dft_file_size,   sizeof(fp.dft_file_size));
    mix(&fp.dft_file_mtime,  sizeof(fp.dft_file_mtime));
    mix(&fp.n_ctx,           sizeof(fp.n_ctx));
    mix(&fp.flash_attn,      sizeof(fp.flash_attn));
    mix(&fp.kv_unified,      sizeof(fp.kv_unified));
    mix(&fp.rope_type,       sizeof(fp.rope_type));
    mix(&fp.cache_type_k,    sizeof(fp.cache_type_k));
    mix(&fp.cache_type_v,    sizeof(fp.cache_type_v));
    mix(&fp.rope_freq_base,  sizeof(fp.rope_freq_base));
    mix(&fp.rope_freq_scale, sizeof(fp.rope_freq_scale));
    mix(&fp.rope_scaling_type, sizeof(fp.rope_scaling_type));
    mix(&fp.dft_cache_type_k, sizeof(fp.dft_cache_type_k));
    mix(&fp.dft_cache_type_v, sizeof(fp.dft_cache_type_v));
    mix(&fp.swa_full,        sizeof(fp.swa_full));
    mix(&fp.yarn_ext_factor, sizeof(fp.yarn_ext_factor));
    mix(&fp.yarn_attn_factor, sizeof(fp.yarn_attn_factor));
    mix(&fp.yarn_beta_fast,  sizeof(fp.yarn_beta_fast));
    mix(&fp.yarn_beta_slow,  sizeof(fp.yarn_beta_slow));
    mix(&fp.yarn_orig_ctx,   sizeof(fp.yarn_orig_ctx));
    mix(&fp.lora_hash,       sizeof(fp.lora_hash));
    if (has_layout(fp)) {
        mix(&fp.state_layout_tgt, sizeof(fp.state_layout_tgt));
        mix(&fp.state_layout_dft, sizeof(fp.state_layout_dft));
    }
    return hash;
}

std::string server_prompt_cache_ssd::model_dir() const {
    char buf[17];
    snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(fp_hash()));
    return dir + "/" + buf;
}

std::string server_prompt_cache_ssd::entry_path(const std::string & key) const {
    return model_dir() + "/" + key + SSD_EXT;
}

bool server_prompt_cache_ssd::init(const server_prompt_cache_ssd_fingerprint & fp_in) {
    fp = fp_in;

    // snapshots are stored per model, so switching models never collides
    const std::string mdir = model_dir();

    std::error_code ec;
    std::filesystem::create_directories(mdir, ec);

    for (const auto & p : std::filesystem::directory_iterator(mdir, ec)) {
        if (!p.is_regular_file()) {
            continue;
        }
        const std::string name = p.path().filename().string();

        // remove temp files left by a crashed write, only our own format
        if (string_ends_with(name, SSD_TMP_EXT)) {
            std::remove(p.path().c_str());
            continue;
        }
        if (!string_ends_with(name, SSD_EXT)) {
            continue;
        }

        entry e;
        server_prompt_cache_ssd_fingerprint fp_file;
        if (!read_header(p.path().string(), e, fp_file)) {
            SRV_WRN("ssd cache: removing corrupt entry '%s'\n", name.c_str());
            std::remove(p.path().c_str());
            continue;
        }

        // entries for a different model are kept on disk, just not indexed
        if (fp_file != fp) {
            continue;
        }

        e.snapshot_id = next_snapshot_id.fetch_add(1, std::memory_order_relaxed);
        lru.push_back(std::move(e));
        index[lru.back().key] = std::prev(lru.end());
        total_size += lru.back().size;
    }

    // order by last access, oldest first
    lru.sort([](const entry & a, const entry & b) {
        return a.last_access_ms < b.last_access_ms;
    });
    index.clear();
    for (auto it = lru.begin(); it != lru.end(); ++it) {
        index[it->key] = it;
    }

    const std::string limit_str = limit_size > 0 ? std::to_string(limit_size / (1024 * 1024)) + " MiB" : std::string("none");
    SRV_INF("ssd cache: %zu entries, %.3f MiB (limit: %s) in '%s'\n",
            lru.size(), total_size / (1024.0 * 1024.0), limit_str.c_str(), mdir.c_str());
    SRV_INF("ssd cache: I/O mode = %s\n", streaming ? "streaming" : "buffered");

    return true;
}

bool server_prompt_cache_ssd::save_file(const std::string & path, const server_prompt & prompt, size_t main_size, size_t drft_size, const state_writer & write_state, int64_t last_access_ms, size_t & file_size) const {
    const std::vector<char> packed = prompt.tokens.serialize();
    const uint32_t version = has_layout(fp) ? SSD_VERSION_LAYOUT : SSD_VERSION;
    const size_t fp_size = fingerprint_size(version);

    if (limit_size > 0) {
        size_t remaining = limit_size;
        auto fits = [&](size_t size) {
            if (size > remaining) {
                return false;
            }
            remaining -= size;
            return true;
        };

        // Include all format metadata. Subtract each blob size to avoid overflow.
        const size_t header_size = sizeof(SSD_MAGIC) + sizeof(SSD_VERSION) + sizeof(last_access_ms) + fp_size
                                 + sizeof(uint8_t) + 2*sizeof(uint32_t) + 3*sizeof(uint64_t);
        bool fits_limit = fits(header_size) && fits(packed.size()) && fits(main_size) && fits(drft_size);
        for (const auto & ckpt : prompt.checkpoints) {
            fits_limit = fits_limit
                      && fits(sizeof(ckpt->n_tokens) + sizeof(ckpt->id_task) + sizeof(ckpt->pos_min) + sizeof(ckpt->pos_max) + 3*sizeof(uint64_t))
                      && fits(ckpt->data_tgt.size()) && fits(ckpt->data_dft.size()) && fits(ckpt->data_spec.size());
        }
        if (!fits_limit) {
            SRV_WRN("ssd cache: snapshot exceeds size limit %.3f MiB, skipping\n", limit_size / (1024.0 * 1024.0));
            return false;
        }
    }

    const std::string tmp_path = path + ".tmp";

    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f) {
        SRV_ERR("ssd cache: cannot open '%s' for writing\n", tmp_path.c_str());
        return false;
    }

    auto write = [&](const void * data, size_t size) -> bool {
        f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(size));
        return f.good();
    };

    const uint32_t magic   = SSD_MAGIC;
    bool ok = write(&magic, sizeof(magic))
           && write(&version, sizeof(version))
           && write(&last_access_ms, sizeof(last_access_ms))
           && write(&fp, fp_size);

    if (ok) {
        const uint8_t has_mtmd = prompt.tokens.has_mtmd ? 1 : 0;
        ok = write(&has_mtmd, sizeof(has_mtmd));
    }

    if (ok) {
        const uint32_t n_tokens = static_cast<uint32_t>(packed.size() / sizeof(llama_token));
        ok = write(&n_tokens, sizeof(n_tokens))
           && write(packed.data(), packed.size());
    }

    if (ok) {
        const uint32_t n_ckpt = static_cast<uint32_t>(prompt.checkpoints.size());
        ok = write(&n_ckpt, sizeof(n_ckpt));
        for (const auto & ckpt : prompt.checkpoints) {
            uint64_t sz;
            ok = write(&ckpt->n_tokens, sizeof(ckpt->n_tokens))
               && write(&ckpt->id_task,  sizeof(ckpt->id_task))
               && write(&ckpt->pos_min,  sizeof(ckpt->pos_min))
               && write(&ckpt->pos_max,  sizeof(ckpt->pos_max));
            sz = ckpt->data_tgt.size();
            ok = ok && write(&sz, sizeof(sz)) && (sz == 0 || write(ckpt->data_tgt.data(), sz));
            sz = ckpt->data_dft.size();
            ok = ok && write(&sz, sizeof(sz)) && (sz == 0 || write(ckpt->data_dft.data(), sz));
            sz = ckpt->data_spec.size();
            ok = ok && write(&sz, sizeof(sz)) && (sz == 0 || write(ckpt->data_spec.data(), sz));
            if (!ok) {
                break;
            }
        }
    }

    if (ok) {
        const uint64_t sz = main_size;
        ok = write(&sz, sizeof(sz)) && (sz == 0 || write_state(f, false));
    }
    if (ok) {
        const uint64_t sz = drft_size;
        ok = write(&sz, sizeof(sz)) && (sz == 0 || write_state(f, true));
    }

    if (ok) {
        f.flush();
        const uint64_t total_size = static_cast<uint64_t>(f.tellp());
        ok = write(&total_size, sizeof(total_size));
    }

    if (ok) {
        f.flush();
        ok = f.good();
    }
    f.close();
    ok = ok && !f.fail();

    if (ok) {
        std::error_code ec;
        file_size = std::filesystem::file_size(tmp_path, ec);
        ok = !ec && (limit_size == 0 || file_size <= limit_size);
    }

    if (!ok) {
        std::remove(tmp_path.c_str());
        SRV_ERR("ssd cache: failed to write '%s'\n", tmp_path.c_str());
        return false;
    }

    // publish atomically, the previous snapshot stays until this succeeds
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        SRV_ERR("ssd cache: failed to publish '%s'\n", path.c_str());
        return false;
    }

    return true;
}

bool server_prompt_cache_ssd::read_header(const std::string & path, entry & e, server_prompt_cache_ssd_fingerprint & fp_out) const {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }

    // total file size, used to validate the sizes read from the file
    f.seekg(0, std::ios::end);
    const uint64_t file_size = static_cast<uint64_t>(f.tellg());
    f.seekg(0, std::ios::beg);

    auto read = [&](void * data, size_t size) -> bool {
        f.read(reinterpret_cast<char *>(data), static_cast<std::streamsize>(size));
        return f.good();
    };

    uint32_t magic, version;
    if (!read(&magic, sizeof(magic)) || magic != SSD_MAGIC) {
        return false;
    }
    if (!read(&version, sizeof(version)) || (version != SSD_VERSION && version != SSD_VERSION_LAYOUT)) {
        return false;
    }

    int64_t last_access_ms;
    if (!read(&last_access_ms, sizeof(last_access_ms))) {
        return false;
    }

    server_prompt_cache_ssd_fingerprint fp_file;
    if (!read_fingerprint(read, version, fp_file)) {
        return false;
    }

    uint8_t has_mtmd;
    if (!read(&has_mtmd, sizeof(has_mtmd))) {
        return false;
    }

    uint32_t n_tokens;
    if (!read(&n_tokens, sizeof(n_tokens))) {
        return false;
    }

    // the token data must fit in the remaining file
    const uint64_t tokens_size = static_cast<uint64_t>(n_tokens) * sizeof(llama_token);
    const uint64_t pos = static_cast<uint64_t>(f.tellg());
    if (pos > file_size || tokens_size > file_size - pos) {
        return false;
    }

    llama_tokens packed(n_tokens);
    if (!read(packed.data(), packed.size() * sizeof(llama_token))) {
        return false;
    }

    server_tokens tokens;
    try {
        tokens = server_tokens::deserialize(packed, has_mtmd != 0);
    } catch (const std::exception &) {
        return false;
    }

    // validate the trailing total size to catch a truncated body
    if (file_size < sizeof(uint64_t)) {
        return false;
    }
    f.seekg(static_cast<std::streamoff>(file_size - sizeof(uint64_t)));
    uint64_t total_size;
    if (!read(&total_size, sizeof(total_size))) {
        return false;
    }
    if (total_size != file_size - sizeof(total_size)) {
        return false;
    }

    e.key            = make_key(tokens);
    e.size           = file_size;
    e.last_access_ms = last_access_ms;
    e.n_tokens       = tokens.size();
    e.tokens         = std::move(tokens);
    fp_out           = fp_file;

    return true;
}

bool server_prompt_cache_ssd::read_state(const entry & e, server_prompt & prompt, server_prompt_data & data) const {
    bool invalid_data;
    return read_state(e, prompt, data, nullptr, nullptr, 0, invalid_data);
}

bool server_prompt_cache_ssd::read_state(const entry & e, server_prompt & prompt, server_prompt_data & data, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, bool & invalid_data) const {
    invalid_data = true;
    prompt.invalidate_ssd_snapshot();
    std::ifstream f(entry_path(e.key), std::ios::binary);
    if (!f) {
        return false;
    }

    f.seekg(0, std::ios::end);
    const uint64_t file_size = static_cast<uint64_t>(f.tellg());
    f.seekg(0, std::ios::beg);

    auto read = [&](void * dst, size_t size) -> bool {
        f.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(size));
        return f.good();
    };

    // check that a blob of the given size fits in the remaining file
    auto fits = [&](uint64_t size) -> bool {
        const uint64_t pos = static_cast<uint64_t>(f.tellg());
        return pos <= file_size && size <= file_size - pos;
    };

    uint32_t magic, version;
    if (!read(&magic, sizeof(magic)) || magic != SSD_MAGIC) {
        return false;
    }
    if (!read(&version, sizeof(version)) || (version != SSD_VERSION && version != SSD_VERSION_LAYOUT)) {
        return false;
    }

    int64_t last_access_ms;
    if (!read(&last_access_ms, sizeof(last_access_ms))) {
        return false;
    }

    server_prompt_cache_ssd_fingerprint fp_file;
    if (!read_fingerprint(read, version, fp_file) || fp_file != fp) {
        return false;
    }

    uint8_t has_mtmd;
    if (!read(&has_mtmd, sizeof(has_mtmd))) {
        return false;
    }

    uint32_t n_tokens;
    if (!read(&n_tokens, sizeof(n_tokens))) {
        return false;
    }

    const uint64_t tokens_size = static_cast<uint64_t>(n_tokens) * sizeof(llama_token);
    if (!fits(tokens_size)) {
        return false;
    }

    llama_tokens packed(n_tokens);
    if (!read(packed.data(), packed.size() * sizeof(llama_token))) {
        return false;
    }

    try {
        prompt.tokens = server_tokens::deserialize(packed, has_mtmd != 0);
    } catch (const std::exception &) {
        return false;
    }

    uint32_t n_ckpt;
    if (!read(&n_ckpt, sizeof(n_ckpt))) {
        return false;
    }
    prompt.checkpoints.clear();
    for (uint32_t i = 0; i < n_ckpt; ++i) {
        common_prompt_checkpoint ckpt;
        uint64_t sz;
        if (!read(&ckpt.n_tokens, sizeof(ckpt.n_tokens))) return false;
        if (!read(&ckpt.id_task,  sizeof(ckpt.id_task)))  return false;
        if (!read(&ckpt.pos_min,  sizeof(ckpt.pos_min)))   return false;
        if (!read(&ckpt.pos_max,  sizeof(ckpt.pos_max)))   return false;
        if (!read(&sz, sizeof(sz))) return false;
        if (!fits(sz)) return false;
        ckpt.data_tgt.resize(sz);
        if (sz && !read(ckpt.data_tgt.data(), sz)) return false;
        if (!read(&sz, sizeof(sz))) return false;
        if (!fits(sz)) return false;
        ckpt.data_dft.resize(sz);
        if (sz && !read(ckpt.data_dft.data(), sz)) return false;
        if (!read(&sz, sizeof(sz))) return false;
        if (!fits(sz)) return false;
        ckpt.data_spec.resize(sz);
        if (sz && !read(ckpt.data_spec.data(), sz)) return false;
        prompt.checkpoints.push_back(std::make_shared<const common_prompt_checkpoint>(std::move(ckpt)));
    }

    uint64_t main_size;
    if (!read(&main_size, sizeof(main_size))) {
        return false;
    }
    if (!fits(main_size)) {
        return false;
    }
    const auto main_pos = f.tellg();
    f.seekg(static_cast<std::streamoff>(main_size), std::ios::cur);

    uint64_t drft_size;
    if (!read(&drft_size, sizeof(drft_size))) {
        return false;
    }
    if (!fits(drft_size)) {
        return false;
    }
    const auto drft_pos = f.tellg();
    f.seekg(static_cast<std::streamoff>(drft_size), std::ios::cur);

    // the trailing total size guards against truncated files
    uint64_t total_size;
    if (!read(&total_size, sizeof(total_size))) {
        return false;
    }
    if (file_size < sizeof(total_size) || total_size != file_size - sizeof(total_size) ||
            static_cast<uint64_t>(f.tellg()) != file_size) {
        return false;
    }

    // Check both state headers before reading the main payload or changing either context.
    if (ctx_tgt) {
        auto valid_header = [&](std::streampos pos, uint64_t size) {
            if (size < sizeof(LLAMA_STATE_SEQ_IO_MAGIC) + sizeof(llama_seq_id)) {
                return false;
            }
            f.seekg(pos);
            uint32_t magic;
            return read(&magic, sizeof(magic)) && magic == LLAMA_STATE_SEQ_IO_MAGIC;
        };
        if (!valid_header(main_pos, main_size) || (drft_size > 0 && !valid_header(drft_pos, drft_size))) {
            return false;
        }
        if ((ctx_dft != nullptr) != (drft_size > 0)) {
            return false;
        }
        invalid_data = false;
    }

    if (!ctx_tgt || !streaming) {
        f.seekg(main_pos);
        data.main.resize(main_size);
        if (main_size && !read(data.main.data(), main_size)) {
            invalid_data = f.eof();
            return false;
        }
        f.seekg(drft_pos);
        data.drft.resize(drft_size);
        if (drft_size && !read(data.drft.data(), drft_size)) {
            invalid_data = f.eof();
            return false;
        }
    }

    if (ctx_tgt) {
        auto restore = [&](llama_context * ctx, std::streampos pos, uint64_t size, const common_state_data & buffer) {
            auto apply = [&](llama_io_read_i & io) {
                const size_t n = llama_state_seq_read(ctx, io, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
                if (n != size) {
                    invalid_data = io.has_invalid_data() || n > 0;
                    return false;
                }
                return true;
            };
            if (streaming) {
                f.seekg(pos);
                ssd_io_read io(f, size, io_buffer_size);
                return apply(io);
            }
            ssd_io_read_buffer io(buffer);
            return apply(io);
        };
        if (!restore(ctx_tgt, main_pos, main_size, data.main)) {
            return false;
        }
        if (drft_size > 0 && !restore(ctx_dft, drft_pos, drft_size, data.drft)) {
            return false;
        }
    }

    return true;
}

bool server_prompt_cache_ssd::save(const server_prompt_cache_state & state) {
    return save(state.prompt, state.data.main.size(), state.data.drft.size(), [&](std::ostream & f, bool draft) {
        const auto & data = draft ? state.data.drft : state.data.main;
        f.write(reinterpret_cast<const char *>(data.data()), data.size());
        return f.good();
    });
}

bool server_prompt_cache_ssd::save_context(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    if (prompt.tokens.empty()) {
        return false;
    }
    if (is_saved(prompt)) {
        return true;
    }
    try {
        const size_t main_size = llama_state_seq_get_size_ext(ctx_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t drft_size = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (main_size == 0 || (ctx_dft && drft_size == 0)) {
            SRV_ERR("%s", "ssd cache: failed to determine sequence state size\n");
            return false;
        }

        if (streaming) {
            return save(prompt, main_size, drft_size, [&](std::ostream & f, bool draft) {
                const size_t size = draft ? drft_size : main_size;
                ssd_io_write io(f, size, io_buffer_size);
                return llama_state_seq_write(draft ? ctx_dft : ctx_tgt, io, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) == size;
            });
        }

        server_prompt_cache_state state;
        state.prompt = prompt.clone();
        state.data.main.resize(main_size);
        state.data.drft.resize(drft_size);
        if (llama_state_seq_get_data_ext(ctx_tgt, state.data.main.data(), main_size, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) != main_size ||
                (ctx_dft && llama_state_seq_get_data_ext(ctx_dft, state.data.drft.data(), drft_size, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) != drft_size)) {
            SRV_ERR("%s", "ssd cache: failed to capture sequence state\n");
            return false;
        }
        if (!save(state)) {
            return false;
        }
        prompt.ssd_snapshot_id = state.prompt.ssd_snapshot_id;
        return true;
    } catch (const std::exception & err) {
        SRV_ERR("ssd cache: failed to save context: %s\n", err.what());
        return false;
    }
}

bool server_prompt_cache_ssd::is_saved(const server_prompt & prompt) const {
    if (prompt.ssd_snapshot_id == 0) {
        return false;
    }
    const auto it = index.find(make_key(prompt.tokens));
    if (it == index.end() || it->second->snapshot_id != prompt.ssd_snapshot_id) {
        return false;
    }
    std::error_code ec;
    return std::filesystem::file_size(entry_path(it->first), ec) == it->second->size && !ec;
}

bool server_prompt_cache_ssd::save(const server_prompt & prompt, size_t main_size, size_t drft_size, const state_writer & write_state) {
    if (prompt.tokens.size() == 0) {
        return false;
    }

    const std::string key  = make_key(prompt.tokens);
    const std::string path = entry_path(key);
    const int64_t now = now_ms();

    size_t file_size = 0;
    if (!save_file(path, prompt, main_size, drft_size, write_state, now, file_size)) {
        return false;
    }

    const uint64_t snapshot_id = next_snapshot_id.fetch_add(1, std::memory_order_relaxed);
    auto it = index.find(key);
    if (it != index.end()) {
        total_size -= it->second->size;
        it->second->size           = file_size;
        it->second->last_access_ms = now;
        it->second->n_tokens       = prompt.tokens.size();
        it->second->tokens         = prompt.tokens.clone();
        it->second->snapshot_id    = snapshot_id;
        lru.splice(lru.end(), lru, it->second);
    } else {
        entry e;
        e.key            = key;
        e.size           = file_size;
        e.last_access_ms = now;
        e.n_tokens       = prompt.tokens.size();
        e.tokens         = prompt.tokens.clone();
        e.snapshot_id    = snapshot_id;
        lru.push_back(std::move(e));
        index[lru.back().key] = std::prev(lru.end());
    }
    total_size += file_size;

    update();

    if (index.find(key) == index.end()) {
        return false;
    }
    prompt.ssd_snapshot_id = snapshot_id;
    return true;
}

const server_prompt_cache_ssd::entry * server_prompt_cache_ssd::find_best(const server_tokens & tokens_new, int & lcp_out) {
    lcp_out = -1;
    const entry * best = nullptr;

    for (const auto & e : lru) {
        const int lcp = static_cast<int>(e.tokens.get_common_prefix(tokens_new));
        const float f_keep = static_cast<float>(lcp) / static_cast<float>(e.tokens.size());
        if (f_keep < 0.25f) {
            continue;
        }
        if (lcp > lcp_out) {
            lcp_out = lcp;
            best = &e;
        }
    }

    if (best == nullptr) {
        n_misses_++;
    }

    return best;
}

bool server_prompt_cache_ssd::load(const entry & e, server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    const std::string path = entry_path(e.key);

    const std::string key = e.key;
    auto fail = [&](bool remove_entry) {
        // A streamed restore may already have changed either context.
        if (ctx_tgt) {
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), id_slot, -1, -1);
        }
        if (ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, -1, -1);
        }
        prompt.clear();
        if (remove_entry) {
            std::remove(path.c_str());
            auto it = index.find(key);
            if (it != index.end()) {
                total_size -= it->second->size;
                lru.erase(it->second);
                index.erase(it);
            }
        }
        return false;
    };

    server_prompt prompt_loaded;
    server_prompt_data data;
    try {
        bool invalid_data;
        if (!read_state(e, prompt_loaded, data, ctx_tgt, ctx_dft, id_slot, invalid_data)) {
            SRV_ERR("ssd cache: failed to restore state '%s' (%s)\n", key.c_str(), invalid_data ? "invalid data" : "runtime failure, keeping snapshot");
            return fail(invalid_data);
        }
    } catch (const std::exception & err) {
        SRV_ERR("ssd cache: failed to restore state '%s': %s\n", key.c_str(), err.what());
        return fail(false);
    }

    prompt = std::move(prompt_loaded);

    // mark as most recently used
    const int64_t now = now_ms();
    touch_file(path, now);
    auto it = index.find(e.key);
    if (it != index.end()) {
        prompt.ssd_snapshot_id = it->second->snapshot_id;
        it->second->last_access_ms = now;
        lru.splice(lru.end(), lru, it->second);
    }

    n_hits_++;

    return true;
}

void server_prompt_cache_ssd::update() {
    if (limit_size == 0) {
        return;
    }

    while (!lru.empty() && total_size > limit_size) {
        const std::string key = lru.front().key;
        const size_t size     = lru.front().size;
        SRV_WRN("ssd cache: size limit reached, evicting '%s' (%.3f MiB)\n", key.c_str(), size / (1024.0 * 1024.0));

        std::remove(entry_path(key).c_str());
        index.erase(key);
        total_size -= size;
        lru.pop_front();

        n_evictions_++;
    }
}

void server_prompt_cache_ssd::touch_file(const std::string & path, int64_t last_access_ms) const {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    if (!f) {
        return;
    }
    // last_access_ms sits right after magic(4) + version(4)
    f.seekp(sizeof(uint32_t) * 2);
    f.write(reinterpret_cast<const char *>(&last_access_ms), sizeof(last_access_ms));
    f.flush();
}
