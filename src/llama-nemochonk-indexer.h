#pragma once

#include "ggml.h"

#include <algorithm>
#include <cstdlib>

// Opt-in while validating the ROCm memory/performance trade-off. Read once per
// process: changing the graph mode while a context is alive is not supported.
inline int64_t llama_nemochonk_indexer_tile() {
    static const int64_t tile = []() -> int64_t {
        const char * value = std::getenv("LLAMA_NEMO_INDEXER_TILE");
        if (!value) {
            return 0;
        }
        char * end = nullptr;
        const long n = std::strtol(value, &end, 10);
        return end != value && *end == '\0' && (n == 16 || n == 32 || n == 64 || n == 128) ? n : 0;
    }();
    return tile;
}

// The indexer and top-k are independent across query rows. Keep full key
// extent (including masks) for each row, but only materialize a small group
// of score rows at a time. The left-associated concat makes the previous
// group's scores dead before the next group is evaluated by the allocator.
// No score approximation, key truncation, or change to the selected K.
inline ggml_tensor * llama_nemochonk_indexer_top_k_tiled(
        ggml_context * ctx, ggml_tensor * q, ggml_tensor * keys,
        ggml_tensor * weights, ggml_tensor * mask, int64_t top_k, int64_t tile) {
    const int64_t tokens = q->ne[2];
    GGML_ASSERT(tile >= 16 && tile % 8 == 0);
    GGML_ASSERT(mask->type == GGML_TYPE_F16);
    GGML_ASSERT(tokens == weights->ne[1] && tokens == mask->ne[1]);
    if (tokens <= tile) {
        return ggml_top_k(ctx, ggml_lightning_indexer(ctx, q, keys, weights, mask), top_k);
    }

    ggml_tensor * indices = nullptr;
    for (int64_t start = 0; start < tokens; ) {
        int64_t count = std::min(tile, tokens - start);
        // The 4-head ROCm indexer chooses a different vector kernel below
        // eight queries. Avoid a 1..7-row tail so all tiles use the same
        // kernel as the untiled prefill, even for an uneven final ubatch.
        if (tokens - start > tile && tokens - start - tile < 8) {
            count -= 8;
        }
        auto * qt = ggml_view_4d(ctx, q, q->ne[0], q->ne[1], count, q->ne[3],
                q->nb[1], q->nb[2], q->nb[3], start*q->nb[2]);
        auto * wt = ggml_view_4d(ctx, weights, weights->ne[0], count, weights->ne[2], weights->ne[3],
                weights->nb[1], weights->nb[2], weights->nb[3], start*weights->nb[1]);
        auto * mt = ggml_view_4d(ctx, mask, mask->ne[0], count, mask->ne[2], mask->ne[3],
                mask->nb[1], mask->nb[2], mask->nb[3], start*mask->nb[1]);
        auto * scores = ggml_lightning_indexer(ctx, qt, keys, wt, mt);
        ggml_set_name(scores, "nemochonk_indexer_tile_scores");
        auto * selected = ggml_top_k(ctx, scores, top_k);
        indices = indices ? ggml_concat(ctx, indices, selected, 1) : selected;
        start += count;
    }
    return indices;
}

// Backend-local fusion: the score tile is private scratch belonging to this
// node. No score views/concat nodes can extend its lifetime across graph splits.
// Only enabled for the single-stream NemoChonk shape, on a supporting ROCm device.
// Avoid extra launches for small score tensors, but bound the working set
// for wide/deep prefill. Keep forced modes for regression A/B until the
// long-context acceptance run is complete.
inline int64_t llama_nemochonk_indexer_auto_tile(int64_t n_kv, int64_t tokens) {
    constexpr int64_t tile = 32;
    constexpr int64_t min_saved_scores = 16*1024*1024/sizeof(float);
    return n_kv >= 16384 && n_kv <= INT32_MAX && tokens > tile && tokens <= 1024 &&
           n_kv*(tokens-tile) >= min_saved_scores ? tile : 0;
}

inline int64_t llama_nemochonk_indexer_backend_tile(int64_t n_kv, int64_t tokens) {
    static const int64_t forced = []() -> int64_t {
        const char * value = std::getenv("LLAMA_NEMO_INDEXER_BACKEND_TILE");
        if (!value) {
            return -1; // automatic
        }
        char * end = nullptr;
        const long n = std::strtol(value, &end, 10);
        return end != value && *end == '\0' && (n == 0 || n == 16 || n == 32 || n == 64 || n == 128) ? n : 0;
    }();
    return forced >= 0 ? forced : llama_nemochonk_indexer_auto_tile(n_kv, tokens);
}

inline ggml_tensor * llama_nemochonk_indexer_top_k_backend(
        ggml_context * ctx, ggml_tensor * q, ggml_tensor * keys,
        ggml_tensor * weights, ggml_tensor * mask, int64_t top_k, int64_t tile) {
    GGML_ASSERT(tile == 16 || tile == 32 || tile == 64 || tile == 128);
    GGML_ASSERT(q->ne[0] == 128 && q->ne[1] == 4 && q->ne[3] == 1);
    GGML_ASSERT(q->type == GGML_TYPE_F32 && keys->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(weights->type == GGML_TYPE_F32 && mask->type == GGML_TYPE_F16);
    GGML_ASSERT(keys->ne[0] == q->ne[0] && keys->ne[1] == 1 && keys->ne[3] == 1);
    GGML_ASSERT(mask->ne[0] == keys->ne[2] && mask->ne[1] == q->ne[2] &&
                mask->ne[2] == 1 && mask->ne[3] == 1);
    GGML_ASSERT(weights->ne[0] == q->ne[1] && weights->ne[1] == q->ne[2] &&
                weights->ne[2] == 1 && weights->ne[3] == 1);
    GGML_ASSERT(top_k == 2048 && keys->ne[2] > top_k && q->ne[2] > tile);
    ggml_tensor * args[] = { q, keys, weights, mask };
    auto * ids = ggml_custom_4d(ctx, GGML_TYPE_I32, top_k, q->ne[2], 1, 1, args, 4,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_nemo_indexer_top_k"));
    ids->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) tile;
    return ids;
}

// Direct sparse FA is beneficial from 16k measured KV cells on both RDNA3
// cards. The backend/type/shape checks still gate dispatch. Explicit zero
// preserves dense for regression or temporary diagnosis.
inline int64_t llama_nemochonk_sparse_min_kv() {
    static const int64_t min_kv = []() -> int64_t {
        const char * value = std::getenv("LLAMA_NEMO_SPARSE_MIN_KV");
        if (!value) {
            return 16384;
        }
        char * end = nullptr;
        const long long n = std::strtoll(value, &end, 10);
        return end != value && *end == '\0' && n >= 4096 && n <= INT32_MAX ? n : 0;
    }();
    return min_kv;
}

// TOP_K supplies unique physical cache cell IDs, in unspecified order. The
// original binary (0/-inf, no additive bias) KQ mask must still be applied:
// in short/fragmented rows it can invalidate selected -inf scores.
// Return valid cells in ascending physical-cell order, then -1 padding.
// This also stabilizes sparse FA's reduction order across identical selections.
inline ggml_tensor * llama_nemochonk_sparse_ids(
        ggml_context * ctx, ggml_tensor * top_k, ggml_tensor * mask) {
    GGML_ASSERT(top_k->type == GGML_TYPE_I32 && top_k->ne[0] == 2048);
    GGML_ASSERT(top_k->ne[2] == 1 && top_k->ne[3] == 1 && top_k->ne[1] > 0);
    GGML_ASSERT(mask->type == GGML_TYPE_F16 && mask->ne[0] > 2048 && mask->ne[0] <= INT32_MAX);
    GGML_ASSERT(mask->ne[1] == top_k->ne[1] && mask->ne[2] == 1 && mask->ne[3] == 1);
    ggml_tensor * args[] = { top_k, mask };
    return ggml_custom_4d(ctx, GGML_TYPE_I32, top_k->ne[0], top_k->ne[1], 1, 1, args, 2,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_nemo_sparse_ids"));
}
