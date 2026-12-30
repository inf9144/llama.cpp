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
