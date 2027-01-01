#pragma once

// Internal server interface for transient GPU vision with CPU-resident weights.
// Keep this separate from mtmd.h to avoid rebuilding every MTMD consumer.
#include "mtmd.h"

struct mtmd_streamed_vision_info {
    size_t compute_bytes = 0; // actual image graph, including scheduled weight copies
    int gpu_matmuls = 0;
    int total_matmuls = 0;
};

// Conservative free VRAM: when the Linux AMD driver counters are available,
// cap the backend-reported free bytes to the physical VRAM left.
MTMD_API void mtmd_dynamic_device_memory(ggml_backend_dev_t dev, size_t * free, size_t * total);

// Return an empty estimate for unsupported batch types/devices. No graph buffers
// are allocated by the estimate. The CPU projector and its weights are unchanged.
MTMD_API mtmd_streamed_vision_info mtmd_batch_streamed_vision_estimate(
        mtmd_batch * batch, ggml_backend_dev_t dev, llama_flash_attn_type flash_attn);

// Re-measure immediately before execution. If donor is provided, reuse its
// compute buffer in-place (no free/reallocation). Output is host-only.
MTMD_API int32_t mtmd_batch_encode_streamed_vision(
        mtmd_batch * batch, ggml_backend_dev_t dev, llama_flash_attn_type flash_attn,
        size_t reserve_bytes, llama_context * donor = nullptr);
