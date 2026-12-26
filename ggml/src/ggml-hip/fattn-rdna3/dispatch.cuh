#pragma once

#include "../../ggml-cuda/common-context.cuh"
#include "../../ggml-cuda/common.cuh"

namespace ggml::hip_rdna3_fattn {

// The fork's gfx11 FlashAttention path. Indexed bias / KV rows and new types
// are handled by the upstream dispatcher.
bool supported(int device, const ggml_tensor * dst);
size_t get_alloc_size(int device, const ggml_tensor * dst);
void compute(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

} // namespace ggml::hip_rdna3_fattn
