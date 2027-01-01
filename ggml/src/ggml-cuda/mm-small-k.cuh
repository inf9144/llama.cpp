#pragma once

#include "common-context.cuh"

// matmul with a tiny inner dimension, e.g. the hyper-connection stream mixing of NemoChonk (K = 3)
#define MM_SMALL_K_MAX_K 8
#define MM_SMALL_K_MAX_M 16

bool ggml_cuda_should_use_mm_small_k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

#if defined(GGML_USE_HIP)
void ggml_cuda_op_nemo_hc_write(ggml_backend_cuda_context & ctx, const ggml_tensor * mix, const ggml_tensor * streams,
                              const ggml_tensor * write, const ggml_tensor * update, ggml_tensor * dst);
#endif
