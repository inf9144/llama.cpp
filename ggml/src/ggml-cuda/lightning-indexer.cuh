#include "common-context.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

#ifdef GGML_USE_HIP
// Backend-local, exact query-row tiling; score scratch is accounted for in
// the result allocation, rather than a hidden hipMalloc at execution time.
bool ggml_cuda_nemo_indexer_top_k_supported(const ggml_tensor * dst);
size_t ggml_cuda_nemo_indexer_top_k_alloc_size(const ggml_tensor * dst);
void ggml_cuda_nemo_indexer_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif
