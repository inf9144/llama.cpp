#pragma once

#ifdef GGML_USE_HIP
struct ggml_tensor;
struct ggml_backend_cuda_context;
struct ggml_cuda_gated_delta_net_fused_cache;

// Experimental internal op, not used by the production model builder yet.
// Cache-fusion plumbing is shared with the padded GDN path.
bool ggml_cuda_is_native_gdp(const ggml_tensor * op);
bool ggml_cuda_native_gdp_supported(const ggml_tensor * op);
void ggml_cuda_op_native_gdp(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_native_gdp_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                        const ggml_cuda_gated_delta_net_fused_cache & cache);
#endif
