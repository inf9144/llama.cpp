#include "common.cuh"

static __device__ __forceinline__ float rms_norm_warp_sum(float sum) {
#if defined(GGML_USE_HIP) && defined(RDNA3_0)
    // Keep the gfx11 FP32 RMS rounding order before activation quantization.
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += ggml_cuda_shfl_xor(sum, offset, WARP_SIZE);
    }
    return sum;
#else
    return warp_reduce_sum(sum);
#endif
}

template <int block_size, typename src_t = float>
static __device__ __forceinline__ float rms_norm_block_sum(float sum, float * shared_sums) {
#if defined(GGML_USE_HIP) && defined(RDNA3_0)
    if constexpr (std::is_same_v<src_t, float>) {
        sum = rms_norm_warp_sum(sum);
        if constexpr (block_size > WARP_SIZE) {
            static_assert(block_size <= 1024 && block_size % WARP_SIZE == 0);
            const int lane = threadIdx.x % WARP_SIZE;
            if (lane == 0) {
                shared_sums[threadIdx.x / WARP_SIZE] = sum;
            }
            __syncthreads();
            sum = rms_norm_warp_sum(lane < block_size / WARP_SIZE ? shared_sums[lane] : 0.0f);
        }
        return sum;
    }
#endif
    return block_reduce<block_reduce_method::SUM, block_size>(sum, shared_sums);
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Returns false for layouts/devices that should use the existing operations.
bool ggml_cuda_op_rms_norm_mul_sigmoid_fused(ggml_backend_cuda_context & ctx,
        const ggml_tensor * norm, const ggml_tensor * mul, const ggml_tensor * sigmoid, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
