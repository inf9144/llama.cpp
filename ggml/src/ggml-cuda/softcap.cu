#include "common-context.cuh"
#include "common-launch.cuh"
#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = tanhf(scale * x[i]) * softcap;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(softcap_f32, launch_params, x, dst, scale, softcap, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

// SCALE -> TANH -> SCALE -> RELU -> SQR, with the same two scale factors.
static __global__ void softcap_relu_sqr_f32(const float * x, float * dst, const float scale, const float softcap, const int64_t n) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) {
        ggml_cuda_pdl_sync();
        const float r = fmaxf(tanhf(scale*x[i])*softcap, 0.0f);
        dst[i] = r*r;
    }
}

void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst,
                                  float scale, float softcap) {
    const int64_t n = ggml_nelements(dst);
    const auto params = ggml_cuda_kernel_launch_params((n + CUDA_SOFTCAP_BLOCK_SIZE - 1)/CUDA_SOFTCAP_BLOCK_SIZE,
                                                       CUDA_SOFTCAP_BLOCK_SIZE, 0, ctx.stream());
    ggml_cuda_kernel_launch(softcap_relu_sqr_f32, params, (const float *) src->data, (float *) dst->data, scale, softcap, n);
}
