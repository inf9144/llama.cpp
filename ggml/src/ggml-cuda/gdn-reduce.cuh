#pragma once

#include "common-reduce.cuh"
#include "common.cuh"

template <int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ float gdn_warp_sum(float sum) {
#if defined(GGML_USE_HIP) && defined(RDNA3_0)
    static_assert(width >= 2 && width <= 32 && (width & (width - 1)) == 0);
    // Keep the descending XOR order for the inputs and state updates of the gfx11 recurrence.
    if constexpr (width == 32) {
        sum += ggml_hip_swizzle<GGML_HIP_SWIZZLE_SWAP16>(sum);
    }
    if constexpr (width >= 16) {
        sum += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(sum);
    }
    if constexpr (width >= 8) {
        constexpr int swizzle_xor4 = 0x101f;
        sum += ggml_hip_swizzle<swizzle_xor4>(sum);
    }
    if constexpr (width >= 4) {
        sum += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(sum);
    }
    return sum + ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(sum);
#else
    return warp_reduce_sum<width, only_lane0_is_used>(sum);
#endif
}
