#include "nemochonk-gdp.cuh"

#ifdef GGML_USE_HIP
#include "gated_delta_net.cuh"
#include "common-launch.cuh"
#include "gdn-reduce.cuh"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int gdp_k = 128;
constexpr int gdp_v = 64;
constexpr int gdp_steps = 3;

struct native_args {
    const float * q, * k, * v, * g, * b, * state;
    const float * pk, * pv, * pgb;
    const int32_t * nr; // replay count in recurrent steps (multiple of three)
    float * attn, * new_state;
    int64_t H, T, B, P; // T=model tokens, P=pending recurrent steps
    bool keep;
    float * stores[4];
    int64_t st2[4], st3[4];
};

// Each group owns one state column. Load one key shard, perform a delta
// update, and (only for the last substep) read the compact query. The two
// ungated steps have no log-gate load, exp or state-decay multiplication.
template <int L, bool decay, bool store, bool readout>
static __device__ __forceinline__ void native_step(
        float (&state)[gdp_k/L], const float * key, float value, float gate, float beta,
        int lane, int col, bool first, const float * q, float * attn,
        float * pk, float * pv, float * pb) {
    constexpr int R = gdp_k/L;
    float k[R];
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        k[r] = key[r*L + lane];
        sum += state[r]*k[r];
    }
    const float kv = gdn_warp_sum<L>(sum);
    const float d = (value - (decay ? gate*kv : kv))*beta;
    float out = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if constexpr (decay) {
            state[r] = gate*state[r] + k[r]*d;
        } else {
            state[r] += k[r]*d;
        }
        if constexpr (readout) {
            out += state[r]*q[r*L + lane];
        }
    }
    if constexpr (readout) {
        const float y = gdn_warp_sum<L, true>(out)*(1.0f/sqrtf((float)gdp_k));
        if (lane == 0) {
            attn[col] = y;
        }
    }
    if constexpr (store) {
        if (first) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                pk[r*L + lane] = k[r];
            }
            if (lane == 0) {
                *pb = beta;
            }
        }
        if (lane == 0) {
            pv[col] = value;
        }
    }
}

template <int C, bool fused_pending>
__global__ void __launch_bounds__(ggml_cuda_get_physical_warp_size()*4, 2)
native_gdp_kernel(native_args a) {
    constexpr int W = ggml_cuda_get_physical_warp_size();
    constexpr int L = W/C;
    constexpr int R = gdp_k/L;
    const int lane = threadIdx.x % L;
    const int c = threadIdx.x/L;
    const int col = (blockIdx.z*blockDim.y + threadIdx.y)*C + c;
    const int64_t h = blockIdx.x;
    const int64_t s = blockIdx.y;
    const bool first = blockIdx.z == 0 && threadIdx.y == 0 && c == 0;

    const int64_t state_off = (s*a.H + h)*gdp_k*gdp_v;
    const float * initial = a.state + state_off + col*gdp_k;
    float * final_state = a.new_state + state_off + col*gdp_k;
    float state[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        state[r] = initial[r*L + lane];
    }

    // Replay the kept pending tokens. State, V and gate cache are compact;
    // K and beta still have the three real updates of every model token.
    const int n_replay = a.nr[s];
    const int64_t p_tokens = a.P/gdp_steps;
    const float * pk = a.pk + (s*a.P*a.H + h)*gdp_k;
    const float * pv = a.pv + (s*a.P*a.H + h)*gdp_v;
    const float * pg = a.pgb + s*(a.P + p_tokens)*a.H + h;
    const float * pb = pg + p_tokens*a.H;
    const int64_t dk = a.H*gdp_k;
    const int64_t dv = a.H*gdp_v;

    // n_rep is produced in groups of three by the recurrent-memory layer.
    // The prototype uses the same units. Reject malformed counts without
    // touching the pending buffers (all threads see the same count).
    assert(n_replay >= 0 && n_replay <= a.P && n_replay%gdp_steps == 0);
    if (n_replay < 0 || n_replay > a.P || n_replay%gdp_steps != 0) {
        return;
    }
    for (int64_t t = 0; t < n_replay/gdp_steps; ++t) {
        const int64_t j = t*gdp_steps;
        const float gate = expf(pg[t*a.H]);
        native_step<L, true, false, false>(state, pk+j*dk, pv[j*dv+col], gate, pb[j*a.H],
                                           lane, col, false, nullptr, nullptr, nullptr, nullptr, nullptr);
        native_step<L, false, false, false>(state, pk+(j+1)*dk, pv[(j+1)*dv+col], 1.0f, pb[(j+1)*a.H],
                                            lane, col, false, nullptr, nullptr, nullptr, nullptr, nullptr);
        native_step<L, false, false, false>(state, pk+(j+2)*dk, pv[(j+2)*dv+col], 1.0f, pb[(j+2)*a.H],
                                            lane, col, false, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
    if (a.keep) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            final_state[r*L + lane] = state[r];
        }
    }

    const float * q = a.q + (s*a.T*a.H + h)*gdp_k;
    const float * k = a.k + (s*a.T*gdp_steps*a.H + h)*gdp_k;
    const float * v = a.v + (s*a.T*gdp_steps*a.H + h)*gdp_v;
    const float * g = a.g + s*a.T*a.H + h;
    const float * b = a.b + s*a.T*gdp_steps*a.H + h;
    float * attn = a.attn + (s*a.T*a.H + h)*gdp_v;

    float * sk = nullptr, * sv = nullptr, * sg = nullptr, * sb = nullptr;
    if constexpr (fused_pending) {
        sk = a.stores[0] + s*a.st3[0] + h*gdp_k;
        sv = a.stores[1] + s*a.st3[1] + h*gdp_v;
        sg = a.stores[2] + s*a.st3[2] + h;
        sb = a.stores[3] + s*a.st3[3] + h;
    }

    // One iteration per real token. The first update decays, the next two
    // are pure delta updates; the query is used only at the end.
    for (int64_t t = 0; t < a.T; ++t) {
        const float log_g = *g;
        const float gate = expf(log_g);
        if constexpr (fused_pending) {
            if (first && lane == 0) {
                *sg = log_g;
            }
        }
        native_step<L, true, fused_pending, false>(
                state, k, v[col], gate, *b, lane, col, first, nullptr, nullptr, sk, sv, sb);
        k += dk; v += dv; b += a.H;
        if constexpr (fused_pending) {
            sk += a.st2[0]; sv += a.st2[1]; sb += a.st2[3];
        }
        native_step<L, false, fused_pending, false>(
                state, k, v[col], 1.0f, *b, lane, col, first, nullptr, nullptr, sk, sv, sb);
        k += dk; v += dv; b += a.H;
        if constexpr (fused_pending) {
            sk += a.st2[0]; sv += a.st2[1]; sb += a.st2[3];
        }
        native_step<L, false, fused_pending, true>(
                state, k, v[col], 1.0f, *b, lane, col, first, q, attn, sk, sv, sb);
        k += dk; v += dv; b += a.H;
        if constexpr (fused_pending) {
            sk += a.st2[0]; sv += a.st2[1]; sb += a.st2[3]; sg += a.st2[2];
        }
        q += dk; g += a.H; attn += dv;
    }
    if (!a.keep) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            final_state[r*L + lane] = state[r];
        }
    }
}

static bool shape(const ggml_tensor * t, ggml_type type, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
    return t && t->type == type && ggml_is_contiguous(t) &&
           t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == n2 && t->ne[3] == n3;
}

static void launch_native(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                          const ggml_cuda_gated_delta_net_fused_cache * cache) {
    GGML_ASSERT(ggml_cuda_native_gdp_supported(dst));
    native_args a = {};
    a.q = (const float *)dst->src[0]->data;
    a.k = (const float *)dst->src[1]->data;
    a.v = (const float *)dst->src[2]->data;
    a.g = (const float *)dst->src[3]->data;
    a.b = (const float *)dst->src[4]->data;
    a.state = (const float *)dst->src[5]->data;
    a.pk = (const float *)dst->src[6]->data;
    a.pv = (const float *)dst->src[7]->data;
    a.pgb = (const float *)dst->src[8]->data;
    a.nr = (const int32_t *)dst->src[9]->data;
    a.H = dst->src[0]->ne[1];
    a.T = dst->src[0]->ne[2];
    a.B = dst->src[0]->ne[3];
    a.P = dst->src[6]->ne[2];
    a.keep = dst->op_params[GGML_INTERNAL_OP_PARAMS] != 0;
    a.attn = (float *)dst->data;
    a.new_state = cache ? cache->data : a.attn + a.T*a.B*a.H*gdp_v;
    if (cache) {
        for (int j = 0; j < 4; ++j) {
            a.stores[j] = cache->in_dst[j];
            a.st2[j] = cache->in_nb2[j];
            a.st3[j] = cache->in_nb3[j];
        }
    }
    const bool fused = a.stores[0] != nullptr;
    GGML_ASSERT(!fused || a.T*gdp_steps <= a.P);

    // Reuse the diagnostic geometry controls of the padded GDP experiment.
    static const int cols = [] {
        const char * e = getenv("GGML_HIP_NEMO_GDP_COLS");
        const int c = e ? atoi(e) : 2;
        GGML_ASSERT(c == 1 || c == 2 || c == 4);
        return c;
    }();
    static const int requested_warps = [] {
        const char * e = getenv("GGML_HIP_NEMO_GDP_WARPS");
        const int w = e ? atoi(e) : -1;
        GGML_ASSERT(w == -1 || w == 0 || w == 1 || w == 2 || w == 4);
        return w;
    }();
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    GGML_ASSERT(GGML_CUDA_CC_IS_RDNA3_0(dev.cc) && dev.warp_size == 32);
    // gfx1100 (Navi31) has more CUs and benefits from two waves per CTA;
    // gfx1101 (Navi32) slightly favors four for prefill. The decode timings
    // were effectively tied. Use CU count rather than the device ordinal.
    int warps = requested_warps < 0 ? (dev.nsm >= 80 ? 2 : 4) :
                requested_warps ? requested_warps : 4;
    if (requested_warps == 0) {
        while (warps > 1 && a.H*a.B*(gdp_v/(cols*warps)) < dev.nsm) {
            warps /= 2;
        }
    }
    dim3 grid(a.H, a.B, gdp_v/(cols*warps));
    dim3 block(dev.warp_size, warps, 1);
    auto params = ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream());
    static std::atomic<unsigned> seen[GGML_CUDA_MAX_DEVICES]{};
    const unsigned bit = fused ? 1u : cache ? 2u : 4u;
    auto & marker = seen[ctx.device];
    if (!(marker.load(std::memory_order_relaxed) & bit) &&
            !(marker.fetch_or(bit, std::memory_order_relaxed) & bit)) {
        GGML_LOG_INFO("Nemo HIP native GDP: 128x64, three steps (%s), cols=%d warps=%d (0=auto), device=%d actual_warps=%d\n",
                      fused ? "replay + fused pending" : cache ? "replay + fused state" : "replay",
                      cols, requested_warps < 0 ? warps : requested_warps, ctx.device, warps);
    }
#define LAUNCH(COLS) \
    if (fused) { ggml_cuda_kernel_launch(native_gdp_kernel<COLS, true>, params, a); } \
    else { ggml_cuda_kernel_launch(native_gdp_kernel<COLS, false>, params, a); }
    switch (cols) {
        case 1: { LAUNCH(1); break; }
        case 2: { LAUNCH(2); break; }
        default: { LAUNCH(4); break; }
    }
#undef LAUNCH
}
} // namespace

bool ggml_cuda_is_native_gdp(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    return id && strcmp(id, "ggml_internal_nemo_gdp_native") == 0;
}

bool ggml_cuda_native_gdp_supported(const ggml_tensor * op) {
    if (!ggml_cuda_is_native_gdp(op) || !op->src[0] || !op->src[6]) {
        return false;
    }
    const int64_t H = op->src[0]->ne[1];
    const int64_t T = op->src[0]->ne[2];
    const int64_t B = op->src[0]->ne[3];
    const int64_t P = op->src[6]->ne[2];
    if (H <= 0 || H > 256 || B <= 0 || B > 65535 || T <= 0 || T > INT32_MAX/gdp_steps ||
            P <= 0 || P > INT32_MAX/gdp_steps || P%gdp_steps != 0) {
        return false;
    }
    return shape(op->src[0], GGML_TYPE_F32, gdp_k, H, T, B) &&
           shape(op->src[1], GGML_TYPE_F32, gdp_k, H, T*gdp_steps, B) &&
           shape(op->src[2], GGML_TYPE_F32, gdp_v, H, T*gdp_steps, B) &&
           shape(op->src[3], GGML_TYPE_F32, 1, H, T, B) &&
           shape(op->src[4], GGML_TYPE_F32, 1, H, T*gdp_steps, B) &&
           shape(op->src[5], GGML_TYPE_F32, gdp_k, gdp_v, H, B) &&
           shape(op->src[6], GGML_TYPE_F32, gdp_k, H, P, B) &&
           shape(op->src[7], GGML_TYPE_F32, gdp_v, H, P, B) &&
           shape(op->src[8], GGML_TYPE_F32, 1, H, P+P/gdp_steps, B) &&
           shape(op->src[9], GGML_TYPE_I32, B, 1, 1, 1) &&
           shape(op, GGML_TYPE_F32, gdp_v*H, B*(T+gdp_k), 1, 1);
}

void ggml_cuda_op_native_gdp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    launch_native(ctx, dst, nullptr);
}

void ggml_cuda_op_native_gdp_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                        const ggml_cuda_gated_delta_net_fused_cache & cache) {
    launch_native(ctx, dst, &cache);
}
#endif
