#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// The real target-model layout: 24 heads, 128 query/key rows, 64 live value
// columns, three recurrent updates per token, 12 pending steps for MTP3.
static constexpr int64_t S = 128;
static constexpr int64_t H = 24;
static constexpr int64_t P = 12;
static constexpr int64_t D = S*S*H;

struct inputs {
    ggml_tensor * q;
    ggml_tensor * k;
    ggml_tensor * v;
    ggml_tensor * g;
    ggml_tensor * b;
    ggml_tensor * state;
    ggml_tensor * pk;
    ggml_tensor * pv;
    ggml_tensor * pgb;
    ggml_tensor * nr;

    inputs(ggml_context * ctx, int64_t T) {
        q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, T);
        k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, T);
        v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, T);
        g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H, T);
        b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H, T);
        state = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, S, H);
        pk = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, P);
        pv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, P);
        pgb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H, 2*P);
        nr = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    }

    void init(int32_t replay) const {
        std::mt19937 rng(0x474450);
        std::uniform_real_distribution<float> u(0, 1);
        for (auto * t : {q, k, v, g, b, state, pk, pv, pgb}) {
            std::vector<float> a(ggml_nelements(t));
            for (int64_t i = 0; i < (int64_t) a.size(); ++i) {
                const int64_t step = i/(t->ne[0]*t->ne[1]) % t->ne[2];
                float f = 2*u(rng)-1;
                if (t == q && step%3 != 2) {
                    f = 0;
                } else if ((t == v || t == pv) && i%S >= 64) {
                    f = 0;
                } else if (t == state) {
                    f = (i/S)%S >= 64 ? 0 : f*0.05f;
                } else if (t == g) {
                    f = step%3 == 0 ? -0.125f*u(rng) : 0;
                } else if (t == pgb) {
                    f = step >= P ? u(rng) : (step%3 == 0 ? -0.125f*u(rng) : 0);
                } else if (t == b) {
                    f = u(rng);
                }
                a[i] = f;
            }
            if (t == q || t == k || t == pk) {
                for (size_t i = 0; i < a.size(); i += S) {
                    float n2 = 0.0f;
                    for (int64_t j = 0; j < S; ++j) {
                        n2 += a[i+j]*a[i+j];
                    }
                    if (n2 > 0) {
                        const float norm = sqrtf(n2);
                        for (int64_t j = 0; j < S; ++j) {
                            a[i+j] /= norm;
                        }
                    }
                }
            }
            ggml_backend_tensor_set(t, a.data(), 0, ggml_nbytes(t));
        }
        ggml_backend_tensor_set(nr, &replay, 0, sizeof(replay));
    }
};

struct branch {
    ggml_cgraph * graph;
    ggml_tensor * gdn;
    ggml_tensor * state;
    ggml_tensor * pk;
    ggml_tensor * pv;
    ggml_tensor * pgb;

    branch(ggml_context * ctx, const inputs & in, int64_t T, bool keep, bool gdp) {
        graph = ggml_new_graph_custom(ctx, 128, false);
        gdn = ggml_gated_delta_net_ext(ctx, in.q, in.k, in.v, in.g, in.b, in.state,
                                      in.pk, in.pv, in.pgb, in.nr, keep);
        if (gdp) {
            ggml_gated_delta_net_set_gdp_layout(gdn, 64, 3);
        }

        // Match build_recurrent_attn_replay: CPY into distinct recurrent
        // cache buffers, followed by pending stores. The full pending
        // store fuses for T<=P; prefill only fuses the state store.
        state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
        pk = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, P);
        pv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, P);
        pgb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H, 2*P);
        const auto store = [&](ggml_tensor * src, ggml_tensor * dst) {
            ggml_build_forward_expand(graph, ggml_cpy(ctx, src, dst));
        };
        store(ggml_view_2d(ctx, gdn, D, 1, D*sizeof(float), S*H*T*sizeof(float)),
              ggml_view_2d(ctx, state, D, 1, D*sizeof(float), 0));

        const int64_t n = std::min(T, P);
        const auto pending = [&](ggml_tensor * x, ggml_tensor * dst, int64_t off) {
            store(ggml_view_4d(ctx, x, x->ne[0], H, n, 1, x->nb[1], x->nb[2], x->nb[3], 0),
                  ggml_view_4d(ctx, dst, x->ne[0], H, n, 1, dst->nb[1], dst->nb[2], dst->nb[3], off*dst->nb[2]));
        };
        pending(in.k, pk, 0);
        pending(in.v, pv, 0);
        pending(in.g, pgb, 0);
        pending(in.b, pgb, P);

        // Keep the attention result live as in the actual graph. No extra
        // DUP or SUM kernel: attention is the first S*H*T floats of gdn.
        auto * attn = ggml_view_3d(ctx, gdn, S, H, T, S*sizeof(float), S*H*sizeof(float), 0);
        ggml_build_forward_expand(graph, attn);
    }

    void init() const {
        for (auto * t : {gdn, state, pk, pv, pgb}) {
            // Nonzero padding catches missed stores, including fused state
            // tails and unused pending slots. The two branches share inputs.
            ggml_backend_tensor_memset(t, 0x3e, 0, ggml_nbytes(t));
        }
    }
};

static void eval(ggml_backend_t backend, const branch & br) {
    GGML_ASSERT(ggml_backend_graph_compute(backend, br.graph) == GGML_STATUS_SUCCESS);
}

static double timed(ggml_backend_t backend, const branch & br, int repeats) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    for (int i = 0; i < repeats; ++i) {
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, br.graph) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(backend);
    return std::chrono::duration<double, std::micro>(clock::now()-start).count()/repeats;
}

static double median(std::array<double, 5> a) {
    std::sort(a.begin(), a.end());
    return a[a.size()/2];
}

struct parity {
    double nmse = 0;
    double max_abs = 0;
    bool ok = true;

    void compare(const ggml_tensor * a, const ggml_tensor * b, size_t n,
                 bool exact = false, bool state_padding = false, bool attn_padding = false) {
        std::vector<float> x(n), y(n);
        ggml_backend_tensor_get(a, x.data(), 0, n*sizeof(float));
        ggml_backend_tensor_get(b, y.data(), 0, n*sizeof(float));
        double err2 = 0, norm2 = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(x[i]) || !std::isfinite(y[i])) {
                ok = false;
                continue;
            }
            const double e = (double)x[i] - y[i];
            max_abs = std::max(max_abs, std::abs(e));
            err2 += e*e;
            norm2 += (double)x[i]*x[i];
            // Check the structural zeros explicitly, not accidental zeros in
            // live columns (different warp reductions may round differently).
            const bool padding = (state_padding && (i/S)%S >= 64) ||
                                 (attn_padding && (i%S >= 64 || (i/(S*H))%3 != 2));
            if ((padding && (x[i] != 0 || y[i] != 0)) || (exact && x[i] != y[i])) {
                ok = false;
            }
        }
        nmse = std::max(nmse, err2/std::max(norm2, 1e-30));
        ok = ok && nmse <= 1e-6;
    }
};

static bool bench(ggml_backend_t backend, int64_t tokens) {
    const int64_t T = 3*tokens;
    const bool keep = T <= P;
    ggml_context_ptr ctx(ggml_init({2*1024*1024, nullptr, true}));
    GGML_ASSERT(ctx);
    const inputs in(ctx.get(), T);
    const branch a(ctx.get(), in, T, keep, false);
    const branch b(ctx.get(), in, T, keep, true);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);
    in.init(9);
    a.init();
    b.init();

    // Warm up both graph variants, including first capture/compilation.
    for (int i = 0; i < 4; ++i) {
        eval(backend, a);
        eval(backend, b);
    }
    parity p;
    p.compare(a.gdn, b.gdn, S*H*T, false, false, true);
    p.compare(a.state, b.state, D, false, true);
    p.compare(a.pk, b.pk, S*H*P, true);
    p.compare(a.pv, b.pv, S*H*P, true);
    p.compare(a.pgb, b.pgb, 2*H*P, true);
    if (!p.ok) {
        printf("GDP_PARITY_FAIL tokens=%lld nmse=%.9g max_abs=%.9g\n", (long long) tokens, p.nmse, p.max_abs);
        return false;
    }

    const int repeats = tokens <= 4 ? 100 : tokens <= 128 ? 20 : 8;
    std::array<double, 5> base{}, cand{}, speedup{};
    for (size_t i = 0; i < base.size(); ++i) {
        // Alternate order to reduce clock/temperature bias.
        if (i%2 == 0) {
            cand[i] = timed(backend, b, repeats);
            base[i] = timed(backend, a, repeats);
        } else {
            base[i] = timed(backend, a, repeats);
            cand[i] = timed(backend, b, repeats);
        }
        speedup[i] = base[i]/cand[i];
    }
    const auto print_samples = [](const std::array<double, 5> & values) {
        printf("[%.6f,%.6f,%.6f,%.6f,%.6f]", values[0], values[1], values[2], values[3], values[4]);
    };
    printf("GDP_JSON {\"tokens\":%lld,\"steps\":%lld,\"heads\":24,\"keep\":%s,\"repeats\":%d,"
           "\"baseline_us\":%.6f,\"candidate_us\":%.6f,\"speedup\":%.6f,\"nmse\":%.9g,\"max_abs\":%.9g,\"parity\":true,\"baseline_samples_us\":",
           (long long)tokens, (long long)T, keep ? "true" : "false", repeats, median(base), median(cand),
           median(speedup), p.nmse, p.max_abs);
    print_samples(base);
    printf(",\"candidate_samples_us\":");
    print_samples(cand);
    printf("}\n");
    return true;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc != 3 || strcmp(argv[1], "--backend") != 0) {
        fprintf(stderr, "usage: %s --backend ROCm0|ROCm1\n", argv[0]);
        return 1;
    }
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name(argv[2], nullptr));
    GGML_ASSERT(backend);
    printf("backend=%s\n", ggml_backend_name(backend.get()));
    for (const int64_t tokens : {1, 4, 128, 1024}) {
        if (!bench(backend.get(), tokens)) {
            return 1;
        }
    }
    return 0;
}
