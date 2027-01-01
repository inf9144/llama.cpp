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
#include <memory>
#include <vector>

// The real target-model layout: 24 heads, 128 query/key rows, 64 live value
// columns, three recurrent updates per token, 12 pending steps for MTP3.
static constexpr int64_t S = 128;
static constexpr int64_t H = 24;
static constexpr int64_t P = 12;
static constexpr int64_t V = 64;
static constexpr int64_t D = S*S*H;
static constexpr int64_t DN = S*V*H;

// Pack precisely the live data of the reference path, not an independently
// generated random workload. All transforms happen outside timed calls.
enum class layout { query, value, gate, state, gate_beta, attention };
static std::vector<float> pack(const ggml_tensor * src, layout kind, int64_t T = 0) {
    const size_t n = kind == layout::attention ? S*H*T : ggml_nelements(src);
    std::vector<float> x(n), y;
    ggml_backend_tensor_get(src, x.data(), 0, n*sizeof(float));
    const auto row = [&](size_t i, size_t count) {
        y.insert(y.end(), x.begin()+i, x.begin()+i+count);
    };
    switch (kind) {
        case layout::query:
            for (size_t i = 2*S*H; i < n; i += 3*S*H) row(i, S*H);
            break;
        case layout::gate:
            for (size_t i = 0; i < n; i += 3*H) row(i, H);
            break;
        case layout::value:
            for (size_t i = 0; i < n; i += S) row(i, V);
            break;
        case layout::state:
            for (size_t i = 0; i < n; i += S*S) row(i, S*V);
            break;
        case layout::gate_beta:
            GGML_ASSERT(n == 2*P*H);
            for (size_t i = 0; i < P*H; i += 3*H) row(i, H);
            row(P*H, P*H);
            break;
        case layout::attention:
            for (size_t i = 2*S*H; i < n; i += 3*S*H) {
                for (int64_t h = 0; h < H; ++h) row(i+h*S, V);
            }
            break;
    }
    return y;
}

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

static inputs make_compact_inputs(ggml_context * ctx, const inputs & in, int64_t tokens) {
    inputs compact = in;
    compact.q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, tokens);
    compact.v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, V, H, 3*tokens);
    compact.g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H, tokens);
    compact.state = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, V, H);
    compact.pv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, V, H, P);
    compact.pgb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H, P+P/3);
    return compact;
}

static void init_compact(const inputs & in, const inputs & compact) {
    const auto convert = [](const ggml_tensor * src, ggml_tensor * dst, layout kind) {
        const auto data = pack(src, kind);
        GGML_ASSERT(data.size()*sizeof(float) == ggml_nbytes(dst));
        ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
    };
    convert(in.q, compact.q, layout::query);
    convert(in.v, compact.v, layout::value);
    convert(in.g, compact.g, layout::gate);
    convert(in.state, compact.state, layout::state);
    convert(in.pv, compact.pv, layout::value);
    convert(in.pgb, compact.pgb, layout::gate_beta);
}

struct branch {
    ggml_cgraph * graph;
    ggml_tensor * gdn;
    ggml_tensor * state;
    ggml_tensor * pk;
    ggml_tensor * pv;
    ggml_tensor * pgb;

    branch(ggml_context * ctx, const inputs & in, int64_t T, bool keep, bool gdp,
           bool native = false, bool no_fusion = false) {
        graph = ggml_new_graph_custom(ctx, 128, false);
        const int64_t C = native ? V : S;
        const int64_t Q = native ? T/3 : T;
        const int64_t G = native ? P/3 : P;
        const int64_t state_size = S*C*H;
        if (native) {
            ggml_tensor * args[] = {in.q, in.k, in.v, in.g, in.b, in.state, in.pk, in.pv, in.pgb};
            gdn = ggml_custom_4d(ctx, GGML_TYPE_F32, C*H, Q+S, 1, 1, args, 9,
                                nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_nemo_gdp_native"));
            static_assert(GGML_MAX_SRC == 10);
            gdn->src[9] = in.nr;
            gdn->op_params[GGML_INTERNAL_OP_PARAMS] = keep;
        } else {
            gdn = ggml_gated_delta_net_ext(ctx, in.q, in.k, in.v, in.g, in.b, in.state,
                                          in.pk, in.pv, in.pgb, in.nr, keep);
            if (gdp) {
                ggml_gated_delta_net_set_gdp_layout(gdn, V, 3);
            }
        }
        if (no_fusion) {
            ggml_set_output(gdn);
        }

        // Match build_recurrent_attn_replay: CPY into distinct recurrent
        // cache buffers, followed by pending stores. The full pending
        // store fuses for T<=P; prefill only fuses the state store.
        state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state_size, 1);
        pk = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, P);
        pv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, H, P);
        pgb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H, G+P);
        const auto store = [&](ggml_tensor * src, ggml_tensor * dst) {
            ggml_build_forward_expand(graph, ggml_cpy(ctx, src, dst));
        };
        store(ggml_view_2d(ctx, gdn, state_size, 1, state_size*sizeof(float), C*H*Q*sizeof(float)),
              ggml_view_2d(ctx, state, state_size, 1, state_size*sizeof(float), 0));

        const auto pending = [&](ggml_tensor * x, ggml_tensor * dst, int64_t off, int64_t capacity) {
            const int64_t n = std::min(x->ne[2], capacity);
            store(ggml_view_4d(ctx, x, x->ne[0], H, n, 1, x->nb[1], x->nb[2], x->nb[3], 0),
                  ggml_view_4d(ctx, dst, x->ne[0], H, n, 1, dst->nb[1], dst->nb[2], dst->nb[3], off*dst->nb[2]));
        };
        pending(in.k, pk, 0, P);
        pending(in.v, pv, 0, P);
        pending(in.g, pgb, 0, G);
        pending(in.b, pgb, G, P);

        auto * attn = ggml_view_3d(ctx, gdn, C, H, Q, C*sizeof(float), C*H*sizeof(float), 0);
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
        compare_data(x, y, exact, state_padding, attn_padding);
    }

    void compare_compact(const ggml_tensor * a, const ggml_tensor * b, layout kind,
                         bool exact = false, int64_t T = 0) {
        const auto x = pack(a, kind, T);
        std::vector<float> y(x.size());
        GGML_ASSERT(ggml_nbytes(b) >= y.size()*sizeof(float));
        ggml_backend_tensor_get(b, y.data(), 0, y.size()*sizeof(float));
        compare_data(x, y, exact);
    }

    void compare_data(const std::vector<float> & x, const std::vector<float> & y,
                      bool exact = false, bool state_padding = false, bool attn_padding = false) {
        GGML_ASSERT(x.size() == y.size());
        double err2 = 0, norm2 = 0;
        for (size_t i = 0; i < x.size(); ++i) {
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

static bool check(parity & p, const branch & a, const branch & b, int64_t T, bool native) {
    if (native) {
        p.compare_compact(a.gdn, b.gdn, layout::attention, false, T);
        p.compare_compact(a.state, b.state, layout::state);
        p.compare_compact(a.pv, b.pv, layout::value, true);
        p.compare_compact(a.pgb, b.pgb, layout::gate_beta, true);
    } else {
        p.compare(a.gdn, b.gdn, S*H*T, false, false, true);
        p.compare(a.state, b.state, D, false, true);
        p.compare(a.pv, b.pv, S*H*P, true);
        p.compare(a.pgb, b.pgb, 2*H*P, true);
    }
    p.compare(a.pk, b.pk, S*H*P, true);
    return p.ok;
}

static bool bench(ggml_backend_t backend, int64_t tokens, bool native) {
    const int64_t T = 3*tokens;
    const bool keep = T <= P;
    ggml_context_ptr ctx(ggml_init({2*1024*1024, nullptr, true}));
    GGML_ASSERT(ctx);
    const inputs in(ctx.get(), T);
    const inputs candidate = native ? make_compact_inputs(ctx.get(), in, tokens) : in;
    const branch a(ctx.get(), in, T, keep, false);
    const branch b(ctx.get(), candidate, T, keep, !native, native);
    // Compare against the previous padded optimization in the same process
    // and launch geometry rather than comparing to yesterday's clock speeds.
    std::unique_ptr<branch> padded, unfused, committed, ref_commit;
    if (native) {
        padded = std::make_unique<branch>(ctx.get(), in, T, keep, true);
        if (tokens == 4) {
            unfused = std::make_unique<branch>(ctx.get(), candidate, T, keep, false, true, true);
            committed = std::make_unique<branch>(ctx.get(), candidate, T, false, false, true);
            ref_commit = std::make_unique<branch>(ctx.get(), in, T, false, false);
        }
    }
    GGML_ASSERT(ggml_backend_supports_op(backend, b.gdn));
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);
    in.init(9);
    if (native) init_compact(in, candidate);
    a.init();
    b.init();
    if (padded) padded->init();

    // Warm up both graph variants, including first capture/compilation.
    for (int i = 0; i < 4; ++i) {
        eval(backend, a);
        eval(backend, b);
        if (padded) eval(backend, *padded);
    }
    parity p;
    check(p, a, b, T, native);
    if (padded) check(p, a, *padded, T, false);
    // Test both ends of replay capacity and explicit commit, including the
    // non-fused tail/copy path. This adds no context fill and only tiny tensors.
    if (unfused) {
        for (int32_t replay : {0, 3, 12}) {
            ggml_backend_tensor_set(in.nr, &replay, 0, sizeof(replay));
            a.init(); b.init(); unfused->init(); committed->init(); ref_commit->init();
            eval(backend, a); eval(backend, b); eval(backend, *unfused);
            eval(backend, *committed); eval(backend, *ref_commit);
            check(p, a, b, T, true);
            check(p, a, *unfused, T, true);
            check(p, *ref_commit, *committed, T, true);
        }
        const int32_t replay = 9;
        ggml_backend_tensor_set(in.nr, &replay, 0, sizeof(replay));
    }
    if (!p.ok) {
        printf("GDP_PARITY_FAIL tokens=%lld nmse=%.9g max_abs=%.9g\n", (long long) tokens, p.nmse, p.max_abs);
        return false;
    }

    const int repeats = tokens <= 4 ? 100 : tokens <= 128 ? 20 : 8;
    std::array<double, 5> base{}, cand{}, speedup{}, pad{}, vs_pad{};
    if (native) {
        timed(backend, a, repeats);
        timed(backend, *padded, repeats);
        timed(backend, b, repeats);
    }
    for (size_t i = 0; i < base.size(); ++i) {
        // Alternate order to reduce clock/temperature bias.
        if (i%2 == 0) {
            cand[i] = timed(backend, b, repeats);
            if (padded) pad[i] = timed(backend, *padded, repeats);
            base[i] = timed(backend, a, repeats);
        } else {
            base[i] = timed(backend, a, repeats);
            if (padded) pad[i] = timed(backend, *padded, repeats);
            cand[i] = timed(backend, b, repeats);
        }
        speedup[i] = base[i]/cand[i];
        if (padded) vs_pad[i] = pad[i]/cand[i];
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
    if (native) {
        printf(",\"padded_us\":%.6f,\"speedup_vs_padded\":%.6f,\"padded_samples_us\":", median(pad), median(vs_pad));
        print_samples(pad);
    }
    printf("}\n");
    return true;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool native = argc == 4 && strcmp(argv[3], "--native") == 0;
    if ((argc != 3 && !native) || strcmp(argv[1], "--backend") != 0) {
        fprintf(stderr, "usage: %s --backend ROCm0|ROCm1 [--native]\n", argv[0]);
        return 1;
    }
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name(argv[2], nullptr));
    GGML_ASSERT(backend);
    printf("backend=%s\n", ggml_backend_name(backend.get()));
    for (const int64_t tokens : {1, 4, 128, 1024}) {
        if (!bench(backend.get(), tokens, native)) {
            return 1;
        }
    }
    return 0;
}
