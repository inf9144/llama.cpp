#pragma once

#include "ggml.h"

// Internal op shared by model construction, backend probing and the
// standalone GPU parity benchmark. All ten sources are actual dependencies.
// Q/g use model-token units; K/V/b and replay counts use recurrent steps.
inline ggml_tensor * llama_nemochonk_gdp_native(
        ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * g, ggml_tensor * b, ggml_tensor * state,
        ggml_tensor * pk, ggml_tensor * pv, ggml_tensor * pgb, ggml_tensor * nr, bool keep) {
    ggml_tensor * args[] = {q, k, v, g, b, state, pk, pv, pgb};
    const int64_t H = q->ne[1];
    const int64_t T = q->ne[2];
    const int64_t B = q->ne[3];
    GGML_ASSERT(q->ne[0] == 128 && v->ne[0] == 64 && k->ne[2] == 3*T);
    auto * result = ggml_custom_4d(ctx, GGML_TYPE_F32, 64*H, B*(T+128), 1, 1, args, 9,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_nemo_gdp_native"));
    // ggml_custom_4d currently requires n_args < GGML_MAX_SRC.
    static_assert(GGML_MAX_SRC == 10);
    result->src[9] = nr;
    result->op_params[GGML_INTERNAL_OP_PARAMS] = keep;
    return result;
}
