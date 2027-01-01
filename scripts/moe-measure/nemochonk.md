# NemoChonk Nano 95B A7B: Codex compatibility and ROCm acceptance

This is an isolated migration from `codex-compat` (base
`9fb091724b5d5fa7cad3136be9276cbdfc8c8b8c`), not a change to the Qwen
production profile. The stock upstream Mistral template is unchanged.
The custom template is selected explicitly via `--chat-template-file`.

## What is changed

- Native Mistral wire format, including `[THINK]`, `[TOOL_CALLS]`,
  `[ARGS]`, and the vision marker. Preserve chronological reasoning,
  tool results and deferred tool descriptions. No Qwen control tokens.
- Compaction keeps the regular prompt (static tools included) and appends
  a final instruction. Suppress automatic tool prompt hints on this path,
  and disable the tool parser/grammar, not the historical tool definitions.
  Return an ordinary Responses checkpoint and replay it with the existing bridge.
- Client reasoning aliases: none/off/minimal/low -> low; medium/high ->
  high; xhigh/max/ultra -> max. Native Mistral has no reasoning-off mode;
  "none" is compatibility, not a way to turn reasoning off. Keep the same
  effort when compacting to retain the exact prefix.
- Deferred tool allow-lists, custom apply_patch (retain the constraint in
  the grammar, remove its regex from the prompt), native structured output.
  All changes are scoped to the explicit NemoChonk-Codex template.

The existing fork-wide Responses bridge, expert cache, prefill miss staging,
SSD prompt cache and ROCm kernels are reused without new kernel changes.
The default NemoChonk indexer/recurrent/attention graph remains upstream.
An opt-in query-row-tiled indexer/Top-K experiment is described below.
Qwen-specific QSA and DFlash paths are **not** forcibly enabled on this architecture.
Correctness, support for MTP+vision, cache placement, peak VRAM and performance
must be established by the runs below before considering production.

## First run: 24 + 16 GiB

Stop the production server first. No existing model or SSD cache is removed.
The harness starts its own loopback server and kills only its process group.
By default the harness uses native llama.cpp HF notation:
`-hf ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:<quant>`.
Existing cached GGUFs are reused by llama.cpp; missing files are downloaded
on demand. `--spec-type draft-mtp` automatically resolves the repository's
MXFP4 MTP sidecar in MTP cases. The vision phase enables automatic projector
resolution (Q8_0 preferred to BF16 by the current downloader for IQ3); other
phases explicitly disable mmproj. CPU projector placement is unchanged.
The initial download is included in server startup, not in the measured
prompt/decode timings. It builds with ROCm 10.1 in a separate build directory
and runs the C++ regression binaries first.

```bash
python3 scripts/moe-measure/nemochonk_ab.py --phase quick --quant IQ3_XXS --compaction-smoke
```

Add `--offline` to require existing HF cache entries (no network access).
If necessary, raise `--startup-timeout` for the first download.
To use explicitly stored GGUFs instead, add `--models-dir /path/to/ggufs`.
The original expected local filenames are:

- `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf`
- `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` (for comparison)
- `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`
- `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (only vision phase)

Omit `--quant IQ3_XXS` to test both quants; this can download both model
files if not already cached. Use `--hf-repo owner/repo` for an alternative
compatible repository, with the selected quant appended automatically.
Use `--dry-run` to see full argv without building or starting anything.
For an already built matching binary, use `--binary /path/to/llama-server`.
Do not use an older binary for the template tests.

Initial placement hypothesis: full GPU layers, CPU input embedding,
output on ROCm0, 58:42 layer split, standalone MTP on ROCm0 with all of its
layers offloaded and CPU input embedding. With 40 GiB total, free VRAM on
each card and graph/compute buffers matter as much as the total. These are
test defaults, not established production settings. No automatic fit or
expert cache in the resident experiment; an OOM is valuable evidence.
In the cache experiment, use explicit host-expert placement and
`--moe-cache-fit` (or `--cache-mib` for a controlled budget). A cache run can
be started independently after a resident failure:

```bash
python3 scripts/moe-measure/nemochonk_ab.py --phase quick --quant IQ3_XXS --placement cache --compaction-smoke
```

## Acceptance matrix

| Phase | Checks |
|---|---|
| quick | 32k context, 8k prompt, cold/warm AR vs MTP-3, actual greedy token IDs, draft acceptance, per-card VRAM. Optional live compaction smoke. |
| compat | Render normal vs compaction with tools, compare bytes and actual token LCP, Responses SSE checkpoint, cached token count and checkpoint replay. |
| matrix | MTP lengths 0/1/2/3 on either quant. Compare same token input, same sampler, generated token LCP and speed. |
| long | 128k/256k/400k/500k allocated ctx with 90% synthetic prompt fill, cold/warm speed and near-450k compaction at final context. |
| ssd | Evict prompt, restart server, repeat exact token prompt, inspect restored cache and output. |
| vision | CPU Q8 projector. Synthetic two-color image as both user and tool output through Responses; verify MTP compatibility. |
| profile | Short standalone rocprofv3 kernel, copy, HIP API and optional allocation traces. Routing trace only with explicit --trace, since it alters the expert-cache path. |
| all | All phases except profile (which is a separate, deliberately intrusive run). |

Run separately rather than launch the entire matrix at once during the first
iteration. Examples after the first handoff:

```bash
python3 scripts/moe-measure/nemochonk_ab.py --phase matrix --quant IQ3_XXS --placement cache
python3 scripts/moe-measure/nemochonk_ab.py --phase compat --quant IQ3_XXS
python3 scripts/moe-measure/nemochonk_ab.py --phase long --quant IQ3_XXS
python3 scripts/moe-measure/nemochonk_ab.py --phase ssd --quant IQ3_XXS
python3 scripts/moe-measure/nemochonk_ab.py --phase vision --quant IQ3_XXS
python3 scripts/moe-measure/nemochonk_ab.py --phase profile --quant IQ3_XXS --measure
```

Use `--case` with a substring of the dry-run label to rerun a single case,
`--tensor-split` to adjust card placement, `--contexts` to select long
contexts, `--long-draft 0` for AR controls, `--trace` to collect expert
routing, and `--measure` for the instrumented build. Do not compare profiled
or instrumented throughput directly with non-instrumented throughput.
The optional `--workload` must be a sanitized text file; the archive retains
all request/response data. The synthetic workload measures fill/compute and
cache behavior, not long-context reasoning quality.

## Handoff and gates

Return the printed `bench-results/nemochonk-*-handoff.tar.gz`.
It includes revision, requested HF references or local model sizes, binary/template hashes, commands,
build/test logs, server logs, sampled GPU/host memory, exact completion
tokens, JSON timings and API/SSE logs, and optional trace CSVs/summary.
It retains failures (including load OOMs) and proceeds with independent cases.
SSD snapshots remain in their isolated cache directory outside the archive;
delete manually when no longer needed. Each case defaults to a 20,000 MiB
SSD cache budget; keep adequate free space if running a large matrix.
Do not start a parallel production server while measuring.

The report's "ok" is a completed experiment, not a production approval.
Review these separately:
1. C++ tests pass, unchanged Qwen regression; native chat, tools, structured
   response and Responses event lifecycle correct.
2. Compaction byte and token LCP are exact, cached tokens close to the prior
   input length (short provisional tolerance 5%, capped at a checkpoint
   interval), usable summary, no tool event and replay works.
   Exact token LCP alone does not prove the KV/recurrent state was reused.
3. No significant MTP correctness regression; greedy-token divergences are
   investigated rather than assumed to be errors (batch-dependent numerics).
   Quant comparisons are not exact-output equivalence tests.
4. No OOM, fallback or hidden placement regressions, acceptable per-GPU
   peaks and warm/cold speed. Check graph splits, KV and expert-cache budgets.
5. SSD actually restores tokens after process restart. CPU vision works
   for user and tool images. Only after these pass choose production settings.

## Candidate production configuration (after measurement)

Keep existing Codex provider, API and catalog alias. Use
`model_context_window = 500000` and
`model_auto_compact_token_limit = 450000` in the Codex config, and update
matching context values in the model catalog. Use high default client
reasoning, preserve prior reasoning, and do not claim that none disables it.
Set the server's context size to 500000 (or a verified aligned allocation),
reasoning budget 24000, `--reasoning-preserve`, CPU projector, and the explicit
NemoChonk template. Generate the provisional argv with the harness dry-run.
The production split, cache budgets, batch sizes and MTP n-max must be chosen
from the actual logs; no production files are overwritten.


## Exact indexer/Top-K tiling (experimental)

The stock score tensor is `n_kv * n_query_rows * sizeof(float)`. The
candidate computes the full key range for each group of query rows and runs
the existing Top-K immediately, then concatenates only I32 indices. It
keeps the existing Lightning Indexer and Top-K kernels, masks, KV type,
top-k width and attention implementation. This is graph-level tiling, not
a new single fused GPU kernel; the downstream dense mask still exists.
The smaller graph intermediate is visible to the GGML allocator and is
not replaced by hidden backend scratch. Decode-sized batches use the
original graph; short final tiles are balanced to avoid changing the
4-head HIP tile/vector kernel selection.

`LLAMA_NEMO_INDEXER_TILE=32` enables the candidate in the server process;
unset or `0` is the upstream reference. Supported tiles are 16, 32, 64,
128. The mode is fixed for the process lifetime. The harness explicitly
sets it for each case, adds the tile to the run label and report, and
records GPU GTT as well as VRAM peaks. For an identical A/B repeat of
the 500k allocation/32k prompt baseline:

```bash
python3 scripts/moe-measure/nemochonk_ab.py \
  --phase quick --quant IQ3_XXS --placement cache \
  --tensor-split 58,42 --cpu-moe-layers 12 --cache-mib 2048,0 \
  --short-context 500000 --prompt-tokens 32768 \
  --ubatch 128 --draft-ubatch 128 --case mtp3 \
  --compaction-smoke --offline --indexer-tiles 0,32
```

The harness builds and runs `test-nemochonk-indexer` on CPU, and runs its
explicit backend variant on both selected GPUs when any candidate tile
is enabled. Tests compare selected ID sets (Top-K order is unspecified),
including tail shapes, F16/Q8_0 keys, causal masks with fewer than K valid
cells, mask broadcasting and ties. It also measures 500k x 128 and
500k x 1024 allocator sizes without physically allocating the long-context
tensors, with and without the downstream dense mask.

A/B comparison: use `indexer_comparisons` in report.json; check identical
settings, greedy token prefix, MTP acceptance, compute reserves, prompt
and decode timings, and actual peak VRAM/GTT. The measured VRAM target
under load is 500–600 MiB free on ROCm0 (desktop GPU) and 300–400 MiB on
ROCm1. These are tuning goals, not enforced safety guarantees. Keep the
same cache, layer split and ubatches for the first A/B, then retune
expert cache and increase both ubatches in separate steps. Do not treat
a short prompt at 500k allocated context as a 450k long-context acceptance
test. ROCm performance and output equivalence require the actual machine.


## First production-path profile

Use the identical verified server binary; no model/kernel changes or rebuild
are needed for this script-only update. With the successful 500k allocation,
profile a single 16k cold prompt and warm replay, with MTP3 and 64 decode
tokens, keeping the previous cache and ubatch settings. This is a useful
initial dynamic GPU trace, not a deep-context benchmark.

```bash
python3 scripts/moe-measure/nemochonk_ab.py \
  --phase profile --quant IQ3_XXS --placement cache \
  --tensor-split 58,42 --cpu-moe-layers 12 --cache-mib 2048,0 \
  --short-context 500000 --prompt-tokens 16384 --completion 64 \
  --ubatch 128 --draft-ubatch 128 --indexer-tiles 0 --offline \
  --binary build-rocm-nemochonk/bin/llama-server --skip-tests
```

Only reuse a binary whose hash/revision has already been tested. Omit
`--binary` and `--skip-tests` to rebuild and test. Profiling does not
implicitly enable expert routing traces (which disable in-graph cache
lookup); use `--trace` separately only when deliberately diagnosing
routing. The handoff includes raw per-agent rocprof CSVs, API calls,
optional allocation trace, GPU memory samples, server log, and raw
kernel-name summaries. Request responses include observations of host
clocks to aid offline timing alignment; do not assume matching epochs
without validation. Tracing itself introduces overhead, so compare normal
unprofiled timings for speed acceptance. The initial profile will inform
which indexer/Top-K, masked attention, recurrent and MoE kernels to
optimize; actual 450k behavior must be verified separately as needed.

### Backend-local indexer / sparse-attention crossover (2026-12-30)

The 500k allocation / 16,384-token rocprofv3 handoff (131530-28108) shows
10.28 s MMQ, 8.30 s CPU-to-XTX copies, 0.97 s flash attention,
0.163 s indexer, 0.102 s radix top-k and 0.013 s top-k mask in the cold
request (summed GPU durations, not additive wall time). Attention grows
roughly 5x between the first and last ~4k tokens. Measure the long-context
operators directly before spending time filling another 450k context.

The experimental backend-local internal op keeps the exact upstream
indexer and top-k arithmetic. On ROCm it executes the score tiles and
top-k on the same stream into a single I32 result, with private score
scratch included in the allocator's result size. This is a node-level
fusion, not a single fused GPU kernel. It avoids cross-node score views
and concat lifetimes. Top-k's existing internal scratch pool still applies.
Only NemoChonk, Q8_0 indexer keys, single stream, 128D x 4, top-k 2048,
query width larger than the opted-in tile are eligible. No default change.

Run the model-free crossover first, on both GPUs (no HF download or server
startup, no context fill; builds only the existing test target):

```bash
python3 scripts/moe-measure/nemochonk_kernels.py
```

It tests exact selected-cell sets (including ties and padding), allocator
reserve-only 500224 x 128/1024, plus 16384/131072/500224 KV cells x 1/4/128
queries plus one 500224 x 1024 case, using Nemo's actual 256D, 16:1 Q8_0 attention. It alternates warm
baseline/candidate graph timings. The sparse FA candidate uses **host-prepared
sorted/valid indices from the exact same top-k selection** in this test:
its speed is the optimistic attention-only bound, **not** end-to-end sparse
selection speed. Dense timings include top-k mask construction; sparse
timings do not include compact-filter/sort. NMSE and maximum absolute error
are logged; a sparse tolerance failure is recorded and disqualifies that
shape, without aborting the rest of the matrix. Sparse FA is not enabled
in the production model by this change.

Only after reviewing the crossover and the exact ROCm regression, an
optional full-model A/B (same memory setup as the previous baseline):

```bash
python3 scripts/moe-measure/nemochonk_ab.py --phase quick --quant IQ3_XXS \
  --placement cache --short-context 500000 --prompt-tokens 32768 \
  --case mtp3 --tensor-split 58,42 --cpu-moe-layers 12 --cache-mib 2048,0 \
  --ubatch 128 --draft-ubatch 128 --indexer-backend-tiles 0,32 \
  --compaction-smoke --offline
```

This switch uses the separately labelled backend-local candidate
(`LLAMA_NEMO_INDEXER_BACKEND_TILE`); the older graph-level tiling remains
available for comparison through `--indexer-tiles`. Keep both disabled by
default until the full model verifies correctness, peak VRAM/GTT, speed
and compaction equivalence. CPU oracle and synthetic short-visible-cell
attention parity passed locally; HIP compilation/testing requires hardware.

### Direct sparse attention integration (opt-in)

The completed 133514-36907 handoff on both RDNA3 devices passed exact
indexer selection and all attention tolerance checks. At 500224 cells,
backend-local tile32 reduces the indexer-only allocation from 245.25 to
62.06 MiB (128 queries) and 1962.00 to 69.06 MiB (1024 queries), at about
1.4% extra time at that depth. The earlier **attention-only** upper bound
is 17–48x on the XTX and 19–41x on the 7800 XT for the tested long-context
shapes, not end-to-end inference speed.

The new experiment eliminates the dense top-k attention mask in eligible
Nemo layers. A backend-local filter/radix-sort (bitonic fallback) consumes
the same top-k IDs and original, binary causal mask, produces sorted
valid physical cells with -1 padding, and feeds the existing RDNA3 Q8
sparse FA. It preserves the exact selected-cell set; the floating-point
reduction order can differ slightly. The original causal mask is still
needed by the indexer. Keep the dense path for unsupported devices,
shapes, cache placements and shorter KV extents. Both optimizations are
off by default. The native dense path and existing Qwen paths are
unchanged when the switches are off.

The updated model-free test includes the real backend filter/sort
(ATTENTION sparse_filter_fa_us), verifies the selected IDs against a
host reference, and also measures the full indexer+selection+attention
graph (COMBINED) at 500224 x 128/1024, plus a short CPU oracle.
The driver exits nonzero on incomplete matrices or failed parity.
After it passes, run the exactly paired full-model comparison:

```bash
python3 scripts/moe-measure/nemochonk_kernels.py && \
python3 scripts/moe-measure/nemochonk_ab.py --phase quick --quant IQ3_XXS \
  --placement cache --short-context 500000 --prompt-tokens 32768 \
  --case mtp3 --tensor-split 58,42 --cpu-moe-layers 12 --cache-mib 2048,0 \
  --ubatch 128 --draft-ubatch 128 --kernel-ab --compaction-smoke --offline
```

The pair is dense/upstream baseline vs backend-local tile32 plus
`LLAMA_NEMO_SPARSE_MIN_KV=16384`. The latter threshold is a conservative
initial crossover, not a tuned optimum. Independent experiments may use
`--indexer-backend-tiles 32 --sparse-min-kv 16384`. Server logs and the
report identify layer selection, fallback, memory, cold/warm timing,
greedy token LCP, MTP and compaction behavior. The full model uses a
32k actual prompt with 500k reserved, not a 450k context fill. Local
CPU parity and graph C++ syntax checks passed; ROCm compile/run and
end-to-end scheduler behavior remain hardware validation items.

### Automatic dispatch and short ubatch tuning (accepted 134940-43339)

Both model-free GPU regressions and the paired 500k-reserved/32k-filled
full model A/B passed on both RDNA3 devices. All 128 greedy tokens and
MTP acceptance were identical; compaction reused 249/253 tokens in both
runs. Prefill 603.16 -> 611.44 t/s; cold decode 94.75 -> 99.98 t/s;
warm decode 107.04 -> 114.09 t/s. Minimum free driver VRAM increased
by 517 MiB (XTX) and 198 MiB (7800 XT). All nine main/draft attention
layers selected the candidate. At 500224 cells the combined graph
is 4.80/4.87x faster at width 128 and 4.12/4.07x at width 1024.

Automatic Nemo dispatch now uses direct sparse attention from 16384
KV cells on supported RDNA3 Q8 shapes, and backend-local tile32 when
the conservative estimated score-scratch saving is at least 16 MiB
and the KV extent is at least 16384 cells. This heuristic avoids
short-prefill overhead and leaves decode/verification untiled.
The exact crossover is not yet fully tuned. The existing diagnostic
overrides remain temporarily available for controlled A/B and rollback
during long-context acceptance; ordinary runs require none. The
harness unsets the experimental switches by default; explicit legacy
indexer sweeps still isolate against dense attention.

For the next step, measure ubatches with the actual 500k graph reserve
and a short, identical 8192-token cold/warm request. Keep batch=1024,
draft ubatch=128, placement, split and expert cache fixed. Build and
run regressions just once. The sample-based guard skips fill when a
GPU is below its requested post-startup reserve, and terminates the
owned server process group after sustained severe VRAM/GTT pressure.
AMD driver counters are device-wide, not per-process, and 0.5-second
sampling cannot guarantee prevention or detection of all transient
evictions. The report ranks only completed cases meeting the sampled
reserves and GTT growth limit. This does not yet tune expert cache or
test long-context quality.

```bash
python3 scripts/moe-measure/nemochonk_ab.py --phase tune --quant IQ3_XXS \
  --placement cache --short-context 500000 --prompt-tokens 8192 \
  --completion 64 --tensor-split 58,42 --cpu-moe-layers 12 \
  --cache-mib 2048,0 --draft-ubatch 128 --tune-ubatches 128,256,512,1024 \
  --tune-reserve 0000:03:00.0=600 --tune-reserve 0000:14:00.0=350 --offline
```

Once a safe ubatch is identified, use the remaining per-device headroom
to compare resident expert placement versus larger hot expert cache.
Only then perform the full-depth run. At 8k the sparse path need not
execute during the request; the 500k reserve and previous A/B establish
its graph memory effect. The final long-context run must verify actual
dispatch, memory stability, decode, SSD cache and compaction.

### All-XTX dynamic expert cache and progressive long-context acceptance

At 500k reserved/8192 filled, batch and ubatch 1024, split 58:42, draft
ubatch 128, the 1523/1524 handoffs compare fixed 12-layer host experts
with cache 2688 MiB (A), 11-layer host experts with cache 2048 MiB (B),
and all layers assigned to ROCm0 with their routed experts on host
(24 initial layers, cache 14304 MiB on ROCm0 only; C). B actually has
the same static placement as the 12-layer/2048 MiB reference; the
boundary layer has no additional routed weights. ROCm1 stays resident,
as does the draft.

C has 18912 MiB host experts on ROCm0, 14297.31 MiB actual device cache,
and only 1605.11 MiB main model weights statically resident there.
The 7800 XT still holds 13223.32 MiB of main model weights. A/C prefill
1377/1455 t/s, cold decode 110.47/140.51 t/s, warm decode 117.91/149.45
t/s; decode hit rates 79.17/99.55% and prefill hit rates 55.41/93.68%.
Minimum sampled free memory C is 640 MiB and 25 MiB, with no meaningful
device-wide GTT growth during the short run. These figures are for a
synthetic repeated-document prompt, not general agent quality or
long-context stability.

The dedicated `accept` phase makes progressively longer Responses
requests using the same developer message, tools, checkpoint key and
growing user text. It measures the actually rendered token size,
validates that its prefix grows, logs observed prefix reuse, new prompt
tokens and decode timings, and writes progressive.json after each
depth. At the final depth it reuses that request as the compaction
seed instead of filling the long prompt again. The compaction prefix
is checked using actual rendered bytes and token IDs, followed by
a real checkpoint lifecycle and replay. A low cache reuse or changed
render stops the sweep rather than silently paying for another full
fill. Input sizes are within about 1024 tokens below the requested
depth (plus BOS). Compaction acceptance requires prefix reuse, a
complete checkpoint and successful key recovery. This is a functional
smoke test, not a long-context quality benchmark. Memory observation
remains passive; no artificial VRAM threshold or tune guard in accept.

```bash
python3 scripts/moe-measure/nemochonk_ab.py --phase accept --quant IQ3_XXS \
  --placement cache --short-context 500000 \
  --accept-depths 32768,128000,256000,450000 --completion 128 \
  --tensor-split 58,42 --cpu-moe-layers 24 --cache-mib 14304,0 \
  --batch 1024 --ubatch 1024 --draft-ubatch 128 \
  --binary build-rocm-nemochonk/bin/llama-server --skip-tests --offline
```

This is a Python-only harness change, so the existing tested binary can
be reused if it is still the accepted 865963a build. Local mock tests
validate staged requests, the reused final seed, interruption on lost
prefix and the original compaction path. Real model/ROCm validation of
the progressive phase remains pending. SSD restore and image/tool image
fixtures remain separate acceptance checks.

### Vision CPU vs transient GPU + scheduler diagnostics

Build `llama-server` and `test-mtmd-model`. With the server stopped,
run `test-mtmd-model --streamed` for the synthetic Pixtral CPU/GPU parity test
(including an artificially insufficient memory budget and CPU re-encode).
Use the usual production context, batch, cache and MTP configuration for both
runs. No prompt-cache snapshot or 500k-token fill is needed.

1. CPU baseline: start the normal server with `--no-mmproj-offload`, piping
   console output to `tee /tmp/nemochonk-vision-cpu.log`.
   Run `python scripts/moe-measure/nemochonk_vision_ab.py --label cpu --server-log /tmp/nemochonk-vision-cpu.log`.
2. Stop the server. Replace `--no-mmproj-offload` by
   `--mmproj-offload-dynamic`, keep other arguments unchanged, and pipe output
   to `tee /tmp/nemochonk-vision-dynamic.log`.
   Run `python scripts/moe-measure/nemochonk_vision_ab.py --label dynamic --server-log /tmp/nemochonk-vision-dynamic.log --require-gpu`. Reuse an existing CPU baseline if the model and settings are unchanged.
3. Return both handoffs. Optional `--image path` (repeatable) replaces the two
   synthetic test images. The images themselves are not archived.

Dynamic vision is experimental. Pixtral still images (including NemoChonk)
now prefer streaming the existing CPU-resident projector weights through the
GPU scheduler. The scheduler reuses the temporary storage for weight copies
between splits. Each actual image is measured before allocation; the report
includes the compute estimate and GPU matmul count. On Linux, AMD sysfs
physical VRAM counters bound the runtime free-memory estimate when available. Full-resident temporary
GPU encoding is still available for unsupported batches if it fits. The
server chooses a GPU with enough space, and if needed temporarily releases
that device's target-model compute reserve. It does not release KV buffers,
model weights, or the permanent MoE cache. The GPU vision instance is
destroyed before returning the borrowed reserve. If no GPU plan succeeds,
encoding falls back to CPU. The
optional `--mmproj-dynamic-reserve-mib` (256 by default) is a temporary
vision-only safety margin, not a limit on the production MoE cache.
`--mmproj-device ROCm1` restricts the dynamic device selection to one GPU.

The allocator callback logs unexpected reallocations at INFO only when their
cumulative count reaches a power of two; DEBUG keeps individual events.
The new graph-replan summaries count the scheduler's allocation-plan rebuilds
(including expected topology changes) and how many increase the aggregate
compute buffer size, separately for target and draft. Reserve time includes
the synchronization required by the replan. These are lifetime counters, not
request-local; compare consecutive observations. This change does not yet
eliminate the allocator work itself.

## RDNA3 fusion and low-bit MMB crossover

`--phase optimize` runs three short real-model cases with the same model,
cache budget, reserved context, ubatch, token fixture, greedy seed and MTP
length (3 by default). No long context-fill or profiler.

1. `baseline`: previous kernel dispatch (both new fusion and low-bit MMB
   disabled). The HC dependency order in the graph is shared by all cases.
2. `fusion`: default RDNA3 fused softcap+ReLU² and three-stream residual
   write, with the original low-bit matrix dispatch.
3. `lowbit`: the production RDNA3 policy, including BF16 WMMA prefill GEMM
   for IQ3_XXS/IQ2_S (dense, routed and streamed experts). Quantized weights
   remain unchanged; BF16 rounding of activations and decoded weights
   means numerical parity, not necessarily bitwise equality. The default
   retains the existing shape/device/batch constraints and fallback paths.

Validation on RX 7900 XTX + RX 7800 XT: both devices passed all 16 targeted
CPU-reference tests. With 128k prompt and 2048 greedy output tokens, the
combined optimized paths produced identical token IDs (cold and warm),
prefill improved from 1263 to 1335 t/s, and cold/warm decode from 107.5/108.1
to 110.2/111.7 t/s. MTP acceptance was 68.00% vs 68.27%. Live Codex tool
calling was also checked by the operator. These measurements establish
the crossover on NemoChonk; other models/shapes have not been profiled.

The harness first executes targeted CPU-reference parity tests on both
ROCm devices, then measures one cold and one cached repeat per case.
The report includes exact greedy token prefixes, dispatch markers,
prefill/decode timings and per-device VRAM/GTT peaks. A missing marker
is evidence of a missed dispatch, not evidence of a speedup.
Stop the live server and use its actual cache budget, for example:

```bash
python scripts/moe-measure/nemochonk_ab.py \
  --phase optimize --quant IQ3_XXS --placement cache \
  --short-context 500000 --prompt-tokens 32768 --completion 96 \
  --tensor-split 58,42 --cpu-moe-layers 24 --cache-mib 14304,0 \
  --batch 1024 --ubatch 1024 --draft-ubatch 128 --long-draft 3 \
  --rocm /opt/rocm --build-dir build-rocm-nemochonk-system --jobs 28 --offline
```

The two environment variables are diagnostic controls for the crossover:
`GGML_HIP_NEMO_FUSIONS=0` or `GGML_HIP_MMB_LOWBIT=0` restores the respective
previous path. Neither is required in production. Existing MMVQ small-batch
decode behavior is unchanged. For testing another architecture, the opt-out
allows a controlled comparison with the previous dispatch policy.

## GDP (Gated DeltaProduct) RDNA3 experiment

NemoChonk's 128-dimensional keys/queries and 64-dimensional values use a
square GDN state with 64 permanently zero columns. Each real token has three
delta updates: the log gate is nonzero only at the first, and the query is
nonzero only at the last. The graph explicitly annotates these invariants.
The candidate assigns GPU lanes only to the 64 active columns, omits the
zero query readouts and redundant gate exponentials, and still performs all
three recurrent updates. It materializes the padded zeros in attention,
state snapshots, and pending values, including the fused cache-store path.
It retains the existing padding, data types, and state/cache serialization
layout. No SSD cache format migration is necessary.

For now the candidate is opt-in via `GGML_HIP_NEMO_GDP=1` on RDNA3 F32
scalar-gate GDN with the explicit 64/128, three-step hint and either replay
or at most 12 recurrent steps. Long non-replay prefill and other layouts
keep their existing dispatch. `--phase gdp` runs only the already optimized
production baseline and the GDP candidate, with a fixed VRAM budget and MTP3.
Before benchmarking, it checks the seven targeted GDP tests on each GPU
against CPU, including keep/commit, replay, snapshots, pending-store
fusion and an actual 1024-token-shaped prefill. The test stops if the
candidate dispatch markers for replay, fused stores, or no replay are absent.
The model benchmark records cold/warm timings, token parity, VRAM/GTT, and
dispatch evidence. Start with a short 32k fill; do not repeat the expensive
long-context acceptance until the short crossover and correctness pass.

```bash
python scripts/moe-measure/nemochonk_ab.py \
  --phase gdp --quant IQ3_XXS --placement cache \
  --short-context 500000 --prompt-tokens 32768 --completion 512 \
  --tensor-split 58,42 --cpu-moe-layers 24 --cache-mib 14304,0 \
  --batch 1024 --ubatch 1024 --draft-ubatch 128 --long-draft 3 \
  --rocm /opt/rocm --build-dir build-rocm-nemochonk-system --jobs 28 --offline
```

### Model-free GDP launch geometry crossover

The initial real-model GDP candidate passed all seven tests on each GPU
and returned identical 512 greedy tokens; 32k prefill was 1.55% slower,
cold decode 0.82% faster and warm decode 0.36% faster. Do not enable it
by default based on this single pair. To isolate GPU occupancy and lane
mapping, stop the model server and run:

```bash
python scripts/moe-measure/nemochonk_gdp_ab.py \
  --rocm /opt/rocm --build-dir build-rocm-nemochonk-system --jobs 28
```

This builds only the standalone GGML benchmark (no server rebuild or GGUF),
and tests six launch geometries on each GPU. Every point compares the
original full-width kernel with the candidate in the same process, using
the real 24 heads, 1/4/128/1024 model tokens (3/12/384/3072 recurrent
steps), replay and the fused state/pending stores. It warms both graphs,
checks attention, state, pending data and padding, then alternates five
timing pairs. The timings are synchronized GPU graph calls, not isolated
hardware timer samples. The raw sample vectors, dispatch markers and
parity evidence go into the handoff. The diagnostic controls
`GGML_HIP_NEMO_GDP_COLS` (1/2/4) and `GGML_HIP_NEMO_GDP_WARPS` (0=auto,
1/2/4) affect only the opt-in GDP path. The default production dispatch is
unchanged. A new lane-reduction order may round differently; numerical
parity here is not a substitute for subsequent real-model greedy parity.

### Native rectangular GDP experiment (model-free)

The next candidate removes the padding from the *representation*, not just
the work on padding lanes. Its private HIP op consumes the true 128x64
F32 state, one 128-wide query and one gate per model token, and three
128-wide keys, 64-wide values and betas. The kernel unrolls the three
updates per token: decay on the first update, no decay on the latter two,
one readout on the last. Replay uses compact pending values and gates.
The existing cache-store fusion also recognizes this private op.

```bash
python scripts/moe-measure/nemochonk_gdp_ab.py \
  --native --rocm /opt/rocm --build-dir build-rocm-nemochonk-system --jobs 28
```

The six geometries per GPU now compare three paths in each process:
unannotated GDN, the previous padded GDP, and native GDP. All live input
values are identical, and packing happens outside timing. Besides the
four timed token widths, the four-token case checks replay at 0, 3 and
12 steps, keeping and committing state, and explicitly unfused stores.
The handoff requires both fused and unfused native dispatch evidence.
The model-free experiment does not need a model or the server; model-level
parity and performance are checked separately.

### Native GDP model integration and qualification

The native rectangular operation is now selected by default at recurrent
cache allocation, when the NemoChonk layout matches the validated
128x64/three-step shape, F32 recurrent state, single-slot MTP replay
(up to three draft tokens), and every recurrent layer device supports
the native RDNA3 operation. Layer/no split is supported; CPU, unsupported
GPU backends, non-replay and multi-slot runs retain the square GDN layout.
The graph consumes true queries, values and gates, packs the strided
value view without zero padding and preserves replay and fused stores.
The default launch is two columns per wave, with two waves per CTA on
Navi31 and four on Navi32. The compact recurrent state uses half the
state bytes, and reduces pending V and gate storage. The attention KV,
MoE cache, and draft weights are not reformatted.

Old NemoChonk SSD files remain on disk but are excluded using the actual
target and draft state-layout compatibility IDs. Padded and native
layouts have distinct v3 fingerprints, even for the same GGUF. The
existing v2 namespaces and file format of other architectures are
unchanged. No global cache deletion is required. The diagnostic
`LLAMA_NEMO_NATIVE_GDP=0` forces the reference layout.

Stop the running server and run this one short model crossover, with the
same context reservation, MoE budget and MTP3 for both cases:

```bash
python scripts/moe-measure/nemochonk_ab.py \
  --phase native-gdp --quant IQ3_XXS --placement cache \
  --short-context 500000 --prompt-tokens 32768 --completion 512 \
  --tensor-split 58,42 --cpu-moe-layers 24 --cache-mib 14304,0 \
  --batch 1024 --ubatch 1024 --draft-ubatch 128 --long-draft 3 \
  --rocm /opt/rocm --build-dir build-rocm-nemochonk-system --jobs 28 --offline
```

This checks one default geometry per GPU first, then two 32k model
workloads (reference and actual auto-selected native), cold/warm PP/TG,
greedy token parity, MTP acceptance, fusion markers and memory peaks.
The native case additionally displaces its slot to SSD and restarts the
server, checks a real SSD hit and near-complete prompt reuse, and runs a
short Responses compaction and resumed key recovery. No 450k fill is
necessary for this first qualification. The new production path must
still pass this real-model qualification on the user's hardware.
